#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Who paces a decode step: the host of card 0, of card 1, or the GPUs?

    python3 tools/merlin/step_stamps_report.py merlin-step-stamps-rank*.ndjson

Reads the files of all ranks of one engine started with ``MERLIN_STEP_STAMPS=N``
(vllm/merlin/step_stamps.py) and prints, for decode steps, the medians per step:

* ``period``: from the end of one forward to the end of the next, on the GPU;
* ``wait<=``: the most this rank's GPU can have waited for its own host in the step.
  Work between two points was submitted by the second point's host time; only if the
  GPU reached the first point earlier can it have run dry, and no longer than that.
  A small value clears the host. A LARGE ONE DECIDES NOTHING: a host that submits each
  launch just in time gets one too. Then compare the GPU time of that part between
  steps with a large value and steps with none: only a wait makes it longer;
* ``late``: how much later than the earliest rank this rank's GPU started the forward.
  The other ranks wait that long at the first all-reduce;
* GPU time of the forward, sampling, drafter, lookup and the rest of the step. The
  drafter's work is the same in every step at a fixed request count, so its time also
  shows the GPU clock.

Steps are split by whether the lookup check ran on the GPU, and by whether the reply is
copying: the check ran in at least two thirds of the nine steps around. On copied text
a step costs about 0.35 ms more than on new text, with or without its own check
. Steps 0.75 to 1.0 s after a reply starts are left out: the cards slow down for
a moment there, whatever the text.
"""

import argparse
import json
from statistics import median

FORWARD_START, FORWARD_END, DRAFT_START, DRAFT_END, LOOKUP_END, STEP_END = range(6)
PARTS = (
    ("forward", FORWARD_START, FORWARD_END),
    ("sample", FORWARD_END, DRAFT_START),
    ("draft", DRAFT_START, DRAFT_END),
    ("lookup", DRAFT_END, LOOKUP_END),
    ("rest", LOOKUP_END, STEP_END),
)
SLOW_FROM, SLOW_TO = 0.75, 1.0  # seconds into a reply
AROUND = 4  # steps on each side that decide whether the reply is copying


def load(paths):
    """{rank: {seq: step}}; host and GPU times in microseconds of the shared clock."""
    ranks = {}
    for path in paths:
        with open(path, encoding="utf-8") as lines:
            for text in lines:
                if not text.strip():
                    continue
                run = json.loads(text)
                base = run["mono_ns"] / 1e3
                steps = ranks.setdefault(run["rank"], {})
                for seq, tokens, reqs, _, lookup, host, gpu in run["steps"]:
                    steps[seq] = {
                        "tokens": tokens,
                        "reqs": reqs,
                        "lookup": lookup,
                        "host": [None if h is None else base + h for h in host],
                        "gpu": [None if g is None else base + g for g in gpu],
                    }
    return ranks


def host_wait(step, following):
    """Upper bound of the time the GPU ran dry between this step's forward end and the
    next one's."""
    points = [(step["host"][k], step["gpu"][k]) for k in range(FORWARD_END, STEP_END + 1)]
    points += [(following["host"][k], following["gpu"][k]) for k in (FORWARD_START, FORWARD_END)]
    points = [p for p in points if p[0] is not None]
    return sum(
        max(0.0, min(host - gpu, gpu_next - gpu))
        for (_, gpu), (host, gpu_next) in zip(points, points[1:])
    )


def rows(ranks, max_tokens_per_request=16):
    """One row per decode step whose next step every rank also has."""
    shared = set.intersection(*(set(steps) for steps in ranks.values()))
    out, first, before, reply = [], None, None, 0
    for seq in sorted(shared):
        here = {r: steps[seq] for r, steps in ranks.items()}
        lead = here[min(here)]
        decode = lead["tokens"] <= max_tokens_per_request * lead["reqs"]
        if not decode or before != seq - 1:
            first = None
        before = seq
        if not decode or seq + 1 not in shared:
            continue
        after = {r: steps[seq + 1] for r, steps in ranks.items()}
        if after[min(after)]["tokens"] > max_tokens_per_request * lead["reqs"]:
            continue
        start = lead["gpu"][FORWARD_START]
        if first is None:
            first, reply = start, reply + 1
        earliest = min(s["gpu"][FORWARD_START] for s in after.values())
        out.append(
            {
                "reqs": lead["reqs"],
                "lookup": lead["lookup"],
                "since": (start - first) / 1e6,
                "reply": reply,
                "ranks": {
                    r: {
                        "period": after[r]["gpu"][FORWARD_END] - s["gpu"][FORWARD_END],
                        "wait": host_wait(s, after[r]),
                        "late": after[r]["gpu"][FORWARD_START] - earliest,
                        **{
                            name: s["gpu"][b] - s["gpu"][a]
                            for name, a, b in PARTS
                            if s["gpu"][a] is not None and s["gpu"][b] is not None
                        },
                    }
                    for r, s in here.items()
                },
            }
        )
    for i, step in enumerate(out):
        near = [s for s in out[max(0, i - AROUND) : i + AROUND + 1] if s["reply"] == step["reply"]]
        step["copying"] = 3 * sum(s["lookup"] == 1 for s in near) >= 2 * len(near)
    return out


def table(steps):
    lines = []
    names = {None: "no lookup", 0: "no check", 1: "check"}
    texts = {False: "new text", True: "copying"}
    for reqs in sorted({s["reqs"] for s in steps}):
        mine = [s for s in steps if s["reqs"] == reqs]
        kept = [s for s in mine if not SLOW_FROM <= s["since"] < SLOW_TO]
        lines.append(
            f"{reqs} request(s), medians in us; {len(mine) - len(kept)} steps left out "
            f"({SLOW_FROM} to {SLOW_TO} s into a reply)"
        )
        for lookup in (None, 0, 1):
            for copying in (False, True):
                part = [s for s in kept if s["lookup"] == lookup and s["copying"] == copying]
                if not part:
                    continue
                for rank in sorted(part[0]["ranks"]):
                    def med(key):
                        values = [s["ranks"][rank][key] for s in part if key in s["ranks"][rank]]
                        return f"{median(values):8.0f}" if values else "       -"

                    waits = sorted(s["ranks"][rank]["wait"] for s in part)
                    lines.append(
                        f"  {names[lookup]:9s} {texts[copying]:8s} n={len(part):4d} card {rank}: "
                        f"period {med('period')} wait<= {med('wait')} "
                        f"(9 in 10 under {waits[(9 * len(waits) - 1) // 10]:.0f}) late {med('late')} | "
                        + " ".join(f"{name} {med(name)}" for name, _, _ in PARTS)
                    )
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("files", nargs="+")
    ranks = load(parser.parse_args().files)
    if not ranks:
        raise SystemExit("no runs in these files")
    steps = rows(ranks)
    if not steps:
        raise SystemExit("no decode steps that all ranks recorded")
    print("\n".join(table(steps)))


if __name__ == "__main__":
    main()
