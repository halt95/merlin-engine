# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Inkling2 draft policy; no torch imports or serving-time calibration."""
import math
from dataclasses import dataclass, field

WIDTHS = (0, 1, 3, 5, 7)
MODES = ("off", "adaptive", "coupled", "lookup", "all")


def parse_mode(value):
    if value not in MODES:
        raise ValueError(f"MERLIN_INKLING2_DRAFT must be one of {MODES}")
    return value


@dataclass
class Window:
    # Position i is observed only if all positions before i were accepted.
    passed: list = field(default_factory=lambda: [0.0] * 7)
    reached: list = field(default_factory=lambda: [0.0] * 7)
    verify: dict = field(default_factory=dict)
    draft: dict = field(default_factory=dict)
    decisions: int = 0

    def observe(self, width, accepted, verify_ms, proposed, draft_ms):
        if not 0 <= accepted <= width <= 7 or proposed not in WIDTHS:
            raise ValueError("invalid acceptance observation")
        if not all(math.isfinite(t) and t > 0 for t in (verify_ms, draft_ms)):
            return
        for i in range(7):
            self.passed[i] *= 0.98
            self.reached[i] *= 0.98
            if i < width and i <= accepted:
                self.reached[i] += 1
                self.passed[i] += int(i < accepted)
        for table, key, value in (
            (self.verify, width, verify_ms), (self.draft, proposed, draft_ms)
        ):
            table[key] = value if key not in table else 0.75 * table[key] + 0.25 * value

    def expected(self, width):
        result, survival = 1.0, 1.0
        for i in range(width):
            survival *= (self.passed[i] + 1) / (self.reached[i] + 2)
            result += survival
        return result

    def choose(self, cap=7):
        if not 0 <= cap <= 7:
            raise ValueError("width cap must be in [0, 7]")
        actions = [k for k in WIDTHS if k <= cap]
        self.decisions += 1
        # Cold calibration and periodic probes include plain decode. Never
        # inspect this round's logits/noise to choose a verification prefix.
        unknown = [k for k in actions if k not in self.verify or k not in self.draft]
        if unknown:
            return unknown[(self.decisions - 1) % len(unknown)]
        if self.decisions % 32 == 0:
            return actions[(self.decisions // 32 - 1) % len(actions)]
        cost = {k: (self.verify[k] + self.draft[k]) / self.expected(k)
                for k in actions}
        best = min(actions, key=lambda k: (cost[k], k))
        # Demand a 3% advantage over paused drafting; avoid noise-driven work.
        return best if cost[best] < 0.97 * cost[0] else 0


class WidthPolicy:
    def __init__(self):
        self.windows = {}

    def window(self, depth, load=1):
        # Separate depth and active-load regimes; bounded by model length.
        key = (max(0, int(depth)) // 4096, int(load))
        return self.windows.setdefault(key, Window())


def suffix_reference(tokens, width=7, min_n=3, max_n=8):
    """Longest suffix, rightmost earlier match; never read uncommitted tokens."""
    for n in range(min(max_n, len(tokens) - 1), min_n - 1, -1):
        suffix = tokens[-n:]
        for start in range(len(tokens) - n - 1, -1, -1):
            if tokens[start:start + n] == suffix:
                out = list(tokens[start + n:start + n + width])
                return out + [-1] * (width - len(out))
    return [-1] * width
