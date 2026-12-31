# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Context selection for the Merlin launcher.

No engine imports or network reads. The checkpoint owns the RoPE recipe.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

FACTORS = (1.5, 2.0, 4.0)

# The Flash-Next, Swift1.5 and Huihui quad rows. Their KV demand is replayed through the engine's own sizing
# (tests/merlin_cpu/test_context_size.py): one block per 4,096 tokens plus a part that does not grow with the request.
ONE_REQUEST_ROWS = re.compile(r"fn-(swift1\.5-(huihui-)?)?quad-")
BLOCK_TOKENS = 4096
DFLASH2_MAX_CHUNK = 2144  # the draft head's windows grow with the chunk; replayed up to the swarm's budget


def parse_size(value: str) -> int:
    """--context uses binary K/M (case insensitive); plain integers are tokens."""
    match = re.fullmatch(r"([0-9]+)([kKmM]?)", str(value).strip())
    if not match or int(match[1]) < 1:
        raise ValueError("context must be positive tokens or SIZE[k|m], e.g. 512k")
    return int(match[1]) * {"": 1, "k": 1024, "m": 1048576}[match[2].lower()]


def vllm_size(value: str) -> int:
    """Keep vLLM's extra-argument units: lower-case decimal, upper-case binary."""
    value = value.strip()
    if value.lower() == "auto" or value == "-1":
        return -1
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)([kKmMgGtT])", value)
    if match:
        number, suffix = match.groups()
        if suffix.isupper() and "." in number:
            raise ValueError(
                f"{value!r}: an upper-case suffix (K, M, G, T) means binary units and takes a whole number; "
                f"{number}{suffix.lower()} (lower case) is the decimal figure")
        power = "kmgt".index(suffix.lower()) + 1
        return (int(number) * 1024**power if suffix.isupper()
                else int(float(number) * 1000**power))
    return int(value)


def decimal_note(value: str) -> str | None:
    """The line that says what a lower-case suffix on --max-model-len (or MAXLEN) means, else None: there ``512k`` is
    vLLM's decimal 512,000, while --context 512k is 524,288."""
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)([kmgt])", str(value).strip())
    if not match:
        return None
    number, suffix = match.groups()
    note = (f"context: --max-model-len/MAXLEN {number}{suffix} is a decimal figure, {vllm_size(value):,} tokens "
            "(vLLM's rule)")
    if "." in number:
        return note
    binary = f"{number}{suffix.upper()}"
    also = f" and --context {number}{suffix}" if suffix in "km" else ""
    return f"{note}; {binary}{also} mean{'' if also else 's'} {vllm_size(binary):,}"


def context_args(size: str | int | None, extra: list[str], flags: dict) -> list[str]:
    if size is None:
        return list(extra)
    tokens = parse_size(str(size))
    if "--max-model-len" in flags:
        raise ValueError("give --context or --max-model-len, not both")
    return [*extra, "--max-model-len", str(tokens)]


def factor_for(size: int, native: int) -> float | None:
    if size <= native:
        return None
    for factor in FACTORS:
        if size <= int(native * factor):
            return factor
    raise ValueError(
        f"context {size:,} exceeds the automatic YaRN limit {native * 4:,}; "
        "use an explicit --hf-overrides recipe"
    )


def yarn_override(config: dict, size: int) -> tuple[dict | None, float | None]:
    key = "text_config" if "text_config" in config else None
    text = config[key] if key else config
    native = text.get("max_position_embeddings")
    if not isinstance(native, int) or native < 1:
        raise ValueError("context: config.json needs max_position_embeddings")
    if size <= native:
        return None, None
    params = text.get("rope_parameters") or text.get("rope_scaling") or {}
    if not isinstance(params, dict):
        raise ValueError("context: layered RoPE needs an explicit --hf-overrides")
    if params.get("rope_type", params.get("type", "default")) != "default":
        return None, None  # checkpoint's own scaling always wins
    params = dict(params)
    for name in ("rope_theta", "partial_rotary_factor", "mrope_section",
                 "mrope_interleaved"):
        if name not in params and name in text:
            params[name] = text[name]
    for name in ("rope_theta", "partial_rotary_factor"):
        if name not in params:
            raise ValueError(
                f"context: config.json lacks {name}; give --hf-overrides "
                "with the model's own YaRN recipe"
            )
    factor = factor_for(size, native)
    params.pop("type", None)
    params.update(rope_type="yarn", factor=factor,
                  original_max_position_embeddings=native)
    override = {"max_position_embeddings": int(native * factor),
                "rope_parameters": params}
    return ({key: override} if key else override), factor


# (factor, drafter) reference-host runs of the exact recipe yarn_override generates, max_position_embeddings raised:
# runs at 393,216, 524,288 and 917,504 tokens. The factor-2 run with DFlash2 used the
# rope-only recipe, which is a different override, so generated factor 2 with DFlash2 is not in this table.
TESTED_RECIPES = {
    (1.5, "mtp"): "recipe tested on Flash-Next 4x3090 with mtp",
    (1.5, "dflash2"): "recipe tested on Flash-Next 4x3090 with dflash2",
    (2.0, "mtp"): "recipe tested on Flash-Next 4x3090 with mtp",
    (4.0, "mtp"): "recipe tested with MTP to 917,504 (917K needles 7/8 overall)",
}


def qualification(checkpoint: str, profile: str, spec: str, factor: float) -> str:
    """The label of the generated recipe: tested only on the checkpoint, layout and drafter that ran that exact override."""
    if checkpoint == "flash-next" and profile == "fn-quad-3090" and (factor, spec) in TESTED_RECIPES:
        return TESTED_RECIPES[factor, spec]
    # The generated factor-2 recipe with DFlash2 ships, labelled untested until its qualification run.
    if checkpoint == "flash-next" and profile == "fn-quad-3090" and (factor, spec) == (2.0, "dflash2"):
        return "\u26ab untested pending gate: generated factor-2 recipe with DFlash2 (only the rope-only recipe ran)"
    return "\u26ab untested model/layout/drafter x YaRN factor"


def resolved_pool(plan, flags: dict) -> int:
    """The row's KV pool in tokens at the resolved pin (the registry's replay capacity scaled to the pin), never counting
    host RAM."""
    return _resolve(plan, flags)[0]


def one_request_limit(plan, flags: dict) -> int:
    """The longest single request the engine admits at the resolved pin.

    The pool figure is in 262,144-token requests, so each 262,144 tokens of it pays the fixed per-request blocks
    (the GDN state, and DFlash2's draft windows) again. One longer request pays them once: it needs its own length in
    blocks plus the fixed part, out of every block but two (the null block and the indexer's shared ring block). That
    is usually more than the pool figure; on a row that holds barely one 262,144-token request it is a little less.
    Rows and geometries the engine replay does not cover keep the pool as their limit."""
    pool, blocks, per_262k = _resolve(plan, flags)
    if (not ONE_REQUEST_ROWS.match(plan.profile["id"]) or not blocks or not per_262k
            or flags.get("--use-replayssm") != "on"  # without it every draft token reserves a state block
            or "--mamba-block-size" in flags
            or (plan.caller_env.get("SPEC") == "dflash2"
                and int(flags["--max-num-batched-tokens"]) > DFLASH2_MAX_CHUNK)):
        return pool
    fixed = per_262k - 262144 // BLOCK_TOKENS
    return (blocks - 2 - fixed) * BLOCK_TOKENS


def _resolve(plan, flags: dict) -> tuple[int, int | None, int | None]:
    """(pool tokens, KV blocks at the pin, blocks one 262,144-token request holds); the last two are None where the row
    records no block count."""
    srv = plan.profile["serve"]
    spec = plan.caller_env.get("SPEC") or "mtp"
    dfl = srv.get("dflash2") if spec == "dflash2" else None
    q4 = None
    if spec == "dflash2" and not dfl:
        # A Qwen4 row's measured DFlash2 pool (its own replay blocks, scaled
        # to the pin like an MTP row's), not Flash-Next's block formula
        dfl = q4 = srv.get("qwen4_dflash2")
    if spec == "dflash2" and not dfl:  # the row's pool is the MTP one: no DFlash2 pool is known for this layout
        raise ValueError(f"context: {plan.profile['id']} has no measured DFlash2 pool")
    cap = dfl or plan.profile.get("capacity", {})
    reference = (dfl or srv).get("kv_cache_memory")
    pool = cap.get("pool_tokens")
    pin = flags.get("--kv-cache-memory-bytes")
    if not pool or not reference or pin is None or pin == "auto":
        raise ValueError("context: cannot resolve a pinned KV pool for this layout")
    # Geometry changes invalidate the registry capacity. Ask for a matching
    # profile rather than claiming that the old pool fits a new geometry.
    for flag, expected in (
        ("--tensor-parallel-size", plan.profile.get("layout", {}).get("tp", srv.get("tensor_parallel", 1))),
        ("--pipeline-parallel-size", plan.profile.get("layout", {}).get("pp", 1)),
        ("--kv-cache-dtype", srv.get("kv_cache_dtype")),
    ):
        actual = flags.get(flag)
        if flag == "--kv-cache-dtype":
            actual = {"fp8": "fp8_e4m3", "bf16": "bfloat16"}.get(actual, actual)
        if expected is not None and actual is not None and str(expected) != actual:
            raise ValueError(f"context: {flag} changes the pool geometry; use a matching profile")
    partition = plan.caller_env.get("PP_PARTITION")
    expected_partition = (dfl or {}).get("partition") or plan.profile.get("layout", {}).get("partition")
    if partition and expected_partition and partition != ",".join(map(str, expected_partition)):
        raise ValueError("context: PP_PARTITION changes the pool geometry; use a matching profile")
    pin = vllm_size(pin)
    # Round down to whole reference blocks where the registry records them.
    blocks = cap.get("kv_blocks")
    if dfl and not q4:
        # The DFlash2 pin is a round byte figure, not whole blocks: the engine keeps pin // block bytes blocks, and
        # its pool follows from the block count (the registry's measured formula, prefill runs on).
        import registry as R
        resolved_blocks = pin // dfl["kv_block_bytes"]
        return R._dflash2_pool(resolved_blocks, dfl["blocks_per_262k"]), resolved_blocks, dfl["blocks_per_262k"]
    if blocks:
        resolved_blocks = pin * blocks // reference
        return pool * resolved_blocks // blocks, resolved_blocks, round((blocks - 1) * 262144 / cap["pool_tokens"])
    return pool * pin // reference, None, None


def pool_note(plan, size: int, flags: dict) -> str:
    """Conservative pool estimate at the resolved pin, never counting host RAM."""
    spec = plan.caller_env.get("SPEC") or "mtp"
    pool = resolved_pool(plan, flags)
    limit = one_request_limit(plan, flags)
    if size > limit:
        raise ValueError(
            f"context {size:,} does not fit the resolved KV pool (~{pool:,} "
            f"tokens, {spec}); the largest context that fits is {limit:,}; lower --context/--max-model-len. "
            "KV RAM cache adds no per-request context."
        )
    head = f"context: {size:,} tokens; resolved KV pool ~{pool:,}; "
    cap = f"scheduler cap {flags['--max-num-seqs']}. Boot reports actual capacity."
    if size > pool:
        return (f"{head}one full-length request fits at a time (largest {limit:,}: its recurrent state is held once, "
                f"the pool figure counts it for every 262,144 tokens), {cap}")
    sessions = min(int(flags["--max-num-seqs"]), pool // size)
    return (f"{head}estimated resident full-context sessions {sessions} "
            f"({pool / size:.2f}x pool/context), {cap}")


def muse_pool_note(plan, size: int, flags: dict) -> str:
    """The pool at this context, pin, chunk and drafter, counted in the engine's blocks (muse_rows.py)."""
    import json

    import muse_rows as M

    if size > 1 << 20:
        raise ValueError(f"context {size:,}: Muse Glimmer 1.5 takes at most 1,048,576 tokens")
    lay, pin = plan.profile["layout"], flags["--kv-cache-memory-bytes"]
    for flag, own in (("--tensor-parallel-size", lay["tp"]), ("--pipeline-parallel-size", lay["pp"]), ("--kv-cache-dtype", "fp8_e4m3")):
        if flags.get(flag) not in (None, str(own)):
            raise ValueError(f"context: {flag} changes the pool geometry; use a matching profile")
    if pin == "auto":
        raise ValueError("context: cannot resolve a pinned KV pool for this layout")
    draft = json.loads(flags.get("--speculative-config") or "{}")
    how = (lay["tp"], lay["pp"], bool(draft), int(flags["--max-num-batched-tokens"]), int(draft.get("num_speculative_tokens", 0)))
    blocks = vllm_size(pin) // max(M.block_bytes(tuple(lay["partition"] or (M.LAYERS,)), lay["tp"], bool(draft)))
    limit = M.longest_request(blocks, *how)
    if size > limit:
        raise ValueError(f"context {size:,} does not fit the KV pool of {plan.profile['id']} at {vllm_size(pin):,} B per card; the largest "
                         f"context that fits is {limit:,}; lower --context/--max-model-len. KV RAM cache adds no per-request context.")
    pool = blocks / M.request_blocks(size, *how) * size
    cap = int(flags["--max-num-seqs"])
    return (f"context: {size:,} tokens; KV pool ~{int(pool):,} (calculated); estimated resident full-context sessions "
            f"{min(cap, int(pool // size))} ({pool / size:.2f}x pool/context), scheduler cap {cap}. Boot reports actual capacity.")


def apply(plan, flags: dict, extra_flags: dict, default_length: int) -> None:
    requested = ("--max-model-len" in extra_flags
                 or bool(plan.caller_env.get("MAXLEN")))
    if not requested:
        return
    size = vllm_size(flags["--max-model-len"])
    if size == -1:  # retain vLLM's auto-fit path
        return
    if size < 1:
        raise ValueError("context must be positive")
    if any(k in extra_flags for k in ("--block-size", "--num-gpu-blocks-override")):
        raise ValueError("context: custom block geometry has no resolved pool estimate")
    # The pool in tokens depends on the context, and the model ends at 1M
    if plan.model == "muse-glimmer":
        plan.notes.append(muse_pool_note(plan, size, flags))
        return
    plan.notes.append(pool_note(plan, size, flags))
    if any(k == "--hf-overrides" or k.startswith("--hf-overrides.")
           or k == "--rope-scaling" or k.startswith("--rope-scaling.")
           for k in flags):
        plan.notes.append("context: explicit override wins; no auto-YaRN added")
        return
    path = Path(plan.ckpt) / "config.json"
    if not path.is_file():
        # Default/smaller dry plans need no invented recipe. Extensions require
        # the real checkpoint (setup checks the pool before downloading it).
        if size <= default_length:
            return
        raise ValueError(f"context: {path} is required to build the model's YaRN recipe")
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"context: cannot read {path}: {e}") from e
    if plan.model not in ("flash-next", "27b", "ornith"):
        text = config.get("text_config", config.get("llm_config", config))
        if size > text.get("max_position_embeddings", 0):
            raise ValueError("context extension for this model needs explicit --hf-overrides")
        return
    override, factor = yarn_override(config, size)
    if override is None:
        return
    plan.args += ["--hf-overrides", json.dumps(override, separators=(",", ":"))]
    plan.env["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"  # tokenizer may cap native
    spec = plan.caller_env.get("SPEC") or "mtp"
    plan.notes += [
        f"context: auto-YaRN factor {factor:g}; "
        + qualification(plan.checkpoint, plan.profile["id"], spec, factor),
        "context: drafter keeps native RoPE; acceptance may drop past native context",
        "context: FP8 KV scales were not calibrated under YaRN",
    ]
