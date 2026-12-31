# SPDX-License-Identifier: Apache-2.0
"""Capture real decode operands using the H2 LLM kwargs and saved prompts."""

import argparse
import json
import os
from pathlib import Path

def _parse_batch_sizes(spec: str) -> list[int]:
    """Parse comma-separated positive batch sizes, preserving order without duplicates."""
    sizes: list[int] = []
    seen: set[int] = set()
    for raw in spec.split(","):
        token = raw.strip()
        if not token:
            raise ValueError(f"Invalid empty batch size in {spec!r}")
        value = int(token)
        if value <= 0:
            raise ValueError(f"Batch size must be positive, got {value}")
        if value not in seen:
            seen.add(value)
            sizes.append(value)
    if not sizes:
        raise ValueError(f"No batch sizes specified in {spec!r}")
    return sizes


def _make_batches(prompts: list[str], batch_size: int) -> list[list[str]]:
    """Build prompt batches of length batch_size, cycling through prompts for batch_size > 1."""
    if not prompts:
        raise ValueError("prompts must be non-empty")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if batch_size == 1:
        return [[p] for p in prompts]
    num_batches = max(len(prompts), 3)
    return [
        [prompts[(i + k) % len(prompts)] for k in range(batch_size)]
        for i in range(num_batches)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine-json", required=True)
    parser.add_argument("--prompts", required=True, help="JSON list of >=3 prompt strings")
    parser.add_argument("--out", required=True)
    parser.add_argument("--checkpoint-id", required=True, help="Checkpoint/pack digest")
    parser.add_argument(
        "--all-skinny",
        action="store_true",
        help="Also record all 13 active BF16 skinny decode linear shapes (1 <= M <= 16).",
    )
    parser.add_argument(
        "--batch-sizes",
        "--batch",
        default="1",
        help=(
            "Comma-separated concurrent prompt batch sizes to generate "
            "(e.g. 1,2,3,4 for M=4,8,12,16 under K=3; default: 1)."
        ),
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Maximum tokens to generate per prompt (default: 256).",
    )
    args = parser.parse_args()
    batch_sizes = _parse_batch_sizes(args.batch_sizes)
    if args.max_tokens <= 0:
        raise ValueError(f"--max-tokens must be positive, got {args.max_tokens}")

    from vllm import LLM, SamplingParams
    from vllm.merlin.envs import read_registered

    assert not read_registered("MERLIN_HY4_BF16_GEMM")
    engine = json.loads(Path(args.engine_json).read_text())
    assert engine["tensor_parallel_size"] == 2
    assert engine["pipeline_parallel_size"] == 2
    assert engine["decode_context_parallel_size"] == 2
    prompts = json.loads(Path(args.prompts).read_text())
    assert len(prompts) >= 3 and all(isinstance(p, str) for p in prompts)
    # These two diagnostic overrides are never used for performance claims.
    engine.update(enforce_eager=True, compilation_config={"mode": 0},
                  worker_extension_cls=
                  "vllm.merlin.hy4_bf16_gemm_capture.CaptureWorker")
    os.environ["MERLIN_HY4_DFLY_GRAPHS"] = "0"
    llm = LLM(**engine)
    sampling = SamplingParams(temperature=0, seed=2161, max_tokens=args.max_tokens,
                              ignore_eos=True)
    for prompt in prompts:
        llm.generate([prompt], sampling, use_tqdm=False)
    llm.collective_rpc(
        "hy4_capture_start",
        args=(str(Path(args.out).resolve()), args.checkpoint_id, args.all_skinny),
    )
    try:
        for b in batch_sizes:
            for i, batch in enumerate(_make_batches(prompts, b)):
                prompt_id = f"b{b}_p{i}" if b > 1 else str(i)
                llm.collective_rpc("hy4_capture_prompt", args=(prompt_id,))
                llm.generate(batch, sampling, use_tqdm=False)
    finally:
        print(llm.collective_rpc("hy4_capture_stop"))


if __name__ == "__main__":
    main()
