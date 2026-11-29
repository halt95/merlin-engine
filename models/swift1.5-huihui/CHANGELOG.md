# Changelog

Release notes of the Swift1.5-Huihui recipe, newest first. See the [README](README.md).

## Merlin 3.0.2.3

The recipe runs on **vLLM 0.33.0**, as in 3.0.2.2; the recipe version stays 3.0.0. See the
[engine changelog](../../docs/CHANGELOG.md#merlin-3023) for the full release. This lane was not re-measured on 3.0.2.3;
its figures stay those of the 3.0.2.2 and 3.0.2.1 cards.

- **The sm_80 rows (A30, A100) default to FP8 KV** at the same per-card pin; their pools are engine-fit estimates, not
  measured on those cards. The four-card RTX 3090 row is unchanged.
- **New untested rows:** 48 GB Ada cards. No 48 GB row has run on hardware.

## Merlin 3.0.2.2

The recipe runs on **vLLM 0.33.0**, as in 3.0.2.1; the recipe version stays 3.0.0. See the
[engine changelog](../../docs/CHANGELOG.md#merlin-3022) for the full release.

- **Qwen3 parser:** the end-of-output hang with tools offered is fixed; content starts at its first visible
  character after the reasoning, streamed or not (`"\n\nAnswer"` becomes `"Answer"`); non-streaming replies keep
  the whitespace beside tool calls and return text written after a call; streamed content after whitespace that
  follows the reasoning no longer depends on where the stream is cut; forced and strict tool calls open with the tool-call token.
- **A Qwen3 tool call opens only at a line start** (the start of the answer, a line start after optional
  whitespace, or right after a call) and never inside a code fence or an inline code span; elsewhere the opener
  is text (`MERLIN_QWEN3_LITERAL_SPANS=0` leaves this as in 3.0.2.1).
- **Strict and free-form tool-call grammars** bound each string from a length table, write one whitespace run
  per gap, and a slow-fill guard ends a tool-call request whose mask fills keep taking long (see the engine
  changelog's known limits for the two value shapes that still hit it).
- **Inherited from the Flash-Next launcher:** the DFlash2 prefill-runs tick costs at chunk 2048, the KV RAM cache
  lock timeout and defaults, and the `P2P=ipc` check.

## Merlin 3.0.2.1

The recipe runs on **vLLM 0.33.0**, as in 3.0.2; the recipe version stays 3.0.0. See the
[engine changelog](../../docs/CHANGELOG.md#merlin-3021) for the full release. The Merlin 3.0.2.1 results are in the
[2026-11-12 bench card](benchmarks/2026-11-12/BENCH-CARD.md); the 2026-11-05 card stays as the 3.0.2 comparator.

- **Inherited from the Flash-Next launcher:** FGPC on (`-- --no-enable-mamba-shared-prefix-checkpoint` turns it off),
  `--long-prefill-token-threshold 512` (`LPT=0` turns it off), the prefill runs (`PREFILL_RUNS=0` turns them off),
  quoted tool calls kept as text
  (`MERLIN_QWEN3_LITERAL_SPANS=0` turns it off) and the KV RAM cache fixes.
