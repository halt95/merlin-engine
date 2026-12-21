# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""sm_86 (Ampere) kernel paths for NemoChonk / Mistral Large 5.

The upstream model code (Mistral5-NemoChonk-Preview, vLLM PR #75326) targets
SM90/SM100: its FP8 KV, FP8 indexer and MXFP4 expert paths either need the
`fp8e4nv` Triton type (SM89+), DeepGEMM (SM90+) or CuTe DSL / FlashInfer
Blackwell kernels. The modules here are the sm_86 replacements:

- `sparse_mqa_sm86`: sparse MQA attention over BF16 or 528-byte FP8
  (`fp8_ds_mla`-style) KV rows, and the FP8 row writer, E4M3 as bytes.
- `indexer_sm86`: the DSA indexer's FP8 K-cache write, FP8 Q quant and the
  ragged / paged MQA logits (DeepGEMM `fp8_mqa_logits` /
  `fp8_paged_mqa_logits` stand-ins) plus a reference top-k.
- `moe_mxfp4_marlin_sm86`: non-gated MXFP4 Marlin expert prep, the
  tanh-clamped squared-ReLU activation and the per-rank shape plan.
- `gdp_sm86`: Gated DeltaProduct (Householder-product delta rule) recurrent
  step with an FP32 state, without expanding tokens into steps.

Nothing here is wired into a model; the port branch selects these on sm_8x.
"""
