# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Exact target-coupled verification and committed-history lookup.

For every seed, output is the ordinary target Gumbel trajectory, provided
target logits equal those of serial decode. Matching proposals are a prefix
of that trajectory. At the first mismatch emit the TARGET draw, discard the
rest, and resume at the next absolute position. There is no p/q test, residual
distribution or acceptance RNG. Never combine this with block verification.
"""
import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.spec_decode.ngram.speculator import _ngram_scan_kernel


@triton.jit
def _pack(draws, drafts, cu, out, count, K: tl.constexpr):
    b = tl.program_id(0)
    start = tl.load(cu + b)
    end = tl.load(cu + b + 1)
    length = end - start
    live = True
    emitted = 0
    for i in tl.static_range(K + 1):
        token = tl.load(draws + start + i, i < length, other=0)
        emit = live & (i < length)
        tl.store(out + b * (K + 1) + i, tl.where(emit, token, -1))
        emitted += emit.to(tl.int32)
        proposal = tl.load(drafts + start + i + 1, i + 1 < length, other=-1)
        live = emit & (i + 1 < length) & (proposal >= 0) & (token == proposal)
    tl.store(count + b, emitted)


def coupled_verify(logits, drafts, cu, pos, mapping, temperature, seeds,
                   width=7, use_fp64=False):
    # apply_sampling_params already applied temperature, penalties and masks.
    # Reuse the CURRENT target sampler, including its finite-precision noise.
    draws = gumbel_sample(logits, mapping, temperature, seeds, pos,
                          apply_temperature=False, is_drafting=False,
                          use_fp64=use_fp64)
    out = torch.empty((cu.numel() - 1, width + 1), device=logits.device,
                      dtype=torch.int64)
    count = torch.empty(cu.numel() - 1, device=logits.device, dtype=torch.int32)
    _pack[(cu.numel() - 1,)](draws, drafts, cu, out, count, width)
    return out, count


@triton.jit
def _lookup_finish(history, stride, mapping, lengths, sampled, scratch,
                   scratch_stride, out, L, NB: tl.constexpr, B: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    slot = tl.load(mapping + b).to(tl.int64)
    n = tl.load(lengths + slot).to(tl.int64)
    block = tl.arange(0, B)
    score = tl.max(tl.load(scratch + b * scratch_stride + block,
                           block < NB, other=0), 0)
    match = (score > 0) & (tl.load(sampled + b) > 0)
    packed = tl.maximum(score - 1, 0)
    size = packed // (L + 1)
    start = packed % (L + 1) + size
    j = tl.arange(0, 8)
    valid = match & (j < 7) & (start + j < n)
    token = tl.load(history + slot * stride + start + j, valid, other=-1)
    tl.store(out + b * 7 + j, token, j < 7)


def lookup(history, mapping, lengths, sampled, scratch, out):
    length = history.shape[1]
    blocks = triton.cdiv(length, 256)
    _ngram_scan_kernel[(mapping.numel(), blocks)](
        history, history.stride(0), mapping, lengths, sampled,
        scratch, scratch.stride(0), length, 3, 8, 8, 256,
        num_warps=4, num_stages=2)
    _lookup_finish[(mapping.numel(),)](
        history, history.stride(0), mapping, lengths, sampled,
        scratch, scratch.stride(0), out, length, blocks,
        triton.next_power_of_2(blocks))
