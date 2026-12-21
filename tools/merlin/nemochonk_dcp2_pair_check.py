# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""NemoChonk DCP2 one-pair GPU check. Production code paths, no model.

Run on ONE pair of GPUs (a whole-machine gap or a free pair):

    CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc-per-node 2 tools/merlin/nemochonk_dcp2_pair_check.py \
        [--out /path/result.json] [--backends ag_rs,a2a,a2a2,ipc]

The pair is set up as the engine sets up a TP2 x DCP2 stage: ``init_distributed_environment`` +
``initialize_model_parallel(2, 1, decode_context_model_parallel_size=2)`` under a VllmConfig with
``decode_context_parallel_size=2``, ``cp_kv_cache_interleave_size=1`` and, per backend, ``dcp_comm_backend``.
Every collective goes through the runtime DCP ``GroupCoordinator`` (``dcp_all_gather``, ``MLADCPManager``).
``merlin_persistent_topk`` is required (FAIL at start without it; no torch top-k anywhere on the GPU side).

Checks, each printed as one ``DCP2CHECK <name> PASS|FAIL ...`` line, then ``DCP2CHECK END PASS|FAIL``:

1. ``topk_*`` (per interleave 1 and 64): the CUDA top-k on the full row (DCP1) vs each rank's CUDA local top-k merged
   over the DCP group, and both vs the exact CPU oracle (``ordered_topk_ref``): kernel dispatch boundaries
   (8191-8193, 32767-32769), equal-score bins, +-0 ties, 2049 equal scores, short rows, decode (64 rows),
   prefill-sized (1100 rows, 3 merge blocks), 1M rows.
2. ``step_<backend>_*``: one flattened MTP decode step through the production paths on each rank: the sm_86 indexer
   op's ``_decode`` (paged logits kernel into a NaN-POISONED reused logits buffer, CUDA local top-k, the DCP merge)
   then ``SparseMQAImpl._forward_dcp`` (the manager's query gather, filter-convert, the FP8 row kernel and
   ``MLADCPManager.combine``: ``cp_lse_ag_out_rs`` or the packed a2a). Rows include a one-token request (rank 1 owns
   nothing: empty owner, unwritten logits row), a 2-token request and long requests. Bars: indices identical to DCP1
   (same op at DCP=1 on a full cache) and to the CPU oracle; output within 2 head-scale BF16 ulps of DCP1's and no
   further from the FP64 reference than DCP1 plus 2 (see ``_ulps``: one ulp of each head's LARGEST component, so a
   head-scale tolerance, not 2 ulps of every component).
3. ``graph_<backend>_*``: the same step captured in a CUDA graph (``graph_capture`` as the runner does), then:
   replay on the captured inputs, replay on CHANGED inputs (new queries, new indexer queries, shorter bounds), an
   intervening LARGER eager batch, and a replay after it, each equal (bit-exact) to an eager run on the same inputs;
   the logits buffer is re-poisoned before every run.
4. ``step_a2a2_*`` / ``graph_a2a2_*`` (phase A, lane ``DCP_COMM=a2a2``): the same step with the attention query
   heads riding the indexer's candidate all-gather (``_decode`` payload into a ``QueryExchange``, then
   ``_forward_dcp(gathered_query=...)``, a2a combine). Same bars as above, plus ``step_a2a2_vs_a2a_bitwise``: indices
   and output bit-identical to the a2a step on the same inputs. ``graph_<backend>_replay_us`` (no bar) is the replayed
   per-step time of the captured step: a2a2 vs a2a is the saving of one collective per attention call at these shapes.
5. ``step_ipc_*`` / ``graph_ipc_*`` (lane ``DCP_COMM=ipc``): phase A with both exchanges on CUDA IPC
   peer buffers (``dcp_ipc_sm86``). Same bars as above, plus ``step_ipc_vs_a2a2_bitwise`` and
   ``step_ipc_vs_a2a_bitwise`` (indices and output bit-identical on the same inputs), ``step_ipc_no_nccl`` (the
   decode step makes no NCCL all-gather / all-to-all), ``step_ipc_mem`` (the step's allocator peak is at most the
   a2a2 step's + 1 MiB; the IPC buffer's own bytes, outside the allocator, are reported) and, after the larger
   eager batch, ``graph_ipc_*`` replays (epochs live on the device, so eager calls between replays must not break
   them). ``graph_<backend>_replay_us``: ipc vs a2a2 is the NCCL -> IPC saving per captured step.
   ``a2af`` / ``a2a2f`` / ``ipcf`` (lane ``DCP_SELECT=fused``): the arm with the exact re-selection as one Triton
   kernel (``dcp_topk_sm86.select_gathered``); same bars, plus ``step_<arm>f_vs_<arm>_bitwise`` (indices and output
   bit-identical to the torch re-selection on the same inputs). Pass e.g. ``--backends a2a,a2a2,a2a2f,ipc,ipcf``.
5b. ``graph_<backend>_native_b<B>_*`` (the NemoChonk builder's native [B, 4] rows, three FULL buckets, B = 2, 4
   and 6, each with a trailing padding request and requests shorter than 4): replay == eager on captured and changed
   inputs (queries, every live bound with its parity, then the live count with decode_lens, offsets and global
   lengths refreshed in place, then the padding request going live), after a larger native eager step, and the final
   replay vs DCP1 + oracle. Every device tensor the captured region reads (decode_lens, query_start_loc, bounds,
   global lengths, and the flat steps' decode_lens, block-table rows and this rank's query heads) is built before
   capture and refreshed in place: the captured step allocates nothing of its own and copies nothing from the host
   (an unpinned host-to-device copy is illegal while recording). ``*_native_layout`` checks the metadata is the native
   [B, 4] layout and the bucket holds a case a flattened-row builder cannot express (short request with leading zero
   rows, trailing padding rows): a flattened builder FAILS it. A FULL [B, 4] bucket (tokens = B * 4) reads the same
   through the earlier decoder (tokens // B == 4), so it cannot tell old from new; the RAGGED steps can (requires_padding
   False, as the builder reports): ``step_<backend>_native_pack`` (d = [4, 4, 2, 4, 3], 17 tokens over B = 5: the old
   decoder's pack_seq_triton device sync, refused in a DCP capture) and ``step_<backend>_native_pack_n15`` (d = [4, 3, 4,
   2, 2], 15 tokens over B = 5: the old reshape condition holds and reads next_n = 3, not 4, so the rows and bounds come
   out wrong and DCP2 trips its per-row-bounds assert). ``graph_<backend>_native_pack*_graph_*``: the same cases
   captured, with changed lengths and a changed per-request split of the same token total replayed in place.
   ``*_native_layout`` FAILS a ragged case the old decoder would read right. ``graph_ipc_native_*_ipc_ran`` = no NCCL call.
6. ``merge_mem_<rows>``: the runtime merge's measured allocator peak (logits alive) at one full block (512 rows x 2048)
   and over several blocks (1100 rows: 512 + 512 + 76) is at most what the memory profile reserves
   (``reserve_merge_peak``: the derived per-block bound ``merge_transient_bytes``, then a two-block dry merge), and the
   dry merge's own peak is at most the derived bound.
"""

import argparse
import json
import os
import sys
from contextlib import contextmanager

import torch
import torch.distributed as dist

from vllm.merlin.nemochonk import dcp_topk_sm86 as D

K = 2048
PAGE = 64
ATTN_ULPS = 2


def require_cuda_topk():
    op = getattr(torch.ops._C, "merlin_persistent_topk", None)
    if op is None:
        raise SystemExit("DCP2CHECK END FAIL merlin_persistent_topk is not built into this tree")
    return op


_WS = {}


def cuda_topk(logits, lengths, k=K, max_len=None, out=None):
    """``merlin_persistent_topk`` itself (never the reference), on a private workspace."""
    from vllm.merlin.nemochonk.indexer_op_sm86 import TOPK_WORKSPACE_BYTES

    op = require_cuda_topk()
    assert logits.is_cuda and k in (512, 1024, 2048)
    ws = _WS.setdefault(logits.device, torch.empty(TOPK_WORKSPACE_BYTES, dtype=torch.uint8, device=logits.device))
    if out is None:
        out = torch.full((logits.shape[0], k), -1, dtype=torch.int32, device=logits.device)
    if max_len is None:
        max_len = int(lengths.max().clamp(min=1))
    op(logits.contiguous(), lengths.to(torch.int32).contiguous(), out, ws, k, max(1, max_len))
    return out


# --------------------------------------------------------------------------- setup


def init_pair(backend):
    """The engine's TP2 x DCP2 groups and a config per comm backend."""
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.v1.worker.workspace import init_workspace_manager

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    cfg = VllmConfig(
        parallel_config=ParallelConfig(
            tensor_parallel_size=2,
            decode_context_parallel_size=2,
            cp_kv_cache_interleave_size=1,
            dcp_comm_backend=_engine_backend(backend),
        )
    )
    ctx = set_current_vllm_config(cfg)
    ctx.__enter__()
    init_distributed_environment(world_size=2, rank=rank, local_rank=local_rank, backend="nccl")
    initialize_model_parallel(2, 1, decode_context_model_parallel_size=2)
    init_workspace_manager(torch.device("cuda", local_rank))
    return cfg, ctx


FUSED_ARMS = ("a2af", "a2a2f", "ipcf")
"""``<arm>f``: the arm with ``DCP_SELECT=fused`` (``MERLIN_NEMOCHONK_DCP_FUSED_SELECT=1`` around its merges only)."""


def _base(backend):
    return backend[:-1] if backend in FUSED_ARMS else backend


def _engine_backend(backend):
    """``--dcp-comm-backend`` of a lane arm (a2a2 and ipc ride the a2a combine)."""
    backend = _base(backend)
    return "a2a" if backend in ("a2a2", "ipc") else backend


@contextmanager
def fused_select(on):
    """The fused re-selection switch for one call (restored after), so a fused arm and its reference arm
    run in one process without leaking the switch into each other."""
    old = os.environ.get(D.FUSED_SELECT_ENV)
    if on:
        os.environ[D.FUSED_SELECT_ENV] = "1"
    else:
        os.environ.pop(D.FUSED_SELECT_ENV, None)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(D.FUSED_SELECT_ENV, None)
        else:
            os.environ[D.FUSED_SELECT_ENV] = old


def config_for(cfg, backend):
    import copy

    out = copy.copy(cfg)
    out.parallel_config = copy.copy(cfg.parallel_config)
    out.parallel_config.dcp_comm_backend = backend
    return out


def make_impl(cfg, backend, heads_per_rank, dev):
    """A SparseMQAImpl whose `_forward_dcp` runs unchanged: the AttentionImpl base sets the DCP rank/world from the
    runtime group; the manager is the production MLADCPManager for `backend`."""
    from vllm.distributed.parallel_state import get_dcp_group
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import SparseMQAImpl, _sm8x_sparse_mqa_fwd
    from vllm.v1.attention.ops.dcp import MLADCPManager

    impl = SparseMQAImpl.__new__(SparseMQAImpl)
    assert impl.dcp_world_size == 2, impl.dcp_world_size
    impl.kernel = _sm8x_sparse_mqa_fwd
    impl.scale = 256**-0.5
    impl.num_heads = heads_per_rank
    impl.cp_kv_cache_interleave_size = 1
    impl.dcp_manager = MLADCPManager(
        vllm_config=config_for(cfg, _engine_backend(backend)),
        device=get_dcp_group().device,
        num_heads=heads_per_rank,
        query_head_dim=256,
        output_head_dim=256,
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        padded_num_heads=None,
        is_lse_base_on_e=True,
        use_pcp=False,
    )
    impl._fsel = backend in FUSED_ARMS
    backend = _base(backend)
    assert impl.dcp_manager.use_a2a == (backend in ("a2a", "a2a2", "ipc"))
    impl._qfuse = None
    impl._ipc = backend == "ipc"
    if impl._ipc:
        from vllm.merlin.nemochonk import dcp_ipc_sm86 as IPC

        os.environ[IPC.IPC_ENV] = "1"
        try:
            installed = IPC.install(impl.dcp_manager, num_heads=heads_per_rank, head_dim=256, topk=K)
        finally:
            os.environ.pop(IPC.IPC_ENV, None)
        if not installed:
            raise SystemExit("DCP2CHECK END FAIL the NemoChonk DCP IPC workspace did not install: "
                             f"{getattr(impl.dcp_manager, 'nck_dcp_ipc_reason', None)}")
    if backend in ("a2a2", "ipc"):
        from vllm.merlin.nemochonk.dcp_qfuse_sm86 import QueryExchange

        impl._qfuse = QueryExchange(torch.zeros(64, heads_per_rank * 2, 256, dtype=torch.bfloat16, device=dev))
    return impl


class Scenario:
    """Requests written once into DCP1 caches (indexer 132-byte rows, attention 528-byte FP8 rows) and, on this rank,
    local caches holding only the tokens it owns at their local slots (the block table's DCP slot mapping)."""

    def __init__(self, lens, rank, world, dev, seed):
        from vllm.merlin.nemochonk.indexer_sm86 import indexer_k_norm_cache_write_sm86
        from vllm.merlin.nemochonk.sparse_mqa_sm86 import write_fp8_rows_sm86

        g = torch.Generator().manual_seed(seed)
        self.lens, self.rank, self.world, self.dev = lens, rank, world, dev
        self.ln = ((1 + 0.1 * torch.randn(128, generator=g)).bfloat16().to(dev),
                   (0.1 * torch.randn(128, generator=g)).bfloat16().to(dev))  # fmt: skip
        per = [-(-n // PAGE) for n in lens]
        mb = max(per)
        nb = sum(per) + 1
        self.bt1 = torch.zeros(len(lens), mb, dtype=torch.int32)
        self.btl = torch.zeros(len(lens), mb, dtype=torch.int32)
        perm1, perml = torch.randperm(nb, generator=g) + 1, torch.randperm(nb, generator=g) + 1
        o = 0
        for i, p in enumerate(per):
            self.bt1[i, :p], self.btl[i, :p] = perm1[o : o + p], perml[o : o + p]
            o += p
        self.bt1, self.btl = self.bt1.to(dev), self.btl.to(dev)
        self.idx1 = torch.zeros(nb + 1, PAGE, 132, dtype=torch.uint8, device=dev)
        self.idxl = torch.zeros_like(self.idx1)
        self.att1 = torch.zeros(nb + 1, PAGE, 528, dtype=torch.uint8, device=dev)
        self.attl = torch.zeros_like(self.att1)
        self.kv64 = []  # FP64-reference inputs per request: (K, V) as the FP8 rows decode
        for r, n in enumerate(lens):
            t = torch.arange(n, device=dev)
            key_i = torch.randn(n, 128, generator=g).bfloat16().to(dev)
            k = torch.randn(n, 256, generator=g).bfloat16().to(dev)
            v = torch.randn(n, 256, generator=g).bfloat16().to(dev)
            s1 = self.bt1[r, t // PAGE].long() * PAGE + t % PAGE
            owner, local = D.global_to_owner_local(t, world, 1)
            sl = torch.where(owner == rank, self.btl[r, local // PAGE].long() * PAGE + local % PAGE, -1)
            indexer_k_norm_cache_write_sm86(key_i, *self.ln, 1e-6, self.idx1, s1)
            indexer_k_norm_cache_write_sm86(key_i, *self.ln, 1e-6, self.idxl, sl)
            write_fp8_rows_sm86(k, v, self.att1, s1)
            write_fp8_rows_sm86(k, v, self.attl, sl)
            self.kv64.append(s1)


def flattened_rows(lens, next_n):
    """The builder's flattened MTP decode (enforced under DCP on sm_8x): one row per query token, row j of a request
    bounded at len - next_n + j + 1 (>= 1). Returns (request of each row, global bound of each row)."""
    req, bound = [], []
    for r, n in enumerate(lens):
        for j in range(min(next_n, n)):
            req.append(r)
            bound.append(n - min(next_n, n) + j + 1)
    return torch.tensor(req, dtype=torch.int32), torch.tensor(bound, dtype=torch.int32)


def native_bounds(lens, d_lens, next_n):
    """Native [B, next_n] rows as the NemoChonk sm_8x builder writes them: row j of request r is bounded at
    max(0, L - d + 1 + j) for j < d and 0 otherwise (d = 0: a CUDA-graph padding request, all rows 0)."""
    return torch.tensor([[max(0, n - d + 1 + j) if j < d else 0 for j in range(next_n)]
                         for n, d in zip(lens, d_lens)], dtype=torch.int32)  # fmt: skip


def native_tokens(d_lens, next_n, layout):
    """(request of each token, its row r * next_n + j). `native`: a FULL uniform bucket, next_n tokens per request
    (padding requests included, their rows bounded at 0); `pack`: d tokens per request (the op's pack branch)."""
    req, pos = [], []
    for r, d in enumerate(d_lens):
        for j in range(next_n if layout == "native" else d):
            req.append(r)
            pos.append(r * next_n + j)
    return torch.tensor(req, dtype=torch.int32), torch.tensor(pos, dtype=torch.long)


def native_state(d_lens, dev):
    """Device (decode_lens [B], query_start_loc [B+1]) for `d_lens`, built OUTSIDE graph capture (PyTorch rejects an
    unpinned host-to-device copy while recording) and refreshed in place with `fill_native_state`."""
    return (torch.zeros(len(d_lens), dtype=torch.int32, device=dev),
            torch.zeros(len(d_lens) + 1, dtype=torch.int32, device=dev))  # fmt: skip


def fill_native_state(d, q_start, d_lens):
    """In-place refresh of `native_state` tensors (outside capture): decode_lens and its running offsets."""
    host = torch.tensor(d_lens, dtype=torch.int32)
    d.copy_(host)
    q_start[0] = 0
    q_start[1:].copy_(host.cumsum(0))


def native_meta(bounds, block_table, d, q_start, tokens, global_lens, max_seq_len, padded):
    """The builder's native decode metadata (per-row bounds, local under DCP). Allocation-free and copy-free: `d`
    (decode_lens) and `q_start` are the prebuilt device tensors of `native_state`, so this runs inside a capture.
    `padded` is the builder's `requires_padding`: the NemoChonk builder (`_build_decode_rows`) always reports False,
    ragged steps included, so the op must find a ragged step from the token count alone (`Step.meta` passes False)."""
    from types import SimpleNamespace as NS

    return NS(
        num_decodes=d.shape[0],
        num_decode_tokens=tokens,
        max_seq_len=max_seq_len,
        decode=NS(block_table=block_table, seq_lens=bounds, decode_lens=d, requires_padding=padded,
                  global_seq_lens=global_lens, query_start_loc=q_start),
    )


def flat_rows_per_request(lens, d_lens, next_n):
    """Rows a flattened builder emits for each request: min(next_n, L) per live request, none for a padding request
    (d = 0)."""
    return [min(next_n, n) if d else 0 for n, d in zip(lens, d_lens)]


def flat_row_count(lens, d_lens, next_n):
    """Total rows of `flat_rows_per_request`."""
    return sum(flat_rows_per_request(lens, d_lens, next_n))


def native_tokens_per_request(d_lens, next_n, layout):
    """Query tokens each request owns in the native layout: next_n each (`native`, padding requests included) or d."""
    return [next_n] * len(d_lens) if layout == "native" else list(d_lens)


def old_decoder_reads(meta):
    """What the earlier sm_8x decoder (45dbee0347 `indexer_op_sm86.py:351-371`) makes of `meta`, from the same two
    fields it read: `padded = requires_padding or num_decode_tokens % B != 0`; not padded, it reshaped the tokens to
    `[B, -1]` (next_n = tokens // B) and took the row count from that. Returns (`pack_seq_triton`, None): its device
    `.item()` sync, refused under DCP capture; or (`reshape`, next_n it saw)."""
    dec, n = meta.decode, meta.num_decode_tokens
    B = dec.decode_lens.shape[0]
    if dec.requires_padding or n % B:
        return "pack_seq_triton", None
    return "reshape", n // B


def old_decoder_misreads(meta, next_n):
    """Why the earlier decoder gets `meta` wrong (None: it reads it right). A full [B, next_n] bucket
    (tokens = B * next_n) is read right by construction: tokens // B == next_n."""
    path, seen = old_decoder_reads(meta)
    if path == "pack_seq_triton":
        return f"tokens {meta.num_decode_tokens} % B {meta.decode.decode_lens.shape[0]} != 0: the old pack_seq_triton path"
    if seen != next_n:
        return f"the old reshape reads next_n={seen} (tokens {meta.num_decode_tokens} // B), the rows are next_n={next_n}"
    return None


def layout_problems(meta, lens, d_lens, next_n, layout):
    """What makes `meta` NOT the native [B, next_n] row layout (empty list = native). A flattened-row builder gives
    [rows, 1] bounds with one decode_len per token, and a bucket whose every request has as many flat rows as native
    tokens would let the flat rows pass for native ones, so the bucket must hold a case only native rows express: a
    request shorter than next_n (leading zero rows), a trailing padding request (its rows exist, bounded at 0) or a
    ragged request whose d differs from its flat row count."""
    dec, B = meta.decode, len(d_lens)
    bad = []
    if dec.seq_lens.ndim != 2 or tuple(dec.seq_lens.shape) != (B, next_n):
        bad.append(f"seq_lens shape {tuple(dec.seq_lens.shape)} is not the native [B={B}, {next_n}]")
    want = B * next_n if layout == "native" else sum(d_lens)
    if meta.num_decode_tokens != want:
        bad.append(f"{meta.num_decode_tokens} decode tokens, native {layout} has {want}")
    if dec.decode_lens.shape[0] != B or getattr(dec, "query_start_loc", None) is None or (
        dec.query_start_loc.shape[0] != B + 1
    ):
        bad.append("decode_lens / query_start_loc are not per request")
    if dec.requires_padding:
        bad.append("requires_padding=True: the builder never sets it, so the op's own token count must find a ragged step")
    if flat_rows_per_request(lens, d_lens, next_n) == native_tokens_per_request(d_lens, next_n, layout):
        bad.append("bucket has no request only native rows express (every request's flat row count equals its native "
                   "token count)")
    if layout == "pack" and old_decoder_misreads(meta, next_n) is None:
        bad.append("the ragged step reads right through the old decoder's reshape (tokens // B == next_n): "
                   "the case cannot tell the old decoder from the new one")
    return bad


def decode_meta(bounds, block_table_rows, global_bounds, max_seq_len, decode_lens):
    """The flattened decode metadata. Allocation-free like `native_meta` (it runs inside a capture): `decode_lens`
    (all ones) and `block_table_rows` (the block-table row of each flattened row) are prebuilt by the caller."""
    from types import SimpleNamespace as NS

    rows = bounds.shape[0]
    return NS(
        num_decodes=rows,
        num_decode_tokens=rows,
        max_seq_len=max_seq_len,
        decode=NS(
            block_table=block_table_rows,
            seq_lens=bounds.reshape(rows, 1),
            decode_lens=decode_lens,
            requires_padding=False,
            global_seq_lens=global_bounds,
        ),
    )


class PoisonedLogits:
    """Routes the op's paged logits into one reused buffer that is filled with NaN before every run, as a graph pool
    buffer holds stale data across replays: columns the kernel leaves unwritten (an empty local row) stay NaN."""

    def __init__(self, op_module, numel, dev):
        from vllm.merlin.nemochonk import indexer_sm86

        self.buf = torch.empty(numel, dtype=torch.float32, device=dev)
        self.real = indexer_sm86.fp8_paged_mqa_logits_sm86
        self.width = indexer_sm86.paged_logits_width
        op_module.fp8_paged_mqa_logits_sm86 = self

    def poison(self):
        self.buf.fill_(float("nan"))

    def __call__(self, q, kv_cache, weights, context_lens, block_tables, max_model_len, max_seq_len=None, out=None):
        rows = q.shape[0] * q.shape[1]
        w = self.width(max_seq_len, max_model_len)
        assert rows * w <= self.buf.numel(), (rows, w)
        out = self.buf[: rows * w].view(rows, w)
        return self.real(q, kv_cache, weights, context_lens, block_tables, max_model_len, max_seq_len, out)


# --------------------------------------------------------------------------- checks


def topk_cases(gen, dev):
    def rnd(rows, n, coarse=False):
        if coarse:
            return (torch.randint(0, 64, (rows, n), generator=gen) * 0.25).float().to(dev)
        return torch.randn(rows, n, generator=gen).to(dev)

    for n in (8191, 8192, 8193, 32767, 32768, 32769, 65536):
        yield f"topk_boundary_{n}", rnd(4, n, coarse=True), torch.tensor([n, n - 1, n // 2, 3])
    z = torch.zeros(2, 4096)
    z[1, ::2] = -0.0
    yield "topk_signed_zero", z.to(dev), torch.tensor([4096, 4096])
    yield "topk_equal_2049", torch.zeros(1, 2049, device=dev), torch.tensor([2049])
    yield "topk_short", rnd(5, 2100), torch.tensor([0, 1, 2047, 2048, 2049])
    yield "topk_decode_64rows", rnd(64, 131072), torch.randint(1, 131073, (64,), generator=gen)
    yield "topk_prefill_1100rows", rnd(1100, 8192, coarse=True), torch.randint(1, 8193, (1100,), generator=gen)
    yield "topk_1m", rnd(2, 1 << 20), torch.tensor([1 << 20, (1 << 20) - 7])


def check_topk(rank, world, dev, report):
    gen = torch.Generator().manual_seed(1529)
    gather = D.dcp_all_gather()
    ok = True
    for interleave in (1, 64):
        for name, logits, lengths in topk_cases(gen, dev):
            lengths = lengths.to(dev).to(torch.int32)
            want = cuda_topk(logits, lengths)
            oracle = D.ordered_topk_ref(logits.cpu(), lengths.cpu(), K)
            cols = torch.arange(logits.shape[1], device=dev)
            owner, _ = D.global_to_owner_local(cols, world, interleave)
            local = logits[:, owner == rank].contiguous()
            got = cuda_topk(local, D.local_len(lengths, rank, world, interleave).to(torch.int32))
            D.merge_dcp_topk(local, got, K, rank, world, interleave, gather)
            same = bool(torch.equal(got, want)) and bool(torch.equal(want.cpu(), oracle))
            ok &= same
            report(f"{name}_I{interleave}", same, f"rows={logits.shape[0]} width={logits.shape[1]}")
    return ok


def _ulps(x, ref):
    """Max |x - ref| in HEAD-SCALE BF16 ulps: one ulp of each head's largest |ref| component (2^(e-7)), applied to
    every component of that head. Components much smaller than the head's maximum get a looser tolerance than their
    own ulps, so this bounds the error relative to the head's scale, not per component."""
    mag = ref.float().abs().amax(-1, keepdim=True).clamp_min(2.0**-126)
    ulp = torch.pow(2.0, torch.floor(torch.log2(mag)) - 7)
    return float(((x.float() - ref.float()).abs() / ulp).max())


class Step:
    """One flattened decode step on this rank (DCP2) and the DCP1 reference, over static tensors."""

    LENS = (1, 2, 4100, 70001, 140003)
    NEXT_N = 4
    MAX_MODEL_LEN = 262144
    HEADS_IDX, HEADS_ATTN = 4, 8  # per rank (the lane's TP2 split of 8 / 16)

    def __init__(self, sc, impl, op, logits, rank, world, dev, seed, max_seq_len, layout="flat", d_lens=None):
        """layout: `flat` (one row per query token, the earlier DCP rows), `native` (the builder's [B, 4] rows in
        a FULL uniform bucket; d_lens 0 = padding request) or `pack` (native rows, d tokens per request: the op's
        zero-sync pack branch; ragged steps, requires_padding False as the builder reports)."""
        from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

        self.sc, self.impl, self.op, self.logits = sc, impl, op, logits
        self.rank, self.world, self.dev = rank, world, dev
        self.layout = layout
        self.bound2 = self.local2 = None
        if layout == "flat":
            req, bound = flattened_rows(sc.lens, self.NEXT_N)
        else:
            self.d_lens = list(d_lens)
            req, pos = native_tokens(self.d_lens, self.NEXT_N, layout)
            self.pos = pos.to(dev)
            self.bound2 = native_bounds(sc.lens, self.d_lens, self.NEXT_N).to(dev)  # global, mutable in place
            self.local2 = D.local_len(self.bound2, rank, world, 1).to(torch.int32)
            self.glob = torch.zeros(len(sc.lens), dtype=torch.int32, device=dev)
            self.d_dev, self.qs_dev = native_state(self.d_lens, dev)  # built here, outside any capture
            self._refresh_state()
            bound = self.bound2.reshape(-1)[self.pos]
        self.rows = req.numel()
        self.req = req.to(dev)
        self.bound = bound.to(dev)  # global per token, mutable in place (changed-input replays)
        self.local = D.local_len(self.bound, rank, world, 1).to(torch.int32)
        self.max_seq_len = max_seq_len
        self.topk = torch.full((self.rows, K), -1, dtype=torch.int32, device=dev)
        self.topk1 = torch.full((self.rows, K), -1, dtype=torch.int32, device=dev)
        self.out = torch.zeros(self.rows, self.HEADS_ATTN, 256, dtype=torch.bfloat16, device=dev)
        self.q8 = torch.empty(self.rows, self.HEADS_IDX * world, 128, dtype=torch.uint8, device=dev)
        self.w = torch.empty(self.rows, self.HEADS_IDX * world, dtype=torch.float32, device=dev)
        self.query = torch.empty(self.rows, self.HEADS_ATTN * world, 256, dtype=torch.bfloat16, device=dev)
        self.rows_l, self.stride_l = flat_kv_row_view(sc.attl, PAGE)
        self.rows_1, self.stride_1 = flat_kv_row_view(sc.att1, PAGE)
        self._prebuild_capture_inputs()
        self.new_inputs(seed)

    def _prebuild_capture_inputs(self):
        """Every tensor the captured step (`dcp2`) would otherwise build, made here, outside any capture, and only
        refreshed in place afterwards: this rank's query heads contiguous (`my_q`, refreshed by `new_inputs`; slicing
        the heads and calling .contiguous() inside the step allocates), and for a flat step the decode_lens (all
        ones) and the block-table row of each flattened row (`req` is fixed for a flat step)."""
        self.my_q = self.my_heads(self.query).contiguous()
        if self.layout == "flat":
            self.ones = torch.ones(self.rows, dtype=torch.int32, device=self.dev)
            self.bt_rows_l = self.sc.btl[self.req.long()]
            self.bt_rows_1 = self.sc.bt1[self.req.long()]

    def new_inputs(self, seed):
        from vllm.merlin.nemochonk.indexer_sm86 import indexer_q_quant_sm86

        g = torch.Generator().manual_seed(seed)
        q = torch.randn(self.rows, self.HEADS_IDX * self.world, 128, generator=g).bfloat16().to(self.dev)
        w = torch.randn(self.rows, self.HEADS_IDX * self.world, generator=g).bfloat16().to(self.dev)
        q8, w8 = indexer_q_quant_sm86(q, w, 0.125, 1e-10)
        self.q8.copy_(q8)
        self.w.copy_(w8)
        self.query.copy_((torch.randn(self.rows, self.HEADS_ATTN * self.world, 256, generator=g) * 0.3).bfloat16())
        self.my_q.copy_(self.my_heads(self.query))

    def shorten(self, by):
        """Changed-input replay: every row's bound drops by `by` (>= 1 kept), in place. Native: live rows only
        (0 stays 0), which flips the context parity of every odd `by`."""
        if self.bound2 is not None:
            self.bound2.copy_(torch.where(self.bound2 > 0, (self.bound2 - by).clamp(min=1), 0))
            self._sync_native()
            return
        self.bound.copy_((self.bound - by).clamp(min=1))
        self.local.copy_(D.local_len(self.bound, self.rank, self.world, 1).to(torch.int32))

    def _refresh_state(self):
        """decode_lens, query_start_loc and global lengths from d_lens, in place (outside capture)."""
        fill_native_state(self.d_dev, self.qs_dev, self.d_lens)
        self.glob.copy_(torch.tensor([n if d else 0 for n, d in zip(self.sc.lens, self.d_lens)], dtype=torch.int32))

    def set_live(self, r, d):
        """Changed live count in place, with every piece of metadata kept consistent: request r now decodes d tokens
        (0 = padding request: bounds 0, decode_len 0, offsets and global length refreshed)."""
        self.d_lens[r] = d
        self.bound2[r].copy_(native_bounds([self.sc.lens[r]], [d], self.NEXT_N)[0])
        self._refresh_state()
        self._sync_native()

    def drop_live(self, r):
        self.set_live(r, 0)

    def set_d(self, d_lens):
        """`pack` only: a different per-request split of the same token total, in place. The token -> request map,
        the row positions, the bounds, decode_lens and the offsets all change; the shapes do not."""
        assert self.layout == "pack" and sum(d_lens) == self.rows
        self.d_lens = list(d_lens)
        req, pos = native_tokens(self.d_lens, self.NEXT_N, self.layout)
        self.req.copy_(req)
        self.pos.copy_(pos)
        self.bound2.copy_(native_bounds(self.sc.lens, self.d_lens, self.NEXT_N))
        self._refresh_state()
        self._sync_native()

    def _sync_native(self):
        self.local2.copy_(D.local_len(self.bound2, self.rank, self.world, 1).to(torch.int32))
        self.bound.copy_(self.bound2.reshape(-1)[self.pos])
        self.local.copy_(D.local_len(self.bound, self.rank, self.world, 1).to(torch.int32))

    def layout_problems(self):
        """Both metas (DCP2 local bounds, DCP1 global) against the native layout contract."""
        out = []
        for dcp in (True, False):
            out += layout_problems(self.meta(dcp), self.sc.lens, self.d_lens, self.NEXT_N, self.layout)
        return out

    def meta(self, dcp):
        if self.bound2 is None:
            if dcp:
                return decode_meta(self.local, self.bt_rows_l, self.bound, self.max_seq_len, self.ones)
            return decode_meta(self.bound, self.bt_rows_1, None, self.max_seq_len, self.ones)
        # requires_padding is False for every native step, ragged `pack` ones too (what the builder reports)
        if dcp:
            return native_meta(self.local2, self.sc.btl, self.d_dev, self.qs_dev, self.rows, self.glob,
                               self.max_seq_len, False)  # fmt: skip
        return native_meta(self.bound2, self.sc.bt1, self.d_dev, self.qs_dev, self.rows, None, self.max_seq_len,
                           False)  # fmt: skip

    def my_heads(self, x):
        h = self.HEADS_ATTN
        return x[:, self.rank * h : (self.rank + 1) * h]

    def dcp2(self):
        """The production DCP2 step: op._decode (indexer + merge), then _forward_dcp (gather, attention, combine)."""
        meta = self.meta(dcp=True)
        my_q = self.my_q  # prebuilt, refreshed in place by new_inputs (nothing is allocated here: this is captured)
        ex = self.impl._qfuse
        payload = sink = gathered = None
        if ex is not None:  # phase A: the query rides the candidate all-gather
            assert ex.fits(self.rows)
            payload = ex.payload(my_q)
            sink = lambda g: ex.store(g, self.rows)  # noqa: E731
        with fused_select(self.impl._fsel):
            sent = self.op._decode(meta, self.sc.idxl, self.q8, self.w, K, self.MAX_MODEL_LEN, self.topk,
                                   (self.rank, self.world, 1), D.dcp_all_gather(ipc=self.impl._ipc), payload,
                                   sink)  # fmt: skip
        if ex is not None:
            assert sent
            gathered = ex.take(self.rows)
            assert gathered is not None
        out = self.impl._forward_dcp(
            my_q, self.rows_l, self.req, self.sc.btl, self.topk, PAGE, self.stride_l, gathered
        )
        self.out.copy_(out)

    def dcp1(self):
        """DCP1 on the full caches: the same op at DCP=1, then the decode branch of SparseMQAImpl.forward."""
        from vllm.v1.attention.backends.mla.sparse_utils import triton_convert_req_index_to_global_index

        meta = self.meta(dcp=False)
        self.op._decode(meta, self.sc.idx1, self.q8, self.w, K, self.MAX_MODEL_LEN, self.topk1)
        idx, counts = triton_convert_req_index_to_global_index(
            self.req, self.sc.bt1, self.topk1, BLOCK_SIZE=PAGE, BLOCK_STRIDE_ROWS=self.stride_1,
            NUM_TOPK_TOKENS=K, return_valid_counts=True,
        )  # fmt: skip
        out = torch.empty_like(self.query)
        self.impl.kernel(self.query, self.rows_1.unsqueeze(1), idx.unsqueeze(1), self.impl.scale, None, counts, out)
        return self.my_heads(out).clone()

    def oracle_topk(self):
        """Exact CPU selection over DCP1's paged logits (the score kernel at DCP=1, no top-k kernel)."""
        from vllm.merlin.nemochonk.indexer_sm86 import fp8_paged_mqa_logits_sm86

        rows_bt = self.sc.bt1[self.req.long()]  # eager only: never captured
        lg = fp8_paged_mqa_logits_sm86(
            self.q8.reshape(self.rows, 1, -1, 128), self.sc.idx1, self.w, self.bound.reshape(-1, 1), rows_bt,
            self.MAX_MODEL_LEN, max_seq_len=int(self.bound.max()),
        )  # fmt: skip
        return D.ordered_topk_ref(lg.cpu(), self.bound.cpu(), K)

    def fp64(self, topk):
        """FP64 attention over the selected tokens, from the FP8 rows as stored (`sparse_mqa_ref`)."""
        from vllm.merlin.nemochonk.sparse_mqa_sm86 import decode_fp8_rows_ref, sparse_mqa_ref

        outs = []
        rows1 = self.rows_1.cpu()
        for i in range(self.rows):
            r = int(self.req[i])
            slots = self.sc.kv64[r].cpu()
            ids = topk[i].cpu().long()
            ids = ids[ids >= 0]
            if ids.numel() == 0:  # a row with no selected token (native inactive / padding row)
                outs.append(torch.zeros(1, self.HEADS_ATTN, 256, dtype=torch.float32))
                continue
            k, v = decode_fp8_rows_ref(rows1[slots[ids]])
            o, _ = sparse_mqa_ref(self.my_heads(self.query[i : i + 1]).cpu(), k, v,
                                  torch.arange(ids.numel()).view(1, 1, -1), self.impl.scale)  # fmt: skip
            outs.append(o)
        return torch.cat(outs).to(self.dev)


def check_layout(step, name, report):
    """A native-layout step must carry the builder's [B, next_n] metadata and a case only native rows express."""
    bad = step.layout_problems()
    detail = "; ".join(dict.fromkeys(bad)) or "native [B, next_n] rows, native-only case"
    report(f"{name}_native_layout", not bad, detail)
    return not bad


# FULL buckets of the native replay (lens; the last request is the trailing padding one) and the ragged pack split
NATIVE_BUCKETS = ((4100, 5), (3, 4100, 1, 5), Step.LENS + (5,))
PACK_D = (4, 4, 2, 4, 3)
# Ragged steps (the op's zero-sync pack branch; requires_padding False as the builder reports). PACK_D: 17 tokens over
# B = 5 (17 % 5 != 0: the old decoder took its pack_seq_triton path, whose device .item() sync is refused in a DCP
# capture). PACK_FULL_D: 15 tokens over B = 5 (15 % 5 == 0, requires_padding False): the old decoder's reshape
# condition HOLDS, and reads the rows as [5, 3] instead of [5, 4] (see `old_decoder_misreads`), so the ragged rows
# come out wrong and DCP2 trips its "per-row decode bounds" assert. A FULL [B, 4] bucket (tokens = B * 4) cannot tell
# the old decoder from the new one (tokens // B == 4 either way); these two can.
PACK_FULL_D = (4, 3, 4, 2, 2)
PACK_SPLITS = (PACK_D, PACK_FULL_D)


def compare(step, name, report):
    if step.layout != "flat" and not check_layout(step, name, report):
        return False
    step.logits.poison()
    step.dcp2()
    torch.cuda.synchronize()
    step.logits.poison()
    ref = step.dcp1()
    torch.cuda.synchronize()
    oracle = step.oracle_topk()
    idx_ok = bool(torch.equal(step.topk, step.topk1)) and bool(torch.equal(step.topk1.cpu(), oracle))
    f64 = step.fp64(step.topk1)
    e21 = _ulps(step.out, ref)
    e2 = _ulps(step.out, f64)
    e1 = _ulps(ref, f64)
    finite = bool(torch.isfinite(step.out.float()).all())
    ok = idx_ok and finite and e21 <= ATTN_ULPS and e2 <= e1 + ATTN_ULPS
    report(name, ok, f"idx_identical={idx_ok} dcp2_vs_dcp1_ulps={e21:.3f} dcp2_vs_fp64={e2:.3f} "
                     f"dcp1_vs_fp64={e1:.3f} finite={finite}")  # fmt: skip
    return ok


def check_step(cfg, backend, rank, world, dev, report, op, logits):
    impl = make_impl(cfg, backend, Step.HEADS_ATTN, dev)
    sc = Scenario(Step.LENS, rank, world, dev, seed=6814)
    step = Step(sc, impl, op, logits, rank, world, dev, seed=1, max_seq_len=max(Step.LENS))
    ok = compare(step, f"step_{backend}", report)
    if impl.dcp_manager.use_a2a:
        from vllm.merlin.nemochonk import dcp_ipc_sm86 as IPC

        # informational: which exchanges the manager built (on a single node: upstream's direct symmetric-memory a2a)
        report(f"step_{backend}_exchanges", True, f"combine={IPC.combine_mode(impl.dcp_manager)} "
               f"query_gather={IPC.query_gather_mode(impl.dcp_manager)} "
               f"ipc={getattr(impl.dcp_manager, 'nck_dcp_ipc', None) is not None} (informational)")
    # One-token row: rank 1 owns no key of it (its local row is empty).
    empty = int(D.local_len(step.bound[:1], 1, world, 1)[0]) == 0
    report(f"step_{backend}_empty_owner_row", empty, "row 0: global bound 1, rank 1 local 0")
    refs = {"a2a2": ("a2a",), "ipc": ("a2a2", "a2a"), "a2af": ("a2a",), "a2a2f": ("a2a2",),
            "ipcf": ("ipc", "a2a2")}.get(backend, ())  # fmt: skip
    for other in refs:
        # vs the NCCL arm on the same inputs: bit-identical indices and output
        ref = Step(sc, make_impl(cfg, other, Step.HEADS_ATTN, dev), op, logits, rank, world, dev, seed=1,
                   max_seq_len=max(Step.LENS))  # fmt: skip
        logits.poison()
        ref.dcp2()
        logits.poison()
        step.dcp2()
        torch.cuda.synchronize()
        same = bool(torch.equal(step.topk, ref.topk)) and bool(torch.equal(step.out, ref.out))
        report(f"step_{backend}_vs_{other}_bitwise", same, f"indices and output bit-identical to the {other} step")
        ok &= same
        if backend == "ipc" and other == "a2a2":
            ok &= check_ipc_step(step, ref, report)
    return ok and empty, impl, sc


def nccl_calls(step):
    """The DCP group's NCCL calls (all_gather, all_to_all_single) made by one eager DCP2 step."""
    from vllm.distributed.parallel_state import get_dcp_group

    group = get_dcp_group()
    calls = []
    real_ag, real_a2a = group.all_gather, dist.all_to_all_single

    def count(name, fn):
        def wrapped(*a, **k):
            calls.append(name)
            return fn(*a, **k)

        return wrapped

    group.all_gather = count("all_gather", real_ag)
    dist.all_to_all_single = count("all_to_all_single", real_a2a)
    try:
        step.logits.poison()
        step.dcp2()
        torch.cuda.synchronize()
    finally:
        group.all_gather = real_ag
        dist.all_to_all_single = real_a2a
    return calls


def check_ipc_step(step, ref, report):
    """The IPC step makes no NCCL call, and its allocator peak stays the NCCL step's."""
    calls = nccl_calls(step)
    report("step_ipc_no_nccl", not calls, f"NCCL calls in the IPC decode step: {calls or 'none'}")

    def peak(s):
        s.logits.poison()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        s.dcp2()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base

    p_ref, p_ipc = peak(ref), peak(step)
    ws = step.impl.dcp_manager.nck_dcp_ipc
    good = p_ipc <= p_ref + 2**20
    report("step_ipc_mem", good, f"allocator peak ipc={p_ipc} a2a2={p_ref} bytes; IPC buffer "
           f"{ws.layout.total_bytes} bytes per rank (cudaMalloc, outside the allocator)")  # fmt: skip
    return not calls and good


def check_graph(cfg, backend, rank, world, dev, report, op, logits, impl, sc, layout="flat", d_lens=None,
                tag=""):
    """Capture one DCP2 step as the runner does and replay it against eager on the same backend. `native`:
    the builder's [B, 4] rows in a FULL uniform bucket (d_lens 0 = trailing padding request); between replays the
    queries, every live bound (parity) and the live count change in place, and a larger eager step intervenes."""
    from vllm.distributed.parallel_state import graph_capture

    tag = tag or ("" if layout == "flat" else f"_{layout}")
    backend_tag = f"{backend}{tag}"
    cap = Step(sc, impl, op, logits, rank, world, dev, seed=2, max_seq_len=Step.MAX_MODEL_LEN, layout=layout,
               d_lens=d_lens)  # fmt: skip
    ok = True
    if layout != "flat" and not check_layout(cap, f"graph_{backend_tag}", report):
        return False
    if _base(backend) == "ipc":
        calls = nccl_calls(cap)
        report(f"graph_{backend_tag}_ipc_ran", not calls, f"NCCL calls in the eager step: {calls or 'none'}")
        ok &= not calls
    # warm-up (compiles, a2a buffers), then capture as the runner does
    logits.poison()
    cap.dcp2()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with graph_capture(dev) as ctx:
        logits.poison()
        with torch.cuda.graph(graph, stream=ctx.stream):
            cap.dcp2()
    torch.cuda.synchronize()

    def replay_vs_eager(name):
        logits.poison()
        graph.replay()
        torch.cuda.synchronize()
        got_idx, got_out = cap.topk.clone(), cap.out.clone()
        logits.poison()
        cap.dcp2()
        torch.cuda.synchronize()
        same = bool(torch.equal(got_idx, cap.topk)) and bool(torch.equal(got_out, cap.out))
        report(f"graph_{backend_tag}_{name}", same, "replay == eager (indices and output, bit-exact)")
        return same

    ok &= replay_vs_eager("captured_inputs")
    # informational: replayed per-step time of the captured step (a2a2 vs a2a = one collective fewer per call)
    for _ in range(10):
        graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(100):
        graph.replay()
    t1.record()
    torch.cuda.synchronize()
    report(f"graph_{backend_tag}_replay_us", True, f"{t0.elapsed_time(t1) * 10:.1f} us per captured step "
           f"({cap.rows} rows; informational)")
    cap.new_inputs(seed=3)
    cap.shorten(5)
    ok &= replay_vs_eager("changed_inputs")
    if layout == "native" and sum(1 for d in cap.d_lens if d) > 1:
        cap.shorten(2)
        cap.drop_live(0)  # one live request fewer, in place: decode_len, offsets, global length, bounds all follow
        ok &= check_layout(cap, f"graph_{backend_tag}_live_dropped", report)
        ok &= replay_vs_eager("changed_live_count")
        last = len(cap.d_lens) - 1
        if not cap.d_lens[last]:
            cap.set_live(last, Step.NEXT_N)  # the trailing padding request goes live (a bound-0 row group revives)
            ok &= check_layout(cap, f"graph_{backend_tag}_pad_revived", report)
            ok &= replay_vs_eager("padding_request_goes_live")
    if layout == "pack":
        # same token total, different split: the token -> request map, row positions, bounds and offsets all change
        cap.set_d(sorted(cap.d_lens))  # [2, 3, 4, 4, 4] for PACK_D
        ok &= check_layout(cap, f"graph_{backend_tag}_resplit", report)
        ok &= replay_vs_eager("changed_decode_lens")
    # an intervening larger eager batch (more rows than the capture), then replay again
    big_lens = Step.LENS + (9000, 30001, 3)
    big_sc = Scenario(big_lens, rank, world, dev, seed=77)
    # the larger eager step: native = FULL (all live), pack = ragged over 8 requests (28 tokens: 28 % 8 != 0)
    big_d = (None if layout == "flat" else [4, 4, 3, 4, 2, 4, 4, 3] if layout == "pack"
             else [Step.NEXT_N] * len(big_lens))  # fmt: skip
    big = Step(big_sc, impl, op, logits, rank, world, dev, seed=4, max_seq_len=max(big_sc.lens), layout=layout,
               d_lens=big_d)  # fmt: skip
    ok &= compare(big, f"graph_{backend_tag}_larger_eager_batch", report)
    cap.new_inputs(seed=5)
    ok &= replay_vs_eager("after_larger_eager")
    # and the replayed step is still the DCP1 result
    ok &= compare(cap, f"graph_{backend_tag}_final_vs_dcp1", report)
    return ok


def check_merge_mem(rank, world, dev, report):
    """Runtime merge peak vs the profile's reservation, at one full block and over several blocks (1100 rows = 3
    blocks: block N+1 must not overlap block N's union)."""
    width = 1 << 16
    gather = D.dcp_all_gather()

    def peak(fn):
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        fn()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base

    ok = True
    for rows in (D.MERGE_ROWS, 1100):
        gen = torch.Generator().manual_seed(9 + rows)
        logits = torch.randn(rows, width, generator=gen).to(dev)
        lengths = torch.full((rows,), width, dtype=torch.int32, device=dev)
        out = cuda_topk(logits, lengths)
        D.merge_dcp_topk(logits, out.clone(), K, rank, world, 1, gather)  # warm (NCCL buffers, kernels)
        run = peak(lambda: D.merge_dcp_topk(logits, out, K, rank, world, 1, gather))
        reserved = peak(lambda: D.reserve_merge_peak(K, world, rows, dev))
        dry = peak(lambda: D.profile_merge_peak(K, world, rows, dev))
        bound = D.merge_transient_bytes(K, world)
        good = run <= reserved and run <= bound and dry <= bound and reserved >= bound
        ok &= good
        report(f"merge_mem_{rows}", good, f"rows={rows} blocks={-(-rows // D.MERGE_ROWS)} runtime_peak={run} "
                                          f"profile_reserved_peak={reserved} profile_dry_peak={dry} "
                                          f"derived_bound={bound} bytes")  # fmt: skip
        del logits, lengths, out
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--backends", default="ag_rs,a2a,a2a2,ipc")
    args = ap.parse_args()
    backends = [b for b in args.backends.split(",") if b]
    require_cuda_topk()
    cfg, ctx = init_pair(backends[0])
    from vllm.merlin.nemochonk import indexer_op_sm86 as op

    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 2, "run on one pair: torchrun --nproc-per-node 2"
    dev = torch.device("cuda", torch.cuda.current_device())
    # the decode step's top-k scratch, reserved before any capture (as the profile run does)
    from vllm.v1.worker.workspace import current_workspace_manager

    current_workspace_manager().get_simultaneous(((op.TOPK_WORKSPACE_BYTES,), torch.uint8))
    results = []

    def report(name, ok, detail=""):
        results.append({"name": name, "ok": ok, "detail": detail})
        if rank == 0:
            print(f"DCP2CHECK {name} {'PASS' if ok else 'FAIL'} {detail}", flush=True)

    # 40 rows x max_model_len columns: the largest logits any step here asks for (DCP1 at the capture width)
    logits = PoisonedLogits(op, 40 * Step.MAX_MODEL_LEN, dev)
    ok = check_topk(rank, world, dev, report)
    for backend in backends:
        step_ok, impl, sc = check_step(cfg, backend, rank, world, dev, report, op, logits)
        ok &= step_ok
        ok &= check_graph(cfg, backend, rank, world, dev, report, op, logits, impl, sc)
        # Native rows: two FULL buckets (B = 2 and 6, a trailing padding request each), then the eager pack
        for lens in NATIVE_BUCKETS:
            nsc = Scenario(lens, rank, world, dev, seed=1545)
            d = [Step.NEXT_N] * (len(lens) - 1) + [0]
            ok &= check_graph(cfg, backend, rank, world, dev, report, op, logits, impl, nsc, layout="native",
                              d_lens=d, tag=f"_native_b{len(lens)}")  # fmt: skip
        psc = Scenario(Step.LENS, rank, world, dev, seed=1546)
        for d_pack in PACK_SPLITS:
            name = "native_pack" if d_pack == PACK_D else f"native_pack_n{sum(d_pack)}"
            pack = Step(psc, impl, op, logits, rank, world, dev, seed=9, max_seq_len=max(Step.LENS),
                        layout="pack", d_lens=list(d_pack))  # fmt: skip
            ok &= compare(pack, f"step_{backend}_{name}", report)
            # the pack branch captured and replayed too (its metadata prebuilt; replays change lengths, the split)
            ok &= check_graph(cfg, backend, rank, world, dev, report, op, logits, impl, psc, layout="pack",
                              d_lens=list(d_pack), tag=f"_{name}_graph")  # fmt: skip
            if _base(backend) == "ipc":
                calls = nccl_calls(pack)
                report(f"step_{backend}_{name}_no_nccl", not calls, f"NCCL calls: {calls or 'none'}")
                ok &= not calls
    ok &= check_merge_mem(rank, world, dev, report)
    flag = torch.tensor([int(ok)], device=dev)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    ok = bool(flag.item())
    if rank == 0:
        print(f"DCP2CHECK END {'PASS' if ok else 'FAIL'}", flush=True)
        if args.out:
            with open(args.out, "w") as f:
                json.dump({"ok": ok, "results": results}, f, indent=1)
    from vllm.distributed import cleanup_dist_env_and_memory

    cleanup_dist_env_and_memory()
    ctx.__exit__(None, None, None)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
