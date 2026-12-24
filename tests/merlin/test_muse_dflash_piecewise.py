import types

import numpy as np
import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.spec_decode.dflash import cudagraph as dcg
from vllm.v1.worker.gpu.spec_decode.dflash import speculator as ds
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
    _select_draft_cudagraph_mode,
)


@pytest.mark.parametrize(
    ("incoming", "context_kv_only", "supports_full", "piecewise_available", "expected"),
    [
        (CUDAGraphMode.PIECEWISE, False, False, True, CUDAGraphMode.PIECEWISE),
        (CUDAGraphMode.FULL_AND_PIECEWISE, False, False, True, CUDAGraphMode.PIECEWISE),
        (CUDAGraphMode.FULL_AND_PIECEWISE, False, True, True, CUDAGraphMode.FULL_DECODE_ONLY),
        (CUDAGraphMode.FULL_DECODE_ONLY, False, True, False, CUDAGraphMode.FULL_DECODE_ONLY),
        (CUDAGraphMode.FULL, False, True, False, CUDAGraphMode.FULL_DECODE_ONLY),
        (CUDAGraphMode.FULL_DECODE_ONLY, False, False, True, CUDAGraphMode.NONE),
        (CUDAGraphMode.PIECEWISE, True, False, True, CUDAGraphMode.NONE),
        (CUDAGraphMode.PIECEWISE, False, False, False, CUDAGraphMode.NONE),
        (CUDAGraphMode.NONE, False, False, True, CUDAGraphMode.NONE),
        (CUDAGraphMode.FULL_AND_PIECEWISE, False, False, False, CUDAGraphMode.NONE),
    ],
)
def test_select_draft_cudagraph_mode(
    incoming, context_kv_only, supports_full, piecewise_available, expected
):
    assert (
        _select_draft_cudagraph_mode(
            incoming,
            context_kv_only=context_kv_only,
            supports_full=supports_full,
            piecewise_capture_available=piecewise_available,
        )
        == expected
    )


def test_init_cudagraph_manager_requires_compiled_non_breakable_draft(monkeypatch):
    created = []

    class FakeManager:
        def __init__(self, vllm_config, device, mode, decode_query_lens):
            created.append((mode, dict(decode_query_lens)))

    monkeypatch.setattr(ds, "DFlashCudaGraphManager", FakeManager)
    cfg = object()
    fake = types.SimpleNamespace(
        context_kv_only=False,
        vllm_config=types.SimpleNamespace(compilation_config=cfg),
        device=None,
        model=object(),
        attn_cg_support=types.SimpleNamespace(
            min_cg_support=types.SimpleNamespace(value=0),
            min_cg_attn_backend="test",
        ),
        _speculator_name="DFlash",
        num_query_per_req=16,
        max_num_reqs=8,
        query_cudagraph_manager=None,
        _query_graph_lens=lambda: {16: 8},
    )

    monkeypatch.setattr(ds, "has_compiled_submodule", lambda model: False)
    monkeypatch.setattr(ds, "is_breakable_cudagraph_enabled", lambda c: False)
    ds.DFlashSpeculator.init_cudagraph_manager(fake, CUDAGraphMode.PIECEWISE)
    assert created[-1][0] == CUDAGraphMode.NONE

    monkeypatch.setattr(ds, "has_compiled_submodule", lambda model: True)
    ds.DFlashSpeculator.init_cudagraph_manager(fake, CUDAGraphMode.PIECEWISE)
    assert created[-1][0] == CUDAGraphMode.PIECEWISE
    assert created[-1][1] == {16: 8}

    monkeypatch.setattr(ds, "is_breakable_cudagraph_enabled", lambda c: True)
    ds.DFlashSpeculator.init_cudagraph_manager(fake, CUDAGraphMode.PIECEWISE)
    assert created[-1][0] == CUDAGraphMode.NONE

    monkeypatch.setattr(ds, "is_breakable_cudagraph_enabled", lambda c: False)
    fake.context_kv_only = True
    ds.DFlashSpeculator.init_cudagraph_manager(fake, CUDAGraphMode.PIECEWISE)
    assert created[-1][0] == CUDAGraphMode.NONE


def test_prepare_dflash_inputs_builds_metadata_for_piecewise_and_full(monkeypatch):
    batch = types.SimpleNamespace(
        query_start_loc_np=np.array([0, 2, 5], dtype=np.int32),
        query_start_loc=torch.tensor([0, 2, 5], dtype=torch.int32),
        seq_lens=torch.tensor([8, 9], dtype=torch.int32),
        dcp_local_seq_lens=None,
        num_reqs=2,
        num_reqs_after_padding=2,
    )
    monkeypatch.setattr(
        dcg.InputBatch, "make_dummy", staticmethod(lambda nr, nt, ib: batch)
    )
    monkeypatch.setattr(
        dcg, "build_slot_mappings_by_layer", lambda sm, kv: {"layer": sm}
    )
    calls = []

    def fake_build(**kwargs):
        calls.append(kwargs)
        return "meta"

    monkeypatch.setattr(dcg, "build_attn_metadata", fake_build)
    block_tables = types.SimpleNamespace(
        cp_size=1,
        get_dummy_block_tables=lambda n: "bt",
        get_dummy_slot_mappings=lambda n: "sm",
    )
    for full_cudagraph in (False, True):
        calls.clear()
        state = dcg._prepare_dflash_inputs_to_capture(
            num_reqs=2,
            num_tokens=5,
            input_buffers=object(),
            block_tables=block_tables,
            attn_groups=[],
            kv_cache_config=object(),
            max_model_len=1024,
            full_cudagraph=full_cudagraph,
            causal=False,
        )
        assert state[0] == "meta"
        assert state[1] == {"layer": "sm"}
        assert len(calls) == 1
        assert calls[0]["max_query_len"] == 3
        assert calls[0]["for_cudagraph_capture"] is full_cudagraph


def test_capture_gates_prepare_forward_to_full_graphs(monkeypatch):
    captured = []

    def fake_super_capture(self, create_forward_fn, progress_bar_desc="", stream=None):
        captured.append(create_forward_fn)

    monkeypatch.setattr(dcg.CudaGraphManager, "capture", fake_super_capture)
    seen_geometry = []
    monkeypatch.setattr(
        dcg,
        "_prepare_dflash_inputs_to_capture",
        lambda *args, **kwargs: (
            seen_geometry.append((args[0], args[1], kwargs["full_cudagraph"]))
            or ("meta", "slots")
        ),
    )

    mgr = object.__new__(dcg.DFlashCudaGraphManager)
    mgr.max_num_reqs = 8
    mgr.vllm_config = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(data_parallel_size=1)
    )
    events = []
    mgr.capture(
        lambda *args: events.append(("forward", args[-1])),
        input_buffers=None,
        block_tables=None,
        attn_groups=[],
        kv_cache_config=None,
        max_model_len=1024,
        causal=False,
        prepare_forward=lambda nr, meta: events.append(("prepare", nr, meta)),
    )
    create_forward_fn = captured[0]

    pw_desc = types.SimpleNamespace(
        cg_mode=CUDAGraphMode.PIECEWISE, num_tokens=16, num_reqs=1
    )
    pw_forward = create_forward_fn(pw_desc)
    events.clear()
    pw_forward(CUDAGraphMode.PIECEWISE)
    assert events == [("forward", CUDAGraphMode.PIECEWISE)]
    assert seen_geometry[-1] == (1, 16, False)

    full_desc = types.SimpleNamespace(
        cg_mode=CUDAGraphMode.FULL, num_tokens=16, num_reqs=4
    )
    full_forward = create_forward_fn(full_desc)
    events.clear()
    full_forward(CUDAGraphMode.FULL)
    assert events == [("prepare", 4, "meta"), ("forward", CUDAGraphMode.FULL)]
    assert seen_geometry[-1] == (4, 16, True)


def _fake_piecewise_manager(
    query_len,
    max_reqs=8,
    *,
    max_num_seqs=8,
    max_num_active_seqs=None,
    max_num_batched_tokens=2048,
    capture_limit=128,
    shared_limit=128,
):
    mgr = object.__new__(dcg.DFlashCudaGraphManager)
    mgr.cudagraph_mode = CUDAGraphMode.PIECEWISE
    mgr.decode_max_reqs = {query_len: max_reqs}
    mgr.max_num_reqs = max_num_seqs
    mgr.lora_capture_cases = [0]
    mgr._capture_descs = {}
    mgr._candidates = {}
    mgr._decode_descs = {}
    mgr._lora_dispatch_map = {}
    mgr._max_lora_case = 0
    mgr._graphs_captured = True
    mgr._warned_over_capture = False
    mgr._max_candidate_tokens = 0
    mgr.vllm_config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(max_model_len=1_048_576),
        scheduler_config=types.SimpleNamespace(
            max_num_seqs=max_num_seqs,
            max_num_active_seqs=max_num_active_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        ),
    )
    mgr.compilation_config = types.SimpleNamespace(
        max_prefill_cudagraph_capture_tokens=capture_limit,
        prefill_cudagraph_capture_token_sizes=(
            [capture_limit] if capture_limit else []
        ),
        max_cudagraph_capture_size=shared_limit,
    )
    dcg.DFlashCudaGraphManager._init_candidates(mgr)
    return mgr


def test_dflash_piecewise_captures_only_uniform_draft_shapes():
    mgr = _fake_piecewise_manager(16)
    descs = mgr._capture_descs[CUDAGraphMode.PIECEWISE]
    assert [d.num_tokens for d in descs] == [128, 112, 96, 80, 64, 48, 32, 16]
    for desc in descs:
        assert desc.uniform_token_count == 16
        assert desc.num_reqs == desc.num_tokens // 16
        assert desc.num_tokens % desc.num_reqs == 0
    assert mgr._max_candidate_tokens == 128
    desc = dcg.DFlashCudaGraphManager.dispatch(
        mgr,
        num_reqs=3,
        num_tokens=48,
        uniform_token_count=16,
        num_active_loras=0,
        max_query_len=16,
    )
    assert (desc.cg_mode, desc.num_tokens, desc.num_reqs, desc.uniform_token_count) == (
        CUDAGraphMode.PIECEWISE,
        48,
        3,
        16,
    )
    padded = dcg.DFlashCudaGraphManager.dispatch(
        mgr,
        num_reqs=1,
        num_tokens=17,
        uniform_token_count=16,
        num_active_loras=0,
        max_query_len=16,
    )
    assert padded.cg_mode == CUDAGraphMode.PIECEWISE and padded.num_tokens == 32
    over = dcg.DFlashCudaGraphManager.dispatch(
        mgr,
        num_reqs=9,
        num_tokens=144,
        uniform_token_count=16,
        num_active_loras=0,
        max_query_len=16,
    )
    assert over.cg_mode == CUDAGraphMode.NONE


@pytest.mark.parametrize("query_len", [15, 5])
def test_dflash_piecewise_alternate_query_widths(query_len):
    mgr = _fake_piecewise_manager(query_len)
    descs = mgr._capture_descs[CUDAGraphMode.PIECEWISE]
    assert [d.num_tokens for d in descs] == [
        query_len * n for n in range(8, 0, -1)
    ]
    assert all(d.num_tokens % d.num_reqs == 0 for d in descs)
    desc = dcg.DFlashCudaGraphManager.dispatch(
        mgr,
        num_reqs=2,
        num_tokens=2 * query_len,
        uniform_token_count=query_len,
        num_active_loras=0,
        max_query_len=query_len,
    )
    assert (
        desc.cg_mode == CUDAGraphMode.PIECEWISE
        and desc.num_tokens == 2 * query_len
    )
    over = dcg.DFlashCudaGraphManager.dispatch(
        mgr,
        num_reqs=9,
        num_tokens=9 * query_len,
        uniform_token_count=query_len,
        num_active_loras=0,
        max_query_len=query_len,
    )
    assert over.cg_mode == CUDAGraphMode.NONE


@pytest.mark.parametrize(
    ("kwargs", "expected_tokens"),
    [
        # Reviewer example: 256 seqs fit 4096 draft tokens, but the draft
        # buffers hold only max_num_batched_tokens=2048 -> cap at n=128.
        (
            dict(
                max_reqs=256,
                max_num_seqs=256,
                max_num_batched_tokens=2048,
                capture_limit=4096,
                shared_limit=4096,
            ),
            2048,
        ),
        # Configured prefill capture ceiling below the buffer capacity.
        (
            dict(
                max_reqs=256,
                max_num_seqs=256,
                max_num_batched_tokens=2048,
                capture_limit=96,
                shared_limit=96,
            ),
            96,
        ),
        # VllmConfig can lower max_num_active_seqs below max_num_seqs.
        (
            dict(
                max_reqs=256,
                max_num_seqs=256,
                max_num_active_seqs=4,
                max_num_batched_tokens=2048,
                capture_limit=2048,
                shared_limit=2048,
            ),
            64,
        ),
        # Shared legacy max_cudagraph_capture_size also bounds the ladder.
        (
            dict(
                max_reqs=64,
                max_num_seqs=64,
                max_num_batched_tokens=2048,
                capture_limit=2048,
                shared_limit=128,
            ),
            128,
        ),
    ],
)
def test_dflash_piecewise_candidates_respect_buffer_and_capture_bounds(
    kwargs, expected_tokens
):
    mgr = _fake_piecewise_manager(16, **kwargs)
    descs = mgr._capture_descs[CUDAGraphMode.PIECEWISE]
    assert descs
    assert descs[0].num_tokens == expected_tokens
    assert mgr._max_candidate_tokens == expected_tokens
    assert all(d.num_tokens % d.num_reqs == 0 for d in descs)
    over = dcg.DFlashCudaGraphManager.dispatch(
        mgr,
        num_reqs=expected_tokens // 16 + 1,
        num_tokens=expected_tokens + 16,
        uniform_token_count=16,
        num_active_loras=0,
        max_query_len=16,
    )
    assert over.cg_mode == CUDAGraphMode.NONE


def test_dflash_piecewise_candidates_empty_when_capture_disabled():
    mgr = _fake_piecewise_manager(
        16,
        max_reqs=8,
        max_num_seqs=8,
        capture_limit=0,
        shared_limit=0,
    )
    assert CUDAGraphMode.PIECEWISE not in mgr._capture_descs
    over = dcg.DFlashCudaGraphManager.dispatch(
        mgr,
        num_reqs=1,
        num_tokens=16,
        uniform_token_count=16,
        num_active_loras=0,
        max_query_len=16,
    )
    assert over.cg_mode == CUDAGraphMode.NONE
