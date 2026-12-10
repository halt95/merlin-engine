"""Standalone CPU contract tests for DFlash2 + host KV RAM tier (PR 1)."""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

import vllm.v1.kv_cache_interface as kvi
from vllm.merlin import kv_host_tier, kv_host_tier_census, kv_host_tier_units
from vllm.merlin.kv_restore_dependencies import fine_grained_group_ids
from vllm.merlin.kv_tier_lookup import Tier, tier_version
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler


def _make_dflash2_5group_layout(
    *, keep_eagle_tail_unit: bool, hash_block_size: int = 64, num_blocks: int = 64
):
    groups = [
        kvi.KVCacheGroupSpec(
            ["layers.0"],
            kvi.MambaSpec(
                shapes=((1, 1, 1),),
                dtypes=(torch.bfloat16,),
                block_size=4096,
                mamba_cache_mode="align",
            ),
        ),
        kvi.KVCacheGroupSpec(
            ["layers.1.ple"],
            kvi.MambaSpec(
                shapes=((1, 1, 1),),
                dtypes=(torch.bfloat16,),
                block_size=4096,
                mamba_cache_mode="align",
            ),
        ),
        kvi.KVCacheGroupSpec(
            ["layers.3"],
            kvi.FullAttentionSpec(
                block_size=4096,
                num_kv_heads=2,
                head_size=256,
                dtype=torch.float8_e4m3fn,
            ),
            is_eagle_group=False,
        ),
        kvi.KVCacheGroupSpec(
            ["layers.3.idx"],
            kvi.CircularBufferSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.float8_e4m3fn,
            ),
        ),
        kvi.KVCacheGroupSpec(
            ["layers.40"],
            kvi.SlidingWindowSpec(
                block_size=2048,
                num_kv_heads=2,
                head_size=256,
                dtype=torch.bfloat16,
                sliding_window=2048,
            ),
            is_eagle_group=True,
        ),
    ]
    cfg = kvi.KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        hash_block_size=hash_block_size,
    )
    coord = get_kv_cache_coordinator(
        kv_cache_config=cfg,
        max_model_len=1048576,
        max_in_flight_tokens=2048,
        use_eagle=True,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        pcp_world_size=1,
        scheduler_block_size=4096,
        hash_block_size=hash_block_size,
        allow_partial_hash_hits=True,
        num_prefill_lookahead=7,
        causal_sliding_window_kv=True,
        keep_eagle_tail_unit=keep_eagle_tail_unit,
    )
    return cfg, coord


def test_dflash_keep_eagle_tail_unit_restore_blocks_and_unit_table() -> None:
    init_none_hash(get_hash_fn_by_name("sha256"))
    hbs = 64

    cfg_drop, coord_drop = _make_dflash2_5group_layout(
        keep_eagle_tail_unit=False, hash_block_size=hbs, num_blocks=256
    )
    assert coord_drop.eagle_group_ids == {4}
    assert coord_drop.drop_eagle_group_ids == {4}
    assert kv_host_tier.restore_unit_blocks(cfg_drop, coordinator=coord_drop) == 68

    cfg_keep, coord_keep = _make_dflash2_5group_layout(
        keep_eagle_tail_unit=True, hash_block_size=hbs, num_blocks=64
    )
    assert coord_keep.eagle_group_ids == {4}
    assert coord_keep.drop_eagle_group_ids == set()
    assert kv_host_tier.restore_unit_blocks(cfg_keep, coordinator=coord_keep) == 67

    gpu_pool = coord_keep.block_pool
    host_pool = BlockPool(
        num_gpu_blocks=64,
        enable_caching=True,
        hash_block_size=hbs,
        enable_kv_cache_events=False,
    )
    units = kv_host_tier_units.mount(
        gpu_pool,
        host_pool,
        cfg_keep,
        cfg_keep.prefix_cacheable_group_ids,
        coord_keep.group_block_sizes,
        hbs,
        eagle_group_ids=coord_keep.drop_eagle_group_ids,
        fine_group_ids=fine_grained_group_ids(coord_keep),
    )
    assert all(units.group_margin(g) == 0 for g in units.groups)

    # Exact 4096-token prompt (64 hashes, 0 lookahead proof needed beyond 4096).
    block_hashes = [
        BlockHash(hashlib.sha256(f"dflash-tail-{i}".encode()).digest())
        for i in range(4096 // hbs)
    ]
    req = SimpleNamespace(
        request_id="req-dflash-keep-tail",
        block_hashes=block_hashes,
        num_computed_tokens=4096,
        num_prompt_tokens=4096,
    )
    gpu_tier = gpu_pool.tier
    assert gpu_tier is not None
    gpu_tier.advance_step(1)

    alloc = {}
    for gid in cfg_keep.prefix_cacheable_group_ids:
        bsize = coord_keep.group_block_sizes[gid]
        n_full = 4096 // bsize
        blks = gpu_pool.get_new_blocks(n_full)
        gpu_pool.cache_full_blocks(
            request=req,
            blocks=blks,
            num_cached_blocks=0,
            num_full_blocks=n_full,
            block_size=bsize,
            kv_cache_group_id=gid,
        )
        alloc[gid] = blks

    gpu_tier.set_acked_step(1)
    unit = units.record_finished(req)
    assert unit is not None
    assert unit.boundary == 4096

    for gid in cfg_keep.prefix_cacheable_group_ids:
        bsize = coord_keep.group_block_sizes[gid]
        n_full = 4096 // bsize
        hblks = host_pool.get_new_blocks(n_full)
        host_pool.cache_full_blocks(
            request=req,
            blocks=hblks,
            num_cached_blocks=0,
            num_full_blocks=n_full,
            block_size=bsize,
            kv_cache_group_id=gid,
        )
        for blk in alloc[gid]:
            gpu_pool.free_blocks([blk])
    gpu_pool.reset_prefix_cache()

    followup_hashes = block_hashes + [
        BlockHash(hashlib.sha256(b"dflash-tail-followup").digest())
    ]
    plan = coord_keep.find_longest_union_hit(
        followup_hashes, 4096 + hbs - 1, host_pool, version=tier_version, epoch=0
    )
    assert plan.boundary == 4096
    assert plan.gpu_boundary == 0
    for gid in cfg_keep.prefix_cacheable_group_ids:
        assert all(s.tier is Tier.HOST for s in plan.groups[gid] if s is not None)


def test_scheduler_and_census_use_drop_eagle_group_ids() -> None:
    init_src = inspect.getsource(SimpleCPUOffloadScheduler.__init__)
    bind_src = inspect.getsource(SimpleCPUOffloadScheduler.bind_gpu_block_pool)
    census_src = inspect.getsource(kv_host_tier_census.TierCensus)

    assert "keep_eagle_tail_unit=" in init_src
    assert "dflash_no_block_drop()" in init_src
    assert "self.cpu_coordinator.drop_eagle_group_ids" in bind_src
    assert "co.drop_eagle_group_ids" in census_src
    assert "co.eagle_group_ids" not in census_src


def test_dflash2_standalone_kv_ram_cache_cli_floor(tmp_path) -> None:
    import json

    repo = Path(__file__).resolve().parents[2]
    tools_dir = str(repo / "tools" / "merlin")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import launch as L
    import preflight as pf
    import registry as R
    import setup_cli as setup

    reg = R.load_registry("flash-next")
    p_quad = R.get_profile(reg, "fn-qwen4-35b-quad-3090")
    assert R.host_row_bytes(p_quad, spec="dflash2") == 15700113920 // 1247
    assert R.restore_unit_rows("flash-next", p_quad, spec="dflash2") == 68
    assert R.restore_unit_min_gib_per_rank("flash-next", p_quad, 4, spec="dflash2") == 1

    assert (
        pf.dflash2_tier_conflicts(
            "flash-next", {"SPEC": "dflash2", "MERLIN_KV_HOST_TIER_GIB": "8"}, None
        )
        == []
    )

    ckpt_dir = tmp_path / "qwen4-ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5_moe",
                "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                "text_config": {
                    "model_type": "qwen3_5_moe_text",
                    "hidden_size": 2048,
                    "num_hidden_layers": 40,
                    "num_nextn_predict_layers": 1,
                    "mamba_ssm_dtype": "float32",
                },
            }
        ),
        encoding="utf-8",
    )
    dfl_dir = tmp_path / "Qwen4-35B-A3B-Dflash2"
    dfl_dir.mkdir()
    (dfl_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DFlash2DraftModel"],
                "hidden_size": 2048,
                "dflash_config": {
                    "block_size": 8,
                    "target_layer_ids": [0, 10, 20, 30, 38],
                },
            }
        ),
        encoding="utf-8",
    )

    plan = L.build(
        "flash-next",
        "fn-qwen4-35b-quad-3090",
        str(ckpt_dir),
        {
            "SPEC": "dflash2",
            "DFLASH2_MODEL": str(dfl_dir),
            "MERLIN_KV_HOST_TIER_GIB": "6",
            "TREE": str(repo),
            "VENV": str(tmp_path),
        },
        [],
        None,
        "qwen4-35b-a3b",
        repo,
    )
    assert plan.env["MERLIN_KV_HOST_TIER_GIB"] == "6"

    # SWARM=1 stays refused when serve.qwen4_dflash2.swarm is untested/absent.
    a_ok = setup.Answers(model="qwen4-35b-a3b", spec="dflash2", kv_ram_cache_gib=16)
    probs = setup.ple_tier_problems(
        a_ok,
        SimpleNamespace(ple=None, kv_ram_cache_gib=16),
        repo,
        {"cuda_arch": "8.6"},
        [4],
        rows=["fn-qwen4-35b-quad-3090"],
    )
    assert not any(p.code == "kv-tier" for p in probs)


def test_fn_dflash2_restore_unit_rows_71_and_swarm(tmp_path) -> None:
    import copy
    import json
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    tools_dir = str(repo / "tools" / "merlin")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import launch as L
    import registry as R
    import setup_cli as setup

    reg = R.load_registry("flash-next")
    p_fn = R.get_profile(reg, "fn-quad-3090")
    assert R.restore_unit_rows("flash-next", p_fn, spec="dflash2") == 71
    assert R.restore_unit_min_gib_per_rank("flash-next", p_fn, 4, spec="dflash2") == 1
    assert L.swarm_dflash2_ok(p_fn) is True
    assert setup._swarm_dflash2_model("flash-next") is True

    ckpt_dir = tmp_path / "flash-next"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen4_exp_text", "hidden_size": 2560, "num_hidden_layers": 48}),
        encoding="utf-8",
    )
    dfl_dir = tmp_path / "flash-next-dflash2"
    dfl_dir.mkdir()
    (dfl_dir / "config.json").write_text("{}", encoding="utf-8")
    (dfl_dir / "model-00001-of-00001.safetensors").write_bytes(b"")

    plan = L.build(
        "flash-next",
        "fn-quad-3090",
        str(ckpt_dir),
        {
            "SPEC": "dflash2",
            "SWARM": "1",
            "MERLIN_KV_HOST_TIER_GIB": "12",
            "DFLASH2_MODEL": str(dfl_dir),
            "TREE": str(repo),
            "VENV": str(tmp_path),
        },
        [],
        None,
        "flash-next",
        repo,
    )
    assert plan.args[plan.args.index("--kv-cache-memory-bytes") + 1] == "3000000000"
    assert plan.args[plan.args.index("--max-num-seqs") + 1] == "24"
    assert not any("KV_BYTES=" in n for n in plan.notes)

    reg_bad = copy.deepcopy(reg)
    row_bad = R.get_profile(reg_bad, "fn-quad-3090")
    row_bad["serve"]["dflash2"]["swarm"]["kv_cache_memory"] = row_bad["serve"]["dflash2"]["kv_cache_memory"]
    assert any("serve.dflash2.swarm kv_cache_memory" in e for e in R.validate_registry(reg_bad))
