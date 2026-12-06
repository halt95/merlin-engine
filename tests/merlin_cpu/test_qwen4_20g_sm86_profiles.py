# SPDX-License-Identifier: Apache-2.0
"""CPU validation & launch-plan tests for fn-qwen4-35b-{quad,2x}20g-sm86 profiles."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TOOLS_MERLIN = _REPO_ROOT / "tools" / "merlin"
if str(_TOOLS_MERLIN) not in sys.path:
    sys.path.insert(0, str(_TOOLS_MERLIN))

import launch  # noqa: E402
import preflight  # noqa: E402
import registry  # noqa: E402

_EXPECTED_EP2_CFG = (
    "m=256-524,e=128,topk=8,k=2048,n=512,bits=4,bm=16,g=64x128x3,ack=bitwise;"
    "m=1024-,e=128,topk=8,k=2048,n=512,bits=4,bm=32,g1=64x256x1,g2=64x128x2,ack=bitwise"
)


class Qwen420gSm86ProfilesTests(unittest.TestCase):
    """Ensure promoted 20 GB sm_86 Qwen4 profiles build cleanly without altering sibling rows."""

    def _make_qwen4_ckpt(self, root: Path) -> Path:
        ckpt = root / "ckpt"
        ckpt.mkdir()
        (ckpt / "config.json").write_text(json.dumps({
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {
                "num_hidden_layers": 40,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "hidden_size": 2048,
                "mtp_num_hidden_layers": 1,
            },
        }), encoding="utf-8")
        return ckpt

    def _make_dflash_dir(self, root: Path) -> Path:
        dflash = root / "dflash2"
        dflash.mkdir()
        (dflash / "config.json").write_text(json.dumps({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 2048,
            "dflash_config": {"mask_token_id": 0, "target_layer_ids": [1, 10, 20, 30, 38]},
            "block_size": 8,
        }), encoding="utf-8")
        return dflash

    def test_registries_cards_matrix_and_siblings_unchanged(self) -> None:
        reg = registry.load_registry("flash-next")
        self.assertEqual(registry.validate_registry(reg), [])
        by_id = {p["id"]: p for p in reg["profiles"]}

        quad = by_id["fn-qwen4-35b-quad-20g-sm86"]
        two = by_id["fn-qwen4-35b-2x20g-sm86"]
        self.assertEqual(quad["status"], "testing")
        self.assertEqual(quad["match"]["testing_gpu_names"], ["RTX 3080$"])
        self.assertEqual(quad["match"]["status_p2p_modes"], ["on"])
        self.assertEqual(quad["layout"]["partition"], [22, 18])
        self.assertEqual(quad["serve"]["mtp_k"], 2)
        self.assertEqual(quad["serve"]["draft_head"], "int4")
        self.assertEqual(quad["capacity"]["estimate"], False)
        self.assertEqual(quad["capacity"]["pool_tokens"], 3389862)

        self.assertEqual(two["status"], "testing")
        self.assertEqual(two["match"]["testing_gpu_names"], ["RTX 3080$"])
        self.assertEqual(two["match"]["status_p2p_modes"], ["on"])
        self.assertEqual(two["serve"]["max_num_batched_tokens"], 2048)
        self.assertEqual(two["serve"]["kv_cache_memory"], 5897191424)
        self.assertEqual(two["serve"]["mtp_k"], 2)
        self.assertEqual(two["serve"]["draft_head"], "int4")
        self.assertEqual(two["capacity"]["estimate"], False)
        self.assertEqual(two["capacity"]["kv_blocks"], 227)
        self.assertEqual(two["capacity"]["pool_tokens"], 846350)
        self.assertEqual(two["capacity"]["fit_262k"], 3)
        self.assertEqual(two["capacity"]["fit_131k"], 6)

        for card_rel in (
            "models/qwen4-35b-a3b/benchmarks/2026-12-06-quad-3080-20g/BENCH-CARD.md",
            "models/qwen4-35b-a3b/benchmarks/2026-12-06-2x-3080-20g/BENCH-CARD.md",
        ):
            self.assertTrue((_REPO_ROOT / card_rel).is_file(), f"missing {card_rel}")

        matrix_md = (_REPO_ROOT / "docs" / "merlin" / "hardware-matrix.md").read_text(encoding="utf-8")
        rendered = preflight.render_matrix(reg).splitlines()
        for pid in ("fn-qwen4-35b-quad-20g-sm86", "fn-qwen4-35b-2x20g-sm86"):
            expected_line = next(ln for ln in rendered if f"| `{pid}` |" in ln)
            self.assertIn(expected_line, matrix_md)

        for sib_id in (
            "fn-qwen4-35b-quad-3090",
            "fn-qwen4-35b-2x3090",
            "fn-qwen4-35b-quad-20g-sm89",
            "fn-quad-20g-sm86",
        ):
            sib = by_id[sib_id]
            self.assertNotIn("mtp_k", sib["serve"])
            self.assertNotIn("draft_head", sib["serve"])
            self.assertNotIn("VLLM_MERLIN_DRAFT_MOE_QUANT", sib.get("env") or {})
            self.assertNotIn("MERLIN_MARLIN_MOE_CFG", sib.get("env") or {})

    def test_launch_plans_defaults_opt_outs_and_dflash2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = self._make_qwen4_ckpt(root)
            dflash = self._make_dflash_dir(root)

            plan_quad = launch.build(
                "flash-next", "fn-qwen4-35b-quad-20g-sm86", str(ckpt),
                {"GPUS": "0,1,2,3", "P2P": "on"}, [], checkpoint="qwen4-35b-a3b",
            )
            self.assertEqual(plan_quad.env.get("VLLM_PP_LAYER_PARTITION"), "22,18")
            self.assertEqual(plan_quad.env.get("NCCL_MAX_NCHANNELS"), "8")
            self.assertEqual(plan_quad.env.get("NCCL_BUFFSIZE"), "8388608")
            self.assertEqual(plan_quad.env.get("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"), "256")
            self.assertEqual(plan_quad.env.get("VLLM_E2_QSA_LOGITS_GRANULE_MB"), "256")
            self.assertEqual(plan_quad.env.get("MERLIN_PREFILL_JIT_WARMUP"), "1")
            self.assertEqual(plan_quad.env.get("VLLM_MERLIN_DRAFT_MOE_QUANT"), "int4")
            self.assertEqual(plan_quad.env.get("MERLIN_MARLIN_MOE_CFG"), _EXPECTED_EP2_CFG)
            self.assertEqual(
                plan_quad.args[plan_quad.args.index("--speculative-config") + 1],
                '{"method":"mtp","num_speculative_tokens":2,"draft_sample_method":"probabilistic","draft_lm_head_quant":"int4"}',
            )

            plan_2x = launch.build(
                "flash-next", "fn-qwen4-35b-2x20g-sm86", str(ckpt),
                {"GPUS": "0,1", "P2P": "on"}, [], checkpoint="qwen4-35b-a3b",
            )
            self.assertEqual(plan_2x.env.get("VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC"), "1")
            self.assertEqual(plan_2x.env.get("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"), "64")
            self.assertEqual(plan_2x.env.get("VLLM_E2_QSA_LOGITS_GRANULE_MB"), "64")
            self.assertEqual(plan_2x.env.get("MERLIN_PREFILL_JIT_WARMUP"), "1")
            self.assertEqual(plan_2x.env.get("VLLM_MERLIN_DRAFT_MOE_QUANT"), "int4")
            self.assertEqual(plan_2x.env.get("MERLIN_MARLIN_MOE_CFG"), _EXPECTED_EP2_CFG)
            self.assertEqual(plan_2x.args[plan_2x.args.index("--kv-cache-memory-bytes") + 1], "5897191424")
            self.assertEqual(plan_2x.args[plan_2x.args.index("--max-num-batched-tokens") + 1], "2072")
            self.assertEqual(
                plan_2x.args[plan_2x.args.index("--speculative-config") + 1],
                '{"method":"mtp","num_speculative_tokens":2,"draft_sample_method":"probabilistic","draft_lm_head_quant":"int4"}',
            )

            plan_dfl = launch.build(
                "flash-next", "fn-qwen4-35b-2x20g-sm86", str(ckpt),
                {"GPUS": "0,1", "P2P": "on", "SPEC": "dflash2", "DFLASH2_MODEL": str(dflash)},
                [], checkpoint="qwen4-35b-a3b",
            )
            self.assertNotIn("VLLM_MERLIN_DRAFT_MOE_QUANT", plan_dfl.env)
            self.assertEqual(plan_dfl.args[plan_dfl.args.index("--kv-cache-memory-bytes") + 1], "4627824640")


if __name__ == "__main__":
    unittest.main()
