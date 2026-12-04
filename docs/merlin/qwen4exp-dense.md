# Qwen4Exp dense FFN

This adds a dense gated MLP to `Qwen4ExpDecoderLayer`. A dense model built from Flash-Next's blocks (4-stream hyper-connections + GDN + QSA attention + an optional PLE) can then load without a model-file change. The target is a dense Qwen 4 27B, if Qwen ships it on this lineage instead of on the `qwen3_5` one.

Nothing here has run on a GPU or against a real checkpoint. No dense Qwen4Exp config or tensor index exists yet.

**Official dense Qwen 4 (transformers PR 51678, `qwen4` / `qwen4_text`):** it is this design: the Qwen4Exp blocks with a
dense SiLU MLP on every layer and no PLE. Its config class (`vllm/transformers_utils/configs/qwen4.py`) sets
`num_experts=0`, so rule 2 below selects dense on every layer and the MTP layer, with no env switch and no alias.

## What was added

- **`vllm/models/qwen4_exp/common/dense_ffn.py`** holds the per-layer selection rule (`is_moe_layer`) and the dense width check (`dense_intermediate_size`).
- **`vllm/models/qwen4_exp/nvidia/model.py`, `Qwen4ExpDecoderLayer`:**
  - **Construction.** A dense layer builds `Qwen3NextMLP`, which is `Qwen2MoeMLP`: a `MergedColumnParallelLinear` `gate_up_proj`, a `RowParallelLinear` `down_proj` and `SiluAndMul`. This is the same class and arguments as upstream's dense branch before vllm PR 57387, plus `reduce_results=not use_hc_sequence_parallel`, so HC SP gets partial sums like the MoE block. A MoE layer builds `Qwen4ExpSparseMoeBlock` with exactly the previous arguments.
  - **Forward.** The MoE-SP local-token call (`already_sequence_parallel=True`) is MoE only. Under HC SP or MoE SP, a dense layer all-gathers its tokens, runs the TP-sharded MLP and reduce-scatters the partial sums.
  - **MTP.** The MTP head (`nvidia/mtp.py`) builds the same decoder layer at index `num_hidden_layers + i`, so the selection rule below decides its MLP too, with no MTP change.
- **Quantisation.** The dense linears take `vllm_config.quant_config` and their prefixes are `model.layers.N.mlp.gate_up_proj` / `.down_proj`. That is the hook the W4A16 Marlin (GPTQ / AutoRound-INC), compressed-tensors (AWQ) and FP8 linear methods use. `packed_modules_mapping` already maps `gate_up_proj` to `gate_proj` + `up_proj` on the CausalLM, VL and MTP classes.
- **Weight names.** `Qwen3NextModel.hf_to_vllm_mapper`, which `Qwen4ExpModel` inherits, already stacks `.mlp.gate_proj` / `.mlp.up_proj` into `.mlp.gate_up_proj`. A pre-fused `mlp.gate_up_proj` and `mlp.down_proj` load directly. The tests cover all three.
- **Shared-expert and EPLB bookkeeping** were already safe with no MoE layers:
  - fused-shared-expert resolution finds no MoE layer, so it is off;
  - `maybe_fuse_shared_experts` passes the weights through unchanged;
  - `set_moe_parameters` reports 0 MoE layers, so `is_mixture_of_experts()` is False.

  The tests confirm this, and no code changed there.
- **AMD (`amd/model.py`, `amd/mtp.py`) is not changed.** ROCm is outside the Merlin target (sm_80/86/89).

## Which config signals select dense

They are checked in this order (`dense_ffn.py`):

1. **`VLLM_QWEN4EXP_DENSE_FFN=1`:** every layer is dense, the MTP layer included.
   - The switch is registered in `vllm/merlin/envs.py` (the knob registry) and parsed strictly: exactly `0` or `1`, or unset (= 0). Anything else (`true`, `yes`, an empty value) is a boot error.
   - It is a compile/AOT cache factor: the same `config.json` builds a different decoder module with it on, so a MoE-graph cache is never reused by a dense boot. It is keyed as a derived factor (`add_merlin_compile_factors`) only when it is `1`, so a boot without it, Flash-Next included, keeps the AOT key it had before. `--fail-on-environ-validation` accepts it.
   - With it on, `num_experts` stays 512 and `model_config.is_moe` stays True, so `--enable-expert-parallel` is refused at config time (`refuse_dense_expert_parallel`, called from the Qwen4Exp `verify_and_update_config`). A config with no routed experts is refused the same way.

   The switch exists because transformers' `Qwen4ExpTextConfig` (5.17-5.19):
   - fills in `num_experts=512` when `config.json` has no such key;
   - **refuses `num_experts: 0`** (and `None`) at construction: `validate_architecture`, "num_experts must be > 0".

   So a dense checkpoint read through that class, directly or through the `VLLM_FLASHNEXT_FAMILY_ALIASES` table, cannot say "dense" in its config. The env reaches the target and the MTP draft config alike. A dict `--hf-overrides` reaches only the target: `SpeculativeConfig.compose_draft_hf_overrides` drops dict overrides for the draft.
2. **No routed experts:** `num_experts` is missing, `None` or `0`. This is what a future config class that permits dense would produce. `intermediate_size` is then required, and a missing one raises.
3. **Upstream's per-layer rule** (pre-PR 57387, Qwen2-MoE / Qwen3-Next convention):
   - dense if the 0-based layer index is in `mlp_only_layers`;
   - or if `(index + 1) % decoder_sparse_step != 0`. `decoder_sparse_step` defaults to 1 (all MoE), and a value below 1 raises.

   The **MTP layer** (index `num_hidden_layers + i`) takes the same rule at its own index, as upstream did, so `decoder_sparse_step` reaches it. For example, 4 layers with `decoder_sparse_step: 2` give MoE on layers 1 and 3 and a **dense** MTP layer (index 4, `5 % 2 != 0`). Listing every backbone index in `mlp_only_layers` does **not** make the MTP layer dense. An all-dense model says so with rule 1, rule 2, or by listing the MTP index in `mlp_only_layers` too.

`intermediate_size` next to `num_experts > 0` does **not** select dense (Qwen3-Next configs carry both).

Flash-Next's `config.json` has no `intermediate_size`, `mlp_only_layers` or `decoder_sparse_step`. Its MoE build is unchanged, and `test_moe_config_builds_moe_block_as_before` checks the exact constructor call per layer, MTP included.

## Evidence from the Intel kernel PR, against our code

Source: a third-party XPU kernel change, unverified. Its companion model change is not public, so there is no model file to compare against.

| Claim | Our code | Status |
|---|---|---|
| Dense HC, H5120, HC4 | `GatedResidual` is MoE-agnostic and sized from `hidden_size`, `hc_count` and `hc_lowrank`. The down/inject GEMM is `lowrank + hc_count` rows padded to 16: 320 + 4 = 324 → 336, i.e. **the same 12 padding rows Intel skips at TP2**. The fused HC down+SiLU kernel runs only on sm_90+, so sm_86 takes the unfused path. | Supported by config; untested at H5120 |
| GDN merged QKVZ and BA; INT4 "BA48/96" | Merged `in_proj_qkvz` / `in_proj_ba` come from `Qwen3_5Model`'s mapper. `in_proj_ba` is `2 × linear_num_value_heads`. Flash-Next has 48 value heads, so B/A is 96 rows at TP1 and 48 at TP2: our own low-latency GEMM plans have exactly `(96, 2560)` / `(48, 2560)` "GDN fused B/A". So "BA48/96" most likely means 48 GDN value heads, which is Flash-Next's count, and could even be the Flash-Next shape. | Head counts are config-driven; the exact 27B values are **unknown** |
| QSA attention; "local Q12/KV2 at TP2" | QSA head math is generic GQA (`qsa.py:596-605`). Q12/KV2 per rank at TP2 means 24 Q / **4 KV** heads; Flash-Next has 24 / 2. The fused indexer path requires indexer head_dim 128, rotary 64 and `indexer_kv_heads == 1` (`indexer_qsa.py:85-87`); transformers itself requires `indexer_kv_heads=1`. Block top-k must be 512 or 2048 (`validate_qsa_block_topk`). The sm_86 FP8 byte decoder has only been exercised at head_dim 256. | Should load; QSA kernels are **unverified at 4 KV heads** |
| MTP draft=4, FULL_DECODE_ONLY graphs | The MTP head reuses the decoder layer, so its MLP follows the selection rule at its index (dense under the env switch or with no routed experts). K=4 versus our K=3 ladder (`tools/merlin/registry.py:50`) is a launcher setting. | See the MTP notes below |
| An H2560 shape is listed too | 2560 is **Flash-Next's own hidden size** (`hidden_size: 2560` in its config), so this is probably Flash-Next or a Qwen 4 Flash, not necessarily a smaller dense sibling. | Note |

## Unknown until the real config ships

- **Config class and acceptance:** the `model_type` and class, and whether `num_experts: 0` is used (it fails in transformers ≤ 5.19 before any vLLM code runs). Also the dense width (`intermediate_size`) and `hidden_act`: `Qwen2MoeMLP` takes `silu` only and raises otherwise.
- **HC:** `hc_count` (Intel says 4) and `hc_lowrank` (we assume 320).
- **GDN:** `linear_num_key_heads` / `linear_num_value_heads` ("BA48/96"), and the head dims.
- **Attention:** heads (24 Q / 4 KV?), `head_dim`, `layer_types` and the QSA period, and the indexer fields (budget / ratio must give a block top-k of 512 or 2048).
- **PLE:** whether there is one, plus `ple_layer_ids` and `ple_embed_dim`. That last one defaults to `hidden_size`, so at H5120 the table is about twice Flash-Next's per layer, which moves the host-RAM floor.
- **MTP:** layout and count (below).
- **Tensor names:** `mlp.gate_proj` / `up_proj` / `down_proj` versus a fused `gate_up_proj`, or something else. Also any renames that would miss `packed_modules_mapping`.

## MTP: what still assumes the Flash-Next layout

The dense MLP is handled. These parts are not, and any one of them breaks on a different layout (`nvidia/mtp.py`):

- **Fusion:** the `residual_linear_shared` fusion, `fc_embedding` + shared `fc_hidden` (`:262-279`). A Qwen3.5-style concat `fc` (`Linear(2H, H)`) would need code.
- **Layer type:** every MTP layer is built as QSA (`layer_type="qwen_sparse_attention"`, `:283`). A GDN or full-attention MTP layer needs code.
- **Norm:** `pre_fc_norm_hidden` (`:297`) is sized `hc_count × H`, because the MTP head expects the multi-stream backbone hidden state (scheme A).
- **Layer count:** with more than one MTP layer, step i uses layer `i % n` (`current_step_idx`, `:381`); a different sharing rule needs code. The spec rewrite reads `mtp_num_hidden_layers` / `num_nextn_predict_layers` and `index_share_for_mtp_iteration` (`config/speculative.py:875-896`).
- **No PLE:** the MTP layer gets none (`input_ids=None` and so on). That is fine as long as `ple_layer_ids` stays within the backbone.
- **Buffer size:** the target keeps a `[max_num_batched_tokens, hc_count × H]` MTP hidden buffer. At H5120 / HC4 / 8192 tokens that is about 335 MB in BF16, which comes out of the KV pin.

## Launcher and tools

A dense 27B needs its own checkpoint and profile rows either way, and that is a deployment decision. None of these blocks a plain `vllm serve`; each blocks the `merlin serve` profile path. Only the PLE check was changed here.

| Where | Hard-code | Dense 27B on this lineage? |
|---|---|---|
| `tools/merlin/registry.py:47-49` (`N_LAYERS = 48`), used at `:139` and `:186` | Every PP partition must sum to 48 | **Hits** any PP>1 profile unless the model also has 48 layers. A dense 27B at H5120 likely has more (Qwen3.8-27B has 64). The fix is a per-checkpoint layer count; where a dense row lives is a deployment decision. |
| `tools/merlin/registry.py:50` (`MTP_K = 3`), `capture_sizes_for` | K=3 capture ladder | Only if MTP draft=4 is adopted. |
| `tools/qsa_calibrate.py:59-62` (`LAYERS` = 3, 7, …, 47), `:320`, `:357`, `:372`, `:384` ("12 QSA layers") | Flash-Next QSA indices | **Hits**: FP8 KV calibration dies on any other layer count or period. Derive the indices from `layer_types`. |
| `tools/merlin/launch.py:1502` (`identify_checkpoint`) | `qwen4_exp`/`exp` → Flash-Next candidates | **Hits**: a dense Qwen4Exp checkpoint is classed as Flash-Next, then fails the sha lists. Pass the name explicitly. |
| `tools/merlin/launch.py:524`; `profiles/flash-next.json` `"ep": true` rows | `--enable-expert-parallel` | **Hits** if a dense row is cloned from an EP row. Set `ep: false`. The engine refuses EP at config time on a dense config (the env switch, or no routed experts), so such a row fails at boot with a clear error. |
| `tools/merlin/launch.py` `host_phase` / `ple_dtype_ok` (**changed here**) | Refuses unless `ple_embedding_dtype == float8_e4m3fn` | Before this change it refused **any** config without `text_config.ple_embedding_dtype = float8_e4m3fn`, so a dense model with no PLE was blocked from `merlin serve`. Now the check applies only when the text config has PLE layers or names a `ple_embedding_dtype`. PLE layers means a non-empty `ple_layer_ids`: that is all the engine builds PLE from, and transformers turns a missing value into `[]`. Flash-Next (PLE layers, FP8) is unchanged, and a PLE model without the FP8 key is still refused. |
| `tools/merlin/launch.py:69-70`, `preflight.py:61` (`FN_PLE_TABLE_GIB`), `setup_cli.py:92` | Flash-Next RAM floor / PLE GiB | Wrong numbers for a different PLE table, or none. |
| `tools/merlin/launch.py:52`, `:54`, `:544` | Qwen3.8 sampling, froggeric template, `qwen3_coder`/`qwen3` parsers | Masks the checkpoint's own template and generation config. Run the first smoke with `CHAT_TEMPLATE=` empty. |
| `profiles/flash-next.json` `base` (`max_model_len` 262144, `served_names`, `draft_vocab_sha256`) and `serve.kv_cache_memory` pins | Flash-Next values | Every pin is invalid for a new model and must be re-measured. |

## Day-one smoke

1. **Config first** (KB, before the weights):
   - read `architectures`, `model_type`, `num_experts`, `intermediate_size`, `mlp_only_layers`, `decoder_sparse_step`, `hidden_act`, `hc_*`, `linear_*`, the head counts, `indexer_*`, `ple_*`, `mtp_*` and `layer_types`;
   - grep the tensor index for `mlp.experts.` (MoE), `mlp.gate_proj` / `mlp.gate_up_proj` (dense) and the `mtp.` names.
2. **Pick the signal:**
   - **Config has `num_experts: 0`:** check that the installed transformers accepts it (5.17-5.19 does not). If it doesn't, keep a local copy of `config.json` with the key removed and set `VLLM_QWEN4EXP_DENSE_FFN=1`.
   - **New `model_type`:** set `VLLM_FLASHNEXT_FAMILY_ALIASES` too, and set `VLLM_QWEN4EXP_DENSE_FFN=1`, because the aliased class injects 512 experts.
   - **Config has `mlp_only_layers` covering every backbone layer:** check that it lists the MTP index (`num_hidden_layers + i`) too. If it doesn't, the MTP layer builds MoE (upstream's rule) and a dense MTP checkpoint fails to load; set `VLLM_QWEN4EXP_DENSE_FFN=1` instead.
   - **Config has `decoder_sparse_step`:** the MTP layer follows the same formula at its index. Check that against the `mtp.layers.*.mlp.*` names in the tensor index.
3. **Plain `vllm serve`** on the BF16 weights at TP4, `SPEC=none`, eager allowed, no `--enable-expert-parallel`. Expect no "weights not initialized" error and no unexpected `mlp.*` names. Then run GSM8K-50 and a 32K needle.
4. **`SPEC=mtp`.** Check that the draft builds a dense MTP layer: there must be no `mtp.layers.N.mlp.experts` in the expected-weights error, if one appears. Then run the T=0 identity check against `SPEC=none`.
5. **Quantised checkpoint** (W4A16 / AWQ / FP8): repeat steps 3-4. Then run QSA FP8 KV calibration after fixing `qsa_calibrate.LAYERS`.
6. **Profile rows, pins and gates** as in the readiness note (section 3). This is a deployment decision.

## Tests

`tests/models/qwen4_exp/test_dense_ffn.py` runs on CPU with no Hub access, using a tiny in-memory config (4 layers, H64, HC4, GDN×3 + QSA). It uses the production `Qwen4ExpDecoderLayer` constructor with the real HC modules and real dense MLP. GDN and QSA are stubbed because they need CUDA and Triton, and the MoE block is a recording stub. The tests cover:

- the selection rule for every signal, the MTP index included (`decoder_sparse_step`, `mlp_only_layers`), and the strict 0/1 env parse;
- dense construction with HC and QSA, MTP included;
- quant-config routing;
- dense weight-name loading:
  - through the real `Qwen4ExpModel.load_weights` (split and fused gate/up, plus HC down/inject stacking);
  - through the real `Qwen4ExpForCausalLM` / `Qwen4ExpForConditionalGeneration` loaders, for the VL `model.language_model.layers.*` names;
  - through the real `Qwen4ExpMTP.load_weights`, for `mtp.layers.0.mlp.*` (split and fused, under the `mtp.`, `model.mtp.`, `model.language_model.mtp.` and `language_model.mtp.` prefixes);
- the MoE constructor call, which is unchanged for every layer;
- the EP refusal, through the real Qwen4Exp `verify_and_update_config`;
- the **MLP branch of the real `Qwen4ExpDecoderLayer.forward`**, dense and MoE, with no SP, HC SP and MoE SP, at 8 and 7 tokens (even and uneven at TP2).

For the forward tests, the HC modules are replaced after construction by row-wise fakes, because their ops are Triton. TP2 is faked at the collective level: the process group is TP1 (CPU, gloo) while the `ParallelConfig` says TP2, and `sp_all_gather` / `sp_reduce_scatter` / `sp_shard` are replaced by rank-0 fakes that record call order and shapes. The tests check that a dense layer under SP:

- all-gathers and slices to the full token count;
- runs with `down_proj.reduce_results=False` and never gets `already_sequence_parallel=True`;
- reduce-scatters back to its local rows.

They also check that MoE keeps its paths: local tokens under MoE SP, and gather then reduce-scatter (or shard) under HC SP. Reverting the `model.py` forward hunks fails the dense-SP tests.

`tests/test_envs.py` checks that the switch is a hashed factor, that the compile hash differs between `0` and `1`, and that `--fail-on-environ-validation` accepts it. `tests/merlin_cpu/test_merlin_launch.py` checks the launcher PLE rule, directly and through `host_phase`.

The tests do **not** cover the HC ops' forward numerics (Triton), a real multi-rank run (the TP2 collectives are faked), a real FusedMoE build, or a real quant method.
