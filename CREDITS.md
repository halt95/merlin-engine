# Credits

Merlin is built on the work below. Thank you.

**Models:** [Qwen](https://huggingface.co/Qwen) ([Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), Apache-2.0) · [UkisAI](https://huggingface.co/ukisai/Swift1.5-Qwen3.8-Flash-Next) (Swift 1.5) ·
[huihui-ai](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated) (abliteration) · [BottleCap AI](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-27B) (ThinkingCap) ·
[NVIDIA](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) (Nemotron) · [Tencent](https://huggingface.co/tencent/Hy4-flash) (Hy4 Flash) · [Thinking Machines](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Inkling 2 Mini) · [ornith-ai](https://huggingface.co/ornith-ai/Ornith-1.5-122B) (Ornith 1.5, a fine-tune of Qwen's [Qwen3.5-122B-A10B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B))

**Quantisation:** [Intel](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) (AutoRound; the same recipe for Qwen4-35B-A3B) ·
[RadixArk](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4) (FP8 PLE table, [Qwen4-35B-A3B DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2): downloaded by setup, not redistributed, no stated licence) · [DominikBucko](https://github.com/DominikBucko/qwen38-flash-next-2x3090) (MTP packing) ·
[philbert](https://huggingface.co/philbert440) (AWQ) · [philbert440/hy4-flash-v100](https://github.com/philbert440/hy4-flash-v100) (Apache-2.0; ideas behind the 3.0.2.4 Hy4 Flash prefill, indexer and DCP combine work, written again as our own code)

**Engine:** [vLLM](https://github.com/vllm-project/vllm), FlashInfer, compressed-tensors · [peakcrosser7](https://github.com/peakcrosser7/vllm/commits/release/qwen38next_offload)
(Flash-Next model support, PLE offload) · [RecoverSSM](https://github.com/vllm-project/vllm/pull/58863) (GDN state recovery) · [Sumandora](https://github.com/Sumandora/remove-refusals-with-transformers) (abliteration method) ·
[froggeric](https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates) (chat template) · [aikitoria](https://github.com/aikitoria/open-gpu-kernel-modules)
(P2P on consumer Ampere) · [Zagitta](https://github.com/Zagitta/gpu-unlock) (GPU unlock) · [incoai](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) (DFlash2 drafter) ·
[club-3090](https://github.com/noonghunna/club-3090/discussions/1735) (sm_80 FP8 KV decoder port) · [Sudzpel](https://github.com/Sudzpel) (GPU unlock proposal and measurements) ·
[brandon-nuttall](https://github.com/brandon-nuttall) (YaRN past 262K report, `SEQS`/`MAXLEN` launcher fix, `use_local_argmax_reduction`, TP2×PP4 community rig, Hy4 sparse decode and prefill kernels, the EP4 Marlin MoE sweep harness and the 4 × RTX 3080 20 GB Qwen4 bench card) · [R-omk](https://github.com/R-omk) (YaRN past 262K crash report and recipes) · [CoolShades](https://github.com/CoolShades) (idle-power report and first fix behind the v2.5.2 engine fix) ·
[jbeemer1](https://github.com/jbeemer1) (KV RAM cache report) · [the-crypt-keeper](https://github.com/the-crypt-keeper) (Hy4 Flash indexer kernel report and L40S measurements, glibc floor report) · [bakiburakogun](https://github.com/bakiburakogun) (PLE pull multi-node pipeline parallelism) · [daifeiya](https://github.com/daifeiya) (`fn-4x48g-tp4-sm89` request) · [nomonkeynodeal](https://github.com/nomonkeynodeal) (Hy4 Flash on four 48 GB RTX 4090 report) · [forlayo](https://github.com/forlayo) (Flash-Next decode optimisation proposal, evaluated and not in 3.0.2.3 or 3.0.2.4) · [pondzikk](https://github.com/pondzikk) · [lucifer1004](https://github.com/lucifer1004) · [Jon-Nielsen](https://github.com/Jon-Nielsen) · [mgabor3141](https://github.com/mgabor3141) ·
[Neiko2002](https://huggingface.co/Neiko2002) · [Yarikdevcom](https://github.com/yarikdevcom) (independent work on the same hardware class)

Upstream fixes are credited in the engine repository.
