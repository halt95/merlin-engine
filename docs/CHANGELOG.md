# Changelog

Every Merlin release, newest first. Figures are as published for each release.

| Release | Date | Engine | Models |
|---|---|---|---|
| [3.0.3.4](#merlin-3034) | 2026-12-31 | vLLM 0.35.0 | Setup with two questions, chat page, `merlin tune`; larger KV pool on the Qwen4 and Qwen3.8 Flash-Next families; faster on RTX 3090 for Nemotron 3.5 Super VL, the Qwen3.8 Flash-Next family, Qwen4-35B-A3B, Muse Glimmer, Ornith 1.5, NemoChonk and Hy4.1 Flash |
| [3.0.3.3](#merlin-3033) | 2026-12-25 | vLLM 0.35.0 | Hy4.1 Flash (new); images as an option on Hy4.1 Flash and Hy4 Flash; Muse Glimmer, NVMe KV cache and launcher fixes |
| [3.0.3.2](#merlin-3032) | 2026-12-24 | vLLM 0.35.0 | Muse Glimmer 1.5 30B (new); NemoChonk, KV cache, launcher and parser fixes; script guard off by default |
| [3.0.3.1](#merlin-3031) | 2026-12-21 | vLLM 0.35.0 | NemoChonk Nano 95B-A7B (new); ThinkingCap-Qwen4-35B-A3B (new); Swift1.5 and Swift1.5-Huihui on the Flash-Next profiles; Qwen4-35B-A3B and Inkling 2 Mini updates |
| [3.0.3.0](#merlin-3030) | 2026-12-15 | vLLM 0.35.0 | Qwen4-35B-A3B (new MTP head, DFlash2 on every row, 24 / 32 seats, whole-block KV pins; the abliterated lane ships with the Huihui rotated pack); Flash-Next quad swarm option; script guard on by default; Inkling 2 Mini fix |
| [3.0.2.5](#merlin-3025) | 2026-12-07 | vLLM 0.33.0 | Qwen4-35B-A3B on DFlash2, Hy4 Flash sparse kernels |
| [3.0.2.4](#merlin-3024) | 2026-12-04 | vLLM 0.33.0 | Qwen4-35B-A3B (new); Hy4 Flash and Inkling 2 Mini updates |
| [3.0.2.3](#merlin-3023) | 2026-11-28 | vLLM 0.33.0 | Inkling 2 Mini (new, experimental); Flash-Next and Hy4 Flash updates |
| [3.0.2.2](#merlin-3022) | 2026-11-21 | vLLM 0.33.0 | Seven launch models, Hy4 Flash (new) |
| [3.0.2.1](#merlin-3021) | 2026-11-12 | vLLM 0.33.0 | Seven launch models |
| [3.0.2](#merlin-302) | 2026-11-05 | vLLM 0.33.0 | Seven launch models |
| [3.0.1](#merlin-301) | 2026-11-02 | vLLM 0.32.0 | Seven launch models |
| [3.0.0](#merlin-300) | 2026-10-22 | vLLM 0.32.0 | Seven launch models |
| [2.5.3](#v253) | 2026-10-12 | Merlin engine v2.5.2 (vLLM 0.30.0) | Flash-Next, Swift1.5-Huihui (new); Qwen3.8-27B v1.3.0 / v1.3.1 and ThinkingCap (new) |
| [2.5.2](#v252) | 2026-10-12 | Merlin engine v2.5.2 (vLLM 0.30.0) | Flash-Next |
| [2.5.1](#v251) | 2026-10-06 | vLLM 0.30.0 + Merlin commits | Flash-Next, Swift1.5 |
| [2.2.0](#v220) | 2026-09-25 | vLLM 0.30.0 + 58 commits | Flash-Next, Swift1.5 (new); Qwen3.8-27B v1.0.0 (new) |
| [2.0.1](#v201) | 2026-09-18 | vLLM pre-0.30 | Flash-Next |
| [2](#v2) | 2026-09-17 | vLLM pre-0.30 | Flash-Next |
| [1](#v1) | 2026-09 | vLLM 0.28.0 + patches | Flash-Next |

## Merlin 3.0.3.4

Released 2026-12-31. Engine: vLLM 0.35.0. Tag `merlin-v3.0.3.4`. Wheel and sha256: [`release/merlin-wheel.sha256`](../release/merlin-wheel.sha256).

Bench cards: [3.0.3.4](../benchmarks/2026-12-30/README.md).

Unless a line says otherwise, everything was measured on RTX 3090 with P2P; "one card", "two cards" and "four cards" mean those.

### 3.0.3.4 highlights

**Up to 70 % faster writing, 43 % faster reading at 1M, and up to 398,000 more tokens of KV cache.**

| On four cards | Before | 3.0.3.4 | |
|:--|--:|--:|--:|
| ⚡ **Writing, one request** | | | |
| Nemotron 3.5 Super VL | 105 | **178** tok/s | **+70 %** |
| Qwen4-35B-A3B | 284 | **320** tok/s | **+13 %** |
| Muse Glimmer 1.5 | 314 | **354** tok/s | **+12 %** |
| Ornith 1.5 | 152 | **171** tok/s | **+12 %** |
| Flash-Next | 178 | **197** tok/s | **+11 %** |
| ⚡ **Writing, eight at once** | | | |
| Nemotron 3.5 Super VL | 444 | **603** tok/s | **+36 %** |
| Flash-Next | 606 | **712** tok/s | **+18 %** |
| 📖 **Reading long prompts** | | | |
| NemoChonk, 1M | 4,072 | **5,813** tok/s | **+43 %** |
| Flash-Next, 262K | 6,818 | **8,644** tok/s | **+27 %** |
| Qwen4-35B-A3B, 1M | 13,037 | **14,653** tok/s | **+12 %** |
| 🧠 **KV cache** | | | |
| Qwen4 family | 4,644,803 | **5,043,151** tokens | **+398,000** |
| Qwen3.8 Flash-Next family | 886,980 | **980,346** tokens | **+93,000** |

Before: each model's last bench card; for the KV cache, 3.0.3.3. One request at 4K, eight at 16K, thinking on.

- **Setup asks two things:** which model, and whether to download it. Everything else takes the recommended value; `./setup.sh --ask` asks for more settings.
- **A chat page in the browser** is built in and opens after a setup for local use.
- **1M context on Flash-Next** for one request, with `--context 1m` (experimental, YaRN past 262K).
- **`merlin tune`** looks for a larger KV cache for your PC, checks that 524 MiB stay free on every card, and keeps it for later starts. Some models have nothing to gain.
- **Muse Glimmer starts on cards that have no profile of their own,** with calculated settings.

### 3.0.3.4 new

- **Setup asks two things,** the model and the download, with the total size. Before, it asked 4 to 11 questions. The other settings take the recommended value and are listed; each has a flag, and `--ask` (the same as `--reconfigure`) asks for most of them.
- **A chat page is built in:** after `./setup.sh` for local use, open the address it prints, or let it open by itself on a desktop. Streaming answers, thinking folded above them, pictures where the model takes them, chats saved only in the browser, a day and a night look ([how it works](how-to-serve.md#the-chat-page)). `merlin serve` and `vllm serve` have it with `--ui`; without it they serve as before.
- **`merlin tune <model>`** starts the model with long texts and large pictures, works out a larger KV size that should leave 524 MiB free on every card, and checks it with a second start (three at most). Later starts use it. If there is nothing to gain, as with Flash-Next on four cards, the usual size stays. `merlin tune --reset` goes back ([how it works](how-to-serve.md#merlin-tune)).
- **Muse Glimmer on cards without a profile of their own,** for example four RTX 3080 Ti or RTX 4070 (12 GB), or three 16 GB cards (256K context). The settings are calculated and marked as never run. Cards a little below their class (A10, L4, A40, L40S) get a smaller KV pool than before.
- **Messages say what is wrong and what to do:** `merlin serve`, `doctor`, `list` and `pull` start with one sentence for each. The full report follows.
- **A waiting line at the first start** that names the step and the time left.
- **NemoChonk's `ADAPTIVE_MTP=1` works with `--swarm` and the KV RAM cache.** It drafts two tokens instead of three once three or more requests run. It is off by default, and conversations that come back from the KV RAM cache have not been tested with it.
- **DFlash2 for Flash-Next on every GPU setup with a profile,** except the 16-seat ones: `--spec dflash2`. Before, it ran on four RTX 3090 only. MTP stays the default. Four 20 GB cards of the RTX 30 class hold 271,974 tokens, one full 262K request, tested on four RTX 3090 limited to 20 GB. On all other GPUs the KV pools are calculated and nothing has run, and every start says so (four RTX 4090: 850,443 tokens). With one card, or with the model split into three or four stages, Flash-Next has never run with DFlash2 at all.
- **`--swarm` with DFlash2 on Swift1.5 and Swift1.5-Huihui,** on four cards: 24 requests at once. In one start on 2026-12-27 with Swift1.5 at least 922 MiB per card stayed free, and the first token of a conversation's next two turns came after 6.3 and 1.1 s (median) instead of 59 s without the RAM cache.

#### 3.0.3.4 new flags and environment variables

| Name | Where | Default | What it does |
|---|---|---|---|
| `--ask` | setup | off | Ask every setting, like `--reconfigure`. |
| `--ui`; `--no-ui` | setup, `vllm serve`; `merlin serve` has only `--ui` | on after a setup for this machine only, else off | Serve the chat page. |
| `merlin tune`, `merlin tune --reset` | command | - | Find and check a larger KV size for this PC; go back to the profile's. |
| `DFLASH2_K` | launcher (Flash-Next with `--spec dflash2`) | `3` | Draft tokens per step, 1 to 7. |
| `ADAPTIVE_MTP` | launcher (NemoChonk) | `0` | Two draft tokens from three requests on; now also with `--swarm` and the KV RAM cache. |
| `TOPK_FAST` | launcher (NemoChonk) | `0` | Faster search in long prompts, with the same results. |
| `INDEXER_F16` | launcher (NemoChonk) | `0` | Scores long prompts with FP16 instead of BF16; replies can differ. |
| `MERLIN_SM86_SKINNY_GEMM`, `NEMOCHONK_MTP_SKINNY_GEMM` | engine, launcher (NemoChonk) | `0` on NemoChonk | Kernels for small matrix products, now for NemoChonk too. Replies can differ in rounding. The first has been there for Qwen4-35B-A3B since 3.0.3.0 and stays on there on two and four cards. |
| `VLLM_MERLIN_PREFILL_RUNS_IDLE_CHUNK_TOKENS` | engine, launcher (Flash-Next) | `0`; `2048` on four cards and the MTP drafter | Prompt tokens per step while nobody decodes. A lone request takes such steps from two in a row on (about 4,100 new tokens), else steps of 1,024. |
| `MERLIN_MAMBA_SKIP_SHORT_TAIL_TOKENS` | engine, launcher (Flash-Next, Qwen4) | `0` | Read prompts up to this length in one step. Replies change slightly, and the next turn after such a short prompt gets slower. |
| `MERLIN_IDLE_BATCH_WAIT_MS` | engine, launcher | `0`; `2` for the Qwen3.8 Flash-Next family on four cards | How long an idle server waits for a second request, 2 ms at most. |
| `MERLIN_PCIE_IPC_MAX_TOKENS` | engine, launcher | `0` | Room for a prompt step of this many tokens in the exchange over PCIe peer-to-peer. |
| `VLLM_MERLIN_QSA_ROPE_FP32` | engine, launcher (Qwen4) | `0` | Exact positions when the sparse attention picks its blocks. Takes 256 MiB per card out of the KV pool: on two cards, 1,430,585 tokens instead of 1,477,361. |
| `MERLIN_SKIP_UNUSED_SHARDS` | engine, launcher (Flash-Next, Qwen4) | `0` | Open only the model files a process needs. |
| `MERLIN_MM_BUDGET_ONCE` | engine, launcher | `0` | Calculate the memory for pictures once per start. Made Flash-Next's start longer in our test. |
| `MERLIN_MUSE_QK_ROPE_FUSE`, `MERLIN_MUSE_QK_ROPE_STORE` | engine, launcher (Muse Glimmer) | `0` | Normalise and rotate queries and keys, and write the FP8 KV cache, in one kernel. On two cards the steps were 1.4 % shorter, but in our test the KLD against the BF16 model was slightly higher: 0.03078 instead of 0.03025 over 24 texts. |
| `VLLM_TARGET_SEQ_LENS_ASYNC_PP` | engine, launcher (Muse Glimmer, Ornith 1.5) | `0`; `1` for Muse Glimmer and Ornith 1.5 on four cards | Prepare the check of the drafts without waiting for them, also when the model's layers are split over two pairs of cards. |
| `MERLIN_DRAFT_PACKED_TOPK`, `MERLIN_DFLASH2_ONE_MASK_ROW` | engine, launcher (DFlash2) | `0`; `1` for Muse Glimmer on four cards, Qwen4-35B-A3B on two and four | Send the draft's candidates between the cards in one exchange; embed its mask token once per draft. For Muse Glimmer on two cards we measured no difference in speed; replies can differ, as they do between two starts with the same settings. |
| `MERLIN_MUSE_ROPE_ON_THE_FLY` | engine, launcher (Muse Glimmer) | `0` | Calculate the position table per step instead of storing it: 200 to 220 MiB more free memory per card on two cards. Replies can differ, as they do between two starts with the same settings. |
| `MERLIN_KV_PROMPT_TAIL_TOKENS` | engine (Muse Glimmer, Inkling 2 Mini) | `512` on Muse Glimmer; `128` for Inkling 2 Mini on two cards | How far before the end of a prompt a second question may branch off and still use the cache. |
| `MERLIN_KV_HOST_TIER__EVICT_NEAR_DUPLICATES_LAST` | engine | `0` | When the RAM cache is full, the copies that are needed next are dropped last. |
| `MERLIN_COLD_STAGE_PREFILL_OPT` | engine (experts in host RAM) | `0`; `1` for Hy4.1 Flash on four cards | Fetch the experts for a prompt step while the card computes. |
| `MERLIN_HY4_SWA_DECODE_MAX_ROWS` | engine (Hy4.1 Flash, Hy4 Flash) | `4`; `32` for Hy4.1 Flash on four cards | Up to how many query rows the window layers use the decode kernel: 4, 8, 16, 32 or 64. |
| `MERLIN_HY4_SWA_MULTIROW` | engine (Hy4.1 Flash, Hy4 Flash) | `0`; `1` for Hy4.1 Flash with `--swarm` on four cards | A kernel for 33 to 64 query rows of the window layers. |
| `MERLIN_HY4_SKINNY_GEMM` | engine (Hy4.1 Flash, Hy4 Flash) | `0`; `1` for Hy4.1 Flash on four cards | Kernels for small matrix products. |
| `MERLIN_HY4_ARGMAX_IPC` | engine (Hy4.1 Flash) | `0`; `1` on four cards | The drafter's token exchange between two cards goes over PCIe P2P memory instead of NCCL. |
| `MERLIN_NEMOTRON_UNIFORM_VERIFY` | engine, launcher (Nemotron Super VL) | `0`; `1` on four cards | Complete CUDA graphs for the draft check and the drafter. |
| `MERLIN_SPEC_COUNTS_ON_HOST` | engine, launcher | `0`; `1` for Nemotron Super VL and, with the MTP drafter, the Qwen3.8 Flash-Next family on four cards | Count the accepted tokens on the host. |
| `MERLIN_PCIE_IPC_CPU_SETUP` | engine, launcher | `0`; `1` for Nemotron Super VL, the Qwen3.8 Flash-Next family on four cards, and for Qwen4-35B-A3B on two and four; also for NemoChonk on four | Set the all-reduce over PCIe up on the CPU. |
| `MERLIN_QWEN4_MOE_ALIGN_FUSED_512` | engine, launcher (NemoChonk) | `0` | Align the experts in one kernel launch. Off by default; not shown to give the same replies. |
| `MERLIN_QWEN4_HC_SM8X_DOWN` | launcher (Qwen4) | `1` on two and four cards | The hyper-connections' small matrix product in a kernel of its own. The engine's own default stays `0`. Replies can differ in rounding. |
| `MERLIN_MAMBA2_COMMIT_GRAPH` | engine, launcher (Nemotron Super VL) | `0`; `1` on four cards | A CUDA graph for the Mamba-2 commit. |
| `MERLIN_27B_HOST_SYNC_ALL_ROWS` | launcher (Qwen3.8-27B) | `0`; `1` on two cards without P2P | Wait less on the CPU, as the profiles with P2P already do. |
| `MERLIN_MOE_PLAN_CACHE`, `MERLIN_MOE_DRAFT_SEQ_LENS_NOSYNC`, `MERLIN_MOE_TARGET_SEQ_LENS_ASYNC` | engine, launcher (Ornith 1.5) | `0`; `1` on four cards | Fewer waits between the CPU and the cards. |
| `MERLIN_MIN_P_SPLIT` | engine | `1` | `0` uses the old `min_p` kernel. |
| `MERLIN_RESERVE_VERIFY_BUFFERS` | engine (Qwen4) | `1` | At the end of the start, the buffers for checking the drafts of all requests are reserved at their full size. `0` lets them grow as requests come in, which leaves less memory free. |
| `MERLIN_HUMMING_PTX_NAMES` | engine (Muse Glimmer) | `0` | `1` gives some of the matrix products another name in their GPU code, which the compiler then builds differently for RTX 30 cards. The results are the same bit for bit. On two cards the steps were less than 1 % shorter (2026-12-28), so it stays off. The first start with it takes longer, because these kernels are compiled once more. |

### 3.0.3.4 changed defaults and behaviour

- **Flash-Next on four cards: 980,346 tokens of KV pool instead of 886,980.** A start with more than 262,144 tokens of context gives the pool a little less memory, because long prompts need more beside it: at 1,048,576 tokens of context it is printed as 1,068,360 tokens, room for one such request. The number is higher although the pool is smaller, because one long request needs fewer KV blocks per token than several short ones. A request with 990,000 tokens was tested: a number hidden in it was found, and at least 550 MiB per card stayed free with an 8 MP picture beside it. Starts without the drafter, or with BF16 KV, keep their old pools. Swift1.5 and Swift1.5-Huihui have the larger pool too.
- **Flash-Next with `--swarm` on four cards has the same larger pool:** 980,346 tokens instead of 886,980, with up to 262,144 tokens of context. In one start on 2026-12-27 at least 696 MiB per card stayed free with an 8 MP picture beside a cold 262K prompt. In the same start 30 conversations of about 40,000 tokens each took turns, more than the pool holds at once: all 60 later turns were answered correctly from the cache. Swift1.5 and Swift1.5-Huihui have it too, not run with them.
- **Flash-Next on four cards also takes up to 2,048 prompt tokens per step with more than 262,144 tokens of context:** the first token of a cold prompt with 990,000 tokens came after 127.2 s (one start, 2026-12-27), against 181.1 s with steps of 1,024 tokens on an earlier build. `VLLM_MERLIN_PREFILL_RUNS_IDLE_CHUNK_TOKENS=0` turns it off. Swift1.5 and Swift1.5-Huihui have it too, not run with them.
- **Flash-Next on four cards without P2P has the same KV pool as with P2P:** 980,346 tokens instead of 886,980; with `--swarm` it stays at 886,980. In one start on 2026-12-27 at least 994 MiB per card stayed free, with an 8 MP picture beside a cold 262K prompt.
- **DFlash2 (`--spec dflash2`) also starts with Flash-Next on four cards without P2P,** with the KV pool it has with P2P: 850,443 tokens. In one start on 2026-12-27 at least 822 MiB per card stayed free, with a picture beside a cold 262K prompt, and 199 of 200 GSM8K questions were right.
- **Flash-Next on four cards starts two requests together:** an idle server waits up to 2 ms for a second one. Replies with one request are unchanged; a single request pays for the wait. With a 1,000-token prompt the first token came 3.8 ms later in our test (241.0 instead of 237.2 ms, 2026-12-30). `MERLIN_IDLE_BATCH_WAIT_MS=0` turns it off. Swift1.5 and Swift1.5-Huihui have it too: in one start each, two requests were read together 10 out of 10 times; the gain was not measured with them.
- **Flash-Next on four cards without P2P now counts as tested,** with MTP and DFlash2 and up to 262,144 tokens of context. With MTP it found the hidden number at 131,072 and at 261,888 tokens, and 198 of 200 GSM8K questions were right (2026-12-27, P2P switched off in software). `--swarm`, longer contexts, and Swift1.5 and Swift1.5-Huihui without P2P haven't been tested.
- **Flash-Next on four cards without P2P and with one card per stage** (`--profile fn-quad-3090-nop2p-pp4`): 993,387 tokens of KV pool instead of 858,866. In one start on 2026-12-27 at least 1,142 MiB per card stayed free, with an 8 MP picture beside a cold 262K prompt. A start with more than 262,144 tokens of context or without the drafter keeps the old size.
- **Flash-Next on four cards without P2P spreads the draft head over all four cards,** as with P2P: 2.5 % less time per step with one request at 4K and 2.6 % at 32K, with the same replies. With eight requests we measured about 2 % fewer tokens per second, which may be chance (A/B on four cards without P2P, 2026-12-27). `VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD=0` turns it off, `VLLM_MERLIN_DRAFT_HEAD_KERNEL=0` the new kernel for the head.
- **Flash-Next has a larger KV pool on other GPUs too,** calculated from free memory that was measured on similar cards instead of a flat reserve. Four RTX 4090: 980,346 tokens instead of 886,980, and with one card per stage (`--profile fn-quad-24g-sm89-pp4`) 979,590 instead of 479,447. Four RTX 40 cards with 32 GB: 5 % more; two cards with 48 GB: 5 %; eight RTX 3090: 6 %, or 2 % with `fn-octo-3090-tp4pp2`; most others about 1 to 10 %. Nothing has run at these sizes. By the calculation at least 574 MiB stay free on every card; if a start runs out of memory, `KV_BYTES` takes the old size, which each profile names. Starts without the drafter, with BF16 KV or with more than 262,144 tokens of context keep the old size, and so do starts with `--kv-transfer-config`, on four RTX 3090 too, with another layer split (`PP_PARTITION`, with the MTP drafter) or a larger prompt step (`CHUNK`) than the profile's, with an allocator setting (`PYTORCH_CUDA_ALLOC_CONF`) or larger score buffers of your own, or with `MERLIN_FOUR_CARD_HEAD_PP_COMM=0`. If the old size can't hold the context you set, the larger one stays. The start names the size it took. Swift1.5 and Swift1.5-Huihui have the same pools. On one 80 GB card, and on two without a split into stages, only the working memory changes: long prompts use smaller buffers, which has not run there either.
- **Flash-Next and Swift1.5 on four RTX 4090 are labelled untested instead of testing.** Only the label changed, no fault was found on these cards: the full-model runs of October passed with the smaller pool, and the larger one has not run there. `KV_BYTES=4095737856` starts at the size of those runs.
- **Flash-Next on four RTX 30 cards with 20 GB reads prompts faster:** 60 % instead of half of the experts of the offloaded layers stay on the cards. Prompts of 16K, 69K and 262K tokens took about 8 % less time (262K: 50.1 instead of 54.7 s) in a test on four RTX 3090 limited to 20 GB on 2026-12-27. The speed of the answers is unchanged within the scatter. Nothing has run on real 20 GB cards.
- **Flash-Next with DFlash2 (`--spec dflash2`) on four cards: 850,443 tokens of KV pool instead of 495,480** (starts on 2026-12-27 and 2026-12-29, at least 640 MiB free per card), enough for 3 × 262K or 5 × 131K instead of one or two. Since 3.0.3.0 the drafter had made each KV block about half as large again. Without that the old memory holds 777,287 tokens, which is what `--swarm` gets. Without `--swarm` the pool also gets 320 MiB more per card and holds 850,443. A single request can now have up to 1,048,576 tokens instead of 589,824. At that context length the pool prints 1,052,347 tokens, room for one such request. In one start on 2026-12-27 eight requests at once with 4K and with 16K each ran without an error, and a cold prompt of 990,000 tokens gave its first token after 129.4 s with the number hidden in it found; at least 702 MiB per card stayed free. Swift1.5 and Swift1.5-Huihui have both too: each ran once with 850,443 tokens (2026-12-27, at least 644 MiB free per card), not with the longer context.
- **Flash-Next with DFlash2 on four cards decodes faster:** Flash-Next's new speed switches work with this drafter as well, except those for the MTP head and the wider prompt steps; the first token of a 32K prompt comes 3.3 % sooner. Two new kernels for the drafter save 1.8 % of the time per step with one request and give the same replies (A/B on four cards, 2026-12-26). They are also on without P2P and on four RTX 30 cards with 20 GB. `MERLIN_FA2_TRITON_SPLITKV=0` and `MERLIN_DFLASH_SM86_LINEAR=0` turn them off.
- **Swift1.5 and Swift1.5-Huihui on four cards have Flash-Next's new speed switches and KV pool.** With several requests, two groups now run side by side more often, one on each card pair. The first token of a cold prompt comes 16 % sooner at 32K and 21 % at 262K (30.6 instead of 38.9 s; A/B on four cards, 2026-12-27). The pool holds 980,346 tokens instead of 886,980. Swift1.5-Huihui has the same pool. In one start with the changes and one without, the first token at 262K came after 30.5 instead of 38.8 s.
- **Flash-Next's profile for 16 requests at once on four cards (`--profile fn-quad-3090-seats16`) has the same speed switches,** except the wider prompt steps. The first token of a cold 131K prompt comes 5 % sooner (A/B on four cards, 2026-12-27). Its KV pool holds 980,346 tokens instead of 886,980 as well. Four starts on 2026-12-27 ran with it and 16 short requests at once, with at least 1,248 MiB free per card; long prompts and pictures have not been tried at this size. The same profiles of Swift1.5 and Swift1.5-Huihui have the switches too, not run with them.
- **Flash-Next on four cards decodes and reads long prompts faster:** 9 % less time per step with one request at 4K and 32K, 5 % at 200K, about 7 % with eight requests at once, against the same version with its new switches off, not against 3.0.3.3 (A/B on four cards, 2026-12-25). With several requests, two groups now run side by side more often, one on each card pair. Against 3.0.3.3, the first token of a cold prompt comes 15 % sooner at 32K (3.9 instead of 4.6 s) and 18 % at 102K (11.8 instead of 14.5 s), and 1 to 2 % at 5,100 and 6,100 tokens; from 2,048 to 4,300 tokens it takes as long as before. The next question in a conversation gets its first token about 2.5 % sooner (four cards, 2026-12-30). Some of the changes round differently, so replies can differ. While nobody decodes, a step now takes up to 2,048 prompt tokens and is split over each card pair; a request alone needs about 4,100 new tokens for that. On by default, `=0` turns one off: `MERLIN_FOUR_CARD_DRAFT_GRAPHS`, `MERLIN_FOUR_CARD_HEAD_PP_COMM`, `MERLIN_SPEC_COUNTS_ON_HOST`, `MERLIN_QWEN4_SPARSE_VERIFY_LOGITS`, `MERLIN_QSA_PREFILL_CUT_TOPK`, `MERLIN_QWEN4_GDN_BA_OVERLAP`, `MERLIN_QWEN4_PLE_GPU_READY`, `MERLIN_QWEN4_QSA_INDEXER_TP_SPLIT`, `MERLIN_PCIE_IPC_CPU_SETUP`, `MERLIN_HOST_METADATA_REUSE`, `MERLIN_QWEN4_FINAL_LAYER_KV`, `VLLM_MERLIN_PREFILL_RUNS_IDLE_CHUNK_TOKENS`, `MERLIN_QWEN4_HCSP_PREFILL`.
- **Qwen4-35B-A3B on two cards reads long prompts and decodes faster:** the first token of a cold prompt comes 1.6 % sooner at 32K, 2.2 % at 131K, 4 % at 262K and 10 % at 1M (127.1 instead of 141.6 s). With one request a step takes about 2.5 % less time, at 4K, 32K and 131K. Measured with the default pack and the DFlash2 drafter (A/B with two starts each on two pairs of cards, 2026-12-28). Replies can differ. On by default, `=0` turns one off: `MERLIN_QSA_PREFILL_CUT_TOPK`, `MERLIN_GDN_PREFILL_INLINE_WY`, `MERLIN_QWEN4_FINAL_LAYER_KV`, `MERLIN_QWEN4_FUSED_QSA_PREPARE_SM86`, `MERLIN_QWEN4_QSA_INT16_UNPACK`, `MERLIN_QWEN4_HC_SM8X_DOWN`, `MERLIN_QWEN4_HCSP_DECODE_TUNE`, `MERLIN_SPEC_LOOKUP_KEEP_PLACE`, `MERLIN_HOST_METADATA_REUSE`, `MERLIN_PCIE_IPC_CPU_SETUP`, `MERLIN_MOE_TIGHT_WORKSPACE`, `VLLM_MERLIN_QSA_SCRATCH=graph` (`=off` turns this one off), and with DFlash2 `MERLIN_DRAFT_PACKED_TOPK` and `MERLIN_DFLASH2_ONE_MASK_ROW`. Against 3.0.3.3, the drafts gave as many tokens per step as before, within the scatter (552 replies with 1, 8 and 24 requests at once, 2026-12-30). The abliterated pack has them too. Against 3.0.3.3, with each version run on both pairs of cards (2026-12-30; 95 % range in brackets), tokens per second were level with one request (+0.9 %, -0.4 to +2.2, coding tasks and 4K texts), 3.7 % higher with one at 32K (0.0 to 7.6) and 1.7 % higher with eight coding requests at once (0.3 to 3.1). With 24 requests at once it is about 0.6 % slower (0.04 to 1.15).
- **ThinkingCap-Qwen4-35B-A3B on two cards** has these switches as well: with one request a step takes about 2 % less time at 4K and 32K, and the first token of a cold prompt comes 3.5 % sooner at 32K, 4 % at 131K and 6 % at 262K (26.2 instead of 27.9 s; A/B with two starts each on two pairs of cards, DFlash2 drafter, 2026-12-28). Replies can differ. Measured without `MERLIN_QWEN4_FUSED_QSA_PREPARE_SM86`, `MERLIN_QWEN4_QSA_INT16_UNPACK`, `MERLIN_DRAFT_PACKED_TOPK` and `MERLIN_DFLASH2_ONE_MASK_ROW`. With all of them, against 3.0.3.3, the drafts gave 1.1 % fewer tokens per step over 280 single requests, which may be chance, and 2.2 % fewer over the 160 coding requests among them (each version on its own pair of cards, 2026-12-30).
- **Qwen4-35B-A3B on four cards (with P2P and the DFlash2 drafter, the default) reads long prompts faster:** the first token of a cold prompt comes about 1 % sooner at 32K and 131K, 2 % at 262K and 7 % at 1M (72.8 instead of 78.3 s). With one request a step takes 0.9 to 1.6 % less time. Measured with the default pack (A/B with two starts each on four cards, 2026-12-28). Replies can differ. It has the switches of the two-card profile except `MERLIN_QWEN4_FUSED_QSA_PREPARE_SM86`, `MERLIN_QWEN4_QSA_INT16_UNPACK` and `MERLIN_QWEN4_HCSP_DECODE_TUNE`. The abliterated and ThinkingCap packs have them too, not measured with them on four cards. With `--spec mtp`, or without a drafter (`SPEC=none`), `MERLIN_QWEN4_HC_SM8X_DOWN` stays off on four cards: with it, MTP's first token at 131K came after 10.19 instead of 9.55 s (default pack, one start each, 2026-12-31). A start without a drafter reads prompts in the same steps.
- **Qwen4-35B-A3B with DFlash2 on four cards has a larger KV pool:** 5,043,151 tokens instead of 4,644,803, because both card pairs now hold 20 layers and use more of their memory. 16 × 262K fit instead of 15. The abliterated and ThinkingCap packs have it too. `PP_PARTITION=21,19` sets the old split and the old pool; MTP keeps it.
- **NemoChonk on four cards does less work on long prompts:** a part of a prompt that drafts nothing only fills the drafter's cache. `MTP_PREFILL_KV=0` turns it off. Together with the all-reduce set up on the CPU (`MERLIN_PCIE_IPC_CPU_SETUP`), the first token of a cold prompt of about 1M tokens comes about 12 % sooner (measured on four cards, 2026-12-29). Against 3.0.3.3, the time per step is the same at 4K and 32K, and the first token comes 1 to 2 % sooner (2026-12-30).
- **NemoChonk without drafts (`SPEC=none`) on four cards has a smaller KV pool:** 3,866,537 tokens instead of 4,551,236, still more than with drafts. With the larger one, two of the cards had only 478 MiB left at the first prompts (2026-12-29).
- **Muse Glimmer on four cards decodes faster:** about 8 % less time per step with one request at 4K and 32K (4K: 18.5 instead of 20.2 ms), about 2 % with eight; the first token comes as before (A/B on four cards, 2026-12-28). Replies can differ. The check of the drafts no longer waits for them, and the draft needs fewer exchanges between the cards. The three switches were measured together: `VLLM_TARGET_SEQ_LENS_ASYNC_PP`, `MERLIN_DRAFT_PACKED_TOPK` and `MERLIN_DFLASH2_ONE_MASK_ROW`; `<NAME>=0` turns one off.
- **Muse Glimmer on four cards with TP4** (`muse-glimmer-quad-3090-tp4`, untested): `MERLIN_MUSE_TP4_SPEED_TRIAL=1` in front of the start command also turns on the speed switches that need CUDA graphs. They take about 1.5 GiB per card from the KV pool. We haven't measured the speed yet.
- **Muse Glimmer on other cards can use the speed switches of the RTX 3090 profiles,** as far as the cards allow: RTX 40 and A100 class, other RTX 30 cards, RTX 3090 without P2P and four RTX 3090 with TP4. They are off, so KV pool and context stay those of 3.0.3.3; `<NAME>=1` in front of the start command turns one on ([which ones, and what they cost](merlin/hardware-profiles.md#muse-glimmer-on-other-gpus)). Only `MERLIN_MUSE_SPLIT_FC` is on, on profiles with TP2 or TP4; it takes less memory per card. We have no RTX 40 or A100 class card, so nothing has run there.
- **Hy4.1 Flash on four cards reads long prompts faster:** the first token of a cold prompt of 100K to 262K tokens comes 1 to 3 % sooner. In an A/B test on 2026-12-25 it was about 3 % (262K: 72.8 instead of 75.0 s), from the last bench card to the new one 0.8 to 2 % (262K: 65.4 instead of 66.0 s). Up to 32K the two bench cards differ by less than 1 %. The experts in host RAM are fetched while the card computes, with the same result bit for bit (82.0 instead of 98.3 ms per 1,024 tokens on those layers, measured on one card). `MERLIN_COLD_STAGE_PREFILL_OPT=0` turns it off.
- **Hy4 Flash on four cards reads long prompts with Hy4.1 Flash's kernels:** the first token of a cold prompt comes 21 % sooner at 32K, 28 % at 131K and 36 % at 262K (76.1 instead of 118.3 s; A/B on four cards, 2026-12-27). Replies can differ in rounding; in our comparison with the BF16 original we measured no difference beyond the spread between texts. The KV pool is the same. To turn it off, set these six to 0: `MERLIN_COLD_STAGE`, `MERLIN_HY4_INDEXER_TILED_SCORER`, `MERLIN_HY4_INDEXER_RADIX_SELECT`, `MERLIN_HY4_PREFILL_ATTN`, `MERLIN_HY4_OCC_KERNELS` and `MERLIN_HY4_PREFILL_U16`. With `--swarm` it stays off, because the full KV pool leaves no room for it.
- **Hy4.1 Flash on four cards decodes faster with several requests:** 3.9 % less time per step with eight at once (A/B on four cards together with the faster reading, 2026-12-25). The drafts gave 1 % fewer tokens per step, so that's about 3 % more tokens per second (calculated). One request runs as fast as before. With several requests, replies can differ in rounding. `MERLIN_HY4_SWA_DECODE_MAX_ROWS=4` brings the old way back. This and the faster reading are also on without P2P, where we haven't measured them.
- **Hy4.1 Flash on four cards has its own kernels for small matrix products:** 1.1 % less time per step with one request, unchanged with eight (A/B on four cards, 2026-12-25). The drafts gave 0.8 % fewer tokens per step over 55 texts, which may be chance, so about 0.3 % more tokens per second are left (calculated). Replies can differ in rounding. They are also on without P2P, where we haven't measured them. `MERLIN_HY4_SKINNY_GEMM=0` turns them off.
- **Hy4.1 Flash: a faster token exchange for the drafter.** With `MERLIN_HY4_ARGMAX_IPC=1` the two cards that share the vocabulary compare their best tokens in memory they share over PCIe P2P, not through NCCL. The tokens are the same. On four cards it is on by default. A/B there on 2026-12-27: about 0.6 % less time per step with one request, no measurable difference with eight; all of more than 80,000 picks per card were the same. With `--swarm` it is on too, not measured.
- **Hy4.1 Flash with `--swarm` on four cards is a little faster with many requests:** about 1 % more tokens per second with 12 and with 16 at once, prompt reading included (A/B on four cards, 2026-12-26). The window layers have a kernel of their own for 33 to 64 rows per step. Replies can differ in rounding. `MERLIN_HY4_SWA_MULTIROW=0` turns it off.
- **Nemotron 3.5 Super VL on four cards decodes faster:** 48 % less time per step with one request at 4K and 32K (4K: 21.4 instead of 41.3 ms), 14 to 26 % less with three to nine requests at once (A/B on four cards, 2026-12-25). The draft check and the drafter run in complete CUDA graphs. They round differently, so replies can differ. `MERLIN_NEMOTRON_UNIFORM_VERIFY=0` turns it off.
- **Nemotron 3.5 Super VL on four cards also has the speed switches of the other models:** on top of the graphs, 4.7 % less time per step with one request, 8.5 % with four and 2.2 % with nine (A/B on four cards, 2026-12-26). The accepted tokens are counted on the host, the Mamba-2 commit has a CUDA graph of its own, and the cards exchange data directly over PCIe. Replies can differ, but are no less exact than before. `MERLIN_SPEC_COUNTS_ON_HOST=0`, `MERLIN_MAMBA2_COMMIT_GRAPH=0` and `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0` turn these three off. Four smaller switches came on with them; for the way 3.0.3.3 worked, apart from the graphs, also set `MERLIN_CAUSAL_CONV1D_NOSPEC=0`, `MERLIN_PREFILL_JIT_WARMUP=0`, `VLLM_RECOVERSSM_COMMIT_AFTER_PROPOSE=0` and `VLLM_RECOVERSSM_PP_SPLIT_RECV=0`.
- **Ornith 1.5 on four cards decodes faster:** 12 to 13 % less time per step with one request at 4K and 32K, 4 % with eight at once; the KV pool is unchanged (A/B on four cards, 2026-12-26). The draft head runs on all four cards with its own CUDA graphs, and the CPU and the cards wait less for each other. Replies can differ. `VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD=0` with `VLLM_MERLIN_DRAFT_HEAD_KERNEL=0` brings the old draft head back; `MERLIN_MOE_PLAN_CACHE=0`, `MERLIN_MOE_DRAFT_SEQ_LENS_NOSYNC=0`, `MERLIN_MOE_TARGET_SEQ_LENS_ASYNC=0`, `VLLM_RECOVERSSM_COMMIT_GRAPH=0`, `VLLM_RECOVERSSM_COMMIT_AFTER_PROPOSE=0` and `VLLM_RECOVERSSM_PP_SPLIT_RECV=0` bring back the old waits.
- **Qwen3.8-27B on two cards without P2P decodes faster:** 7.9 % less time per step with one request at 4K (19.7 instead of 21.4 ms) and 7.2 % at 32K, with the same replies (A/B without P2P, 2026-12-26). It waits less on the CPU. ThinkingCap has it too. With P2P nothing changes: the same speed as 3.0.3.3, and 220 of 220 replies the same (2026-12-30). `MERLIN_27B_HOST_SYNC_ALL_ROWS=0` turns it off.
- **Inkling 2 Mini on two cards:** when a new prompt parts shortly before the end of an earlier one, for example with another question on the same text, the shared part now comes from the cache instead of being read again. In our test on 2026-12-29 the prompts parted 12 to 120 tokens before the end; the first token came after 0.29 s instead of 28.5 s with 100K tokens, and after 0.13 s instead of 3.4 s with 17K.
- **Sampling with `min_p` costs less time per step:** Hy4.1 Flash, Hy4 Flash and NemoChonk use `min_p` by default. The sampled tokens are the same. The gain was measured on NemoChonk only. On NemoChonk its default `min_p` now costs about 0.03 instead of 0.16 ms per step with one request (32K prompt) and 0.13 instead of 0.48 ms with eight (4K prompts); the whole step is 0.9 and 1.3 % shorter, and seeded replies with one request are the same as before (four cards, 2026-12-29).
- **Hy4.1 Flash and Hy4 Flash at 1M context** now also calculate the position table per step instead of storing it, about 256 MiB per card (calculated).
- **Less host RAM on more profiles:** Muse Glimmer, Inkling 2 Mini and most profiles of Hy4.1 Flash and Hy4 Flash (not those for 16 seats, TP4 or 48 GB cards) take the exact size for pinned memory instead of rounding up. `MERLIN_PINNED_UVA_EXACT=0` brings the old way back.
- **Setup and `merlin doctor` check the C library and load every native library** before the model is downloaded.
- **Nemotron 3.5 Super VL:** the check of the model's own code covers every folder of the checkpoint and refuses code from another repository.
- **Nemotron 3.5 Super VL on four cards** follows `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC`, now `1` by default; before, the setting had no effect. With the standard all-reduce (`0`), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is refused at the start.

### 3.0.3.4 fixes

#### Replies, tool calls and the API

- Qwen3.8-27B on two cards, and on four with P2P: a kernel for the drafts is compiled at the start and no longer during the first replies.
- Flash-Next: the first request with a temperature above 0 no longer compiles a kernel while serving.
- **Muse Glimmer could run out of GPU memory while serving:** each new combination of request count and prompt piece length kept a buffer on the card for good. In our test on 2026-12-29 on four cards, the server stopped after 64 combinations. Steps without a CUDA graph now share one buffer. Qwen3.8-27B, Ornith and Nemotron 3.5 Super VL use the same code.
- Muse Glimmer with `--swarm`: a kernel could compile while serving. It is now compiled at the start.
- Qwen4-35B-A3B: the first prompt step of more than 4,096 tokens, for example a picture beside a long prompt, could compile a kernel while serving. It is now compiled at the start.
- Qwen4-35B-A3B and NemoChonk: more kernels that could compile while serving are now compiled at the start: for a limit on thinking tokens, for a temperature without top-p, top-k and min-p, for `--swarm` on Qwen4-35B-A3B, and for the draft check and `top_logprobs` on NemoChonk.
- **ThinkingCap-Qwen4-35B-A3B: large V values in very long prompts are no longer cut off by the KV cache's scales.** Qwen4-35B-A3B has had a margin for them since 3.0.3.0 (`MERLIN_QWEN4_QSA_V_HEADROOM`), but on this pack, which has scales of its own, it did nothing since 3.0.3.1. It now has the default pack's factors: in one start with 100 GSM8K questions and five prompts of 131K to 1M tokens none of these values was cut off any more (2026-12-30). Replies can differ. This covers the V part of the cache. Some K values are still cut off in such prompts: 1,076 in this test, and 1,882 on Qwen4-35B-A3B in a test of 7 December with other texts.
- **Inkling 2 Mini with `--swarm` and 24 agents on two cards no longer pauses.** In our test on 2026-12-29 none of 4,546 steps took longer than half a second. In the test of 2026-12-19, 39 of 2,676 steps took 1 second or longer, up to 1.64 s.
- Inkling 2 Mini: the first long prompt could compile ten kernels while serving. The start now compiles them.
- Nemotron 3.5 Super VL: a single request whose last step has no drafts could compile a kernel while serving. It is now compiled at the start.
- Nemotron 3.5 Super VL: once after every start, the first prompt of certain lengths over 8,768 tokens (8,919, for example) loaded a kernel while serving, and on a new installation compiled it. We saw it on four cards on 2026-12-30; 3.0.3.0 to 3.0.3.3 have it as well. The kernel is now ready at the start.
- Inkling 2 Mini: when the longest prompt piece in a step had 11 to 21 tokens, a kernel could compile while serving. We saw it once, with 24 agents (`--swarm`): one step took 4.0 s. It is now compiled at the start.
- Inkling 2 Mini with one seat (the default on one card) and without the drafter with up to 15 seats: a kernel could compile while serving when the last piece of a prompt had exactly 16 tokens. We saw it once, on one card, in a test before this release. It is now compiled at the start.
- With DFlash2 and very few seats (`SEQS`), a kernel could compile while serving when the last piece of a prompt had exactly 16 tokens: with one to three seats on the Qwen3.8 Flash-Next family, and with one seat on Qwen4-35B-A3B and its variants. We found this by reading the code and haven't seen it in a run. It is now compiled at the start.
- With fewer seats than a profile starts with (`SEQS`), kernels could compile while serving when the last piece of a prompt was longer than the largest recorded graph. We saw it in a test before this release, on Qwen4-35B-A3B with DFlash2 and one seat on two cards. Such a start now records the same graphs as the profile's own start. Where the engine can't record them, with the drafter on Flash-Next, Qwen4, the 27B, Ornith, Super VL and NemoChonk, it runs prompts of these lengths once before it is ready; the first such start can take a few minutes longer.
- The Qwen3.8 Flash-Next family on four cards and Ornith on four cards: with fewer than eight seats (`SEQS`) and the standard drafter the server stopped with an error at the start, because the draft head that is split over all four cards needs eight. The launcher now leaves that split off for such a start.
- NemoChonk on four cards and one seat (`SEQS=1`): the server stopped with an error at the start, because the draft head that is split over all four cards needs two. The launcher now leaves that split off for such a start. The start also runs a few short prompts and steps first, so that the first request doesn't have to wait for a kernel.
- Inkling 2 Mini: a picture could compile a kernel while serving, depending on its size. We saw it once, with an 8-megapixel picture on two cards. The kernels for every picture size are now compiled at the start.
- Inkling 2 Mini: several large pictures of different sizes in a row could leave little GPU memory free. PyTorch now joins freed blocks (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`); a value of your own stays, and with `--kv-transfer-config` it is not set.
- Ornith 1.5: the same setting is now on, for the same reason; several pictures of rising size in a row left little GPU memory free on four cards.
- Qwen4 family with DFlash2 on four RTX 3090: the same setting is now on, for the same reason. With MTP it stays off.
- NemoChonk no longer compiles a kernel while serving: with `--swarm` when a prompt's last piece is three tokens long, on three cards at some prompt lengths, and without drafts at some prompt lengths when it serves more than one request at a time.
- The Qwen3.8 Flash-Next family: three kernels for reading prompts are compiled at the start. Before, the server could compile them between replies, when a prompt with one token left to read shared a step with other prompts. We saw it once with `--swarm` and DFlash2; the replies were right.
- A `</think>` inside a tool call's argument is no longer deleted from the argument.
- Muse Glimmer: `reasoning_tokens` in the usage counts the thinking. Before, it was always 0.
- Hy4.1 Flash and Hy4 Flash: a request can't raise the server's pixel limit any more. A `max_pixels` above it gets an error; up to it nothing changes.
- Stopping the server no longer hangs on open replies. As before, they get 60 seconds to finish. What is still open then ends with an error, and the server is gone about 10 seconds later at the latest.
- The kernel for log probabilities (`logprobs`) is compiled at the start on every model. Before, the first such request compiled it in the middle of an answer. That could stall a server that spreads the model over several cards; we saw it on Nemotron 3.5 Super VL.
- **Hardware table: how many 131K contexts fit for Qwen4-35B-A3B with DFlash2.** The number was scaled from the MTP pool and mostly too high; it is now calculated for DFlash2 itself: 13 instead of 14 on four cards and `--tp 4`, for example, with the same KV pool.

#### Launcher and setup

- **Flash-Next on three or four cards with 32 GB and on four with 40 GB** (A100 class, CMP 170HX): the layers are split differently between the cards, 16/17/15 and 12/13/13/10. By measurements on other cards, the old split would most likely have run out of memory; nobody has reported a start on these setups. The KV pools are 9 to 17 % larger as well. Calculated, not run.
- Flash-Next on four 20 GB cards: a start with `--kv-transfer-config` was refused because of an allocator setting of the profile. The launcher leaves that setting out now.
- Flash-Next and Qwen4: a damaged or incomplete PLE table is refused. Before, rows could be missing or wrong without a message.
- If your own `--compilation-config` or `--enforce-eager` leaves out a faster default, the launcher now says which one (on Nemotron 3.5 Super VL and Ornith 1.5).
- Started directly, `tools/merlin/launch.py` ignored `GPUS` on Flash-Next, Qwen4 and Muse Glimmer and took the first cards; `merlin serve` was not affected.
- Hy4.1 Flash and Hy4 Flash: with too little RAM, setup suggests `--kv-ram-cache 0` only where that is enough. `merlin doctor` no longer shows a `SPEC_K` that Hy4.1's launcher refuses.
- Hy4.1 Flash and Hy4 Flash: setup no longer saves an exported `SWARM` or `VISION`; it counts for that run only.
- Muse Glimmer's two profiles for cards without P2P refuse `P2P=on` and name the right profile.
- NVMe KV cache (experimental): one unreadable cache folder no longer hides the others from the message at the start. A model index that names files outside the model's folder turns the cache off.
- A context size with a lower-case `k` or `m` is explained: `512k` is 524,288 tokens.
- The wheel has the kernel tuning tables for the RTX 3080 again. They were missing from the wheels of 3.0.3.1 to 3.0.3.3; installs with `./setup.sh` always had them.

### 3.0.3.4 before you upgrade

- Stop the server and run `git pull && ./setup.sh`. The wheel is new, so setup downloads it again (about 137 MB). The compiled code changed too, for the first time since 3.0.3.0: one more kernel, for NemoChonk's search in long prompts.
- Setup keeps your saved answers and no longer asks for them. `--ask` goes through them again.
- The first start compiles its kernels again and takes longer than later ones.
- Every NVMe KV cache starts empty once with this version. The old folder stays on the drive; delete it by hand or with `--kv-disk-cache-prune`.

### 3.0.3.4 known limits

- **Hy4.1 Flash:** in testing on four cards (TP2×PP2); other cards calculated; the KV disk cache has not been tested with it.
- **Images on Hy4.1 Flash and Hy4 Flash** are off by default and in testing. Text is slower with them on (about 4 % with one request, 3 to 12 % with eight at once, measured on Hy4.1 Flash); not together with `--swarm` or the KV RAM cache; four RTX 3090 only; large solid block digits can be misread.
- **Muse Glimmer:** tested on two cards and on four (TP2×PP2); TP4 on four is untested; other cards calculated and never run; images are scaled to about 3.2 megapixels, and digits in pictures can be misread, even with one request running, and more often with 16 or more at once (`--swarm`); video is read as at most 16 pictures per clip, without sound, one clip per request; the KV RAM cache is not offered on the TP4 profile or on other cards; the KV disk cache is not available.
- **NemoChonk without drafts (`SPEC=none`) on anything but four RTX 3090, or with `W8A16_TRUNK=0`,** may need a smaller KV pool than the start chooses. Set it with `KV_BYTES`.
- **Structured output on Qwen3.8-27B:** name the schema in the prompt too. With the schema only in the request, 12 of 64 replies ran on until the token limit in our test on 2026-12-29 (on 3.0.3.3: 8 of 64); with it named in the prompt, none did on either version. Every finished reply followed its schema.
- **Inkling 2 Mini can lose its place in a long count:** asked to count to 1,500 straight away, without its thinking part and with eight requests at once, it repeated a number or jumped back in 17 of 120 replies, once or several times, and then went on correctly (two cards, 2026-12-30). It happened with and without drafts, and with 16-bit KV too. We haven't found the cause.
- **Temperature 0:** a prompt gives the same reply again when it runs alone. Beside other requests the reply can differ from run to run. We measured this on Inkling 2 Mini, NemoChonk and Qwen3.8-27B; don't rely on it with the other models either.
- `--ple-store disk`, `--kv-ram-cache`, `--kv-disk-cache` and `--swarm` stay experimental and off by default.
- **KV RAM cache (`--kv-ram-cache`):** a long conversation can occasionally be read again in full although there was room for it. The replies stay right.
- **`--kv-disk-cache` after a restart:** a prompt is restored from disk only if it repeats or continues an earlier prompt; another question about the same text is computed again.
- NVMe KV cache (experimental): each entry of the RAM cache is written to disk once. A conversation that a full disk has dropped is not written again while its copy in RAM lives, so it is computed again once RAM has dropped it too, or after a restart.
- NVMe KV cache (experimental): a changed setting leaves the old cache folder on the drive, and the size limit counts only the folder in use. Delete old ones by hand or with `--kv-disk-cache-prune`.
- NVMe KV cache (experimental): a drive that hangs can hold up every request until it answers, and what a write puts on the drive after it has been given up as too slow is not counted in the daily write budget.

### 3.0.3.4 credits

- NemoChonk with two draft tokens under `--swarm` and the KV RAM cache is based on [brandon-nuttall](https://github.com/brandon-nuttall)'s GitHub #72.
- NemoChonk's faster search and quicker scoring follow [brandon-nuttall](https://github.com/brandon-nuttall)'s GitHub #67. Both are off by default.
- NemoChonk's measured kernels for small matrix products follow [brandon-nuttall](https://github.com/brandon-nuttall)'s GitHub #68. They are off by default.
- The KV pools for Flash-Next on eight RTX 3090 are calculated from [brandon-nuttall](https://github.com/brandon-nuttall)'s measurements in GitHub #44.
- Hy4.1 Flash's kernels for small matrix products follow [brandon-nuttall](https://github.com/brandon-nuttall)'s GitHub #62.
- Hy4.1 Flash's token exchange over P2P memory follows [brandon-nuttall](https://github.com/brandon-nuttall)'s GitHub #61.
- The `</think>` fix follows the rule of [chouzz](https://github.com/chouzz)'s vLLM pull request [#76757](https://github.com/vllm-project/vllm/pull/76757).

## Merlin 3.0.3.3

Released 2026-12-25. Engine: vLLM 0.35.0. Tag `merlin-v3.0.3.3`. Wheel and sha256: [`release/merlin-wheel.sha256`](../release/merlin-wheel.sha256).

Bench cards: [3.0.3.3](../benchmarks/2026-12-24/README.md).
Model pages: [Hy4.1 Flash](../models/hy4.1flash/README.md).

### 3.0.3.3 highlights

- **Hy4.1 Flash (new):** Tencent's 220B model on four RTX 3090 with its new DFly2.1 drafter and a 262K context.
- **Images on Hy4.1 Flash and Hy4 Flash,** as an option: `VISION=1`, off by default. Up to 8 megapixels per picture; text is then slower (about 4 % with one request, about 10 % with eight at once). Not together with `--swarm` or the KV RAM cache.
- **Hy4.1 Flash `--swarm`:** 16 concurrent requests instead of 8, backed by the KV RAM cache (experimental). It sets the KV RAM cache to 12g and uses a smaller KV pool (about 542,000 tokens instead of 609,398): by calculation 2 × 262K or 3 × 131K instead of 4 × 131K.
- **Muse Glimmer `--swarm`:** 32 concurrent requests on four RTX 3090, backed by the KV RAM cache (experimental). It sets the cache to `96g` and uses a smaller KV pool (6,491,646 tokens). It serves more requests at once, hardly more per second.
- **NemoChonk `--swarm`:** 24 concurrent requests on four RTX 3090 (experimental). It switches on the KV RAM cache at 32g and uses a slightly smaller KV pool (about 3.33 million tokens).

### 3.0.3.3 new

- **Hy4.1 Flash installs with setup:** `./setup.sh --model hy4.1flash` downloads the [pack](https://huggingface.co/halt95/Hy4.1-flash-W4A16-Merlin), checks every file and starts the server. `merlin pull`, `merlin verify`, `merlin serve` and `merlin doctor` know the model. Hy4 Flash keeps its own name and pack.
- **Images on Hy4.1 Flash and Hy4 Flash,** as an option: `VISION=1`, off by default. Up to 8 megapixels per picture; text is then slower (about 4 % with one request, about 10 % with eight at once). Not together with `--swarm` or the KV RAM cache.
- **Hy4.1 Flash `--swarm`:** 16 concurrent requests instead of 8, backed by the KV RAM cache (experimental). It sets the KV RAM cache to 12g and uses a smaller KV pool (about 542,000 tokens instead of 609,398): by calculation 2 × 262K or 3 × 131K instead of 4 × 131K.
- **Muse Glimmer `--swarm`:** 32 concurrent requests on four RTX 3090, backed by the KV RAM cache (experimental). It sets the cache to `96g` and uses a smaller KV pool (6,491,646 tokens). It serves more requests at once, hardly more per second.
- **NemoChonk `--swarm`:** 24 concurrent requests on four RTX 3090 (experimental). It switches on the KV RAM cache at 32g and uses a slightly smaller KV pool (about 3.33 million tokens).
- **Hy4.1 Flash reads long prompts with faster kernels** on the default profile for four RTX 3090 (with P2P): 4,115 tok/s at 32K and 3,966 tok/s at 262K. Six switches are on by default for this: `MERLIN_COLD_STAGE`, `MERLIN_HY4_INDEXER_TILED_SCORER`, `MERLIN_HY4_INDEXER_RADIX_SELECT`, `MERLIN_HY4_PREFILL_ATTN`, `MERLIN_HY4_OCC_KERNELS` and `MERLIN_HY4_PREFILL_U16`. Set one to `0` to turn it off. With them on, replies differ in rounding; in a paired test against the BF16 original the quality was no worse.
- **Two RTX 3090 class cards without P2P** (NVIDIA's own driver) now start Qwen4-35B-A3B, its abliterated and ThinkingCap packs, and Muse Glimmer. Before, setup refused them. The new profiles are untested, and slower than with P2P. A smoke test on two RTX 3090 with P2P switched off gave 232.3 tok/s with one request and 749.1 in total with eight on Qwen4-35B-A3B, 170.1 and 387.5 on Muse Glimmer.
- **Hy4.1 Flash on four RTX 3090 without P2P**: setup, `merlin serve` and `merlin doctor` pick the profile `hy4.1flash-quad-3090-nop2p` by themselves. It is untested, and has no images and no `--swarm`. Hy4 Flash still needs `--profile` for its own.

#### 3.0.3.3 new flags and environment variables

| Name | Where | Default | What it does |
|---|---|---|---|
| `GENERATION_OVERRIDE` | launcher (Hy4.1 Flash, Hy4 Flash) | `{"min_p":0.1}` | The server's sampling defaults as a JSON object, laid over the pack's own. `none` leaves them out. |
| `VISION` | launcher (Hy4.1 Flash, Hy4 Flash) | `0` (**off**) | `1` turns images on for one start (four RTX 3090). |
| `--vision`, `--no-vision` | setup (Hy4.1 Flash, Hy4 Flash) | off | The same, saved. |
| `--spec off` | setup, `merlin serve` (Hy4.1 Flash, Hy4 Flash) | drafter on | Serve without the drafter; setup saves it until `--reconfigure`. |
| `MERLIN_KV_TIER_SCAN_NEWEST_FIRST` | engine, launcher (Muse Glimmer) | `1`; `0` on Muse Glimmer | Which texts sent only once a full KV RAM cache gives up first: `1` the newest, `0` the oldest. |
| `MERLIN_HY4_E4M3_U16` | engine (Hy4.1 Flash, Hy4 Flash) | `0`; `1` on four RTX 3090 | `1` uses the shorter decode of the FP8 KV cache. |
| `MERLIN_HY4_PREFILL_U16` | engine (Hy4.1 Flash, Hy4 Flash) | `0`; `1` for Hy4.1 Flash on four RTX 3090 | `1` uses the shorter decode of the FP8 KV cache in the prefill kernels too. |

### 3.0.3.3 new lane

- **Hy4.1 Flash (`hy4.1flash`), new.** Tencent's 220B mixture-of-experts model in Merlin's own 4-bit pack (experts by rotated GPTQ), with the DFly2.1 drafter, a 262K context and images as an option. On four RTX 3090: 133.2 tok/s for one request (4K prompt) and 404.2 for eight at once (16K conversations); a KV pool of 609,398 tokens. Hy4.1 Flash is in testing on 4× RTX 3090 (TP2×PP2); other cards calculated. See the [Hy4.1 Flash page](../models/hy4.1flash/README.md).

### 3.0.3.3 changed defaults and behaviour

- **Hy4 Flash and Hy4.1 Flash: `min_p` 0.1 is the default for sampling,** beside Tencent's temperature 0.9 and top_p 1. Without a cut-off, single Chinese words turn up in English text: 18 in 32 stories and essays by Hy4.1 Flash (171,000 tokens). With `min_p` there was 1 (167,000 tokens). `"min_p": 0` in a request, or `GENERATION_OVERRIDE=none` at the start, goes back to Tencent's values.
- **Muse Glimmer's KV RAM cache gives up the oldest texts first** among those sent only once. Before, a full cache could drop a new session before its second turn. `MERLIN_KV_TIER_SCAN_NEWEST_FIRST=1` brings the old order back.
- **Hy4 Flash and Hy4.1 Flash: a shorter decode of the FP8 KV cache** in the attention kernels, switched on in the default profile for four RTX 3090 (with P2P). The decoded values are the same bit for bit. Ten test prompts gave the same replies with and without it; the attention result can still differ in rounding. `MERLIN_HY4_E4M3_U16=0` brings the old one back.
- **Experts in host RAM need less card memory at the start:** Hy4.1 Flash, Hy4 Flash and Flash-Next on four 20 GB cards load those layers through host RAM and split them one at a time.
- **Rotated packs:** a new kernel for rotations of 512 values (Hy4.1 Flash, Muse Glimmer). On Hy4.1 Flash the experts' activation and rotation run as one kernel.
- **Muse Glimmer's drafter runs with partial CUDA graphs** on every profile except two and four RTX 3090 (TP2×PP2), which have a kernel of their own and stay as they were. Before, the drafter ran without graphs on those profiles. On four RTX 3090 with TP4, eight requests reach 727 tok/s together instead of 661. The graphs take 72 MiB per card from the KV pool (TP4: 4,143,791 tokens).
- **Hy4 Flash and Hy4.1 Flash use less host RAM** on the default profile for four RTX 3090 (with P2P): the experts in host RAM take their exact size instead of being rounded up. `MERLIN_PINNED_UVA_EXACT=0` brings the old way back.
- **Hy4 Flash and Hy4.1 Flash: a KV RAM cache of up to 39 GiB needs no more host RAM,** with `--swarm` too: 140 GiB available before the start, as without the cache (198 GiB for Hy4 Flash with the BF16 Engram tables). Before, the cache came on top. A larger cache needs 101 GiB plus its size (Hy4 Flash with BF16 Engram tables: 159 GiB plus its size).
- Hy4 Flash: `MERLIN_HY4_PAIR_REDUCE` on the row without P2P and `MERLIN_HY4_ENGRAM_LOOKUP_NORM` on the two eight-card rows, which never run there, now say so with a warning at start instead of an information line.
- NVMe KV cache (experimental): the log says at start whether an existing cache is used again or which settings started a new one, and names the other cache folders with their total size.
- NVMe KV cache (experimental): refused for weights from an `s3://` address, Tensorizer, ModelExpress or the preload daemon (`--load-format ipc_cache`), and off for the rest of the run once the weights are changed in a running server.

### 3.0.3.3 fixes

#### Launcher and setup

- Setup asks again after a mistyped port or context instead of ending, and refuses a context of 1 token.
- Muse Glimmer: `SEQS=+8` and `LPT=+512` are accepted again, and an answer that consists only of `</` is no longer empty.
- Muse Glimmer: the refusal of `--kv-ram-cache` on a profile that does not offer it no longer says the model was never tested on a GPU.
- Hy4 Flash: a plain `./setup.sh` keeps a saved `--swarm` and `--kv-ram-cache`. Before, it started without them.

#### NVMe KV cache (experimental)

- The cache folder's key now includes the engine's settings and switches, among them the picture size (`IMG_CAP_PX`, `MAX_PIXELS`, `--mm-processor-kwargs`) and the model's processor files, the content of the KV scale file (`KV_SCALES`), `VLLM_KV_CACHE_LAYOUT`, the context-parallel sizes and the split of the layers over pipeline stages. Before, a restart with another value could restore blocks that did not fit it and give wrong replies. A changed setting starts an empty cache, and every cache starts empty once with this version.
- Requests with a LoRA adapter are no longer written to disk or restored from it, because an adapter that was replaced in its folder could not be told from the one before.
- An entry that is too large for the disk, or for what is left of the day's write budget, no longer evicts stored entries first.
- A cache smaller than the RAM cache no longer rewrites the same entries after the last request. No new writes start once the server is shutting down, so entries still waiting then are not on disk after a restart.

### 3.0.3.3 before you upgrade

- Stop the server and run `git pull && ./setup.sh`. The wheel is new, so setup downloads it again (136 MB). No compiled code changed since 3.0.3.0, only the Python part.
- **Hy4 Flash on four RTX 3090:** setup asks once whether you want pictures; Enter means no. `--vision`, `--no-vision` or `--yes` skip the question.
- Every NVMe KV cache starts empty once with this version. The old folder stays on the drive; delete it by hand or with `--kv-disk-cache-prune`.

### 3.0.3.3 known limits

- **Hy4.1 Flash:** in testing on 4× RTX 3090 (TP2×PP2); other cards calculated; the KV disk cache has not been tested with it.
- **Hy4.1 Flash:** the first request that asks for log probabilities (`logprobs`, `top_logprobs`) after a start with an empty compile cache can wait once while a kernel compiles.
- **Images on Hy4.1 Flash and Hy4 Flash** are off by default and in testing. Text is slower with them on (about 4 % with one request, about 10 % with eight at once); not together with `--swarm` or the KV RAM cache; four RTX 3090 only; large solid block digits can be misread. A request can ask for somewhat more than 8 megapixels per picture through `mm_processor_kwargs`; memory was measured with 8.
- **Muse Glimmer:** tested on 2× and 4× (TP2×PP2) RTX 3090; on TP4 only the speed was measured, its status stays untested; other cards calculated; images are scaled to about 3.2 megapixels, and digits in pictures can be misread, even with one request running, and in our tests more often with 16 or more at once (`--swarm`); video is read as at most 16 pictures per clip, without sound, one clip per request; the KV RAM cache is not offered on the TP4 profile or on other cards; the KV disk cache is not available. A follow-up that changes text far before the end of the earlier prompt is read again in full.
- **Inkling 2 Mini with 24 agents still pauses;** that work is not in this release.
- `--ple-store disk`, `--kv-ram-cache`, `--kv-disk-cache` and `--swarm` stay experimental and off by default.
- **`--kv-disk-cache` after a restart:** a prompt is restored from disk only if it repeats or continues an earlier prompt; another question about the same text is computed again.
- NVMe KV cache (experimental): each entry of the RAM cache is written to disk once. A conversation that a full disk has dropped is not written again while its copy in RAM lives, so it is computed again once RAM has dropped it too, or after a restart.
- NVMe KV cache (experimental): a changed setting leaves the old cache folder on the drive, and the size limit counts only the folder in use. Delete old ones by hand or with `--kv-disk-cache-prune`.
- NVMe KV cache (experimental): a drive that hangs can hold up every request until it answers, and what a write puts on the drive after it has been given up as too slow is not counted in the daily write budget.

### 3.0.3.3 credits

- [Tencent](https://huggingface.co/tencent): Hy4.1 Flash and its DFly2.1 drafter (Tencent Hy License 1.0).
- NemoChonk `--swarm` follows [brandon-nuttall](https://github.com/brandon-nuttall)'s GitHub #71.
- Muse Glimmer: the partial CUDA graphs for the drafter are [lucasfoo](https://github.com/lucasfoo)'s GitHub #73.
- NemoChonk on A100 80 GB cards (in 3.0.3.2): [jstumfoll2](https://github.com/jstumfoll2) reported the start-up failure and measured the memory on four cards; the KV pools of the A100 80 GB profiles are based on those readings.
- Hy4.1 Flash's prefill kernels: the high-occupancy kernels are [brandon-nuttall](https://github.com/brandon-nuttall)'s GitHub #40; the prefill attention and the indexer follow ideas from [philbert440/hy4-flash-v100](https://github.com/philbert440/hy4-flash-v100) (Apache-2.0), written again as our own code.

## Merlin 3.0.3.2

Released 2026-12-24. Engine: vLLM 0.35.0. Tag `merlin-v3.0.3.2`. Wheel and sha256: [`release/merlin-wheel.sha256`](../release/merlin-wheel.sha256).

Bench cards: [3.0.3.2](../benchmarks/2026-12-24/README.md).
Model pages: [Muse Glimmer 1.5 30B](../models/muse-glimmer/README.md).

### 3.0.3.2 highlights

- **Muse Glimmer 1.5 30B (new):** two or four RTX 3090 with vision, DFlash2 and a 1M context.
- **Script guard off by default.**
- **A tool call that is only mentioned while thinking no longer runs** (Flash-Next, Swift1.5, Swift1.5-Huihui, Qwen3.8-27B, ThinkingCap 27B, Ornith 1.5, Qwen4-35B-A3B and its abliterated and ThinkingCap packs).
- **The NVMe KV cache survives a full or failing disk,** and one server at a time writes to a cache folder.
- **NemoChonk:** a larger KV pool and faster long prompts on four RTX 3090; it starts on RTX 40 and A100 cards and no longer stops at the context limit.

### 3.0.3.2 new

- **Muse Glimmer 1.5 installs with setup:** `./setup.sh --model muse-glimmer` downloads the [pack](https://huggingface.co/halt95/Muse-Glimmer-1.5-30B-W4A16-Merlin) and the DFlash2 drafter, checks every file and starts the server. `merlin pull`, `merlin verify`, `merlin serve` and `merlin doctor` know the model.
- **Video on Muse Glimmer:** one clip per request, read as up to 16 pictures spread evenly over its length, without sound. `VIDEOS_PER_PROMPT=0` turns it off. See the [Muse Glimmer page](../models/muse-glimmer/README.md#images).
- **NemoChonk `ADAPTIVE_MTP=1` works with two pipeline stages,** the default profile included. It stays off by default: we measured no clear gain. It is refused with more than two stages and with the KV RAM cache.
- **Server health in the log:** when no engine step has finished for more than 30 s with requests in flight and the engine does not answer, the statistics log warns once.
- **A switch that is set but cannot run now says so,** once, with the reason, on Hy4 Flash and for several KV cache, Qwen4, Inkling, lookup, vision and draft switches.

#### 3.0.3.2 new flags and environment variables

| Name | Where | Default | What it does |
|---|---|---|---|
| `IDX_LOCAL_WIDTH` | launcher (NemoChonk) | **on** for the four RTX 3090 rows | Faster long prompts at the same output; `0` turns it off. |
| `GDP_PREFILL` | launcher (NemoChonk) | **on** for the four RTX 3090 rows | New prompts start a little sooner; `0` turns it off. |
| `MERLIN_NEMOCHONK_RESIDUAL_BLOCKS` | engine, launcher (NemoChonk) | **on** | One set of buffers for prompts of every length; `0` turns it off. |
| `VLLM_MERLIN_PREFILL_RUNS_AGE` | engine | `0` (**off**) | `N` lets a long prompt that has waited behind short ones take a turn. |
| `MERLIN_KV_PROMPT_TAIL_TOKENS` | engine, launcher | `0`; `512` on Muse Glimmer | Keeps a second prefix-cache end point so that a follow-up on the same text is found. |
| `MUSE_INT8_ACT` | launcher (Muse Glimmer) | `all` | INT8 activations in the MLP, attention and output head; `mlp`: in the MLP only; `off` runs 16-bit ones. |
| `VIDEOS_PER_PROMPT`, `VIDEO_MAX_FRAMES` | launcher (Muse Glimmer) | `1`, `32` | Video clips per request and frames read from a clip (32 frames make 16 pictures); `VIDEOS_PER_PROMPT=0` turns video off. More than 32 frames need a smaller KV pool of your own (`KV_BYTES`). |
| `MERLIN_KV_DISK_TIER__KEY_TIMEOUT_S` | engine | `30` | Seconds the NVMe KV cache may take to read the model's files at start; after that the cache is off for that start. `0`: no limit. |
| `MERLIN_MUSE_ADAPTIVE_W`, `_SHORT_DRAFT`, `_ROWS_32`, `_UNIFORM_VERIFY`, `_SPARSE_VERIFY`, `_DRAFT_WINDOW`, `_SPLIT_FC`, `_ROPE_ONCE`, `_FUSE_SILU_ROT` | engine, launcher (Muse Glimmer) | **on** for two and four RTX 3090 | Speed switches (on two cards also `_STEP_MS`), explained on the [Muse Glimmer page](../models/muse-glimmer/README.md#settings). |
| `MERLIN_VIDEO_DECODE_TIMEOUT` | engine, launcher | `0` (no limit); `300` on Muse Glimmer | Seconds one pass over a video clip may take with the default reader (OpenCV). |
| `MERLIN_HUMMING_FULL_K`, `MERLIN_HUMMING_EP_INDEXED` | engine | **on** | Kernel settings for mixture-of-experts models started with `--moe-backend humming`; no profile uses it by default. |

### 3.0.3.2 new lane

- **Muse Glimmer 1.5 30B (`muse-glimmer`), new.** Meta's 30B multimodal model in Merlin's own 4-bit pack (rotated GPTQ), with the DFlash2 drafter, images, video, the embedding table in host RAM and a native 1,048,576-token context. On RTX 3090: 303.3 tok/s for one request on two cards and 314.4 on four; KV pools of 2,360,018 and 7,860,528 tokens. Muse Glimmer is tested on 2× and 4× (TP2×PP2) RTX 3090; TP4 untested; other cards calculated. See the [Muse Glimmer page](../models/muse-glimmer/README.md).
- **Muse Glimmer KV RAM cache** (`--kv-ram-cache 32g` on two RTX 3090, `96g` on four; experimental): a returning prompt is restored from host RAM instead of computed again; in our test on two cards the first token of a 64K document came after 0.91 s instead of 19.91 s. On four cards with `96g`, one request at a time, the first token of a 64K text came after 0.63 s instead of 11.16 s (32K: 0.22 s / 5.32 s, 16K: 0.13 s / 2.83 s). See the [Muse Glimmer page](../models/muse-glimmer/README.md). `--swarm` is not offered on Muse Glimmer yet.

### 3.0.3.2 changed defaults and behaviour

- **The script guard is off by default on every model.** 3.0.3.0 and 3.0.3.1 had it on. If replies come back with stray Chinese characters, set `MERLIN_SCRIPT_GUARD=latin`, or `"vllm_xargs": {"merlin_script": "latin"}` for one request. When on, it also masks tool calls, and `merlin_script_scope: content` is refused.
- **NVMe KV cache folders start empty once.** The cache key now includes the config overrides and the model revision. The old folder is left untouched and named in a warning; `--kv-disk-cache-prune` deletes it. **The prune cannot see a running server of 3.0.3.1 or older:** stop those first.
- **One server at a time writes to a cache folder.** A second one with the same model and folder runs on its RAM cache alone and says so.
- **A tool call that is only mentioned while thinking no longer runs** on Flash-Next, Swift1.5, Swift1.5-Huihui, Qwen3.8-27B, ThinkingCap 27B and Ornith 1.5. Calls after the end of thinking are unchanged. A call cut off by the length limit inside thinking no longer runs, and after a tool block that is only quoted, nothing later in the same thinking runs.
- **Qwen4-35B-A3B, Qwen4-35B-A3B-abliterated and ThinkingCap-Qwen4-35B-A3B:** the same rule. Only calls after the end of thinking count, as in Qwen's own parser; a call written without ending the thinking comes back as reasoning text. `MERLIN_QWEN4_CALLS_AFTER_THINK=0` restores the old behaviour.
- **Card-to-card access is checked** when a Flash-Next start takes P2P from the profile's default. Missing or partial access gives a warning and the server starts. It refuses only where the driver reports a peer but BAR1 is under 1 GiB.
- **NemoChonk on four RTX 3090 has a larger KV pool:** 3,393,797 tokens (was 3,166,840), with P2P.
- **Flash-Next without P2P on four RTX 3090 keeps restore points:** after an edit to an earlier turn, with about 121K tokens of history, the first token came after 2.30 s instead of 20.28 s.
- **New start-up refusals:** XPress with probabilistic draft sampling; step-keyed sampling with a drafter that does not support it; the `fly` and `synthetic` acceptance rules in `merlin serve`; the Qwen4 long-prompt split together with `VLLM_BATCH_INVARIANT=1`; flags that replace the config of a rotated pack; a BF16 PLE table with a missing or repeated shard.
- **Exit status:** a server whose workers or engine fail while shutting down now exits 1.
- **ThinkingCap-Qwen4-35B-A3B:** its rows for two and four RTX 3090 (TP2×PP2) are marked tested, so setup and `merlin serve` recommend them first, also on machines with three or eight cards.

### 3.0.3.2 fixes

#### NVMe KV cache

- **Replaced weights:** the cache folder now depends on the exact weights files. Replacing them in the same folder no longer brings back the old model's cache, which could give wrong answers. A copied or touched pack starts with an empty cache. Weights replaced while the server is loading are noticed too: the disk cache is then off for that start.
- The first request after a restart now finds its cache; it was computed again although it was on disk.
- A broken extra file in the model folder or a hanging disk no longer stops the start: the disk cache is off for that start.
- A full, failing or read-only cache disk no longer stops the engine: the write is given up and tried again later.
- A save that timed out could store other content under the old session, so that a later request got another prompt's KV. The queued writes are now dropped first.
- Servers that differed only in config overrides, such as a longer context, shared a folder and could give wrong replies.
- A failed or timed-out restore no longer deletes healthy sessions, and a session saved again just after being dropped is no longer lost.
- An unexpected read or write error no longer ends the disk thread without a log line, and a disk read that never returns no longer holds up the cache or the shutdown.
- `--kv-disk-cache-prune` deletes only cache folders, and leaves those of running servers alone. Old caches are now pruned before the space check.

#### KV RAM cache

- With the KV RAM cache full, the engine could stop at an internal check (Qwen4 and other models). We found this in simulation; no user has reported it. No data was lost. 3.0.3.1 has the fault too.
- A request that is preempted and comes back is counted once; the new `readmit_*` counters show the rest. The meaning of several counters changed: see [features](features.md#kv-ram-cache).
- The restore-stall warning also covers a cache that never restored anything, and a restore whose source vanished before the copy now logs a warning.

#### Server start and shutdown

- Ctrl-C or SIGTERM to the whole process group now ends cleanly with code 0, without a fatal traceback.
- The Qwen4 MTP drafter no longer loads its own copy of the embedding table and output head.
- `--engram-config` with `cpu_offload` is accepted again outside the Flash-Next family, and a leftover `VLLM_PLE_CPU_OFFLOAD` no longer stops other models with such a table.

#### Launcher and setup

- **Flash-Next and Swift1.5 accept `--context 917504` again** on four cards. On four RTX 3090 a single request is accepted up to 970,752 tokens (589,824 with DFlash2); tested with a 910,000-token prompt. Answer quality at these lengths was not tested again.
- The start banner names the extra flags that replace a tested value, and names the session count given after `--`.
- An unrecognised Qwen 4 checkpoint served with its own template gets a warning about the parsers.
- The `merlin` command checks all the checkout files it runs before it trusts them.
- Setup's model menu has shorter titles.
- **Setup's printed start command always uses the API key:** it finds the key from any folder and doesn't start the server when the key can't be read. Before, run from another folder with network access on, it started the server without a key.
- Ctrl-D at a question leaves setup, as Ctrl-C does. It had counted as Enter, also at the question before the download.
- Setup explains a wrong card selection, a wrong `--simulate` value, a full disk or a folder name that is too long in one line instead of ending in a Python error.
- `./setup.sh --dry-run` works without internet when `uv` isn't installed.
- `merlin serve` on 8x RTX 3090 keeps peer-to-peer on inside each card pair when only cards of different pipeline stages lack it (`P2P=ipc`); before, it was off for all cards. Calculated, not run on such a machine; `P2P=off` starts as before.
- Setup asks for about 40 GiB of host RAM for the Qwen4-35B-A3B models with the FP8 table instead of 69, and for 59 GiB with the BF16 table (calculated). It had used Flash-Next's minimum.

#### Replies, tool calls and the API

- A `<tool_call>` mentioned while thinking no longer holds up the reasoning stream.
- `/tokenize` uses the same thinking switches and `reasoning_effort` values as chat.
- **Strict tools with a maximum text length are fast again:** near the limit a mask took up to 104 ms, now 0.024 ms (CPU, Flash-Next tokenizer).
- Grammar-constrained output with a drafter now has the same distribution as without one when drafts are trimmed.

#### Speculative drafting and sampling

- With `--enable-batch-sharded-sampling`, a draft whose stored probabilities were lost is rejected instead of being checked against the wrong numbers.
- The check that repairs the recurrent state after drafting is faster for short rows (one RTX 3090, kernel only: 40.9 % less time for one-token rows on average).
- Nemotron Super VL uses faster settings for that check on RTX 30 cards (kernel only: 14.3 to 11.3 us at one request).

#### NemoChonk

- First token of a new long prompt on four RTX 3090: 1.04M tokens 205.8 s instead of 255.6 s, 262K 30.6 s instead of 32.9 s.
- **A100 80 GB:** the four-card pool is about 36.0M tokens (calculated) instead of 38.7M, which could run out of memory; the profiles for 1, 2, 3 and 8 cards use 2 GiB less per card. On four cards with P2P, `W8A16_TRUNK`, `C1_L5`, `PAIR_REDUCE`, `SPLIT_HEAD` and a prefill chunk of 8192 are on by default. The settings come from one user's readings; we have not run them. Thanks to [jstumfoll2](https://github.com/jstumfoll2) for the measurements.
- Four rows now state speeds and KV pools that a user measured on 3.0.3.1 (4 × RTX 3080 20 GB, 8 × 24 GB cards); they stay marked untested by us. Thanks to brandon-nuttall (GitHub #69).

- **NemoChonk starts on RTX 40, A100 and the other sm_80 and sm_89 cards** (A30, CMP 170HX, L40S, RTX 6000 Ada), and so does Ornith 1.5 on its 4 x 48 GB sm_89 profile. Start-up failed there with `persisted autotuning requires qualified CUDA sm_86`. RTX 30, RTX A6000 and A40 cards were not affected. We have not tested these profiles on their own hardware.
- **NemoChonk no longer stops when a reply reaches the context limit.** One request that wrote up to the limit could end the server with an `AssertionError` in `pp_utils.py`. Affected: the default 4 x RTX 3090 profile, and other TP2 x PP2 profiles started with `SPLIT_HEAD=1`.
- **NemoChonk leaves memory free on each card while it serves.** PyTorch gave unused memory back only when an allocation failed, so after prompts of mixed lengths a card could be left with only a few MiB free. It now frees its unused blocks while 200 MiB per card are still free; where that would leave requests too little room, the limit is not set and start-up says so. `MERLIN_NEMOCHONK_MEMORY_CAP=0` turns it off.

#### Container

- **The container image starts every model `merlin serve` knows,** Qwen4-35B-A3B and NemoChonk included (`MERLIN_MODEL=<name>`, see the [container README](../container/README.md)). The newer models have not been run in a built image. A build from a checkout newer than the release tag needs `SOURCE_REF=<that commit's full SHA>`.

#### Hy4 Flash and Qwen4

- On eight RTX 3090 the KV pin is 8.20 GB per card instead of 10.8, which ran out of memory for a user. We have no eight-card machine to test it on. Thanks to brandon-nuttall (GitHub #47).
- Hy4 Flash with the separate index memory pool could wait for ever on a request that cannot fit, or stop the engine.
- The Qwen4 tail graphs, which were off and unfinished, are removed; `MERLIN_QWEN4_TAIL_GRAPH` is named and ignored.

### 3.0.3.2 before you upgrade

- Stop the server and run `git pull && ./setup.sh`. The wheel is new, so setup downloads it again (136 MB). No compiled code changed since 3.0.3.0, only the Python part.
- The first start of an NVMe KV cache begins empty (see above).
- Set `MERLIN_SCRIPT_GUARD=latin` if you rely on the script guard.
- `merlin serve` no longer takes shortened spellings of `--speculative-config` (such as `--speculative-conf`), because it didn't check them. Write the flag in full.

### 3.0.3.2 known limits

- **Muse Glimmer:** tested on 2× and 4× (TP2×PP2) RTX 3090; TP4 untested; other cards calculated; images are scaled to about 3.2 megapixels; video is read as at most 16 pictures per clip, without sound, one clip per request; the KV RAM cache is not offered on the TP4 profile or on other cards; `--swarm` is not offered on Muse Glimmer yet; the KV disk cache is not available. A follow-up that changes text far before the end of the earlier prompt is read again in full.
- **Inkling 2 Mini with 24 agents still pauses;** that work is not in this release.
- `--ple-store disk`, `--kv-ram-cache`, `--kv-disk-cache` and `--swarm` stay experimental and off by default.
- **`--kv-disk-cache` after a restart:** a prompt is restored from disk only if it repeats or continues an earlier prompt; another question about the same text is computed again.
- **`--kv-disk-cache` with a disk limit smaller than the RAM cache:** the engine can keep writing after the last request and shut down late. Give the disk more room than the RAM cache. 3.0.3.1 has the same limit.
- Moved to a later release: the NVMe KV cache's fused restore and compaction, and the quantised GDN packs for Qwen4.

### 3.0.3.2 credits

- [Meta](https://huggingface.co/meta-models): Muse Glimmer 1.5 30B and its DFlash2 drafter (Apache-2.0).
- Muse Glimmer: The switches for uniform verify, adaptive width, suffix drafts and the chunked prefill all-reduce follow [brandon-nuttall](https://github.com/brandon-nuttall)'s GitHub #66.
- vLLM upstream: ported fixes, including vLLM #72846 (Apache-2.0, attribution in the source files).

## Merlin 3.0.3.1

Released 2026-12-21. Engine: vLLM 0.35.0. Tag `merlin-v3.0.3.1`. Wheel and sha256: [`release/merlin-wheel.sha256`](../release/merlin-wheel.sha256).

Bench cards: [3.0.3.1](../benchmarks/2026-12-21/README.md).
Model pages: [NemoChonk Nano 95B-A7B](../models/nemochonk/README.md) · [ThinkingCap-Qwen4-35B-A3B](../models/qwen4-35b-a3b-thinkingcap/README.md).

### 3.0.3.1 highlights

- **NemoChonk Nano 95B-A7B (new):** four RTX 3090 with vision, MTP and a 1M context.
- **PLE table in RAM by default** on every model that has one.
- **Lookup drafts on by default** on the Qwen4-35B-A3B lanes.
- **Long Qwen4-35B-A3B prompts start about 8 % sooner on two RTX 3090** (DFlash2).
- **Plain Hugging Face BF16 Qwen4 folders serve with FP8 KV.**
- **Setup builds FlashInfer's GPU modules while the model downloads.**

### 3.0.3.1 new

- **Switching a Qwen4 pack between its FP8 and BF16 PLE table** (`--ple`) builds the other variant next to the installed one: identical files are hard-linked (copied across filesystems) and only the differing files are downloaded, about 41 GB instead of 66 GB for BF16 and 21 GB instead of 45 GB for FP8; `--reuse-from DIR` names the source, `--no-reuse` downloads the full pack.
- **ThinkingCap-Qwen4-35B-A3B on Hugging Face:** setup downloads it at pinned revisions (FP8 PLE on `main`, BF16 PLE on `ple-bf16`).
- **Docs:** one page per job (`docs/SETUP.md`, `docs/how-to-serve.md`, `docs/features.md`, `docs/merlin/hardware-matrix.md` with the generated `docs/merlin/hardware-profiles.md`) and one README per model.

- **Lookup drafts** (`MERLIN_SPEC_LOOKUP`): on for the Qwen4-35B-A3B lanes with DFlash2 or MTP, replacing the earlier suffix drafting under DFlash2; off elsewhere. `=0` turns it off.
- **Plain Hugging Face BF16 Qwen4-35B-A3B and Qwen4-35B-A3B-abliterated** serve with FP8 KV using the scales tables shipped in the tree; a folder's own scales still take precedence.
- **NemoChonk installs with one command:** `./setup.sh --model nemochonk` (also in the menu) downloads Mistral's checkpoint at the tested revision, checks every file against `models/nemochonk/checkpoint.sha256` and starts the server; `merlin pull nemochonk` and `merlin verify <dir> --checkpoint nemochonk` work too.
- **Quality statistics tool** in `tools/merlin/eval/`: builds a held-out corpus and scores paired top-1 and KLD verdicts.

#### 3.0.3.1 new flags and environment variables

| Name | Where | Default | What it does |
|---|---|---|---|
| `MERLIN_DFLASH_PREFILL_WINDOW` | engine, launcher | **on** | Skips DFlash/DFlash2 drafter work on long-prompt rows that no draft step or prefix-cache entry can read; `=0` turns it off. |
| `MERLIN_QWEN4_TAIL_GRAPH` | engine | **off** | Not finished, leave it off: it does not handle lookup drafts correctly. Planned for 3.0.3.2. |
| 12 Inkling 2 Mini KV RAM cache switches | engine, launcher | **on** for Inkling 2 Mini when the KV RAM cache is on | Cheaper cache bookkeeping per step. The list is on the [Inkling page](../models/inkling2-mini/README.md). |
| `MERLIN_SPEC_LOOKUP` | engine, launcher | engine **off**; **on** for Qwen4-35B-A3B lanes with DFlash2 or MTP | Per-step lookup drafts. Needs exact rejection sampling; refused with the suffix-draft switches and Inkling lookup modes. |
| `MERLIN_SPEC_LOOKUP_MAX_BATCH` | engine, launcher | `2` | Without a drafter, lookup proposes only up to this many requests per step. |
| `MERLIN_QWEN4_QSA_GROUPED_LOGICAL_ORDER` | engine, launcher | **on** | Orders grouped sparse prefill by position in the prompt; `=0` restores the old order. |
| `VLLM_HOST_EMBED_TABLE` | engine (Qwen4) | **on** (was launcher-only) | Qwen4 token embeddings in host RAM, also under plain `vllm serve`; `=0` opts out. |
| `MERLIN_QWEN4_HCSP_PREFILL` | engine, launcher | **on** for the 2 x RTX 3090 Qwen4-35B-A3B profiles with DFlash2 | Splits long prompt steps over both cards; `=0` turns it off. |
| `MERLIN_QWEN4_HCSP_PREFILL_MIN_TOKENS` | engine, launcher | `2048` | Smallest prompt step that is split. |
| `MERLIN_QWEN4_GDN_W8_SMALLM` | engine (Qwen4) | **off** | Small-M W8A16 GDN kernel (GitHub #18), for the quantised GDN packs planned for 3.0.3.2. |
| `MERLIN_QWEN4_HC_SM8X_DOWN` | engine, launcher | **off** | Opt-in Qwen4 decode kernel (vLLM #72080); see Known limits. |
| `MERLIN_QWEN4_HC_SM8X_SMALL_M` | engine, launcher | **off** | Opt-in Qwen4 decode kernel (vLLM #72822); see Known limits. |
| `--no-prebuild` | `./setup.sh` | prebuild **on** | Skips the background FlashInfer GPU module build; the first start then builds them itself, as in 3.0.3.0. |

### 3.0.3.1 new lane

- **NemoChonk Nano 95B-A7B** (Mistral 5): four RTX 3090 with vision, MTP and a 1M context, 170 tok/s for one request and 632 for eight. See the [NemoChonk page](../models/nemochonk/README.md).
- **NemoChonk KV RAM cache** (`--kv-ram-cache`): experimental and off by default, on the default four-card profile only. See the [NemoChonk page](../models/nemochonk/README.md#kv-ram-cache).
- **ThinkingCap-Qwen4-35B-A3B (`qwen4-35b-a3b-thinkingcap`), new.** BottleCap AI's fine-tune in our [rotated pack](https://huggingface.co/halt95/ThinkingCap-Qwen4-35B-A3B-W4A16-Merlin), with the FP8 or the BF16 PLE table. It uses the same profiles and KV pins as Qwen4-35B-A3B. Install it with `./setup.sh --model qwen4-35b-a3b-thinkingcap`.

### 3.0.3.1 changed defaults and behaviour

- **PLE table in RAM by default.** Setup asks again instead of keeping a saved disk choice (`--yes` takes RAM); `merlin serve` warns whenever `--ple-store disk` is on.
- **Long Qwen4-35B-A3B prompts start about 8 % sooner on two RTX 3090 with DFlash2** (8.1 % at 32K, 8.5 % at 131K uncached): long prompt steps are split over both cards. Not used on four cards, with MTP or with `--swarm`; `MERLIN_QWEN4_HCSP_PREFILL=0` turns it off.
- **DFlash and DFlash2 skip drafter work on long prompts** that no later step can read. Generated tokens are unchanged.
- **Inkling 2 Mini `--swarm` with 24 agents runs to the end on two RTX 3090**, with pauses (see Known limits); 3.0.3.0 stalled there.
- **Qwen4 token embeddings stay in host RAM** under plain `vllm serve` too (`VLLM_HOST_EMBED_TABLE=0` opts out).
- **Swift1.5 and Swift1.5-Huihui follow the Flash-Next profiles:** six more setups (untested) and optional BF16 KV. `merlin serve` now picks 8 cards instead of 4 on 8 x RTX 3090 without P2P and on 8 x A10/A10G, and 4 instead of 2 on CMP 170HX; `--profile` keeps the old layout.
- **KV pins:** the community RTX 3080 20 GB and 8 x RTX 3090 rows are re-fitted from brandon-nuttall's measurements (GitHub #43, GitHub #44); every round-byte pin is rounded down to whole KV blocks, with no change to any pool or fit. See the [hardware matrix](merlin/hardware-matrix.md).
- **Checks before a start:** `merlin serve` verifies a copied or hand-downloaded checkpoint folder against its checksums once, refuses quantised checkpoints without scale tensors, and checks a rotated pack's provenance (exit 78 if its ledger has no `QUANT-NOTE.json`).
- **`merlin serve <folder>` tells the vanilla and abliterated Qwen4 packs apart** by their files and warns when it cannot; give the model name first to override.
- **Setup builds FlashInfer's GPU modules in the background** while the model downloads, and the server starts without waiting for them; the first start uses each module as it finishes. `./setup.sh --no-prebuild` skips it.

### 3.0.3.1 fixes

- **`merlin doctor` checks the model you installed** instead of Flash-Next; `--model` accepts every model setup offers, including Qwen4; `--simulate` ignores `CUDA_VISIBLE_DEVICES`.
- **Qwen4 start-up prepares its long-prompt and mixed-step kernels**, so no kernel compiles while serving after a fresh install (two RTX 3090, default pack: 8 to 0 with DFlash2, 4 to 0 with MTP).
- **Qwen4 PLE offload crash** on the six `MERLIN_QWEN4_PLE_GPU_READY` rows (present in 3.0.3.0).
- **Qwen4 long-prompt replies no longer depend on earlier requests' KV placement** (`MERLIN_QWEN4_QSA_GROUPED_LOGICAL_ORDER`).
- **Qwen4-35B-A3B KV RAM cache on four RTX 3090 with DFlash2** now saves and restores long prompts (131K documents: 1.5 to 1.8 s instead of 11.0 to 11.5 s).
- **Worker cleanup:** a failed, stopped or killed `merlin serve` no longer leaves worker processes behind, and a failed start with an out-of-memory error prints the next lower memory setting.
- **DFlash2 draft-logits cache:** a write race at temperature above 0 (never seen in practice).
- **Inkling 2 Mini short-conv prefix-cache hits** (port of vLLM #70473).
- **RecoverSSM first-request crash** on `KV_BYTES=auto` starts with MTP.
- **PLE offload worker log spam** and **`tools/qsa_calibrate.py`** on pipeline-parallel boots.
- **`merlin serve` exits 1 when the server stops on its own with code 0**, so `Restart=on-failure` restarts it; a stop you ask for keeps its code (GitHub #65).
- **Lookup drafts:** less per-step host work on drafter steps, prompts are indexed on steps that draft nothing, and DFlash2 keeps its drafter on a match not yet checked.

### 3.0.3.1 before you upgrade

- Stop the server and run `git pull && ./setup.sh`. The wheel is new, so setup downloads it again (about 136 MB). No compiled code changed since 3.0.3.0, only the Python part.
- **A saved PLE-on-disk choice is not kept.** The FP8 table needs about 48 GiB of extra host RAM on Flash-Next and about 19 GiB on Qwen4-35B-A3B; pass `--ple-store disk` to stay on disk.
- **Qwen4-35B-A3B replies to long prompts can differ from 3.0.3.0** (prefill order); `MERLIN_QWEN4_QSA_GROUPED_LOGICAL_ORDER=0` restores the old order.
- **The first start of a copied or hand-downloaded checkpoint folder takes longer:** it is hashed once (minutes on NVMe).
- **`./setup.sh` also builds FlashInfer's GPU modules in the background**; it does not delay the start. `--no-prebuild` skips this.

### Known limits in 3.0.3.1

- `--ple-store disk`, `--kv-ram-cache`, `--kv-disk-cache` and `--swarm` stay experimental and off by default. The NVMe KV cache's fused restore and compaction move to 3.0.3.2 (the 3.0.3.0 notes listed them for 3.0.3.1).
- **Qwen4-35B-A3B on two RTX 3090 with eight requests:** the long-prompt split costs a little decode speed. Against 3.0.3.0 on the release build, eight requests sent together get their first token 9 % sooner and finish each batch of eight 4.9 % sooner, while decoding is 1.2 % lower on our test prompts (interval -2.3 to 0.0 %) and not lower on real texts (2.777 against 2.720 tokens per step); one request is 0.8 % lower on the test prompts. `MERLIN_QWEN4_HCSP_PREFILL=0` turns the split off, which is level with 3.0.3.0.
- **Qwen4-35B-A3B KV RAM cache** helps only when it is larger than the GPU pool (on four cards that takes about 132g, [how to size it](features.md#kv-ram-cache)); short prompts whose restore point lies past their end are not saved.
- **Qwen4-35B-A3B replies at temperature 0 can differ between server starts when several requests run at once**, as on 3.0.3.0. One request at a time is repeatable.
- **Off-by-default Qwen4 decode kernels** (`MERLIN_QWEN4_HC_SM8X_DOWN`, `MERLIN_QWEN4_HC_SM8X_SMALL_M`): about 1.7 % faster per step in our test, but replies change slightly and quality was not measured.
- **KV pins from engine replay only** for the 8-card octo, `sm89` and Swift quad rows; the 20 GB pins were checked on 24 GB cards limited to 20 GB, not on real 20 GB cards.
- **Inkling 2 Mini `--swarm` with 24 agents pauses:** 39 of 2,676 steps took 1 s or longer in our test (longest 1.64 s).
- **NemoChonk:** first token of an uncached 1M prompt after 256 s (about 4,100 tok/s, against about 7,900 at 262K); `ADAPTIVE_MTP=1` is refused on profiles with pipeline stages; the KV RAM cache never saves prompts up to 1,792 tokens and is lightly tested under a full pool; several switches ship off (list on the [NemoChonk page](../models/nemochonk/README.md)).
- **Setup asks for too much host RAM for Qwen4-35B-A3B** (the Flash-Next minimum). If it refuses, use `merlin pull` and `merlin serve`, or `--ple-store disk`. Fix planned for 3.0.3.2.
- **The container image starts only the five older models**; install Qwen4-35B-A3B, NemoChonk and the others without it.
- **Cleaning up after a GPU process crash** is covered by CPU tests only.

### 3.0.3.1 credits

- [brandon-nuttall](https://github.com/brandon-nuttall): GitHub #43 and GitHub #44 (20 GB RTX 3080 and 8 x RTX 3090 octo measurements and bench cards).
- [Mistral AI](https://huggingface.co/mistralai): NemoChonk Nano 95B-A7B Preview (Mistral 5 Ecosystem Open-Weight License, a modified MIT licence).
- [BottleCap AI](https://huggingface.co/bottlecapai): ThinkingCap-Qwen4-35B-A3B (Apache-2.0).
- [forlayo](https://github.com/forlayo): GitHub #18 (small-M W8A16 GDN GEMM kernel, shipped off by default).
- vLLM upstream: ported fixes including vLLM #70473 (Apache-2.0, attribution in the source files).

## Merlin 3.0.3.0

Released 2026-12-15. Engine: vLLM 0.35.0 (was 0.33.0). Tag `merlin-v3.0.3.0`. Wheel and sha256: [`release/merlin-wheel.sha256`](../release/merlin-wheel.sha256).

Bench cards: [Qwen4-35B-A3B and Qwen4-35B-A3B-abliterated](../benchmarks/2026-12-14/README.md). Details: [Qwen4 page](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/docs/merlin/qwen4.md) · [Qwen4-35B-A3B-abliterated page](../models/qwen4-35b-a3b-abliterated/README.md) · [Hy4 Flash page](../models/hy4flash/README.md) · [NVMe KV cache](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/docs/merlin/kv-disk-cache.md) · [0.35 install guide](../release/install-0.35.md).

### 3.0.3.0 highlights

- Rebased onto vLLM 0.35.0 (FlashInfer 0.7.6.post1, torch 2.14.0, CUDA 13.0); every lane ported. Against the 3.0.2.5 card on 4 x RTX 3090: Qwen4 eight streams at 4K +0.8 %, one stream +1.3 % (2 x: -3.3 % and -1.3 %), Hy4 Flash 24.33 ms per step against 24.38, Qwen3.8-27B one stream -1.9 % pooled. Greedy output can differ from 3.0.2.5 on every lane. [Release bench](#3030-release-bench).
- **Qwen4-35B-A3B: the default pack is now the rotated pack.** Long-context KLD to BF16 x0.83 at 32K and x0.86 at 131K against the previous pack, speed at parity (paired A/B: DFlash2 one stream +0.66 %, 95 % lower bound -1.51 %; [card section 10](../benchmarks/2026-12-14/Qwen4-35B-A3B-BENCH-CARD.md#10-pooled-ab-against-the-previous-pack)). The previous pack stays on the Hub for rollback; `--ple bf16` selects the BF16-PLE build. [Qwen4 page](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/docs/merlin/qwen4.md).
- **Qwen4-35B-A3B-abliterated ships** ([huihui-ai](https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated), rotated pack, Apache-2.0): 274.2 tok/s one stream and 941.1 at 8 streams on 2 x RTX 3090 DFlash2 (the figures are not comparable with the default pack's 271.3 and 1,060.4 on its card; the same-day ABBA A/B against the default pack, run back to back on the same cards, reads -3.7 % at one stream and -4.6 % at 8 streams). [Model page](../models/qwen4-35b-a3b-abliterated/README.md).
- **The script guard is on by default**: CJK, Hiragana, Katakana and Hangul tokens are masked on every serve row.
- **Qwen4-35B-A3B runs DFlash2 on every row**, 24 concurrent requests by default on the tested 2x and quad P2P rows (32 under `--swarm`; the quad no-P2P PP4 row defaults to 32), whole-block KV pins (below); 1M-token time to first token 149.5 s on 2 x and 79.8 s on 4 x (the [bench card](../benchmarks/2026-12-14/Qwen4-35B-A3B-BENCH-CARD.md)).
- **Flash-Next on 4 x RTX 3090: DFlash2 `--swarm`** (opt-in, GitHub #51, brandon-nuttall): eight streams at 4K +36.2 %, one stream -5.0 % against MTP (the `--swarm` arm). **NVMe KV cache** (experimental, off by default; [guide](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/docs/merlin/kv-disk-cache.md)): after a restart a 262K-token prompt came back from disk in 1.13 s to first token against 32.98 s recomputed.

### Qwen4-35B-A3B KV pins in 3.0.3.0

Every pin is a whole number of KV blocks (bytes per card = blocks x block bytes, checked exactly); the pools are what the engine reports at boot on the reference 4x RTX 3090 host, and the image floor on each row held the 524 MiB bar. For comparison, 3.0.2.5 read 4,893,354 tokens on the quad (8 seats) and 1,596,516 on the 2x (10 seats); at 24 seats the extra decode rows and graphs take part of that memory. The base profile and its `-abliterated` clone carry the same pins. The TP4 pins were checked on the release build on 2026-12-15 (boot fit and image free-memory floor: TP4 DFlash2 610 MiB and TP4 MTP 538 MiB against the 524 MiB bar); their pools are the engine replay's at the pin.

| Row | Lane | Pin (bytes per card) | Blocks | Pool (tokens) |
|---|---|---|---|---|
| `fn-qwen4-35b-quad-3090` | DFlash2 | 15,061,745,664 | 1,197 | 4,644,803 |
| `fn-qwen4-35b-quad-3090` | MTP | 16,151,740,416 | 1,141 | 4,510,855 |
| `fn-qwen4-35b-quad-3090-tp4` | DFlash2 | 14,745,600,000 | 625 | 2,432,384 |
| `fn-qwen4-35b-quad-3090-tp4` | MTP | 15,389,687,808 | 593 | 2,342,479 |
| `fn-qwen4-35b-2x3090` | DFlash2 | 8,965,324,800 | 380 | 1,477,361 |
| `fn-qwen4-35b-2x3090` | MTP | 9,446,621,184 | 364 | 1,436,351 |
| `fn-qwen4-35b-2x3090` | DFlash2 `--swarm`, 32 seats | 8,965,324,800 | 380 | 1,482,874 |
| `fn-qwen4-35b-quad-20g-sm86` | DFlash2 (20 GB emulation) | 11,878,268,928 | 944 | 3,662,248 |
| `fn-qwen4-35b-2x20g-sm86` | DFlash2 (20 GB emulation) | 5,402,787,840 | 229 | 776,218 |

Every other Qwen4 KV pin (both lanes, all rows and the abliterated mirrors) was rounded down to a whole number of its binding worker's KV blocks on 2026-12-15 (by at most one block, under 35 MiB per card). The engine replay gives the same block counts, pools and fits as before at every one of them, so no pool changed. On cards that report less VRAM than the class (A10, A10G, L4), the lowered DFlash2 pin is now also rounded down to whole blocks and its note shows the DFlash2 pool.

- `fn-qwen4-35b-2x20g-sm86` fits two 262K requests at its pin (it fitted three at the earlier 241-block pin). The registry claims follow the engine replay.
- The 24 GB mirror rows (`quad-24g-sm89`, `quad-24g-sm80`, their TP4 rows, `2x24g-sm89` and `sm80-24g-x2-tp2`) take their source row's DFlash2 pin, including the two TP4 mirror rows, which take the checked TP4 pin (625 blocks) as accounting rows. Their MTP pins and the 20 GB mirror rows are unchanged.
- The registry now accepts a swarm pin equal to the DFlash2 pin (it had to be strictly below).
- The quad `--swarm` pin (14,118,027,264 B, 1,122 blocks, pool 4,386,021 tokens) was checked at 32 seats on 2026-12-14 on the rotated pack and the abliterated pack: 32 of 32 concurrent requests served, image free-memory floors 2,276 and 2,280 MiB against the 524 MiB bar. The 32-seat MTP tier is untested and keeps its earlier pins (quad 15,146,680,320 B, 1,070 blocks, pool 4,229,916 tokens; 2x 8,304,721,920 B, 320 blocks, pool 1,262,248). The no-P2P quad rows keep their earlier pins on purpose; their DFlash2 `--swarm` pin (the same 14,118,027,264 B) was checked on 2026-12-15 on the release build without P2P: 32 seats, 8 MP image floor 2,506 MiB against the 524 MiB bar, 32 of 32 streams decoded.
- Hy4 Flash: the opt-in 16-seat row `hy4flash-quad-3090-seats16` pins 1,599,842,304 B (6,351 blocks of 251,904 B, pool 609,398 tokens, fits 4 x 131K or 2 x 262K); a 262K request was served at a free-memory floor of 604 MiB and 16 concurrent requests decoded 129.98 tok/s in total. It stays opt-in and untested; the 8-seat row stays the default.

### 3.0.3.0 release bench

Qwen4-35B-A3B cells are those of the [3.0.3.0 bench cards](../benchmarks/2026-12-14/README.md) (release build, 220 W, P2P, shipped defaults). The other lanes were measured on an earlier, serving-equivalent build. "8 streams" is the summed decode of eight concurrent 4K requests. One-stream cells move several percent with the text, so pack parity rests on the pooled A/B.

Qwen4-35B-A3B, default rotated pack (KV pool at the shipped pins):

| Layout | Drafter | 1 stream, 4K (tok/s) | 1 stream, 32K (tok/s) | 8 streams, 4K (tok/s) | Cold first token, 32K | Cold first token, 131K | KV pool (tokens) |
|---|---|---|---|---|---|---|---|
| 4 x RTX 3090 | DFlash2 | 284.2 | 302.2 | 1,192.4 | 2.056 s | 8.072 s | 4,644,803 |
| 4 x RTX 3090 | MTP | 227.1 | 253.2† | 726.5 | 2.659 s | 10.010 s† | 4,510,855 |
| 2 x RTX 3090 | DFlash2 | 271.3 | 263.1 | 1,060.4 | 3.447 s | 14.853 s | 1,477,361 |
| 2 x RTX 3090 | MTP | 215.7 | 243.2† | 682.2 | 4.131 s | 17.959 s† | 1,436,351 |

† Measured on 2026-12-14 on the pre-release build; not repeated on the release build.

- Against the 3.0.2.5 card (its own pack, KV pin and vLLM 0.33), 4 x DFlash2: 4K 284.2 against 280.5 (+1.3 %), 32K 302.2 against 273.6 (+10.5 %), 8 streams 1,192.4 against 1,182.4 (+0.8 %), cold 32K first token 2.056 s against 2.15 s. 2 x: 4K 271.3 against 274.8 (-1.3 %), 32K 263.1 against 256.8 (+2.5 %), 8 streams 1,060.4 against 1,096.9 (-3.3 %), cold 32K first token 3.447 s against 3.60 s.
- Against the previous pack (pre-release build, 2 x DFlash2: 254.6 tok/s at 4K, 258.7 at 32K, 1,063.9 at 8 streams, cold first token 3.418 s at 32K and 14.729 s at 131K): +6.6 %, +1.7 %, -0.3 %, +0.8 % and +0.8 %; see the pooled A/B in [card section 10](../benchmarks/2026-12-14/Qwen4-35B-A3B-BENCH-CARD.md#10-pooled-ab-against-the-previous-pack).
- Flash-Next (MTP, 4 x): 170.7 tok/s one stream at 4K, 493.8 with 8 streams, cold 32K first token 4.53 s, KV pool 886,980 tokens.
- Hy4 Flash (4 x): decode step 24.33 ms against 24.38 ms (0.2 % faster, inside the 0.6 % spread between repeat runs), output tokens identical.
- Qwen3.8-27B (2 x, MTP): one stream at 4K 226.2 tok/s against 235.0 (-3.7 % median of six requests, -1.9 % pooled: acceptance -1.1 %, step +0.15 ms), 8 streams 680.1 against 681.7 (-0.2 %); KV pool 817,926 tokens against 826,689.
- A 2 x 20 GB emulation of `fn-qwen4-35b-2x20g-sm86` booted at its earlier 218-block pin: pool 738,769 tokens, one 262K request admitted (real 20 GB cards not run).

### 3.0.3.0 new

- Qwen4 DFlash2 on every row and GPU class; `--spec mtp` selects MTP. Rows on hardware not run here are labelled untested. Per-row checks: [Qwen4 page](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/docs/merlin/qwen4.md).
- Flash-Next `--spec dflash2 --swarm` on `fn-quad-3090`: pin 3,628,072,960 B (173 blocks), pool 495,480 tokens, 12 GiB KV RAM cache per rank; the arm without `--swarm`: one stream -4.5 % and eight streams at 4K +33.8 % against MTP (the `--swarm` arm is -5.0 % and +36.2 %, above); GSM8K-50 equal (49 of 50).
- On by default on the Qwen4 RTX 3090 DFlash2 rows (GitHub #50, brandon-nuttall; quad one stream at 4K +5.6 %, two cards +2.5 %, tokens identical): the DFlash2 split-KV kernel and sm_86 draft linears (2 x, quad and TP4), the four-card draft head (the quad TP2 x PP2 row only), and three more switches listed in [Qwen4 options](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/docs/merlin/qwen4-options.md). Opt-in switches are there too.
- NVMe KV cache (experimental): `merlin serve --kv-ram-cache 64g --kv-disk-cache 400g --kv-disk-dir /mnt/nvme/kv`; fused restore and recurrent-state compaction arrive in 3.0.3.1. A tier failure logs an ERROR and serves from the RAM cache.
- NUMA hosts: with `numactl` installed and more than one node, the engine runs under `numactl --interleave=all` (community 2 x A30 run: +2 to +7 % decode, GitHub #56, privat). A refused configuration exits 78 (GitHub #58, alan-hatch); add `RestartPreventExitStatus=78` to a systemd unit.
- Tool calls: Qwen4 ends a call only on control tokens, so a literal `</function><function=...>` in an argument no longer splits it.
- Ports: upstream vLLM #72920, #72894, #73831, #72877, #72524; community ports from [brandon-nuttall](https://github.com/brandon-nuttall).

#### 3.0.3.0 new flags and environment variables

Qwen4 switches, with defaults and measurements: [Qwen4 options](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/docs/merlin/qwen4-options.md). NVMe KV cache flags: [guide](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/docs/merlin/kv-disk-cache.md).

| Name | Where | Default | What it does |
|---|---|---|---|
| `--kv-disk-cache`, `--kv-disk-dir`, `--kv-disk-persist`, `--kv-disk-mode`, `--kv-disk-write-budget`, `--kv-disk-write-rate-max`, `--kv-disk-cache-prune`, `--kv-disk-probe`, `--kv-disk-assume-nvme` | `merlin serve`, setup | off | NVMe KV cache; needs `--kv-ram-cache`. |
| `MERLIN_KV_DISK_TIER__FUSED*`, `MERLIN_KV_DISK_TIER__COMPACT*` | engine | off | Not in 3.0.3.0 (arrive in 3.0.3.1); the launcher and engine refuse them, only `=0` passes. |
| `--spec dflash2 --swarm` | `fn-quad-3090`; every Qwen4-35B-A3B row with a swarm cap (`fn-qwen4-35b-2x3090`, `fn-qwen4-35b-quad-3090`, `fn-qwen4-35b-quad-3090-nop2p`, and their abliterated rows) | off | DFlash2 under the swarm cap: Flash-Next 24 seats, Qwen4-35B-A3B 32 seats. Tested on the 2x and quad P2P rows, and on the quad no-P2P rows (checked 2026-12-15 on the release build without P2P: 32 seats, 32 of 32 streams). Rows without a swarm cap refuse `--swarm` under either drafter. |
| `MERLIN_NUMA_INTERLEAVE` | launcher | auto | `0` never wraps the engine in `numactl`; `1` forces it. |
| `MERLIN_SCRIPT_GUARD`, `merlin_script`, `merlin_script_scope` | engine, launcher, per request | **latin** (was off) | `MERLIN_SCRIPT_GUARD=off` for the server; `merlin_script: "off"` in `vllm_xargs` for one request; `merlin_script_scope: "content"` masks only the answer. |
| `MERLIN_SPEC_JIT_NOSPEC` | engine | **on** | Speculative-decode Triton kernels compile once at warm-up; tokens unchanged. |
| `MERLIN_QWEN4_PLE_GPU_READY`, `MERLIN_SM86_SKINNY_GEMM`, `MERLIN_QWEN4_HC_PREFILL_FUSED`, `MERLIN_QWEN4_QSA_V_HEADROOM` | engine | **on** (`MERLIN_SM86_SKINNY_GEMM` and `MERLIN_QWEN4_HC_PREFILL_FUSED`: the 2 x and quad TP2 x PP2 3090 rows; `MERLIN_QWEN4_PLE_GPU_READY`: those and TP4; `MERLIN_QWEN4_QSA_V_HEADROOM`: see [Qwen4 options](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/docs/merlin/qwen4-options.md)) | `=0` turns each off. |
| `MERLIN_QWEN4_SPARSE_VERIFY_LOGITS`, `MERLIN_KV_TIER_INKLING_ANSWER_UNITS`, `MERLIN_QWEN4_QSA_INDEXER_FUSED_TOPK`, `MERLIN_HY4_OCC_KERNELS`, `MERLIN_QWEN4_PLE_CONV_NOSPEC`, `MERLIN_CAUSAL_CONV1D_NOSPEC`, `AUTO_TOPO=1`, `MERLIN_PCIE_IPC_TUNE_BUS_IDS=1`, `MERLIN_QWEN35_EAGER=1` | engine | off | Opt-in; not part of a release gate. |
| `vllm:merlin_kv_disk_*` | `/metrics` | | [Disk tier metrics](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/docs/merlin/kv-disk-cache.md#metrics). |

### 3.0.3.0 changed defaults and behaviour

- **The script guard is on by default** on every serve row: -0.2 % at one stream and -0.8 % at eight on Qwen4 2 x RTX 3090; at temperature 0 the output of prompts with no CJK is token-identical (256 of 256). Plain `vllm serve` keeps the engine's default (off) unless you export `MERLIN_SCRIPT_GUARD=latin`.
- Qwen4-35B-A3B: DFlash2 default, 24 seats (32 under `--swarm`) and whole-block KV pins on RTX 3090 (pools differ from 3.0.2.5); the QSA indexer split, grouped-row QSA prefill kernel, V headroom and `MERLIN_SPEC_JIT_NOSPEC` (GitHub #26, brandon-nuttall) on.
- Qwen4-35B-A3B: the 16-seat 262K quad row is removed; the default quad row serves 24 seats at 1M.
- Qwen4-35B-A3B: the TP4 + expert-parallelism quad row is removed; TP4 is the faster single-stream layout.
- vLLM 0.35 has no `--mamba-cache-mode` and no EAGLE block drop (`MERLIN_DFLASH_NO_BLOCK_DROP` does nothing). A chat request with no tools keeps tool-call markup as literal text on the Qwen and Flash-Next lanes; `stop_token_ids` accepts at most 128 ids.
- Flash-Next on 4 x RTX 3090 prints `GPU KV cache size: 886,980 tokens` (3.0.2.5: 924,993). The KV pool is unchanged (247 usable blocks); vLLM 0.35 reserves one prefill-checkpoint block per GDN group per request, so 3.38 full 262K sessions fit at once instead of 3.53. Shorter requests are unaffected. Inkling 2 Mini output changes by design.

### 3.0.3.0 fixes

- RadixArk's Qwen4 DFlash2 drafter is Apache-2.0 since 2026-12-07 (3.0.2.5 said no licence was stated).
- Qwen4 DFlash2 on PP4 rows no longer dies in the profile run; Qwen4 on 2 x RTX 3090 boots past two Triton kernels with a comment between decorators.
- Flash-Next quad warm boots; the four-card draft head keeps the split ladder on vLLM 0.35.
- Registry KV pool figures come from an engine replay and reproduce every measured pool exactly.
- Inkling 2 Mini: in 3.0.2.x its loop ran with all-zero message queries; 3.0.3.0 computes the model as defined, so outputs differ. No 3.0.2.x patch.
- vLLM 0.35 ports (Hy4 Flash, Qwen4, Inkling 2 Mini, Qwen3.8-27B); RTX 3080 MoE configs (GitHub #29, brandon-nuttall); KV RAM cache restore-unit floors follow the drafter (GitHub #49, brandon-nuttall); `P2P=on|off` honoured with `--profile`.

### 3.0.3.0 before you upgrade

- Run `./setup.sh` again: it installs vLLM 0.35.0, torch 2.14.0 and FlashInfer 0.7.6.post1 from `release/requirements-0.35.lock`. The 3.0.2.5 wheel cannot be used with this release.
- Run `merlin pull qwen4-35b-a3b` once: a copy of the 2026-12-04 pack fails `merlin verify`. The rotated pack serves on the Marlin MoE path at tensor parallel 4 or lower, without LoRA or host expert offload.
- Unset `MERLIN_DFLASH_NO_BLOCK_DROP` and drop `--mamba-cache-mode` from your own `vllm serve` commands. Each changed default above has an opt-out.

### Known limits in 3.0.3.0

- **Inkling 2 Mini `--swarm` has a host-tier step-time and stall limitation.** It ships as qualified in 3.0.2.5 (8 sessions, 24 with `--swarm` on the two- and four-card 3090 rows). `--swarm` was tested on four cards and stalled on two; with the host KV tier on, step time in the 24-session test is well above the tier-off step time. Fix planned for 3.0.3.1. Without `--swarm` nothing changes.
- Flash-Next DFlash2 `--swarm` costs about 5 % at one stream; use it for eight or more. Qwen3.8-27B on 2 x RTX 3090 decodes one stream about 2 % slower than 3.0.2.5; eight streams are unchanged.
- NVMe KV cache, `--kv-ram-cache`, `--swarm` and `--ple-store disk` are experimental and off by default. `--kv-disk-cache` is refused on Super VL, without `--kv-ram-cache`, and on a network, tmpfs, ramfs or overlay folder.
- Qwen4 limits (seat checks, refused configurations, the abliterated 1M needle): [Qwen4 page](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/docs/merlin/qwen4.md#known-limits).

### 3.0.3.0 credits

- [brandon-nuttall](https://github.com/brandon-nuttall): GitHub #29, #20, #26, #27, #34, #35, #40, #50, #49 and #51. [mwpastore](https://github.com/mwpastore): the Qwen4 2 x RTX 3090 boot report and fix.
- [privat](https://github.com/privat): GitHub #56, the 2 x A30 `numactl` measurement. [alan-hatch](https://github.com/alan-hatch): GitHub #58, the exit-78 code, cold-expert offload and the 20 GB DFlash2 geometry.
- [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2): the DFlash2 drafter. [huihui-ai](https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated): the abliterated checkpoint. vLLM upstream: the ported changes (Apache-2.0, attribution in the source files).

## Merlin 3.0.2.5

Released 2026-12-07. Engine: vLLM 0.33.0. Tag `merlin-v3.0.2.5`. Wheel and sha256: [`release/merlin-wheel.sha256`](../release/merlin-wheel.sha256).

Details: [Qwen4 page](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/docs/merlin/qwen4.md) · [Qwen4 bench card](../benchmarks/2026-12-06/Qwen4-35B-A3B-BENCH-CARD.md) · [Hy4 Flash page](../models/hy4flash/README.md).

### 3.0.2.5 highlights

Figures in brackets: the 3.0.2.4 build measured the same way in the same session.

- Qwen4-35B-A3B on 2× RTX 3090: DFlash2 by default; 275 tok/s one stream (173), 1,097 tok/s at 8 streams (564).
- Qwen4-35B-A3B on 4× RTX 3090: 281 tok/s one stream (191), 1,182 tok/s at 8 streams (659).
- Coding agents on 2× RTX 3090, thinking off: 8 agents with 4K prompts 1,059 tok/s (771); 8 agents with ~65-token prompts ~1,350-1,400 tok/s.
- Hy4 Flash on 4× RTX 3090: sparse decode and prefill kernels on by default.

### 3.0.2.5 new

- Qwen4 suffix lookup on top of DFlash2 (`MERLIN_QWEN4_SUFFIX_DRAFT`, on): drafts from the request's own text.
- Qwen4 TP4 (`--tp 4`, expert parallelism off): opt-in, tested on 4× RTX 3090; TP4 with expert parallelism, and TP above 4, are refused. The quad default stays TP2×PP2. Box run, 4× RTX 3090 with DFlash2 against TP2×PP2: one stream at 4K 287.6 tok/s (TP4, +21.7 %) against 236.2; one stream at 32K +7.0 %; eight streams at 4K -0.6 %; GSM8K equal; the TP4 pool is 2,561,020 tokens against 4,838,984; a 262K request fits. The row carries `MERLIN_SAMPLED_VERIFY_EXACT_MASK=1`.
- Qwen4 `--swarm`: 16 concurrent requests on 2× RTX 3090, 24 on 4×, with DFlash2.
- `--ple-store disk`: a BF16 table is kept in the page cache (`MERLIN_PLE_KEEP=0` turns it off).
- Opt-in: adaptive DFlash2 verify width (`MERLIN_QWEN4_DFLASH_ADAPTIVE_W=1`, needs `CHUNK=2048`).
- Contributed: an MoE kernel sweep tool and a [Qwen4 card on 4× RTX 3080 20 GB](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/qwen4-35b-a3b/benchmarks/2026-12-05-quad-3080-20g/BENCH-CARD.md).

### 3.0.2.5 changed defaults

- Qwen4-35B-A3B on 2× and 4× RTX 3090: DFlash2 is the drafter; `--spec mtp` opts out.
- Qwen4-35B-A3B: 10 concurrent requests on 2× RTX 3090; 4,096-token prefill chunks on 2× and 4×.
- Qwen4-35B-A3B: faster sparse prefill and decode kernels on.
- Hy4 Flash on 4× RTX 3090: sparse decode, sparse prefill and the E4M3 decode fold on (`MERLIN_HY4_SPARSE_DECODE=0`, `MERLIN_HY4_SPARSE_PREFILL=0` or `MERLIN_HY4_E4M3_FOLD=0` turns one off).
- Greedy output can differ from 3.0.2.4.

### 3.0.2.5 fixes

- Idle streaming-input sessions free their KV after 30 s; a closed session frees at once.
- Qwen4 TP4 with expert parallelism off: the INT4 MoE scales are laid out correctly.
- DFlash no longer overwrites draft KV near the context limit ([vLLM #71874](https://github.com/vllm-project/vllm/pull/71874)).
- Qwen4 speed switches no longer change Flash-Next.
- Hy4 Flash `--ple-store disk` boots again.
- The KV RAM cache in a container without a shared lock path now needs an explicit opt-in.
- Qwen4-35B-A3B: no FP8 V-cache clipping at 1M context; output tokens change slightly.
- Qwen4-35B-A3B on 2× RTX 3090: two long prompts that arrive together now prefill together (2 streams at 32K: 450 tok/s; 293).

### 3.0.2.5 before you upgrade

- Run `merlin pull qwen4-35b-a3b` once to fetch the DFlash2 drafter (0.79 GB); without it Qwen4 refuses to start.
- The DFlash2 drafter has no stated licence; Merlin downloads it and does not redistribute it.

### 3.0.2.5 credits

- [brandon-nuttall](https://github.com/brandon-nuttall): Hy4 sparse kernels, the MoE sweep tool and the 4× RTX 3080 card.
- [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2): the Qwen4-35B-A3B DFlash2 drafter.

## Merlin 3.0.2.4

Released 2026-12-04. Engine: vLLM 0.33.0. Wheel: `vllm-0.33.0+merlin3.0.2.4.a322f0ac20-cp313-cp313-linux_x86_64.whl` (231,564,610 bytes, sha256 `e33c7366d9725531d4e34c17923281b89eb9642a5d04c76d6413412bf50416b6`), tag `merlin-v3.0.2.4`.

Built on vLLM 0.33.0, like 3.0.2.3. The recipe VERSION files are unchanged, and two native files change (`csrc/merlin/topk/topk.cu` and `csrc/cpu/spec_decode_utils.cpp`). This release adds Qwen4-35B-A3B (60 rows; tested on 4 x and 2 x RTX 3090), speeds up Hy4 Flash on four cards, fixes the Hy4 host-tier admission stall (16 swarm seats), serves Inkling 2 Mini at its native 1M context by default on two and four cards and re-pins its one-card KV, and corrects the capacity claims to the engine's own KV sizing.

### Highlights

- **New model: Qwen4-35B-A3B**, tested on four and two RTX 3090 (single runs). Its own 60 profiles (`fn-qwen4-35b-*`) cover every supported GPU class; the pack is `halt95/Qwen4-35B-A3B-W4A16-Merlin` (FP8 n-gram table by default, BF16 with `--ple bf16`), downloaded and checked by `./setup.sh --model qwen4-35b-a3b` and `merlin pull qwen4-35b-a3b`. Reasoning effort is high by default (`reasoning_effort: "off"` and `thinking: 0` turn thinking off), the installer offers the native 1,048,576-token context, tensor parallel above 2 is refused, and the two-card 24 GB rows pin 0.375 GiB less KV per card so 8 MP images fit. Decode at 4K: 192.6 tok/s on four, 178.3 tok/s on two; a 1M-token needle is found on both. See [docs/merlin/qwen4.md](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/docs/merlin/qwen4.md).
- **Hy4 Flash on four RTX 3090 (`hy4flash-quad-3090`) decodes and prefills faster and serves 16 swarm seats.** Against the previous row, with bitwise-identical tokens and the 524 MiB floor held: 8 concurrent agents +23.9 %, time to first token at a 4K prompt 20.4 % faster, one stream +2.3 %. The host-tier admission stall is fixed (16 seats proven; 24 stay untested), and the single-push DCP-IPC combine is on wherever `MERLIN_HY4_DCP_IPC=1`.
- **Flash-Next on four RTX 3090 (`fn-quad-3090`) keeps a restore point every 16,384 tokens** (`--prefix-cache-retention-interval 16384`, from the row; a `BLOCK_SIZE` that does not divide 16,384 drops it with a note). Measured on 4 x RTX 3090: an edited turn at about 125K tokens answers in 2.09 s instead of 18.67 s, append turns are unchanged, no pool is lost (0.00 %) and the tokens are identical. Other Flash-Next rows were not measured and do not set it.
- **Hy4 Flash on four RTX 3090 (`hy4flash-quad-3090`) computes the RoPE cos/sin on the fly** (`MERLIN_HY4_ROPE_ON_THE_FLY=1`; export `=0` to turn it off): bitwise the same tokens (6 of 6 compares match), the 524 MiB floor holds, and 72-82 MiB per card are freed. Other Hy4 Flash rows do not set it.
- **Inkling 2 Mini on one RTX 3090 (`inkling2-mini-tp1-spec-3090`) pins 3,719,036,928 B of KV (was 3,193,176,064 B)**, so the pool is 164,666 tokens (was 138,982) and the engine fits a 164,608-token request. Measured on 4 x RTX 3090: the post-warmup headroom guard held (0.79 GiB), the floor minimum is 770 MiB, tokens matched 4/4, and 4K decode is unchanged (198.5 tok/s on card 0). Still no 262K context on one card.
- **Capacity claims now follow the engine's own KV sizing.** A new CPU test replays `kv_cache_planning` for every profile row that states a fit (`tests/merlin_cpu/test_registry_fit_engine_replay.py`) and a claim may not exceed `(blocks - shared - 1) // blocks per request` at the scheduler's gate length, `min(length + lookahead, max_model_len)` (the lookahead block counts below `max_model_len`, not at it). Overstated estimates are corrected, no pin or pool changes: the 131K claims of 25 Flash-Next, Swift1.5 and Huihui sm_80 / 20 GB rows are one to three sessions lower (the 262K claims stand), Hy4 Flash on eight cards fits three 1M sessions (not four; a fourth needs a pin of about 1.1e10 B, the registry pool reads 4,145,665 tokens), and Inkling 2 Mini on two and four cards fits 7 and 16 x 131K (the measured 3 x 262K and 6 x 131K sessions are unchanged). Docs and the hardware matrix quote the corrected figures.
- **Inkling 2 Mini on two and four cards serves the native 1,048,576-token context by default** (it supersedes the 262,144 default), on the 3090 and the untested 48 GB Ada rows, at the pins they already had: no `KV_BYTES` to lower. Since the 1M draft RoPE rows are computed per step and the block tables are ring tables, the served pins hold the image floor at 1M (measured: floor minimum 930 MiB on two cards and 1,306 MiB on four, bar 524; four 8 MP images pass; bitwise match 6 of 6): pool 1,146,340 tokens on two cards, 2,971,967 on four (chunk 4,096). `MAXLEN=262144` serves 262,144 tokens as an optional override: since the host-tier fix the KV host tier keeps the ring tables on, so the tier no longer needs it. The 48 GB Ada two- and four-card rows also take their 3090 siblings' PCIe all-reduce word, long-prefill threshold 512 and (four cards) chunk 4,096, untested. Stale notes corrected: chunk 4,096 moves four-card decode by -0.69 % at 4K and -0.40 % at 136K, not -7 to -12 %; the 131K fits are 7 and 16 (not 8 and 19).

### New

Each entry ends with its default (ON or OFF).

- **Qwen4-35B-A3B support (tested on 4 x and 2 x RTX 3090; every other row untested).** The official Qwen 4 names (`qwen4`, `qwen4_moe`) are built into the engine: config classes that load with the pinned transformers, registry entries onto the `qwen4_exp` path, qwen4 reasoning and tool parsers, a Qwen 4 chat template for checkpoints that ship none, launcher and setup recognition of a local official folder, and a dense Qwen4Exp FFN path. Page: [docs/merlin/qwen4.md](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/docs/merlin/qwen4.md); model README: [models/qwen4-35b-a3b](../models/qwen4-35b-a3b/README.md).
  - **Rows.** 60 rows `fn-qwen4-35b-*` cover every supported GPU class at one, two, three, four and eight cards where the engine's fit allows (the 3090 quad with and without P2P, octo, 20, 24, 32 and 48 GB cards, A100 and the other sm_80 classes, two cards, and one card at 32, 40, 48, 64 and 80 GB). There is no one-card 20 or 24 GB row (the GPU-resident weights are about 23 GiB, 11.7 GiB per card on two RTX 3090, measured at load). Only `fn-qwen4-35b-quad-3090` and `fn-qwen4-35b-2x3090` are tested. The auto-pick prefers the tested rows (a 3-card host with P2P gets the 2-card row, an 8-card host with P2P the 4-card row); use `--profile` for the 3-card (PP3) and 8-card rows. Both tested rows need working P2P (`nvidia-smi topo -p2p r`): two RTX 3090 without P2P have no Qwen4 row, and four RTX 3090 without P2P use the untested `fn-qwen4-35b-quad-3090-nop2p`. Tensor parallel above 2 is refused for Qwen4 in this release (wrong output was found on the reference host); the tested four-card row is TP2 x PP2 (the untested no-P2P `-nop2p-pp4` row is TP1 x PP4). Rows serve the native 1,048,576-token context where the engine fit allows (the 16-seat quad row and the one-card 32 GB row serve 262K). **Every row serves images up to 8 MP** (`IMG_CAP_PX` overrides it); the 24 GB two-card rows pin 0.375 GiB less KV per card to hold the 8 MP image peak.
  - **Pack and download.** The pack is on Hugging Face as `halt95/Qwen4-35B-A3B-W4A16-Merlin`, pinned by commit: the FP8 n-gram (PLE) table on `main` (42.3 GiB) and the BF16 table on the `ple-bf16` branch (61.4 GiB). `./setup.sh --model qwen4-35b-a3b` and `merlin pull qwen4-35b-a3b` download and verify it (`--ple bf16` for the BF16 pack); `--models-dir` takes a local copy, verified against the same checksum lists (`models/qwen4-35b-a3b/checkpoint.sha256`, `checkpoint-bf16ple.sha256`). The one-command installer offers a Qwen4 row's served length (the native 1,048,576 tokens; no YaRN above it), prints the PLE table summary and leaves the `--ple-store` rules to the launcher, labels the tested rows, reads the 3.0.2.4 wheel pin and version, and its serve-start note names the row status and the Qwen4 page. The body is quantised with the same Intel AutoRound recipe as our other packs: routed experts INT4 (g128, symmetric), GDN, attention, shared expert, MTP head and vision in BF16, FP8 KV from the shipped `qsa_kv_scales.json`. The tokenizer is the checkpoint's tokenizer-compat tokenizer and the image processor is built from the checkpoint's own preprocessor files: no remote code runs.
  - **Behaviour.** Reasoning effort is **high** by default (Qwen4 has levels xhigh, high, low and off, no medium; every Qwen3.8 lane stays at medium); `reasoning_effort: "off"` works and `thinking: 0` means off. `PLE_TABLE=bf16` on `merlin serve` (or `--ple bf16` on setup, pull and verify; serve has no `--ple bf16`) selects the BF16 n-gram table. The n-gram table and the token embedding take about 20 GiB of host RAM with the FP8 table (the table alone about 19 GiB) and about 39 GiB with the BF16 table (about 38 GiB for the table). `--ple-store disk` is experimental for Qwen4: with the FP8 table (measured on two RTX 3090: frees ~19 GiB, 177.5 vs 177.9 tok/s), three runs each, there is no measurable cost; the BF16 table (`PLE_TABLE=bf16`) also works from disk (run on two RTX 3090: smoke and a 260,000-token needle pass) but decoded about 11 % slower than from RAM (155.1 against 173.9 tok/s, one stream, 4K) on a host whose page cache was busy with other model files, because the kernel kept evicting parts of the 38 GiB table. Opt-in only; the launcher warns when free page cache is below the BF16 table size, and the decode cost's recovery is tracked. The whole-server host RAM need has not been measured.
  - **Measured on 3.0.2.4 (single runs, effort high, MTP on unless noted; every figure is one run).** Decode at 4K: 192.6 tok/s on four RTX 3090 (TP2 x PP2) and 178.3 tok/s on two (TP2); MTP off 127.9 tok/s on four. Decode at 128K: 180.6 tok/s (four), 161.4 tok/s (two). Eight streams at 4K: 396 tok/s on four. 1M-token needle (1,048,304-token prompt): found, first token in 117.5 s (prefill 8.9k tok/s) on four and 219.2 s on two; 262K needle on two: 40.7 s. KV pool, read at boot (one run each): four RTX 3090 4,306,651 tokens at the 262K speed boot and 4,602,528 at the 1M quality boot (the 1M needle ran on that boot); two RTX 3090 1,564,859 tokens after the 8 MP re-pin (the 219.2 s needle ran at the earlier 1,628,894-token pin); every other pool is an estimate. Quality: GSM8K-300 paired, 294 of 300 for the pack against 293 of 300 for the BF16 model: parity, not lossless; the pack used 12.3 % more completion tokens.
  - **DFlash2 (opt-in, new).** `--spec dflash2` on `fn-qwen4-35b-quad-3090` and `fn-qwen4-35b-2x3090`: RadixArk's `Qwen4-35B-A3B-Dflash2` drafter (K=7, drafter revision `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`, BF16 draft KV beside the FP8 target KV, the MTP pin less 600,000,000 B). `./setup.sh --model qwen4-35b-a3b --spec dflash2` (or `merlin pull qwen4-35b-a3b --spec dflash2`) fetches the drafter at its pinned revision into `qwen4-35b-a3b-dflash2` beside the checkpoint folder, and `merlin serve qwen4-35b-a3b <checkpoint folder> --spec dflash2` starts it; every other Qwen4 row refuses it, and `--swarm` is refused beside it. `SPEC=dflash2` with the launcher keeps working. MTP (K=3) stays the default (OFF). On two RTX 3090 (one run, 2026-12-04, one stream, 4K, reasoning on) DFlash2 K=7 decodes 225.0 tok/s against 177.6 tok/s for MTP K=3 on the same tree (+26.7 %), with output identical to MTP at temperature 0 (3 of 3 prompts, 256 tokens) and 1.92 tokens accepted per draft against 1.27 for MTP on mixed reasoning text (the publisher's 4.4 is measured on code). The two-card pin 9,592,158,720 B (pool about 1.60M tokens by the replay); boot 500 s. On four RTX 3090 (TP2xPP2) it works (boot, a smoke with an image); its speed gain on four cards is not established (single-stream decode on that row is too noisy to call a gain), and output identity against MTP on four cards is not measured. Use `--spec dflash2` on two RTX 3090 (+26.7 %, steady). Not run on DFlash2: the 8 MP image floor and a GSM8K comparison. The drafter is RadixArk's work and is credited as such. RadixArk publishes the drafter without a licence (no licence field in its model card and no licence file at the pinned revision, read anonymously on 2026-12-04); Merlin does not redistribute it, setup fetches it from RadixArk's own repository, and the target model Qwen4-35B-A3B is Apache-2.0.
  - **`--swarm` on the two four-card RTX 3090 rows (new, experimental).** `fn-qwen4-35b-quad-3090` and `fn-qwen4-35b-quad-3090-nop2p` take `--swarm`: 24 seats (default 8) with the KV RAM cache at 12 GiB per rank or more (48g on four ranks); tested (one run on 4 x RTX 3090: 24 seats for 12 rounds plus a concurrent 1M-token session, 1,724 requests, 0 failures, GPU memory floor at least 1.3 GiB, text only, no image sent) on `fn-qwen4-35b-quad-3090`, untested ⚫ (expected to work; the same swarm settings passed on the P2P quad row) on `fn-qwen4-35b-quad-3090-nop2p`. Every other Qwen4 row, the two-card row included, refuses it (its cap is provisional). Default: OFF.
  - **Not in 3.0.2.4:** any Qwen4 row at tensor parallel 4.
  - Default: loads only when a Qwen4 checkpoint is given, no effect on any other lane.
- **Hy4 Flash in `merlin serve`, `list`, `doctor`, `verify` and `pull`, and `--instances`.** `merlin serve hy4flash` and `merlin doctor --model hy4flash` pick the row from the cards (four or eight RTX 3090, four or eight 48 GB Ada); `merlin verify` rehashes the pack against `models/hy4flash/checkpoint.sha256` (FP8, or the BF16 list); `merlin pull hy4flash` is the verified download without the engine install; `merlin serve hy4flash --instances 2` runs two servers on eight 3090s or eight 48 GB cards and refuses four cards, no P2P or too little host RAM with the reason. `--ple int6` is refused for the lane. Default: ON (new commands; no serving change). The serve smoke with two instances has not been run.
- **Inkling 2 Mini swarm (`--swarm`, experimental; tested on four cards, untested on two).** `--swarm` goes through the launcher's swarm path on Inkling (swarm path, `SWARM_FAMILIES`, engine-exact restore unit, stale ring-off warning removed), the two 3090 rows `inkling2-mini-tp2-3090` and `inkling2-mini-tp4-3090` moved their 24-seat cap from provisional so the launcher accepts it, and the host KV tier itself was fixed (see Fixes). The 24-seat qualification run passed on four cards (floor 706 MiB against the 524 MiB bar, `repo_fix` x24 168.3 tok/s, `tool_loop` x24 124.9 tok/s, no stall) and stalled on two (a `tool_loop` x24 engine stall and a 508 MiB floor), so the four-card cap ships labelled tested and the two-card cap stays untested. Default: OFF (the session cap stays 8; `--swarm` / `SWARM=1` opts in, with the KV host cache at 12 GiB per rank; every other Inkling row, the Ada rows included, refuses it).
- **Hy4 Flash quad swarm, 16 seats (experimental; 16 seats tested, 24 untested).** `hy4flash-quad-3090` `kv_tier_seqs.max_num_seqs` 24 to 16, CUDA-graph capture list capped at 64. The qualification run passed at 16 seats (floor 540 MiB against the 524 MiB bar, `repo_fix` x16 93.8 tok/s, `tool_loop` x16 83.5 tok/s, token comparison 3/3, no eager decode batches); the 24-seat arm failed with a 506 MiB floor and an admission stall. The admission fix (see Fixes) is in this release: 16 seats are proven, and 24 seats have not been run since the fix, so 24 stays untested. Default: OFF (`--swarm` opts in, 3 GiB of host cache per rank; every other Hy4 Flash row refuses it).
- **Per-request script guard.** `vllm_xargs={"merlin_script": "latin"}` masks CJK, Hiragana, Katakana and Hangul tokens for that request, on both runners and through speculative verification; `merlin_script_scope: "content"` masks only after the reasoning end. Default: OFF (per-request opt-in; the server-wide `MERLIN_SCRIPT_GUARD` default is off). `MERLIN_SCRIPT_GUARD` now reaches the engine on every served row through `merlin serve` and the launcher (it was stripped on the Flash-Next and Qwen4 rows), a row or registry file may carry `script_guard_default` (`off` or `latin`; `off` on every row here, so behaviour is unchanged), an exported value always wins, the launcher refuses an unknown word and prints a note naming the guard when it is on, and a request's `merlin_script: "off"` opts out of a server-wide guard.
- **NVLink-pair all-reduce, part 1 (opt-in, untested).** NVML plus peer-probe topology detection with disjoint pair matching and a BAR1 >= 1 GiB check, a pair-aware transport communicator, a qualification tool, `python tools/merlin/qualify_nvlink.py` (not wired as a `merlin` subcommand; no profile row is added). Default: OFF (`MERLIN_NVLINK_PAIR_AR=0`; the default arm leaves NCCL stock). `=1` uses the guarded FlashInfer PCIe IPC all-reduce inside a pair. Not yet run on hardware.
- **Cold-expert batched promotion and bounded prefill staging (opt-in).** One-sync batched promotion with a prefill-to-decode warm burst, plus a fixed 48 MiB double-buffered GPU staging pool for heavy-hit cold experts during prefill. Default: OFF (`MERLIN_COLD_STAGE=0`; `_MB` 48, `_MIN_HITS` 8, `_MIN_TOKENS` 33 and `_BURST` 16 apply only when on). No A/B has been run yet.
- **Exact-size pinned host allocation and a CMA-aware PLE warm-up (opt-in).** An exact-byte `cudaHostAllocMapped` allocator with `malloc_trim(0)` in place of PyTorch's power-of-two pinned slabs, `CmaFree` subtracted from available host memory, and a bounded multi-thread `preadv` PLE page-cache warm-up done before READY. Default: OFF (`MERLIN_PINNED_UVA_EXACT=0`, `MERLIN_HOST_MEM_SUBTRACT_CMA=0`, `MERLIN_PLE_WARM_THREADS=0` is the base warm; N >= 1 is the bounded warm). Output is meant to be byte-identical; no performance claim.
- **Octo (8 x RTX 3090) rows, first batch (untested on hardware).** `fn-octo-3090-tp2pp4` and `-tp4pp2` get restore points every 16,384 tokens and the draft-head kernel; `hy4flash-octo-3090` gets DCP IPC, indexer IPC, query pack and RoPE on the fly (profile and test changes only). Default: ON for those rows; the rows stay untested.
- **Hy4 Flash speed adoptions.**
  - Unique-KV SWA prefill GEMM and dense-prefix / union-block DSA prefill: OFF (`MERLIN_HY4_PREFILL_ATTN=0`), lossless, not bitwise.
  - Tiled prefill IndexPool scorer and coarse-radix / bitonic DCP top-512: OFF (`MERLIN_HY4_INDEXER_TILED_SCORER=0`, `MERLIN_HY4_INDEXER_RADIX_SELECT=0`; the latter also needs `MERLIN_HY4_INDEXER_SELECT=1`).
  - Single-push, double-buffered DCP-IPC combine: bitwise, no new knob; it has no switch of its own and is on in every row that sets `MERLIN_HY4_DCP_IPC=1`, the quad row included. The fused `transpose_sigmoid_mul` helper in the same change is not wired into execution. Its quality gate passed (KLD tie, MMLU-Pro -0.3 pp, not significant); its own speed A/B against the old combine was run separately on 2026-12-04 and read a loss (decode time per token at 4K +5.8 %, draft acceptance -8.3 %, one run), and it ships on; the Hy4 speed figures in the next entry were measured with it on in both arms.
  - Credit: ideas from philbert440/hy4-flash-v100 (Apache-2.0), written again as our own code; named in the README credits.
- **Hy4 Flash on four RTX 3090 (`hy4flash-quad-3090`) decodes and prefills faster.** A sparse MLA decode clamp under DCP, a RoPE cache, fused residual and shared-expert paths and the long-prefill workspace (`MERLIN_HY4_PREFILL_WORKSPACE=1` in the row: the indexer scoring aliases the boot-reserved workspace, so the 64 MiB logits cap costs no extra VRAM; it needs `MERLIN_HY4_INDEXER_SELECT=1` and no dual-batch overlap, and the launcher drops it with a note otherwise). Measured on 4 x RTX 3090 against the previous row: the tokens are bitwise identical, the 524 MiB floor holds, 8 concurrent agents +23.9 %, time to first token at a 4K prompt 20.4 % faster and at 32K 14.3 % faster, one stream +2.3 %. Two opt-in switches ride along: `MERLIN_HY4_SPARSE_SPLIT_32` (sparse MLA split-K at 32 tokens, lossless, not bitwise) and `MERLIN_HY4_TARGET_ARGMAX` (vocabulary-parallel target argmax). Default: ON for the row's words, OFF for the two switches.
- **Hy4 Flash 1M opt-in quad row** `hy4flash-quad-3090-1m` and 48 GB Ada rows at 1M: two-pool IndexPool, long-prefill workspace, cold experts on both stages. Default: OFF (named-only, `auto_select: false`, untested; `launch.py --profile hy4flash-quad-3090-1m`).
- **No-P2P and 16-seat rows for Inkling TP2/TP4 and the Hy4 quad (named-only).** `inkling2-mini-tp2-3090-nop2p`, `inkling2-mini-tp4-3090-nop2p`, `inkling2-mini-tp2-3090-seats16`, `inkling2-mini-tp4-3090-seats16`, `hy4flash-quad-3090-nop2p` and `hy4flash-quad-3090-seats16` (`merlin serve <model> <folder> --profile <row>`); the Hy4 rows take the quad row's long-prefill workspace. Default: OFF (named-only, untested; no automatic path picks them and the default rows are unchanged).
- **Flash-Next opt-in 16-seat row** `fn-quad-3090-seats16`: named-only, untested; the default row stays 8 seats; `--swarm` is refused on it. Default: OFF.
- **Swift1.5 and Swift1.5-Huihui quad rows** take the `fn-quad-3090` words (four-card draft head, draft-head kernel, restore points every 16,384, kv_alt) plus seats16 variants. Default: ON for those rows; the seats16 variants are named-only.
- **Inkling 2 Mini calibrated FP8 KV scales**: a per-layer K and V scale sidecar bound to the checkpoint and store revision. Default: OFF (the `KV_SCALES` word is opt-in; with no sidecar the launch plan is identical). Untested.

### Fixes

- **Inkling host KV tier no longer halves the pool.** Keeps `sconv_tail` and the ring block tables on under the host tier (the 262K pool stays 1,052,074 tokens; it was 515,394), with scaled per-step copy credits (at most 128 MiB per step), a DSpark tail fallback, a running-gate escape and an idle breaker. `MAXLEN=262144` is no longer needed with the tier. Default: ON when the tier is on. The qualification run did not fully pass: one restore unit was lost over three rounds and decode during the pool-fill window read 26 % slower with the tier on (band 19 %); see Known limits.
- **Hy4 admission stall under the host tier at 24 seats and its waiting-queue follow-up.** Bounds the preserve-mode demotion wait by progress, stops the write-back from re-copying blocks it already copied for a waiting request, and covers a fixed-need head with no reducible plan. Copying only the canonical duplicate-key twin is an opt-in (`MERLIN_KV_TIER_TWIN_SHADOW=1`, off by default). Ships as the 16-seat cap; the 24-seat rerun at the merged head is post-release. Default: ON when the tier is on.
- **Hy4 Flash restore-unit gate.** The launcher's KV RAM cache gate uses the engine's own restore-unit rows (1 GiB per rank on every Hy4 3090 row) instead of a missing branch; `swarm_rows()` scans `hy4flash`. Default: ON.
- **Capacity claims follow the engine KV sizing.** A CPU replay test checks every profile row's stated fits; overstated claims are corrected (25 Flash-Next, Swift and Huihui sm_80 and 20 GB rows one to three sessions lower at 131K; Hy4 octo 3 x 1M; Inkling TP2 and TP4 7 and 16 x 131K). No pool or pin changes. Default: ON (docs).
- **Top-k base alignment and prompt-score budget.** Fixes the persistent top-k vector-width choice on views with shifted bases, removes dead policy knobs (the launcher no longer exports `MERLIN_FULL_K`, `MERLIN_TIE_DET`, `MERLIN_TIE_RECENT`: 186 of 516 plans change by exactly those three lines) and adds a soft host budget for prompt scores. Default: ON. Native change (`csrc/merlin/topk/topk.cu`).
- **Upstream vLLM fix (PR 60898) ported.** Clamps `token_indices_to_sample` to the request's first query row in the eagle prepare kernel (CPU path and Triton); defensive, no served-path change on Flash-Next or the 27B (Model Runner V2). Default: ON. Native change (`csrc/cpu/spec_decode_utils.cpp`).
- **Installer and launcher nits.** The Ready line prints the engine's fitted context, never -1; `--model` prints no hardware recommendation for a different model; the doctor block names the row a `--tp` or `--instances` layout launches; the 3.0.2.3 changelog date; Inkling TP4 chunk 4,096 (decode -0.69 % at 4K, -0.40 % at 136K). Default: ON.
- **Inkling TP4 pinned PCIe IPC all-reduce tactics.** A packaged table seeds the tune file only when the fingerprint matches on every rank, so fresh installs get the same tactics. Default: ON (`MERLIN_PCIE_IPC_TUNE=pinned`; `fresh` re-measures).
- **Inkling slot-mapping and DSpark query-buffer pad, and the PCIe IPC tune key.** The per-step pad of the slot mappings and the DSpark query buffers ends at the step's padded width instead of `max_num_batched_tokens` (element-identical to the full-width pad after every write); the PCIe IPC all-reduce tune file is keyed on the IPC fields only (world size, ranks, hidden, extra widths, dtype, capture sizes), so chunk 2,048 and 4,096 share one tune, and each tactic is timed over 20 graph replays (was 1). Default: ON (no knob).
- **Inkling draft RoPE rows computed per step (1M at the served pins).** Frees 128 MiB per card at 262K and 512 MiB at 1M; bitwise the same rows. Default: ON (no knob).
- **Inkling TP2 and TP4 serve the native 1M context by default.** Supersedes the 262,144 default; the Ada TP2 and TP4 rows take the 3090 siblings' words. Default: ON; `MAXLEN=262144` for 262K (an optional override only).
- **Row flips.** `fn-quad-3090` restore points every 16,384 tokens (edited-turn TTFT at about 125K: 18.67 s to 2.09 s); `hy4flash-quad-3090` `MERLIN_HY4_ROPE_ON_THE_FLY=1`; `inkling2-mini-tp1-spec-3090` KV pin 3,719,036,928 B (pool 164,666, was 138,982). Default: ON on those rows.
- **Hy4 RoPE on the fly.** The code behind the row flip: bitwise cos/sin without a `[max_model_len, 64]` table, 72-82 MiB per card freed. Default: OFF as a knob (`MERLIN_HY4_ROPE_ON_THE_FLY=0`), ON on `hy4flash-quad-3090` and the octo row.
- **Hy4 quad logits slice and long-prefill workspace.** The `hy4flash-quad-3090` row keeps the launcher's 64 MiB IndexPool logits cap (`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`) and turns on the long-prefill workspace (`MERLIN_HY4_PREFILL_WORKSPACE=1`), which aliases the boot-reserved workspace so the cap costs no extra VRAM and the 131K / 262K prefill is not sliced. Export `MERLIN_HY4_PREFILL_WORKSPACE=0` together with `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=16` for the earlier 16 MiB slicing; selection is unchanged. Default: ON for that row.
- **Docs.** The stale statement that the Inkling KV host tier needs `MAXLEN=262144` is gone from the README, the Inkling page, the hardware matrix and how-to-serve; the Inkling swarm caps read untested (not provisional) on the two 3090 rows; the Hy4 quad (16 seats) and Inkling TP2 / TP4 (24 seats) swarm rows are listed in the README, SETUP, how-to-serve, the Hy4 and Inkling pages and the hardware matrix; and Inkling's 1M default replaces the old "262,144 by default, 1M opt-in" sentence in how-to-serve.

### Measured on Merlin 3.0.2.4

Reference host, vLLM 0.33.0, 4 x RTX 3090 at 220 W with P2P on (Qwen4 also on 2 x RTX 3090). Every figure is a single run unless a band is given; effort high for Qwen4 and Hy4 Flash. Cards: [benchmarks/2026-12-04](../benchmarks/2026-12-04/README.md). Lanes not listed keep their 3.0.2.3, 3.0.2.2 or 3.0.2.1 figures.

| Lane and layout | KV pool | Decode 4K / 128K (tok/s) | Other |
|---|---|---|---|
| Qwen4-35B-A3B, 4 x RTX 3090 (TP2 x PP2), MTP on | 4,306,651 tokens read at the 262K speed boot (4,602,528 at the 1M quality boot) | 192.6 / 180.6 (MTP off at 4K: 127.9) | 8 streams at 4K: 396 tok/s; 1M needle (1,048,304-token prompt) found, first token 117.5 s (prefill 8.9k tok/s); GSM8K-300 paired: 294 / 300 against 293 / 300 for the BF16 model |
| Qwen4-35B-A3B, 2 x RTX 3090 (TP2), MTP on | 1,564,859 tokens, read at boot after the 8 MP re-pin (the first pin read 1,628,894) | 178.3 / 161.4 | 262K needle first token 40.7 s; 1M needle first token 219.2 s; 8 MP image passed |

Against the previous Hy4 Flash quad row (same session; one stream = a 3,840-token prompt with 256 tokens out; 8 agents = eight 1,024-token prompts, total tokens over wall time; TTFT = a cold prompt, median of 3 sends; the previous row was booted twice, the change is against the mean and the band is the spread between the two boots):

| `hy4flash-quad-3090` | previous row | 3.0.2.4 row | change |
|---|---|---|---|
| one stream, tok/s | 97.7 | 99.9 | +2.3 % (band 0.2 %) |
| 8 agents, total tok/s | 182.2 | 225.8 | +23.9 % (band 0.5 %) |
| TTFT, 4,096-token prompt | 2.41 s | 1.92 s | 20.4 % faster (band 0.7 %) |
| TTFT, 32,768-token prompt | 16.9 s | 14.5 s | 14.3 % faster (band 0.2 %) |

The tokens were bitwise identical (0 of 3 prompts differ), the 524 MiB floor held and the pool is unchanged at 609,398 tokens. These absolute figures come from that run's own driver and are not comparable with the ladder, 16K-agent or prefill tables of the 3.0.2.3 card, which are carried unchanged (as are the sessions, needles and GSM8K-200). Other 3.0.2.4 readings, each one run on 4 x RTX 3090: Flash-Next `fn-quad-3090` edited turn at about 125K tokens 18.67 s to 2.09 s with restore points every 16,384 tokens; Inkling 2 Mini one-card pool 164,666 tokens (was 138,982), and 1,146,340 on two cards and 2,971,967 on four at the native 1M context. Inkling 2 Mini decode, Flash-Next decode and every other lane's cells are the 3.0.2.3 or earlier cards, not re-measured.

### Before you upgrade

- **New wheel.** `vllm-0.33.0+merlin3.0.2.4.a322f0ac20-cp313-cp313-linux_x86_64.whl` (231,564,610 bytes, sha256 `e33c7366d9725531d4e34c17923281b89eb9642a5d04c76d6413412bf50416b6`), release tag `merlin-v3.0.2.4`. `csrc/` and `setup.py` differ from 3.0.2.3 (`csrc/merlin/topk/topk.cu`, `csrc/cpu/spec_decode_utils.cpp` and a `setup.py` package_data line), so the 3.0.2.3 wheel cannot be used with this release and a checkout refuses it.
- **Qwen4-35B-A3B downloads from Hugging Face.** `./setup.sh --model qwen4-35b-a3b` and `merlin pull qwen4-35b-a3b` fetch `halt95/Qwen4-35B-A3B-W4A16-Merlin` at its pinned commit (42.3 GiB for the FP8 n-gram pack, 61.4 GiB for the BF16 one); check the disk and host RAM figures in the README requirements first.
- **Plans change by three lines on 186 of 516 rows** (the dead `MERLIN_FULL_K`, `MERLIN_TIE_DET` and `MERLIN_TIE_RECENT` exports are gone).
- **Served defaults that change on upgrade** (each has an opt-out):
  - Inkling 2 Mini on two and four cards serves 1,048,576 tokens by default (was 262,144); `MAXLEN=262144` restores 262K.
  - `inkling2-mini-tp1-spec-3090` pins 3,719,036,928 B of KV (was 3,193,176,064 B), so it uses more VRAM per card and its pool is 164,666 tokens; `KV_BYTES=3193176064` restores the old pin.
  - `fn-quad-3090` keeps a restore point every 16,384 tokens; the Swift1.5 and Swift1.5-Huihui quad rows now take the `fn-quad-3090` words (four-card draft head, draft-head kernel, restore points every 16,384, kv_alt).
  - `hy4flash-quad-3090` computes RoPE on the fly (`MERLIN_HY4_ROPE_ON_THE_FLY=0` turns it off), turns the long-prefill workspace on (`MERLIN_HY4_PREFILL_WORKSPACE=0` together with `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=16` restores the earlier slicing) and runs the single-push DCP-IPC combine (no switch).
  - The Hy4 Flash quad swarm cap is 16 seats (was 24, which stalled at admission); `--swarm` stays off by default.
  - 131K session claims on 25 Flash-Next, Swift1.5 and Huihui sm_80 and 20 GB rows are one to three sessions lower (docs only; no pool or pin changes).
  - Inkling 2 Mini on four cards prefills in chunks of 4,096 tokens (was 2,048).
- **The 3.0.2.3 notes still apply** (glibc 2.34; GCC 11 for the release wheel, GCC 13 for a source build).

### New flags and environment variables

| Name | Where | Default | What it does |
|---|---|---|---|
| `MERLIN_NVLINK_PAIR_AR` | engine | 0 | NVLink-pair all-reduce. |
| `MERLIN_COLD_STAGE` (+ `_MB` 48, `_MIN_HITS` 8, `_MIN_TOKENS` 33, `_BURST` 16) | engine | 0 | Cold-expert batched promotion and bounded prefill staging. |
| `MERLIN_PINNED_UVA_EXACT`, `MERLIN_HOST_MEM_SUBTRACT_CMA` | engine | 0 | Exact-size pinned host allocation; `CmaFree` taken off available host memory. |
| `MERLIN_PLE_WARM_THREADS` | engine | 0 | 0 is the base warm; N >= 1 is the bounded multi-thread warm done before READY. |
| `MERLIN_HY4_PREFILL_ATTN` | engine (Hy4 Flash) | 0 | Unique-KV prefill attention. |
| `MERLIN_HY4_INDEXER_TILED_SCORER`, `MERLIN_HY4_INDEXER_RADIX_SELECT` (needs `MERLIN_HY4_INDEXER_SELECT=1`) | engine (Hy4 Flash) | 0 | Tiled scorer and radix / bitonic top-512. |
| `MERLIN_HY4_ROPE_ON_THE_FLY` | engine (Hy4 Flash) | 0; **1** on `hy4flash-quad-3090` | RoPE cos/sin computed on the fly. |
| `MERLIN_HY4_PREFILL_WORKSPACE` | engine (Hy4 Flash) | 0; **1** on `hy4flash-quad-3090` | Long-prefill workspace aliasing for the IndexPool scoring; needs `MERLIN_HY4_INDEXER_SELECT=1` and no dual-batch overlap. |
| `MERLIN_HY4_SPARSE_SPLIT_32`, `MERLIN_HY4_TARGET_ARGMAX` | engine (Hy4 Flash) | 0 | Sparse MLA split-K at 32 tokens; vocabulary-parallel target argmax. |
| `MERLIN_HY4_INDEXPAGE` | engine (Hy4 Flash 1M rows) | 0; **1** on `hy4flash-quad-3090-1m` (named-only, untested; the 48 GB Ada 1M rows use the one-pool sizing) | Two-pool KV geometry: the IndexPool group gets its own 50,688 B row instead of the shared 251,904 B one. The engine refuses it with the host-RAM KV tier, a KV connector, HiSparse and Model Runner V1. |
| `VLLM_MERLIN_PROMPT_LOGPROBS_HOST_BUDGET_MIB` | engine (prompt scores) | 0 (off) | Host MiB the retained prompt scores of all scoring requests may occupy at once; a request over what is left waits, one over the whole budget runs alone, none is refused. |
| `MERLIN_KV_TIER_TWIN_SHADOW` | engine (KV host tier) | 0 | Skip copying a shadowed duplicate-key twin. |
| `PLE_TABLE` (or `--ple bf16` on setup, pull and verify) | launcher (Qwen4) | `fp8` | `bf16` serves the BF16 PLE pack (about 39 GiB of host RAM with the embedding against about 20 GiB). |
| `PLE_STORE` / `--ple-store disk` | launcher (Flash-Next family, Qwen4) | `ram` | Experimental: reads the n-gram table from NVMe. On Qwen4: FP8 table (measured on two RTX 3090: frees ~19 GiB, 177.5 vs 177.9 tok/s); the BF16 table also works from disk but decoded about 11 % slower on a busy page cache (155.1 vs 173.9 tok/s). |
| `VLLM_QWEN4EXP_DENSE_FFN` | engine (dense Qwen 4) | 0 | The dense Qwen4Exp FFN path; the launcher sets it for a dense checkpoint. |
| `MERLIN_PCIE_IPC_TUNE` | engine (Inkling TP4) | `pinned` | `fresh` re-measures the all-reduce tactics. |
| `MERLIN_SCRIPT_GUARD`, `merlin_script`, `merlin_script_scope` | engine, launcher (every lane), per request | off | Latin-script guard. Server-wide `latin` / `off` (row default `script_guard_default`, your export wins); per request `merlin_script: "off"` opts out. |
| `--swarm` / `SWARM=1` on Inkling TP2 and TP4 3090 and the Hy4 quad | launcher | off | 24 (four cards tested, two cards untested) / 16 sessions (Hy4: 16 tested, 24 untested). |
| `KV_SCALES=<file>` word (`MERLIN_INKLING2_KV_SCALES`; Inkling calibrated FP8 KV scales) | launcher, engine | off (empty) | Per-layer K and V scale sidecar, bound to the checkpoint and store revision. Made offline by `tools/inkling2_kv_calibrate.py` (`serve`, `traffic` and `merge` subcommands; `--model`, `--tp`, `--dump-dir`, `--corpus`, `--depths`, `--images`, `--margin`); nothing in the engine imports it. Untested. |
| `python tools/merlin/qualify_nvlink.py` (`--model`, `--models-dir`, `--report`, `--no-pair-ar`, `--control-reps`, `--dry-run`) | tool (not a `merlin` subcommand) | not run by default | Detects NVLink pairs, runs the community qualification arms and writes an allowlisted JSON report; `--dry-run` prints the arm plan without launching servers. Not yet run on hardware. |
| Named-only rows: `hy4flash-quad-3090-1m`, `fn-quad-3090-seats16`, Swift seats16 | launcher | not auto-selected | The opt-in rows listed above. |

### Known limits

- **Swarm caps.** Inkling 2 Mini's 24 seats passed on four cards and stalled on two, so the four-card cap is tested and the two-card cap stays untested; the Hy4 quad ships 16 seats (tested), and 24 stalled at admission (506 MiB floor against the 524 MiB bar) and stays untested in this release. `--swarm` is experimental on both.
- **Inkling's host KV tier fix** is not fully qualified: the qualification run lost one restore unit over three rounds and read 26 % slower decode in the pool-fill window with the tier on (band 19 %). The follow-up fixes (a first-poll idle history and a walk-local latch) land after this release. The 262K pool at the tier's default is unaffected (1,052,074 tokens).
- **NVLink-pair all-reduce part 1, cold-expert staging, the exact-size pinned allocator and the script guard have not been run on hardware**; all are off by default and carry no performance claim.
- **Octo (8 x RTX 3090) rows are untested on hardware.**
- **The Hy4 single-push DCP-IPC combine has no switch and is on in every `MERLIN_HY4_DCP_IPC=1` row.** Its own speed A/B against the old combine read a loss (decode time per token at 4K up 5.8 %, draft acceptance down 8.3 %, one run). It ships on because its quality gate passed and the quad-row figures above were measured with it on.
- **Inkling's 1M image check on two cards was not judged in the run that measured the 1M default:** that run closed unjudged (13 of 14 bars passed; the four 8 MP images on two cards were not evaluated in it). A later two-card 1M image run passed.
- **Qwen4:** only the four- and two-RTX-3090 rows are tested; every other row is untested. The four-RTX-3090 pool (4,306,651 tokens at the 262K speed boot, 4,602,528 at the 1M quality boot) and the two-RTX-3090 pool (1,564,859 tokens, after the 8 MP re-pin) were read at boot; every other pool is an estimate; both tested rows need P2P (two RTX 3090 without P2P have no Qwen4 row); the speed figures are single runs at 4K and 128K (262K decode was not measured). Tensor parallel above 2 is refused (use the TP2 x PP2 four-card row); the 3-card and 8-card rows need `--profile`; single 20 and 24 GB cards do not fit. DFlash2 is an opt-in (`--spec dflash2`) on the two tested rows, measured on both rows (one run each: +26.7 % on two RTX 3090; on four it works and the speed gain is not established). The pack is downloaded by `merlin pull qwen4-35b-a3b` from `halt95/Qwen4-35B-A3B-W4A16-Merlin` at pinned revisions. The pack's quality against the BF16 checkpoint is judged by paired GSM8K (294 / 300 against 293 / 300 on four RTX 3090: parity, not lossless; 12.3 % more completion tokens); KLD alone is not the bar for this model (see the Qwen4 page).
- **Qwen4's BF16 table on disk** (`PLE_TABLE=bf16` with `--ple-store disk`, opt-in, experimental) passed a smoke and a 260,000-token needle on 2 x RTX 3090, but decoded about 11 % slower than from RAM (155.1 against 173.9 tok/s, one stream, 4K) on a host whose page cache was busy with other model files; it needs about 38 GiB of free page cache to stay warm and the launcher warns below that. The recovery of that cost is tracked. Qwen4's whole-server host RAM need has not been measured.
- **Not run:** `merlin serve hy4flash --instances 2` (no serve smoke with two instances), and the `-nop2p` and `-seats16` rows (Hy4 Flash, Inkling 2 Mini, Flash-Next, Swift1.5) are untested.
- The 3.0.2.3 limits still apply (the Inkling and Hy4 swarm points above replace its entries), as do those of 3.0.2.2 and earlier.

### Docs

- New pages [docs/merlin/qwen4.md](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/docs/merlin/qwen4.md) and `docs/merlin/qwen4exp-dense.md`, the model README [models/qwen4-35b-a3b](../models/qwen4-35b-a3b/README.md) and the 2026-12-04 bench cards; the hardware matrix and how-to-serve list the 60 Qwen4 rows (and the three Flash-Next, Swift1.5 and Swift1.5-Huihui `seats16` rows); how-to-serve and SETUP carry the new flags and environment variables and the Qwen4 refusals.
- New tools: `tools/inkling2_kv_calibrate.py` writes the per-layer K and V FP8 scale sidecar that the `KV_SCALES` word reads (untested), and `tools/merlin/qualify_nvlink.py` is the NVLink-pair qualification report (not run on hardware). Neither is wired into `merlin`.
- SETUP reads the release version from the wheel name in `release/merlin-wheel.sha256` (the CHANGELOG heading is the fallback).
- Every user-facing 3.0.2.4 switch is in the flags table above. Release identity moves to 3.0.2.4 in the SETUP, NOTICE, SECURITY and container files; the READMEs and the hardware matrix already name it.

## Merlin 3.0.2.3

2026-11-28. Built on vLLM 0.33.0, like 3.0.2.2. The seven 262K models of 3.0.2.2 keep their recipes (the VERSION files are
unchanged), and Inkling 2 Mini is an experimental lane with bench cards on one, two and four RTX 3090, installed and served
by `./setup.sh --model inkling2-mini` and `merlin serve inkling2-mini` (the row is picked by card count). The CUDA sources of every other lane are unchanged since 3.0.2.2 (the only CUDA files added are the Inkling 2 Mini
kernels, `csrc/inkling2`); the Rust frontend, the Python side of the engine, the launchers and the profiles change. This release turns on sixteen Hy4 Flash decode switches by default on four cards, turns on the four-card draft head by default on `fn-quad-3090` (new in this release; two fixes came with it, a crash
with 5 or 7 mixed prefill and decode requests under MTP and the boot of `--spec dflash2` on that row), serves 8 MP images
on every Inkling 2 Mini row with a measured KV pin, measures and ships the Inkling 2 Mini two- and four-card pins, adds untested profiles for 48 GB Ada cards, withdraws the 696,249-token
claim for the Hy4 Flash TP4 diagnostic, and builds Linux wheels for glibc 2.34 and newer.

### Highlights

Added untested profiles for 48 GB Ada cards (L40S, RTX 6000 Ada and modified RTX 4090). Thanks to [nomonkeynodeal](https://github.com/nomonkeynodeal) (Hy4 Flash on four 48 GB RTX 4090, GitHub #16) and [the-crypt-keeper](https://github.com/the-crypt-keeper) (Hy4 Flash on eight L40S, GitHub #16 and GitHub #17) for the reports from that hardware class.
Hy4 Flash setup selects four or eight cards with resident experts and DFly2. Flash-Next,
Swift1.5 and Huihui gain eight-card profiles and Ornith a four-card profile. The new rows
default to P2P off. KV pins are estimates.

We withdrew the 696,249-token claim for the opt-in `hy4flash-quad-3090-tp4` diagnostic after CUDA
graph capture ran out of memory on four RTX 3090s in 3.0.2.2 (`./setup.sh --model hy4flash`
selects TP2 × PP2 on those cards).

The 4-card Hy4 Flash row (`hy4flash-quad-3090`) turns on sixteen decode switches by default (the eight below plus eight more listed under Engine): `MERLIN_HY4_ENGRAM_EARLY`,
`MERLIN_HY4_BF16_GEMM`, `MERLIN_HY4_GATE_FP32`, `MERLIN_HY4_SELECT_TOPK_UNSORTED`,
`MERLIN_HY4_INDEXER_CAST_REUSE`, `MERLIN_HY4_ENGRAM_QUERY_PACK`,
`MERLIN_HY4_MLA_OUTPUT_BUFFER` and `MERLIN_HY4_PAIR_REDUCE`, with DFly2's `use_local_argmax_reduction`.
In a development A/B against the 3.0.2.2 stack (two runs) on four RTX 3090s, those eight cut decode time per step by 6.3 % at 4K and 6.2 % at 128K context (the run also set the router/down overlap, which stood down, see below). With `MERLIN_HY4_BF16_GEMM` on, outputs can differ from 3.0.2.2 in the last bits (BF16 rounding), and draft acceptance moved by about -0.05 tokens per step. Export `NAME=0` to
turn one off.

The router/down overlap (`MERLIN_HY4_ROUTER_DOWN_OVERLAP`) is fixed but opt-in on the four-card row: it now also runs with the BF16 GEMM wrapper on, and its stand-down is logged once per reason instead of once per process. A later A/B on the four-card row measured no gain: decode moved +0.4 % at 4K and at 128K, one stream, and -3.8 % at eight streams, all inside the noise band, and one overlap-on run read 494 MiB of room at its lowest, below the 524 MiB floor. The row therefore ships without it; `export MERLIN_HY4_ROUTER_DOWN_OVERLAP=1` turns it on. The 6.3 % figure above and the Hy4 Flash bench card were measured with `MERLIN_HY4_ROUTER_DOWN_OVERLAP=1` set, but the overlap stood down silently on every layer because the BF16 GEMM wrapper was installed first (the bug fixed in this release), so both were measured without it, which is the behaviour the row ships.

The eight-card and 48 GB Ada Hy4 Flash rows now carry the generic 3.0.2.3 decode switches and DFly2's local argmax (untested on that hardware).

The four-card draft head is new in this release and on by default on `fn-quad-3090` (`VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD=1`, `VLLM_MERLIN_DRAFT_HEAD_KERNEL=1`; 3.0.2.2 did not run it). Two fixes came with turning it on. With MTP, 5 or 7 requests that mix prefill and decode no longer kill the engine: the draft head unpads its batch when a padded CUDA graph falls back to eager. `--spec dflash2` boots on `fn-quad-3090` with the head's switches on: they now apply under MTP only.

Inkling 2 Mini serves images up to 8 MP (8,388,608 px) by default on every row, and a non-square image at the cap is
scaled to fit the encoder cache instead of being refused. Its vision projections add the bias inside the GEMM, which
removes a 648 MiB FP32 copy per 8 MP image; outputs are unchanged. On one RTX 3090 (`inkling2-mini-tp1-spec-3090`)
the KV pin is now the measured DSpark guard budget, 3,193,176,064 B, so the pool is 138,982 tokens (was 145,348) and
the row boots without a `KV_BYTES` override, and that row is now labelled testing (full-model runs passed; kernel parity
qualification pending). Inkling 2 Mini adds untested profiles for one, two and four 48 GB Ada cards
(`inkling2-mini-tp1-spec-48g-sm89`, `inkling2-mini-tp2-48g-sm89`, `inkling2-mini-tp4-48g-sm89`; every pin and pool figure is an
estimate): the one-card Ada row is unlocked to eight slots and a 2,048-token chunk, the two Ada multi-card rows keep P2P on by default
(`merlin serve` sets it from the cards' peer access) and accept P2P off with NCCL and the PCIe all-reduce forced off, and the
sm_89 FP8 KV decode reads the cache with the hardware E4M3 conversion; all untested on Ada hardware. Flash-Next adds an untested TP4 profile for four 48 GB Ada cards
(`fn-4x48g-tp4-sm89`, requested by [daifeiya](https://github.com/daifeiya) in GitHub #19).

Inkling 2 Mini on two and four RTX 3090 (`inkling2-mini-tp2-3090`, `inkling2-mini-tp4-3090`) now has measured KV pins and pools and
the label testing (bench cards measured; kernel parity qualification pending). Two cards pin 12,100,000,000 B per card and the
engine reads back a 1,052,074-token pool; four cards pin 16,000,000,000 B per card for a 2,747,953-token pool. Both hold three 262K
and six 131K sessions at once. The rows serve 262,144 tokens by default, and the checkpoint's native 1,048,576-token context is an
opt-in at a lower pin: `MAXLEN=1048576 KV_BYTES=11350000000` on two cards (one 1M request, pool 1,075,286) and
`KV_BYTES=14950000000` on four (two 1M requests, pool 2,823,073), because the 1M-sized draft RoPE table and block tables take
692 MiB (two cards) and 980 MiB (four cards) more per card and break the 524 MiB image floor at the served pins. The pool in tokens is larger at the lower 1M pin than at the served pin because the engine counts per-request fixed overhead against the context length, which a 1M request amortises; the physical blocks are fewer. Both rows add a
long-prefill threshold of 512 tokens, serve up to four images per prompt (`IMAGES` sets it; `--limit-mm-per-prompt` follows), and
take the FlashInfer PCIe all-reduce by default (`MERLIN_INKLING2_PCIE_IPC_AR=1`, TP2 and TP4 with P2P on only; `MERLIN_INKLING2_PCIE_IPC_AR=0` opts out). The release-build quality panel passed with it: GSM8K-200 194/200 on both rows, the needle panel found every needle (262K 12/12, 131K 5/5) and the images were answered correctly, including four 8 MP images in one prompt. In the A/B it raised decode by about 6 % on two cards and by 10 % (4K) to 20 % (32K) on four; the release-build ladder with it reads 294 and 205 tok/s at 4K and 136K on two cards and 367 and 283 on four. Two-card output is value-identical to NCCL; four-card output is not bit-identical to it (the reduction order differs). At temperature 0 that difference can change which tokens are picked: in the release smoke one short prompt reasoned into a repeat loop on four cards with it on and finished with it off, and both finished at the served sampling defaults. Set `MERLIN_INKLING2_PCIE_IPC_AR=0` when four-card greedy output must match NCCL. A 4,096-token chunk was tried on four cards and not shipped. `ready_jit`
reporting is quieter: the audit step no longer takes a lock or logs in steady state, and it reports the first completed step.

Linux wheels now need glibc 2.34 or newer, so they install on Ubuntu 22.04 (GitHub #16; thanks to [the-crypt-keeper](https://github.com/the-crypt-keeper) for the report that the glibc 2.38 floor of the 3.0.2.2 wheel excluded hosts on glibc 2.35).

### Measured on Merlin 3.0.2.3

4× RTX 3090 without NVLink, P2P on, Zagitta's gpu-unlock, 220 W (Inkling 2 Mini: one, two and four cards); runs of 2026-11-27 (UTC). Inkling 2
Mini ran on the files of the release; Flash-Next and Hy4 Flash on a build that predates it by changes to the Inkling 2 Mini lane,
the Hy4 Flash router/down overlap fix (opt-in, not on by default), its stand-down logging and switches on rows the card did not run, and the Flash-Next launcher, which now drops the four-card draft-head switches when `--spec` is not
`mtp` (under MTP, the default, nothing changes); no CUDA, C++ or Rust file differs. Methods as in the 3.0.2.2 section above, except that
the Hy4 Flash and Inkling 2 Mini rows are measured with the frozen ladder (3 cold sends per cell, median); decode is one stream,
thinking on at each lane's served default effort (medium for Flash-Next and Inkling 2 Mini, high for Hy4 Flash).

| Checkpoint | GPUs | KV pool, tokens | Decode, tok/s, 4K / 131K / 262K | 262K prefill | 8 agents, tok/s, thinking on / off | GSM8K-200, thinking on / off |
|---|---|---|---|---|---|---|
| Flash-Next | 4× 24 GB | 924,993 | 178 / 196 / 204 | 6,818 tok/s | 606 / 641 † | 197 ‡ / 198 ‡ |
| Flash-Next | 4× 20 GB (emulated) | 265,888 | 154 / 165 / 172 | 5,277 tok/s | n/a (pool held 6 of 8 on this run) | 198 / 198 |
| Hy4 Flash (`hy4flash-quad-3090`) | 4× | 609,398 | 112 / 103 § / 109 | 1,478 tok/s | 254 / 248 | not run / 197 |
| Inkling 2 Mini (`inkling2-mini-tp1-spec-3090`) | 1× | 138,982 | 198 / 144 ¶ / no 262K | n/a (no 262K on one card; 1,877 tok/s at 106,617 tokens) | n/a (one request at a time) | 193 / NA |
| Inkling 2 Mini (`inkling2-mini-tp2-3090`) | 2× | 1,052,074 ‖ | 294 / 205 ¶ ‖ / 137 ‖ | 2,442 tok/s ‖ | 838 ‖ / NA | 194 / NA |
| Inkling 2 Mini (`inkling2-mini-tp4-3090`) | 4× | 2,747,953 ‖ | 367 / 283 ¶ ‖ / 193 ‖ | 3,599 tok/s ‖ | 1,153 ‖ / NA | 194 ‖ / NA |

‡ 3.0.2.1 figures, carried forward: the 24 GB row's GSM8K-200 was not re-run. † From 3.0.2.1's previous build, as in the 3.0.2.2 section: the Flash-Next thinking-off
8-agent cell. § A 130,175-token prompt (the 131K column of the frozen ladder). ¶ A 136,515-token prompt, the deepest the one-card pool holds. The 20 GB row is
measured on 4 × RTX 3090 that emulate 20 GB cards (4 GiB held back per card), not on real 20 GB cards. ‖ Inkling 2 Mini on two and four cards: measured on the release build with the shipped settings (PCIe all-reduce on, long-prefill threshold 512, up to four images per prompt): decode, 262K prefill and agents on one fresh boot at the shipped KV pin (12,100,000,000 and 16,000,000,000 B per card), GSM8K-200 in the quality run at the same pin. The eight-agent windows are 4.49 s on two cards and 2.73 s on four, so read 838 and 1,153 loosely, and the two-card 262K decode is one boot (the three sends span 136 to 174 tok/s; the interval between events improved by 4 % while tokens per event fell, so the lower median is acceptance noise and no gain is claimed). The first runs, at earlier pins and without the all-reduce and the threshold, are in the bench cards.  Inkling 2 Mini always reasons: every thinking-off row
(decode, GSM8K-200) is NA, and every figure is at its default effort medium.

Against 3.0.2.1 and 3.0.2.2:
- **Flash-Next 4× 24 GB (against 3.0.2.1):** decode +2 % / +4 % at 4K / 131K thinking on (177.6 against 174.0 and 196.5 against 188.3 tok/s)
  and 204.0 tok/s at exact 262K (+6 %; sends 199.4–208.6; 199.1 over 6 sends, 187.6–208.6); thinking off +2 % / +6 % and 151.1 tok/s at 262K (+5 %).
  The median event interval is 17.2 ms at 4K and 131K and 17.3 ms at 262K. Cold prefill is level (6,605 / 7,013 / 6,818 tok/s at 10,157 / 101,845 / 261,888
  tokens; −1 %, 0 %, 0 %). Eight agents thinking on read 606 tok/s against 640: one run on the card's boot, below the 624–697 tok/s that 3.0.2.1's
  repeat runs gave, and not repeated, so the difference is not resolved. Sessions held at once 3 × 256K and 6 × 128K (peak pool use 99.6 %, no preemption), needles 23/23 at 262K and
  10/10 at 131K, and one 8 MP image, two at once and four in one prompt pass (answers 1/1, 2/2 and 1/1), with a lowest total minus used of 982 MiB against the 524 MiB floor.
- **Flash-Next 4× 20 GB (against 3.0.2.2):** decode +1 % / +4 % at 4K / 131K thinking on, 172.1 tok/s at exact 262K (+1 %); cold prefill +9 % to +10 %
  (5,094 / 5,421 / 5,277 tok/s). GSM8K-200 198/200 in both thinking modes. The 8 MP image rows pass (lowest total minus used 1,001 MiB).
- **DFlash2 (opt-in `--spec dflash2`, Flash-Next 4× 24 GB):** boots with the shipped profile and no KV byte override to a 815,203-token pool (3.11× at 262K), with the
  floor, the image rows and the 262K needle passing; decode speed was not measured. The rows ran with `VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD=0` and
  `VLLM_MERLIN_DRAFT_HEAD_KERNEL=0`, which is what a `--spec dflash2` boot on `fn-quad-3090` sets from this release; the same rows on the build before that launcher change, without those two switches, did not boot the lane.
- **Hy4 Flash (first bench card):** thinking on at effort high, K=3: 111.9 / 102.7 / 108.8 tok/s at 3,839 / 130,175 / 261,888 tokens, median event interval 27.0 / 28.5 / 29.7 ms, cold
  prefill 1,816 / 1,749 / 1,478 tok/s at 9,948 / 101,634 / 261,888 tokens (262K time to first token 177.1 s); thinking off 77.7 / 78.5 / 79.3 tok/s. Eight agents 254 tok/s thinking on and 247.5 off;
  2 and 4 agents off 127.9 and 189.2. Two 262K sessions and four 131K sessions held; needles 12/12 at 262K and 5/5 at 131K (text only); GSM8K-200 thinking off 197/200. The row is text only (vision off).
  The 3.0.2.2 table below (75.7 / 67.1 / 89.3 tok/s at 4K / 130,816 tokens / 262K, the deeper two at K=5; 1,384 tok/s prefill at 262K) was measured with a different driver, so the two sets are not a like-for-like
  comparison; no run here separated the causes of the difference.
- **Inkling 2 Mini (first bench card, one RTX 3090, DSpark K=7, FP8 KV, vision tower resident):** 198.0 and 144.1 tok/s at 4,163 and 136,515 tokens thinking on (median event interval 24.3 and 30.9 ms), cold prefill 2,866 and 1,877
  tok/s at 10,565 and 106,617 tokens, GSM8K-200 193/200 thinking on (8,192-token cap). There is no 262K row: the pool is 138,982 tokens and the engine fits the context to 138,880. One 8 MP image and two at once pass
  (lowest total minus used 762 MiB against 524 MiB). Real-text decode at 32K and 131K reads 152.8 and 138.0 tok/s, and the 131K figure ranges 100–143 tok/s across its three prompts, depending on content. The 131K image needle panel
  found 5/5, with the prompt length computed by formula (the server's tokenizer count does not expand the image).
- **Inkling 2 Mini on two RTX 3090 (`inkling2-mini-tp2-3090`, TP2 + EP),** release build with the shipped settings (PCIe all-reduce on, long-prefill threshold 512): 294.3 and 205.1 tok/s at 4,163 and 136,515 tokens thinking on, 137.1 tok/s at an exact 262K prompt (one boot; the sends span 136 to 174; the interval between events improved from 23.89 to 22.90 ms while tokens per event fell from 3.66 to 3.20, acceptance noise, so no gain is claimed; cold TTFT 107.2 s), cold prefill 2,442 tok/s at 262K, eight 16K agents 838 tok/s (a 4.49 s window), real-text decode 228.7, 205.4 and 170.7 tok/s at 32K, 131K and 258K, GSM8K-200 194/200 thinking on, the 262K image needle panel 12/12 and 131K 5/5, four 8 MP images in one prompt answered, lowest room 738 MiB over the 8 MP image rows against 524 MiB; the pool at the shipped 12.1e9 pin is 1,052,074 tokens (4.0 requests of 262,144) with three 262K and six 131K sessions held at once and 99.8–99.9 % of re-sent prompts served from the prefix cache (pin runs, before the all-reduce). The 1M opt-in (11.35e9 B per card) held one 1,048,304-token prompt: cold TTFT 1,151 s, decode 58.9 tok/s, lowest room 854 MiB.
- **Inkling 2 Mini on four RTX 3090 (`inkling2-mini-tp4-3090`, TP4 + EP),** release build with the shipped settings: 366.5 and 283.1 tok/s at 4,163 and 136,515 tokens thinking on, 192.7 tok/s at an exact 262K prompt (cold TTFT 72.8 s), cold prefill 3,599 tok/s at 262K, eight 16K agents 1,153 tok/s (a 2.73 s window), real-text decode 273.8, 286.3 and 234.3 tok/s at 32K, 131K and 258K, GSM8K-200 194/200, the image needle panel 12/12 and 5/5, four 8 MP images in one prompt answered, lowest room 1,062 MiB over the image rows; the pool at the shipped 16e9 pin is 2,747,953 tokens (the pin was raised from 11e9, pool 1,889,215, at the first run), with the same sessions held and the peak-sequence floor 1,586 MiB against 524 (pin runs, before the all-reduce). The 1M opt-in (14.95e9 B per card) held two 1M requests: cold TTFT 769 s, decode 63.2 tok/s (141.5 tok/s on the second, a fresh send; decode at 1M varies with the draft acceptance), lowest room 1,276 MiB (measured at the shipped settings: chunk 2,048, long-prefill threshold 512, all-reduce on).

Bench cards: [Flash-Next](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/flash-next/benchmarks/2026-11-27/BENCH-CARD.md) · [Hy4 Flash](../benchmarks/2026-11-27/Hy4-Flash-BENCH-CARD.md) · [Inkling 2 Mini, one card](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/inkling2-mini/benchmarks/2026-11-27/BENCH-CARD.md) · [two cards](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/inkling2-mini/benchmarks/2026-11-27/TP2-BENCH-CARD.md) · [four cards](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/inkling2-mini/benchmarks/2026-11-27/TP4-BENCH-CARD.md) (index: [3.0.2.3 bench cards](../benchmarks/2026-11-27/README.md)).

### Before you upgrade

- **New wheel.** The wheel is `vllm-0.33.0+merlin3.0.2.3.9c24ea31fe-cp313-cp313-linux_x86_64.whl` (sha256 `92def9ab93cd1824b01631e25f1d7e15e57aaf199c77e589bdf720721b0ab566`); `release/merlin-wheel.sha256` names it, so this checkout refuses the 3.0.2.2 wheel.
- **Linux wheels need glibc 2.34 or newer** (Ubuntu 22.04 and later), see Highlights. `./setup.sh` now checks it
  before any download (2.31 with `--from-source`).
- **Compiler:** the release wheel needs GCC/G++ 11 or newer (serving JIT-compiles FlashInfer and Triton code); 11 and 12
  install with a warning, as serving is untested below 13. A source build still needs 13. The fix names the install
  step for Ubuntu 22.04 / 24.04 and RHEL 9 (Debian 12 packages no GCC 13).
- **The Hy4 Flash four-card row has sixteen decode switches on by default (the eight in Highlights plus eight more listed under Engine); the router/down overlap is opt-in;** `NAME=0` for any of its switches turns that one off (list in Highlights).
- **`fn-quad-3090` runs the new four-card draft head by default;** `--spec dflash2` still boots there, because the head's switches now apply under MTP only (see Highlights).

### Fixes

- **Flash-Next on four cards no longer kills the engine when 5 or 7 requests mix prefill and decode with MTP.** This came with
  turning on the four-card draft head, which is new in this release and on by default on `fn-quad-3090`. The
  four-card draft head ran its draft decode on the padded batch after a padded CUDA graph fell back to eager; it now
  unpads that batch, and the draft's end-of-step bookkeeping runs even when the step raises.
- **`--spec dflash2` boots on `fn-quad-3090` with the new four-card draft head on.** The row's two four-card draft-head switches
  (`VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD`, `VLLM_MERLIN_DRAFT_HEAD_KERNEL`) drive the MTP drafter only; under any other
  `--spec` the launcher no longer exports them.
- **Inkling 2 Mini serves 8 MP images on every row.** The served image cap is 8,388,608 px on all rows, the encoder
  cache is sized from that cap, and a non-square image at the cap is scaled to fit the encoder cache instead of being
  refused (the cap also bounds the patch grid). The vision projections add their bias inside the GEMM, which removes a
  648 MiB FP32 copy per 8 MP image; outputs are unchanged.
- **Inkling 2 Mini on one RTX 3090 boots without a `KV_BYTES` override.** `inkling2-mini-tp1-spec-3090` pins the
  measured DSpark guard budget in whole pool blocks (12,181 blocks, 3,193,176,064 B), so the pool is 138,982 tokens (was
  145,348 at an older pin). The CUDA-graph memory estimate stays on unless a KV byte pin is set.
- **Hy4 Flash reads padded vocabulary ids as the Engram pad.** The checkpoint's Engram table covers 120,818 ids and the
  vocabulary 120,832; ids 120,818 to 120,831 mapped to themselves, so every 3-gram window holding one read different
  Engram rows than the reference model, which reads any id at or past the table as the pad row. Outputs change only for
  requests whose prompt or sampled tokens contain such an id. Hy4 Flash with Engram layers also refuses dual-batch
  overlap and `--ubatch-size`, because its Engram hash reads lookback rows by micro-batch-local request index.
- **Hy4 Flash boot warms the indexer kernels** (expansion, paged MQA logits, group selection and the pipeline stage's
  post-update) over the alignments serving reaches, so none compiles in the middle of a step; a warm-up error logs one
  warning and never stops the boot. The launcher reads the Engram tables' dtype from the checkpoint's safetensors
  headers, so a checkpoint whose config says FP8 Engram but ships BF16 tables serves with `ENGRAM=bf16`. This is the fix for
  GitHub #17 (a Triton kernel compiling in the middle of a forward pass), reported by
  [the-crypt-keeper](https://github.com/the-crypt-keeper) with a reproduction, a candidate fix and the two further kernels this entry also warms, and the
  BF16 Engram tables of Tencent's FP8 checkpoint.
- **Hy4 Flash `gated_pool_fused` qualifies against an FP64 oracle,** and CUDA-graph replay stays bitwise equal to eager.
  The BF16 decode GEMM table keeps only the rows that are accurate and faster than the stock kernel, and logs at boot
  whether it is active or inert.
- **No Merlin Triton kernel takes an unused specialisable input.** The Hy4 FWHT and merge kernels dropped theirs, so the
  boot warm-up covers every serving token count and nothing recompiles mid-serving; a test checks every Merlin kernel.
- **The Hy4 Flash TP4 diagnostic row's stale pool claim is withdrawn** (see Highlights); an explicit launch of
  `hy4flash-quad-3090-tp4` now prints that graph capture ran out of memory on four RTX 3090s.
- **Hy4 Flash rows without a KV tier cap refuse the host-RAM KV tier** before anything loads (the two 48 GB Ada rows),
  naming the rows that carry a cap.
- **Inkling tool calls:** the Python and Rust parsers hand reasoning over to a tool call, replay a request that omitted
  its tools, parse the framed JSON tool grammar and honour `tool_choice: none`.
- **The wheel and NOTICE now carry the licences of the five vendored components** the build fetches (fmha_sm100, tml_fa4,
  vllm_flash_attn, triton_kernels and flashmla): NOTICE names each with its upstream repository, pinned revision, copyright and licence, and the full
  texts ship in the wheel next to the code and in `licenses/`. No code or compiled file changed.

### Engine

- **Inkling 2 Mini lane (experimental).** The Inkling 2 model on sm_86: Marlin weight-only experts for NVFP4 and MXFP8,
  an sm_86 attention path with software E4M3 KV, KV groups for the sliding-window and convolution layers with a per-GPU
  byte budget and a host tier for their tails, a host embedding table, the vision tower and its 8 MP floor, and DSpark
  speculative decoding with a BF16 draft KV and an exact greedy argmax. Five 3090 rows: `inkling2-mini-tp1-spec-3090` (one
  card, DSpark K=7, benched), `inkling2-mini-tp1-3090` (one card, host embedding), `inkling2-mini-tp1-262k-3090` (a 262K
  proposal with host experts), `inkling2-mini-tp2-3090` and `inkling2-mini-tp4-3090`. The three 3090 rows with a bench card (`inkling2-mini-tp1-spec-3090`,
  `inkling2-mini-tp2-3090` and `inkling2-mini-tp4-3090`) are labelled testing and the rest are untested; setup offers the lane (`./setup.sh --model inkling2-mini`). The CUDA sources gain `csrc/inkling2`, and the Rust chat renderer gains an Inkling
  renderer.
- **Hy4 Flash decode stack.** `hy4flash-quad-3090` turns on the eight switches named in Highlights and eight more new ones
  (all in the table below), DFly2's `use_local_argmax_reduction`, and calibrated cold experts on layers 28, 30 and 33 at a
  hot fraction of 0.375 (about 4.6 % less time per token at 4K, with the pool unchanged at 609,398 tokens). Every switch
  is strict `0` or `1` and `NAME=0` turns one off; `MERLIN_HY4_DCP_IPC=0` also turns off the indexer exchange that rides
  on it. Long-prefill chunking is a row key (`long_prefill_token_threshold`: 512 on `hy4flash-octo-3090`, 0 on the
  four-card rows).
- **Hy4 Flash host-RAM KV tier (candidate).** The KV RAM cache works with DFly2 on the three RTX 3090 rows: the tier
  restores sliding-window tails at the full-attention boundary, resumes at the chunk grid, verifies restore hashes and
  handles lost units. The three Hy4 swarm caps are provisional, so `--swarm` refuses them. The cache is off unless asked
  for. Hy4 Flash still refuses prefill/decode disaggregation.
- **Hy4 Flash Engram tables can live on disk** (`PLE_STORE=disk`, `./setup.sh --model hy4flash --ple-store disk`; the
  default is RAM). Cold page faults can raise first-token and decode time until the page cache warms. Setup's host RAM
  check then leaves out the pinned tables; a host below the RAM-store need is a warning, as no disk boot has been
  measured.
- **Boot-time JIT warm-up reaches further** on Flash-Next, the 27B and Inkling: a serving-shape warm-up pass runs before
  the server reports ready, a Triton compile after that point logs its specialisation, and the ready line counts the
  compiles of the boot. `MERLIN_PREFILL_JIT_WARMUP=1` (opt-in) adds Mamba2 and GDN prefill warm-ups.
- **Flash-Next-family rows on sm_80 (A30, A100) default to FP8 KV** at the same per-card pin and admission cap
  (`kv_cache_dtype` `fp8_e4m3`); each pool is the engine-fit estimate, unmeasured on sm_80. The three CMP 170HX 64 GB
  rows move from testing to untested, since their earlier runs were BF16 only. `KV_DTYPE=fp8` is a no-op on every
  Flash-Next row.
- **`fn-quad-3090` turns on the four-card draft head** (`VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD=1`,
  `VLLM_MERLIN_DRAFT_HEAD_KERNEL=1`): the same tokens, unchanged draft acceptance and the same 924,993-token pool. No
  other row carries the switches.
- **Untested profiles for 48 GB Ada cards** (L40S, RTX 6000 Ada and modified RTX 4090 48 GB) for Flash-Next, Swift1.5,
  Huihui, Hy4 Flash, Ornith and Inkling 2 Mini, and a Flash-Next TP4 row for four of those cards (`fn-4x48g-tp4-sm89`, requested by [daifeiya](https://github.com/daifeiya)).
- **KV RAM cache write-back:** demand-victim predictions are scoped per request and dropped on cancel, a predicted victim
  is copied before the backlog drains, a demotion no longer escapes the trace in the six-session case, and decode steps
  with no transfer skip the idle per-step tier work.
- **PLE pull** allows multi-node pipeline parallelism when the PLE ranks are on node 0, contributed by
  [bakiburakogun](https://github.com/bakiburakogun) (GitHub #15), who ran it on two hosts with two RTX 3090 each.
- **forlayo's Ampere and Ada decode proposal was evaluated and is not in this release.** Thanks to [forlayo](https://github.com/forlayo) for the Flash-Next decode optimisation proposal (GitHub #18).
- **Linux wheels** are built for glibc 2.34 and newer (reported by [the-crypt-keeper](https://github.com/the-crypt-keeper), GitHub #16).

### New flags and environment variables

| Name | Where | Default | What it does |
|---|---|---|---|
| `MERLIN_HY4_ENGRAM_EARLY` | engine (Hy4 Flash) | 0; **1** on `hy4flash-quad-3090` | A pipeline stage after the first computes the token-only half of the Engram work (hashes, table rows, key and value projections) before it waits for the previous stage. Same operations and operands. |
| `MERLIN_HY4_BF16_GEMM` | engine (Hy4 Flash) | 0; **1** on `hy4flash-quad-3090` | An experimental sm_86 BF16 decode GEMM table for four and six rows; only rows that are accurate and faster are kept. Outputs can differ from 3.0.2.2 in the last bits (BF16 rounding); draft acceptance moved by about -0.05 tokens per step. |
| `MERLIN_HY4_GATE_FP32` | engine (Hy4 Flash) | 0; **1** on `hy4flash-quad-3090` | The router gate keeps its FP32 weight resident instead of upcasting the BF16 weight on every forward. Bit-identical; 3 MiB more per MoE layer per rank. |
| `MERLIN_HY4_SELECT_TOPK_UNSORTED` | engine (Hy4 Flash) | 0; **1** on `hy4flash-quad-3090` | The merge top-k of the fused IndexPool group select is taken unsorted and then ordered by group id: one radix sort less per sparse layer. Needs `MERLIN_HY4_INDEXER_SELECT=1`. |
| `MERLIN_HY4_INDEXER_CAST_REUSE` | engine (Hy4 Flash) | 0; **1** on `hy4flash-quad-3090` | Reuses copies in the indexer without changing a GEMM or a norm. |
| `MERLIN_HY4_ENGRAM_QUERY_PACK` | engine (Hy4 Flash) | 0; **1** on `hy4flash-quad-3090` | Packs the Engram query copies; the operators are unchanged. |
| `MERLIN_HY4_ROUTER_DOWN_OVERLAP` | engine (Hy4 Flash) | 0 (opt-in; no measured gain on `hy4flash-quad-3090`) | Overlaps the router with the latent down projection. Unchanged operators; scheduling only. |
| `MERLIN_HY4_MLA_OUTPUT_BUFFER` | engine (Hy4 Flash) | 0; **1** on `hy4flash-quad-3090` | The MLA attention writes into a caller-owned output buffer. |
| `MERLIN_HY4_PAIR_REDUCE` | engine (Hy4 Flash) | 0; **1** on `hy4flash-quad-3090` | Packs independent TP2 sums into one reduction. |
| `MERLIN_HY4_ENGRAM_EPILOGUE`, `MERLIN_HY4_ENGRAM_LOOKUP_NORM`, `MERLIN_HY4_ATTN_GATE`, `MERLIN_HY4_DFLY_SKIP_UNUSED_CLEAR`, `MERLIN_HY4_ADAPTIVE_GATHER_COPY`, `MERLIN_HY4_SNAPSHOT_GATHER_COPY`, `MERLIN_HY4_DCP_IPC`, `MERLIN_HY4_DCP_IPC_INDEXER` | engine (Hy4 Flash) | 0; **1** on `hy4flash-quad-3090` | Small-row pointwise fusions (Engram epilogue and lookup norm, attention gate), skipping the draft-index clear, fixed-buffer gather copies, and the DCP2 query gather and combine (and the indexer's candidate gather) on CUDA IPC peer buffers, bit-identical to the NCCL path. `MERLIN_HY4_DCP_IPC_INDEXER` needs `MERLIN_HY4_DCP_IPC=1`. |
| `MERLIN_HY4_DFLY_HEAD_BATCH`, `MERLIN_HY4_CHAIN_INDEXER`, `MERLIN_HY4_CHAIN_IHC`, `MERLIN_HY4_CHAIN_MOE`, `MERLIN_HY4_DFLY_LOOKUP`, `MERLIN_HY4_PREFILL_WORKSPACE` | engine (Hy4 Flash) | 0 (opt-in) | Two vocabulary-head reads per K=3 DFly query (every draft is still the full-vocabulary BF16 argmax); chain fusions of the indexer, iHC and MoE pointwise work; a fixed-K3 lookup proposal for DFly; IndexPool prefill scoring on the boot-reserved sparse MLA scratch. Not on any shipped row. |
| `MERLIN_HY4_PP_LOOKAHEAD`, `MERLIN_HY4_PP0_LOOK_PROBE`, `MERLIN_HY4_ACCEPT_LOG`, `MERLIN_HY4_MEMORY_READBACK` | engine (Hy4 Flash) | off | Diagnostics and experiments, no change to tokens: the first pipeline stage predicts its next step (`off`, `shadow` or `reuse`) and a probe counts exact hits; draft acceptance logging; a per-rank memory read-back. Not for serving. |
| `VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD`, `VLLM_MERLIN_DRAFT_HEAD_KERNEL` | engine (Flash-Next, MTP) | 0; **1** on `fn-quad-3090` | The four-card draft head and its kernel. Strict `0` or `1`; applied under MTP only (see Fixes). |
| `MERLIN_PREFILL_JIT_WARMUP` | engine (boot) | 0 (opt-in) | `1` adds Mamba2 and GDN prefill warm-ups to the boot's JIT warm-up. Needs the JIT kernel warm-up on. `0` or `1` only. |
| `MERLIN_INKLING2_PCIE_IPC_AR` | launcher + engine (Inkling 2 Mini) | **1** on `inkling2-mini-tp2-3090` and `inkling2-mini-tp4-3090`, 0 elsewhere | Strict `0` or `1`: the FlashInfer PCIe all-reduce on the TP2 and TP4 rows with P2P on (NCCL is the fallback; a no-op on one card, forced off with P2P off); `0` opts out on the 3090 rows. Also exports the NCCL settings it needs. Value-identical to NCCL at TP2, not bit-identical at TP4 (reduction order). |
| `MAXLEN`, `KV_BYTES`, `IMAGES`, `CHUNK`, `SEQS` | launcher (Inkling 2 Mini) | the row's values | `MAXLEN=1048576` with a lowered `KV_BYTES` is the 1M opt-in on the TP2 and TP4 rows (11,350,000,000 and 14,950,000,000 B per card); `IMAGES` sets the images per prompt (4 on the TP2 and TP4 rows). |
| `MERLIN_INKLING2_DRAFT` | engine (Inkling 2 Mini) | off | Opt-in DSpark draft policies: `adaptive`, `coupled`, `lookup` or `all`. |
| `MERLIN_INKLING2_VERIFY`, `MERLIN_INKLING2_SM86_GEMV`, `MERLIN_INKLING2_FUSED_ROUTE` | engine (Inkling 2 Mini) | 0 | Strict `0` or `1`: the one-to-eight-token verify route on one card, sm_86 dense projections, and fused routing. |
| `MERLIN_INKLING2_MARLIN_CFG` | engine (Inkling 2 Mini) | unset (native auto) | An inline JSON table of per-shape Marlin expert configurations. |
| `VLLM_INKLING2_SCONV_TAIL` | engine (Inkling 2 Mini) | 1 | Keeps readable convolution tails and sparse prefix boundaries on sm_8x. Exactly `0` or `1`. |
| `VLLM_INKLING2_VOCAB_PARALLEL_ARGMAX` | engine (Inkling 2 Mini) | 0 | A vocabulary-parallel greedy argmax for the target and DSpark. Exactly `0` or `1`. |
| `MERLIN_KV_HOST_TIER__VERIFY_RESTORE` | engine (KV RAM cache) | 0 | Debug: hashes the copy thread's units and verifies a restore. Not for serving. |
| `PLE_STORE` (`--ple-store`) | launcher, setup | `ram` | `disk` keeps the Hy4 Flash Engram tables on disk (see Engine); the Flash-Next family already had it. |

A switch marked **1** is on by default only on the row named; `NAME=0` turns it off.

### Known limits

- **Inkling 2 Mini always reasons.** Every request that asked for thinking off, in seven request forms (reasoning effort
  none, minimal and low, the thinking switch, both together and two more), was served with reasoning on.
  `reasoning_effort` 0.0 is the minimum, every thinking-off row on its card is NA, and every figure is at the default
  effort medium.
- **Inkling 2 Mini has no 262K context on one card.** The one-card pool is 138,982 tokens and the engine fits the
  context to 138,880; the row serves one request at a time. The lane is experimental. Of its eight
  rows `inkling2-mini-tp1-spec-3090`, `inkling2-mini-tp2-3090` and `inkling2-mini-tp4-3090` have bench cards; the others are
  untested. `./setup.sh --model inkling2-mini` downloads the pinned revision and verifies it against
  `models/inkling2-mini/checkpoint.sha256`; it and `merlin serve inkling2-mini` pick the row by card count (1, 2 or 4 x 3090:
  the three bench-card rows; 1, 2 or 4 x 48 GB Ada: the untested Ada rows), and `--profile` names another.
- **Inkling 2 Mini serves 262,144 tokens by default on two and four cards; 1M is an opt-in.** The native 1,048,576-token context
  needs a lower KV pin (`MAXLEN=1048576`, `KV_BYTES` 11,350,000,000 on two cards and 14,950,000,000 on four), which holds one 1M
  request on two cards and two on four. The two- and four-card cards were first measured before the long-prefill threshold, the PCIe all-reduce (now on by default on both rows) and four-image prompts, and were re-measured on the release build with them (the ladder, agents and prefill rows, GSM8K-200, the needle panel and the images).
- **Flash-Next 8 agents, thinking on, read 606 tok/s on one run,** below the 624 to 697 tok/s of 3.0.2.1's repeat runs
  on the same row; it was not repeated, so the difference is not resolved.
- **Flash-Next 4 × 24 GB GSM8K-200 and the thinking-off 8-agent cell are carried from 3.0.2.1,** and DFlash2's decode
  speed was not measured on this release (its boot, pool, floor and needle rows pass).
- **Hy4 Flash's 3.0.2.3 card is not like-for-like with the 3.0.2.2 table.** The driver, the prompts and K differ, and no
  run separated the causes of the difference. The four-card row stays in testing and the eight-card rows are untested on
  hardware. The BF16 Engram pack is untested on hardware.
- **The Hy4 Flash KV RAM cache is a candidate, not a supported feature.** The three RTX 3090 rows accept it with DFly2
  and qualification is pending; `--swarm` refuses it on Hy4 Flash, and the two 48 GB rows refuse it. The
  `hy4flash-quad-3090-tp4` diagnostic row stays opt-in and untested (graph capture ran out of memory at 1,900,000,000 B
  per card).
- **The 48 GB Ada rows and the sm_80 FP8 KV pools are estimates.** No 48 GB row has run on hardware, and the sm_80
  pools were computed by the engine's capacity check, not measured on sm_80 cards.
- **The 3.0.2.2 limits still apply** (the Hy4 Flash points above replace its Hy4 entries), as do those of 3.0.2.1 and
  3.0.2.

### Docs

- Five bench cards (Flash-Next, Hy4 Flash, and Inkling 2 Mini on one, two and four cards) and the 3.0.2.3 index, with a depth chart for Hy4 Flash and
  the Flash-Next summary card; the README's tables and decode chart show the 3.0.2.3 figures, and each carried cell is
  marked.
- The README model table gains Hy4 Flash and Inkling 2 Mini rows, and the decode chart gains Inkling 2 Mini on two and four cards, all from the 3.0.2.3 bench cards. The Inkling 2 Mini cards' real-text decode tables drop the needle column: every send in those cells ends at its 512-token budget inside the reasoning, so they measure speed only, and retrieval is the needle panel on each card.
- Release identity moves to 3.0.2.3 in the READMEs, SETUP, NOTICE, SECURITY, the hardware matrix and the container files.
- The Inkling 2 Mini model page states the lane's status; the 3090 two- and four-card rows and the 48 GB Ada rows are in the hardware matrix (the Ada rows as untested).
- Every user-facing 3.0.2.3 switch is in the table above; the README's Known limits link lands here.
- New tool `tools/merlin/qwen4_day0.py` prepares a local copy of an official Qwen checkpoint (a pinned 40-hex revision) for Merlin without changing the source tree; it never downloads or launches anything, and `--ple-fp8` converts only the BF16, FP16 or FP32 PLE tables, with one scale per logical table, into a separate output tree.
- New tool `tools/merlin/inkling2_lane.py` validates the Inkling 2 Mini profile registry (effort, image cap, KV pin, host expert layers) and builds and checks the lane's launch plans for `launch.py`; stdlib only, with no host probes.

## Merlin 3.0.2.2

2026-11-21. Built on vLLM 0.33.0, like 3.0.2.1. The seven models of 3.0.2.1 keep their recipes (the VERSION files are
unchanged), and Hy4 Flash is new, as a `tools/merlin/launch.py` lane on four RTX 3090s (testing: full-model runs passed, kernel parity
qualification pending) and eight (untested on hardware). The compiled CUDA code is byte-identical to 3.0.2.1's and the Rust frontend is rebuilt only for the new
version string; the Python side of the engine, the launchers and setup change. This release fixes a hang in the Qwen3
parser at the end of an output, changes the whitespace a reply's content starts with and keeps the whitespace beside
tool calls, opens a Qwen3 tool call only at a line start and never inside code, makes forced and strict tool calls on
the Qwen tool parser reliable and bounds what a strict call can cost the server, changes four KV RAM cache defaults,
turns on the 27B four-card P2P decode settings, returns KV-capacity failures as client errors, adds start-up checks
that refuse an install they cannot verify, and adds Hy4 Flash with its decode speed-ups and a choice of FP8 or BF16 Engram packs.

### Highlights

- **The Qwen3 parser no longer loops at the end of an output when tools are offered.** This is the parser behind the
  `qwen3` reasoning parser and the `qwen3_coder` tool-call parser, which Flash-Next, Swift1.5, Swift1.5-Huihui,
  Qwen3.8-27B, ThinkingCap and Ornith 1.5 serve together, in streaming and non-streaming replies. (Nemotron 3.5 Super VL
  uses the same tool-call parser with its own reasoning parser; the hang tests cover the `qwen3` pairing.)
  - **The cause:** the parser holds back a possible `<tool_call>` opener until it can tell whether it is real, in up to
    three layers (an open code fence, a quote in the reasoning, and the tool-name check). If the output ended while an
    opener was still held, the end-of-output step let the layers hand it back to each other and never finished.
    Parsing runs on the API event loop, so the server then stopped answering every other request too.
  - **When it happened:** with tools in the request and the output ending with an opener still held: reasoning that
    ends in `<tool_call>` (with or without a partial `<function=` header); an unclosed code fence in the reasoning
    followed by a tool call; content inside an open code fence that ends in `<tool_call>` (with or without a partial
    header).
  - **Since when:** 3.0.2.1, where the parser keeps quoted and fenced tool calls as text (`MERLIN_QWEN3_LITERAL_SPANS`,
    on by default). With `MERLIN_QWEN3_LITERAL_SPANS=0`, 3.0.2.1 finished every case these tests record.
  - **The fix:** at the end of an output each hold layer is flushed at most once; a layer that takes items after its
    flush raises instead of looping, and the parser is left with no half-flushed state. A code fence that closes and another that opens inside the same piece of text is recognised as
    closed, so for these inputs reasoning and tool calls no longer depend on how a stream was split into pieces. A bare
    `<function=` at the end of a fenced block stays text.
- **Content starts at its first visible character after the reasoning block, in streamed and non-streamed replies
  alike.** A model that reasons writes `...</think>` followed by whitespace and then the answer; that whitespace is now
  dropped, with or without tool calls. For example, content that was `"\n\nAnswer"` in 3.0.2.1, streamed or not, is now
  `"Answer"`. When the reasoning block is followed directly by the answer, nothing changes. When the prompt already
  closed the reasoning block (thinking off), or the parser has no reasoning, nothing is removed. Whitespace later in the
  content is not touched. **This changes output bytes in both modes:** a client that relied on the leading whitespace
  (to separate the answer, or to compare replies byte for byte) must adjust.
- **Whitespace beside tool calls is kept, and text after a tool call is returned.**
  - **Non-streaming replies:** the content around tool calls keeps the model's own whitespace; it is dropped only when
    all of it is whitespace and the reply has tool calls. Text the model writes after a tool call is now returned
    (before, a non-streaming reply dropped it). **These change non-streaming output bytes.**
  - **Streaming replies:** the whitespace between the text and a tool call was already kept in a stream, and still
    is; the non-streamed content now matches it (for example `"Answer\n\n"` before the call, where 3.0.2.1's non-streamed
    reply gave `"Answer"`). Streamed content beside a tool call still changes when whitespace follows the reasoning
    block, through the content-start change above (`"\n\nAnswer\n\n"` becomes `"Answer\n\n"`). A stream holds a run of
    whitespace until the next text or the end of the output decides it, and the last reasoning piece takes back the
    whitespace held before it.
  - **Tool arguments whose schema also allows a string** stay strings unless the text is exactly the JSON text of a
    number, boolean or null; a value the model wrote as a JSON string stays a string, also when a streaming converter
    fails. The same holds on the `gemma4` tool-call format.
- **A Qwen3 tool call opens only at a line start, and never inside a code fence or an inline code span.** This is the
  `qwen3` parser, with `MERLIN_QWEN3_LITERAL_SPANS` on (the default; `0` leaves all of it as in 3.0.2.1).
  - **The position rule:** a call opener (the `<tool_call>` token or a bare `<function=` header) starts a call only at
    the start of the answer, at the start of a line after optional whitespace, or right after another call. Anywhere
    else (a blockquote, a list item, the middle of a sentence) it is text, and so is everything after it; a header right
    after such an opener is the rest of the quote. The decision is made when the opener arrives, so a stream holds
    nothing more for it. Reasoning keeps its own rules. A `</think>` kept in the content (no reasoning parser) still
    starts the answer, so a call written right after it opens.
  - **Code:** inside an open code fence an opener is now always text, also when the output ends inside the fence. This
    replaces the fence hold and its end-of-output rule, under which a block that ended an unclosed fence could still
    become a call. An opener inside an inline code span (a run of backticks closed by the next run of exactly as many on
    the same line) is held with what follows it until the span closes, and the whole span is then text. If the line, the
    reasoning, the turn or the output ends first, the held items take the path they took before, so a real call stays a
    call. A reply that explained the format and wrote `<tool_call>` in a markdown table cell used to lose the rest of
    the reply and return a later example as a phantom call; it now returns the table verbatim and the one real call.
  - **Constrained calls and other parsers:** a request whose calls a structural tag constrains (a named
    `tool_choice`, `"required"` or strict tools) keeps the opener token as the call wherever the grammar placed it. Only
    the Qwen3 parser applies the position rule; the parsers built on it keep their call positions.
  - **Special tokens:** every added token the tokenizer flags special (other than the think and tool-call tokens) is
    ignored when testing for a line start, so `skip_special_tokens` no longer decides whether a header after such a
    token on a line opens a call. A special token the engine drops (one the config does not name, such as a vision or
    pad token) no longer holds back the stream; before, it held every later delta to the end of the stream.
  - **Checked:** re-parsing 600 recorded replies with quoted tool markup (Flash-Next and the 27B) returned no call from a
    blockquote, list, mid-line, inline code or fence, kept every turn-start and line-start call, and kept the quoted
    text; the recorded replies kept all 168 calls.
- **Forced, required and strict tool calls on the Qwen tool parser open and close with the special tokens.** The tool
  grammar named the `<tool_call>` opener as text, so the model could spell it in ordinary tokens; the parser then read
  the call as text and the reply came back with no tool call (seen on Flash-Next). The grammar now uses the token ids
  from the model's vocabulary for `tool_choice="required"`, a named `tool_choice` and tools with `"strict": true`. When
  the four delimiter tokens cannot be found unambiguously in a tokenizer, the text form is kept with one warning. Three
  differences in free text follow from this:
  - an opener token followed by prose instead of a call is refused by the grammar;
  - an opener spelled in ordinary characters is plain text, not a call;
  - a think tag spelled in ordinary characters is allowed, as text.
- **Strict string parameters with `maxLength` are bounded by a character budget.** On a strict Qwen tool, a top-level
  string parameter with `maxLength` is now written as one grammar rule that counts characters (a character spelled in
  byte tokens counts as one), cannot contain the call's closing sequence and accepts only well-formed UTF-8. Before, the
  strict grammar unrolled the bound into one state per character. Parameters and schemas the rule cannot take keep the
  generic strict grammar, and requests without `"strict": true` build the grammar they always built. Strict stays
  opt-in. Measured on 3.0.2.2 as shipped, with the length table below, on Flash-Next (4 × RTX 3090, 2026-11-19):
  - **Decode, strict against default, ms per output token:** 6.55 against 6.39 at one stream (1.03×), 14.57 against
    14.57 at 8 streams (1.00×) and 27.66 against 25.77 at 24 streams (1.07×). The strict mode of 3.0.2.1 took 32.23 ms
    per token at one stream (5.00× its default of 6.45; 3.0.2.1-era figure, 2026-11-15).
  - **First request with a new bounded-string schema:** about 0.22 s longer to its first token than a repeat of the
    same request (new schema 0.479 s at the median, repeat 0.254 s), against about 0.7 s longer in 3.0.2.1.
  - **The first tool request after boot** still pays about 2.7 s more than a repeat (2.975 s against 0.249 s).
  - All 14 strict decode sends were valid, and every one of 71 strict sends stayed within its `maxLength`.
- **Tool-call grammars: string bounds from a length table, one whitespace run per gap, and a slow-fill guard.** A mask
  is filled on the engine-core thread, one request after another, so one tool-call request with slow fills holds every
  stream. Four changes bound that cost; none changes what a call may say.
  - **A length table for string bounds (`VLLM_MERLIN_STRICT_LENGTH_TABLE`, on by default).** xgrammar cannot cache the
    token masks of the character-budget rule above, so near the bound one fill cost up to a few hundred milliseconds. The
    backend now compiles the tag without the budget and applies the bound itself: a per-tokenizer table of how many code
    points each token adds to a value, a per-request tracker that mirrors the tag and advances and rolls back with the
    matcher, and a mask that is the grammar's mask AND the table's for the characters left. It covers top-level
    strings, strings inside JSON parameters (nested objects, arrays, `minLength` with `maxLength`), whole argument
    objects and plain strings; shapes it does not model keep their bound in the grammar and are counted. The masks equal
    the budgeted grammar's at every state (the recorded calls, bounds 0 to 200 on the five lane tokenizers, and random walks
    with drafts and rollback). `VLLM_MERLIN_STRICT_LENGTH_TABLE=0` compiles the tag as given.
  - **One whitespace run per gap, and a cap on it (`VLLM_MERLIN_STRICT_WS_CAP`, 64).** xgrammar writes each
    one-property JSON part with a whitespace run on each side, so two unbounded runs met between parameters and a run of n
    characters had n + 1 parses; the matcher kept them all and its memory grew with the square of the run (4.5 GB at
    15,360 characters on a workstation, an out-of-memory kill on a CPU test host with the cap off). The grammar is now
    compiled with one run per gap, with and without the length table, and 15,360 characters stay under 50 MiB.
    The cap bounds each run at 64 characters at a site and 128 where one parameter ends and the next site starts;
    string values are not capped. Non-strict tags and `response_format` grammars do not change.
  - **One parse for the padding around a value.** Inside a parameter tag xgrammar pads a value with a whitespace run on
    each side, and a value that can be empty (a string pattern such as `^[a-z/._]*$`) split a whitespace-only text between
    the two runs in L + R + 1 ways: a fill took 300 ms at about 90 characters. The grammar now writes these values with
    one parse per text, with the same accepted text, for: an anchored sequence of simple atoms none of which can match
    whitespace; a class pattern `^[C]*$` whose class holds whitespace and not `<`; and a string-or-null union (exactly
    `anyOf` string and null), which is written as the string because xgrammar pads a union but not a plain string. A tool
    with no bounded string keeps its arguments as one JSON-schema element, and only its padded value fragments are
    replaced. A tool without an enforced schema, called with `tool_choice="required"` or a named tool, gets xgrammar's
    generic argument object; in its four XML-style argument formats each value now has one
    parse for the whitespace at its start and end (before, a run of 12,288 characters took 2.9 GB; the tests hold it
    under 50 MiB). Anything the rewrite cannot read back compiles as given.
  - **A slow-fill guard (`VLLM_MERLIN_STRICT_STALL_GUARD`, on by default), a backstop.** Each mask fill of a tool-call
    request that takes at least 300 ms of CPU time on the calling thread (`VLLM_MERLIN_STRICT_STALL_FLOOR_MS`) counts
    toward that request's slow-fill time over its last 64 fills (`VLLM_MERLIN_STRICT_STALL_WINDOW`). At 5000 ms
    (`VLLM_MERLIN_STRICT_STALL_BUDGET_MS`) the request ends with an error, as a request whose tokens the grammar rejects
    does (the client gets `Internal server error`), and other requests continue; a log line and a counter record each
    end. Healthy fills stay under the floor and add nothing. The recorded whitespace stall ends at fill 131 of 138; the
    earlier rule of four slow fills in a row never fired on it, and that silence is kept as a regression test.
    `VLLM_MERLIN_GRAMMAR_STEP_DIAG=1` (off by default) writes one NDJSON line per engine step with the accept, trim and
    per-row mask fill times and the GPU time between the forward pass and sampling.
  - **Still slow, and ended by the guard:** two value shapes (see Known limits).
- **Qwen3.8-27B and ThinkingCap on four RTX 3090s with P2P (`27b-tp4-3090`) turn on four decode settings:**
  `VLLM_DRAFT_BOUNDED_PLAN`, `VLLM_GDN_DECODE_FASTPATH`, `VLLM_GDN_SHARED_ALIGN_INDEX` and `VLLM_TARGET_SEQ_LENS_ASYNC`
  default to 1, as on the two-card row; the two-card all-reduce settings are not set on this row. Your own value of each
  is kept. Measured on 4 × RTX 3090 with P2P (four-arm A/B/B/A): one-stream milliseconds per output token 13.0 to
  17.9 % lower on five of six cells (4K, 131K and 262K, thinking on and off; the sixth, 262K thinking on, 11.6 % inside
  a wider run-to-run band), eight streams unchanged within the band; temperature-0 output identical on 28 of 28 prompts,
  the KV pool (2,012,105 tokens) and the image floor unchanged. On ThinkingCap at 4K: 16.6 % (thinking on) and 16.8 %
  (thinking off) lower, output identical. The other four-card rows and the one-card row set none of them.
- **DFlash2 takes its own prefill-runs tick costs** (`SPEC=dflash2`; the Flash-Next profile's `base.spec_tick_costs`):
  the launcher exports `VLLM_MERLIN_PREFILL_RUNS_TICK_COSTS=289.0,22.6,0.4` (prefill tick ms, decode round ms, fill
  ticks) for DFlash2 only, instead of the engine default `139,25,1` that was measured on the MTP row, and only at the
  chunk they were measured at, 2048 (the DFlash2 rows' default): the first number is the cost of one full-chunk step, so
  with another `CHUNK` the launcher exports nothing, the engine default applies and one start-up note says so. Measured
  on 4 × RTX 3090 (chunk 2048, 24/24 split): the sessions decode 0.296 of the time during a long ingest (target 0.30,
  band ± 0.030) against 0.162 with the default; temperature-0 output was identical on 28 of 28 prompts, the KV pools were
  unchanged and the image floor held. **The cost: a cold prompt's first token comes about 18 to 19 % later** (64K 11.7 to
  13.9 s, 128K 23.8 to 28.2 s). The longest pause between streamed tokens during a 64K ingest stays about 0.82 s on
  DFlash2 with or without the values (0.82 s before, 0.83 s after; MTP: 0.41 s). Every MTP row, and `SPEC=none`, keeps
  the engine default and launches with the same arguments and environment as before; an exported
  `VLLM_MERLIN_PREFILL_RUNS_TICK_COSTS` still wins at every chunk and for both drafters, and the launcher's note says
  which source the engine got. DFlash2 stays opt-in. The variable is a runtime-only knob, so no compile or AOT cache is
  invalidated by the upgrade.
- **A request the KV cache cannot hold gets HTTP 400 with the cause, not 500.** Both scheduler capacity paths (a lone
  running request that cannot grow, and a request that can never fit) now answer as a client error carrying the logged
  cause. A streaming `/v1/responses` request that fails after `response.created` ends with a Responses `error` event,
  and a failed background (stored) response carries its `error`.
- **KV RAM cache: duplicates-first and waiting-last eviction, 8 assembling units and 64 copy credits are now the
  defaults.** These act only in engines booted with the host tier (`--kv-ram-cache`, `--swarm`); an explicit value of
  each variable still wins.
  - **Duplicates first** (`MERLIN_KV_HOST_TIER__EVICT_DUPLICATES_FIRST`, was 0): when the host cache needs room, a unit
    whose exclusive rows all duplicate GPU blocks in the free pool is given up after the running-twin duplicates and
    before the host-only units. The guard is checked on the rows each take actually frees, at the take and again at
    apply, and keeps a unit off the early class while a GPU twin lies within the walk's reclaim lookahead. An admission
    that would take the GPU twins of a dropped host copy is held for at most two walks while the unit is copied first,
    then goes ahead. A copy given up this way is copied again if the GPU later needs that space before the session
    returns.
  - **Waiting last** (`MERLIN_KV_HOST_TIER__EVICT_WAITING_LAST`, was 0): a request in the waiting queue claims the plain
    hashes of its prompt at arrival and gives them up at admission or when it finishes or is aborted while waiting. Host
    eviction takes every unclaimed unit first, in the existing order, then the claimed units, the furthest back in the
    queue first. A unit is claimed by its exclusive rows only; leases, restoring rows and running twins keep their
    protection. Nothing walks the queue per step.
  - **Eight assembling units** (`MERLIN_KV_HOST_TIER__MAX_ASSEMBLING`, was 2) and **64 copy credits**
    (`MERLIN_KV_HOST_TIER__COPY_CREDITS_D`, was 32). The cold-start hold cap stays a third of the GPU pool at any slot
    count (a ninth at 8 slots would have refused the first preempt grace of a run on a 3 x 262K pool); the largest
    recorded unit still replaces it once one exists.
  - **The restore switches:** `MERLIN_KV_HOST_TIER__RESTORE_CREDITS_PER_SLOT` is on (measured alone on the 27B at 96 GB
    with the KV RAM cache on, it cost no hit rate: 98.90 % of the trace's ceiling, no unguarded losses).
    `MERLIN_KV_HOST_TIER__RESTORE_START_ANY_STEP` and `MERLIN_KV_HOST_TIER__RESTORE_SEAT_HOLD` are off, and each is
    opt-in with `1`: the start switch alone costs about 1.9 percentage points of hit rate and adds unguarded losses, and
    the hold needs it. `MERLIN_KV_HOST_TIER__SHARED_ROW_LONE` stays off (experimental): when set, a block with several
    owners is copied on its own only when the union of its owners would never fit the host cache; any union that fits
    fans out to the owners' members as with the switch off.
  - **Diagnostics:** `MERLIN_KV_TIER_DIAG=1` adds lines (see Engine).
- **Hy4 Flash ships with FP8 or BF16 Engram tables.** The FP8 Engram pack stays the default; the BF16 Engram pack
  keeps the n-gram tables at their source precision, at 118 GiB of pinned host RAM instead of 60 GiB (the same
  660,006,416 rows of 96 values at 192 B per row instead of 98 B). `./setup.sh --model hy4flash --engram bf16`
  sizes the host RAM check (about 198 GiB available before the start, against 140 GiB for FP8), the memlock check
  and the download for it and starts the launcher with `ENGRAM=bf16`; on `tools/merlin/launch.py` the `ENGRAM`
  knob names the pack and is checked against the checkpoint's `config.json` (`engram_fp8_embedding` true = FP8,
  false or absent = BF16). With `ENGRAM` unset the FP8 launch is unchanged. The BF16 Engram pack is untested on hardware:
  it needs about 198 GiB of host RAM available, more than our four-card host has.

### Measured on Merlin 3.0.2.2

4× RTX 3090 without NVLink, P2P on, Zagitta's gpu-unlock, 220 W; runs of 2026-11-20 and 2026-11-21 (UTC), on trees that carry this release's engine code; the only later non-comment engine change is the MTP layer-index guard on pipeline-parallel layouts, and Ornith 1.5, the one lane it affects, was re-measured on it.
Every lane was spot-checked on 3.0.2.2 (boot, smoke checks, one 4K thinking-on decode row and one 100K prefill row against its 3.0.2.1 figure and that row's run-to-run band, the KV pool and the needle panel). A lane inside every band keeps its 3.0.2.1 figures, marked ‡ below; a lane outside a band had the affected sections (decode ladder, exact 262K, agents) run again, with cold prefill, and the agents and GSM8K-200 rows in both thinking modes where the layout runs them, alongside.
- decode is one stream, thinking on (effort medium where the template has levels), median of 3 (ThinkingCap 2× at 262K: median of 12);
- 8 agents is the total of eight simultaneous follow-ups on 16K conversations.

The 20 GB row is measured on 4 × RTX 3090 that emulate 20 GB cards (4 GiB held back per card), not on real 20 GB cards.

| Checkpoint | GPUs | KV pool, tokens | Decode, tok/s, 4K / 131K / 262K | 262K prefill | 8 agents, tok/s, thinking on / off | GSM8K-200, thinking on / off |
|---|---|---|---|---|---|---|
| Flash-Next ‡ | 4× 24 GB | 924,993 | 174 / 188 / 192 | 6,839 tok/s | 640 / 641 † | 197 / 198 |
| Flash-Next | 4× 20 GB (emulated) | 265,888 | 153 / 159 / 171 | 4,838 tok/s | n/a (pool held 6 of 8 on this run) | n/a |
| Qwen3.8-27B ‡ | 2× | 826,689 | 248 / 197 / 160 | 1,117 tok/s | 740 / 677 | - / 194 |
| Qwen3.8-27B | 4× | 2,012,105 | 315 / 296 / 267 | 2,118 tok/s | 1,012 / 857 | 198 ‡ / 195 |
| Swift1.5 ‡ | 4× | 924,993 | 180 / 185 / 182 | 6,793 tok/s | 688 / 661 | 199 / 198 |
| Swift1.5-Huihui ‡ | 4× | 924,993 | 178 / 190 / 203 | 6,893 tok/s | 719 / 668 † | 198 / 197 |
| Qwen3.8-27B ‡ | 1× | 271,506 | 131 / 102 / 75 | 587 tok/s | n/a (two at most) | - / 194 |
| ThinkingCap ‡ | 2× | 826,689 | 244 / 179 / 163 | 1,116 tok/s | 731 / 663 | - / 195 |
| ThinkingCap | 4× | 2,012,105 | 287 / 277 / 274 | 2,118 tok/s | 997 / 875 | 197 / 194 |
| Nemotron 3.5 Super VL ‡ | 4× | 1,856,367 | 105 / 102 / 101 | 4,193 tok/s | 444 / 417 | 196 / 194 |
| Ornith 1.5 | 4× | 894,618 | 152 / 106 / 106 | 2,302 tok/s | 522 / 481 | 195 / 192 |

‡ 3.0.2.1 figures, carried forward: the lane (or, in a 4× cell, that one figure) was not re-measured on 3.0.2.2. The 20 GB row has no GSM8K run; the one- and two-card rows have no thinking-on GSM8K-200 run (`-`), as in 3.0.2.1.
† From 3.0.2.1's previous build (built 2026-11-10), as in the 3.0.2.1 section: the Flash-Next and Swift1.5-Huihui thinking-off 8-agent cells (their runs on the published 3.0.2.1 wheel ended early: one reply stopped by itself; overlap windows of 0.25 and 0.29 s), and the carried Qwen3.8-27B one- and two-card, ThinkingCap two-card (its 262K decode excepted) and Nemotron 3.5 Super VL cells, which were not re-measured on the published 3.0.2.1 wheel.

The spot checks of the carried lanes (4K thinking-on decode and 100K prefill on 3.0.2.2, against 3.0.2.1 and that row's band):
- **Flash-Next 4× 24 GB:** 171.6 against 174.0 tok/s (band ±3 %); 6,999 against 7,036 tok/s (band ±3 %).
- **Swift1.5:** 178.4 against 179.8 tok/s (band ±3 %); 6,999 against 6,964 tok/s (band ±3 %).
- **Swift1.5-Huihui:** 178.9 against 178.4 tok/s (band ±3 %); 7,046 against 7,076 tok/s (band ±3 %).
- **Qwen3.8-27B 2×:** 248.7 against 248.4 tok/s (band ±3 %); 1,670 against 1,687 tok/s (band ±3 %).
- **Qwen3.8-27B 1×:** 130.6 against 130.7 tok/s (band ±3 %); 893 against 891 tok/s (band ±3 %).
- **ThinkingCap 2×:** 243.7 against 244.0 tok/s (band ±3 %); 1,674 against 1,679 tok/s (band ±3 %).
- **Nemotron 3.5 Super VL:** 98.3 against 104.8 tok/s (−6 %, inside this row's band of ±9 %); 5,111 against 5,082 tok/s (±3 %).

Every carried lane booted to the same KV pool as on 3.0.2.1.

Against 3.0.2.1:
- **Qwen3.8-27B 4× and ThinkingCap 4×:** decode +20 % at 4K thinking on (315.5 against 262.0 and 287.2 against 240.1
  tok/s), +15 % and +17 % at 131K, and +15 % and +18 % at exact 262K (267.2 and 274.2 tok/s; median of 3 sends,
  266.7–277.6 and 265.2–276.0); thinking off +10 % to +20 % at every depth. The gain is the time per decode step, from
  the four-card P2P decode settings now on by default: a median event interval of 12.8 ms against 15.4 ms at 4K, with
  the tokens per event level. Over 6 sends at exact 262K the 27B gives 275.4 tok/s thinking on (266.7–299.7) and
  181.1 tok/s off (173.0–205.7). Cold prefill 0 % to +1 %; eight agents thinking on +4 % and +2 % (short overlap windows,
  3.41 and 3.61 s), thinking off 0 % and +2 % (857 and 875 tok/s). GSM8K-200 thinking off 195/200 and 194/200
  (3.0.2.1: 195/200 and 193/200).
- **Flash-Next 4× 20 GB:** decode +4 % / 0 % at 4K / 131K thinking on and 170.8 tok/s at exact 262K (+3 %; sends
  163.4–176.8); cold prefill +5 % to +6 % (the 3.0.2.1 20 GB rows were measured on that release's previous build,
  before its prefill runs change).
- **Ornith 1.5:** thinking on, decode is level with 3.0.2.1 at 4K (152.1 against 148.7 tok/s) and 105.8 tok/s at
  exact 262K (−1 %; sends 101.7–112.2). At 131K the median is 106.4 tok/s (−13 %; sends 97.9–124.5):
  two of the three replies stopped by themselves at about 187 tokens, with fewer tokens per step, and six other
  131K texts on the same engine path gave 117.5 tok/s (115.9–121.0; −4 % against 3.0.2.1's 122); with MTP the number of tokens per
  step follows the text generated. Thinking off −5 % to +4 %. Cold prefill +1 %; eight agents +1 % thinking on and −1 %
  off. GSM8K-200 195/200 thinking on and 192/200 off (3.0.2.1: 195/200 and 191/200).
- **ThinkingCap 4×:** GSM8K-200 thinking on 197/200 (3.0.2.1: 196/200).

**Hy4 Flash (new):** measured on 2026-11-20 and 2026-11-21 on the same install, with its own driver (not the frozen
ladder above): one stream, thinking on at effort high (the lane's served default), T=0, each send a cold prefill,
256 tokens out (128 at exact 262K), median of 3 sends; decode tok/s = (completion tokens − 1) / (last − first token
time). DFly2 drafts; K=3 is the shipped default.

| Checkpoint | GPUs | KV pool, tokens | Decode, tok/s, 4K / 128K / 262K | 262K prefill | 8 agents | GSM8K-200 |
|---|---|---|---|---|---|---|
| Hy4 Flash (`hy4flash-quad-3090`) | 4× | 609,398 | 75.7 / 67.1 § / 89.3 § | 1,384 tok/s § | not run | not run |
| Hy4 Flash (`hy4flash-octo-3090`) | 8× | 4,196,751 (estimate) | untested on hardware | untested | untested | untested |

§ Measured at K=5 (the boot of the K sweep that ran every row, prefill included), not at the shipped K=3. At 4K: K=3 75.7 tok/s (13.19 ms per token: median event
interval / tokens per step), K=5 75.3 (13.33 ms), K=7 68.1 (14.77 ms), DFly2 off 45.1 (22.05 ms). 128K is a
130,816-token prompt (sends 66.3–71.4 tok/s), 262K is exactly 261,888 tokens (sends 77.6–89.7). Cold prefill
1,672 tok/s at 10,240 tokens and 1,608 tok/s at 102,400; 262K time to first token 189.3 s. The 8-card
pool is the block arithmetic of the 4-card row, not a boot.

Every row except Hy4 Flash is in the bench cards; the Hy4 Flash rows are in this section and the `hy4flash-quad-3090` profile evidence. Measured on 3.0.2.2: [Flash-Next 4× 20 GB](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/flash-next/benchmarks/2026-11-21/BENCH-CARD.md) · [Qwen3.8-27B 4×](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/qwen38-27b/benchmarks/2026-11-21/BENCH-CARD.md) · [ThinkingCap 4×](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/thinkingcap/benchmarks/2026-11-21/BENCH-CARD.md) · [Ornith 1.5](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/ornith1.5/benchmarks/2026-11-21/BENCH-CARD.md). Carried from 3.0.2.1: [Flash-Next](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/flash-next/benchmarks/2026-11-12/BENCH-CARD.md) · [Swift1.5](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/swift1.5/benchmarks/2026-11-12/BENCH-CARD.md) · [Swift1.5-Huihui](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/swift1.5-huihui/benchmarks/2026-11-12/BENCH-CARD.md) · [Qwen3.8-27B](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/qwen38-27b/benchmarks/2026-11-12/BENCH-CARD.md) · [ThinkingCap](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/thinkingcap/benchmarks/2026-11-12/BENCH-CARD.md) · [Nemotron 3.5 Super VL](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/nemotron-super-vl/benchmarks/2026-11-12/BENCH-CARD.md).

### Before you upgrade

- **New wheel.** The wheel is `vllm-0.33.0+merlin3.0.2.2.c56eeed392-cp313-cp313-linux_x86_64.whl`; `release/merlin-wheel.sha256` names it, so this checkout refuses the 3.0.2.1
  wheel. The wheel's file name now carries the release (`...+merlin3.0.2.2...`), so it differs from the 3.0.2.1
  wheel's. Its package description is now a fixed text, and it declares `jinja2 >= 3.1.6` (the version the release
  lock already pins). Compiled files embed their build date, so a rebuild of the same sources is not byte-identical:
  check a wheel by its published sha256 (`release/merlin-wheel.sha256`), not by rebuilding it.
- **Stop the server before you update.** The engine is installed editable, so `git pull` changes the source a running
  server imports. Every server started from the checkout now holds `.merlin/serve.lock`, and `./setup.sh` refuses to
  reinstall while one runs. A server started by the 3.0.2.1 launcher does not hold the lock: restart it once after
  updating.
- **The launchers check the installed native code at every start, for every model family.** A tree without
  `.build-source` (an install that `./setup.sh` or `release/install-env.sh` never recorded) is refused until
  `./setup.sh` records it, and stale or modified native sources or changed build products are refused with the files to
  commit, remove or repair. A bare checkout used only to launch an installed wheel, and a copy without Git metadata, are
  judged on their recorded product hashes and start. `MERLIN_SKIP_NATIVE_CHECK=1` skips the native-source and FlashInfer
  checks, with a warning on every start; see [release/README.md](../release/README.md).
- **Three switches accept only `0` or `1`.** `MERLIN_REPACK_RELEASE`, `MERLIN_LOAD_PEAK_LOG` and
  `MERLIN_QWEN3_LITERAL_SPANS` stop the start with an error naming the variable for any other value (`true`, `yes`, an
  empty value). Unset keeps the default.
- **Only the literal loopback addresses count as local.** `127.0.0.1` and `::1` serve without an API key and without a
  warning; `localhost` is a name and no longer counts. Setup saves a `localhost` answer as `127.0.0.1` and says so, and generates a key for any other
  bind. `merlin serve` with `HOST=localhost` and no key prints the no-authentication warning. A saved specific address
  (for example an IPv6 address or `::`) is kept when the Access question is asked again, offered as `keep`.
- **The 27B and Nemotron 3.5 Super VL launchers refuse `--disable-chunked-mm-input` with a long-prefill cap** (`LPT` /
  `--long-prefill-token-threshold` above 0): an image longer than the cap could stall scheduling. Remove the flag or set
  `LPT=0`.
- **Output bytes change** (see Highlights): content after the reasoning block no longer starts with whitespace, in
  streamed and non-streamed replies; non-streamed content keeps the whitespace before a tool call; non-streamed replies
  return text written after a tool call. Clients that compare replies byte for byte with 3.0.2.1, or that relied on the
  leading whitespace, will see these differences; tool calls themselves are unchanged.
- **`/v1/messages` and `/v1/responses` streams now get the SSE keep-alive** that `merlin serve` turns on (a `: keep-alive`
  comment line every 15 s while a stream sends nothing), as `/v1/chat/completions` and `/v1/completions` already did.
  `-- --sse-keep-alive-interval 0` turns it off.
- **The DFlash2 drafter's folder follows `--models-dir`** (Flash-Next family, `--spec dflash2` only). With
  `--models-dir DIR`, a new download goes to `flash-next-dflash2` beside `DIR` instead of `~/models/flash-next-dflash2`.
  A drafter already in `~/models/flash-next-dflash2` keeps being used while there is none beside `DIR`, so nothing is
  downloaded again; when both exist the one beside `DIR` is used. The start-up note names the folder it takes.
  `DFLASH2_MODEL` still overrides both. With the default `~/models/<model>` both places are the same folder.
- **Metrics:** `vllm:merlin_kv_host_tier_census_events_total{event="restore_failed"}` (and the write-back log's
  `restore_failed` field) now counts restore failures with the census off, where it stayed 0 before; the gauge series
  `vllm:merlin_kv_host_tier_census{observation="host_rows_duplicate_running"}` and
  `{observation="host_rows_duplicate_imminent"}` are removed (never measured, always 0); a failed store copy now logs
  `SimpleCPUOffload: store copy for event N failed; the host copy is dropped` instead of the restore wording.

### Fixes

- **Streamed content after the reasoning no longer depends on where the stream is cut.** In 3.0.2.1, when whitespace after the reasoning
  block was followed by text and a tool call, the streamed content changed with the delta boundaries: cut inside or
  right after that whitespace, the whitespace moved to the end of the text (`"\nAnswer\n\n\n"` or `"Answer\n\n\n\n"` instead of
  `"\n\nAnswer\n\n"`). The content is now the same at every cut.
- **A stuck KV RAM cache lock now fails with a message after 900 s instead of hanging the boot.** The tier's ranks
  take a host-wide lock (`/tmp/merlin-kv-host-tier.lock`) one at a time while they allocate their arenas. A process that
  held it for good, or a second account on the same host, used to block every later boot with no output, or die with a
  bare `PermissionError` when it tried to create the file. The file is now opened read-only when it exists (any account
  can lock it), created only when it is missing, refused when it is a symbolic link or not a regular file, and waited
  for at most `MERLIN_KV_HOST_TIER__ARENA_LOCK_TIMEOUT_S` seconds (default 900; the measured wait of a four-rank 96 GiB
  boot is 64 s). A rank that has waited 5 s logs one line saying so, and each rank logs how long it held the lock. On a
  timeout the error names the file, its owner and how to find the holder (`fuser` / `lsof`). Nothing changes for a boot
  that is not blocked.
- **KV RAM cache admission:** a copy the write-back refuses no longer frees a host row first; a request whose total
  need is zero is not charged the full admission reservation; copy-on-write refusals and the restore retry bounds are
  kept on host-tier admission, and a returning request with no work left is logged once and skipped. None of these
  changes output tokens.
- **`/v1/responses` refuses two different tools that would reach the model under one name** (for example a function
  and a namespace member that flatten to the same `<namespace>__<name>`) with a 400 that names it. The same tool listed
  twice is not refused.
- **`/v1/messages` merges adjacent turns of the same role** before converting them, so a history split into several
  user or assistant turns gives the same prompt as the one-turn form. Block order and `tool_use` ids are kept, and
  system turns stay boundaries.
- **`/v1/completions` counts cached prompt tokens once per prompt:** repeated stream chunks and the `n > 1` choices of
  one prompt no longer add to the cached count twice.
- **`prompt_logprobs` with the top-20 bound** is admitted with a smaller shared chunk where it was refused at the full
  chunk; a request that cannot fit on its own is still refused.
- **A non-FP8 KV cache uses unit k/v scales** on compressed-tensors checkpoints (a bfloat16 or float16 cache, or a layer
  skipped with `--kv-cache-dtype-skip-layers`), instead of the checkpoint's FP8 scales. The shipped rows serve FP8 KV
  and are unchanged.
- **Server load tracking releases each request once.** A request whose client disconnected could be released twice,
  which lowered the server-load figure below the real load.
- **`merlin serve --instances N` probes readiness over HTTPS** when the server is started with TLS, and refuses a
  readiness probe it cannot make before it starts any server.
- **Setup keeps a specific bind address** instead of widening it, writes IPv6 endpoints in brackets, and a failed
  install restores the checkout's build products and native records together with the previous venv (they are copied
  to `.merlin/products-old-*` for the length of the install).
- **`merlin doctor`** builds every report section from one configuration, refuses a report path that is not a regular
  file, and its GPU probe has a deadline. Before installing, setup checks again, under the install lock, that the
  checkout is still the planned commit with no modified tracked file.
- **The native-build check warns** when the FlashInfer the server will import is not the recorded patched copy or cannot
  be verified, and resolves a bare Rust-frontend name on the `PATH` the engine gets. Both only warn.
- **The 27B four-card profiles advertise 131K session counts that fit the pool:** 14 instead of 15 on `tp4-sm80-24g`
  and 62 instead of 63 on `tp4-sm80-80g` (estimates).
- **The manual downloads in the model READMEs pin the revision setup downloads.** The Flash-Next, Qwen3.8-27B and
  ThinkingCap READMEs and the engine README ran `hf download` without `--revision`, so their `sha256sum -c` step failed
  once the Hugging Face repository moved on. Every manual download in the docs now names the revision that the model's
  `checkpoint.sha256` and `release/download-sizes.json` record, the same one `./setup.sh` fetches.
- **The DFlash2 drafter follows `--models-dir`.** `./setup.sh --spec dflash2` put the drafter in
  `~/models/flash-next-dflash2` whatever `--models-dir` said. Setup and `merlin serve --spec dflash2` now use
  `flash-next-dflash2` beside the checkpoint folder; `DFLASH2_MODEL` still wins, and a drafter already in
  `~/models/flash-next-dflash2` is still found (see Before you upgrade). With the default models folder nothing moves.
- **Speculative decoding with sampling: the resample insert kernel launches with one warp.** The kernel that inserts a
  resampled token (`_insert_resampled_kernel`) reads the count of sampled tokens and stores that count plus one in
  place. Launched with Triton's default four warps, a delayed warp can read the incremented count and index past the
  request's logits rows, which faults on the temperature load; upstream reports `Warp Out of range Address` core dumps
  with Gemma 4 MTP at four speculative tokens. The launch now passes `num_warps=1`, the change of vllm-project/vllm#66048
  (by shustovTE, in vLLM 0.34.0); the other launches in the file already did. The sampling algorithm and every other
  launch are unchanged. Sampled tokens are unchanged.
- **`P2P=ipc` needs peer access inside each tensor-parallel group only.** In ipc mode NCCL runs with
  `NCCL_P2P_DISABLE=1`, so pipeline send and receive and the expert-parallel collectives go through host shared memory;
  only the PCIe-IPC all-reduce maps peer buffers, and the engine builds it on the tensor-parallel group alone. The
  check now asks for CUDA peer access and a BAR1 of at least 1 GiB between the cards of each tensor-parallel group of the
  chosen row's layout (contiguous runs of `tp` cards in rank order), not between every selected pair.
  - `merlin serve` takes `P2P=ipc` into profile selection, so a refused request fails there; when no usual card set
    passes, an ipc row may take peer-connected groups out of order (for example `CUDA_VISIBLE_DEVICES=0,2,1,3`).
  - Refusals name the failed pair or card (`TP pair (GPU 2, GPU 3) has no CUDA peer access`,
    `GPU 5 BAR1 256 MiB < 1 GiB`); `P2P=on` and a partial matrix in auto name the pairs without peer access. The
    unreadable-matrix hint names the serve control (`P2P=ipc` on Flash-Next, `P2P=on` on the 27B and Super VL).
  - `P2P=on` keeps the all-pairs and BAR1 requirements; `on`, `off` and unset select as before.
- **Setup's 20 GB messages:** the recommendation on a host without a Flash-Next layout names the 4 x 20 GB layout, the
  cold-expert note says what the profile check found instead of a bare status word, and the untested notice is cut
  between words and never ends on a number without its unit.

### Engine

- **Parser self-test at every boot:** the served chat template and the tool and reasoning parsers are round-tripped
  once in a background helper on a private tokenizer, comparing the exact stream and the whole text. A mismatch or
  missing coverage is logged as a warning (`Parser/template self-test (...)`) and never blocks the server.
  `merlin doctor --parser-selftest <checkpoint>` runs the same check without a server. It has no off switch. Its cost,
  measured on four boots on 4 × RTX 3090 (Flash-Next with 24 agents, 27B on four cards and on two, and the Flash-Next
  20 GB-card rows emulated) and on a CPU host: the check runs on a background thread for 0.87 to 0.98 s on the four
  boots (about 0.85 s on the CPU host) and the server becomes ready without waiting for it; before start-up completes it takes a
  synchronous snapshot of 0.25 to 0.37 s (CPU host); on the CPU host the server process gains no memory, and a short-lived helper
  process peaks at about 240 MiB for about one second.
- **`/v1/models` adds `kv_cache_capacity_tokens`:** total KV cache tokens shared by all requests on this server (the
  engine's KV pool, the same figure the boot line `GPU KV cache size: N tokens` prints, e.g. 2,012,105 on 27B TP4 and
  924,993 on Flash-Next fn-quad-3090; the minimum over the engines a server routes to; null for render-only servers or
  engines without a KV pool). A single request is limited by `max_model_len`, not by this figure. It does not shrink
  with occupancy. Like the boot line, it is sized in `max_model_len`-length requests, so on hybrid models it depends on
  `max_model_len`.
- **New metric:** `vllm:merlin_scheduler_policy_events_total{policy,event}` carries prefill-run and decode-first counter
  deltas.
- **MTP draft layers** are built at their runtime index on single-stage layouts when every by-name lookup agrees
  (otherwise, and on every pipeline-parallel layout, the previous construction runs, with one warning), the draft step reaches the MTP module, and the speculative config reads one
  module count. Outputs are bit-identical on the 27B and ThinkingCap.
- **Diagnostics, all off by default and none changing a token or a policy decision:**
  - `MERLIN_SPEC_RESIDUAL_DIAG=1` counts the rejection sampler's residual draws per rank on the device (rejection
    events, residual draws with no finite mass, draws outside the support, token 0 at a rejection) and keeps a ring of
    the first 4,096 zero-mass events. A counter line goes to the engine log every 512 verify steps and at shutdown, and
    `MERLIN_SPEC_RESIDUAL_DIAG_OUT` names a directory for a per-rank JSON dump. Every rank that builds a rejection
    sampler logs one line that reads back the stable residual setting, the diagnostic switch and the sampling methods.
  - `MERLIN_KV_TIER_DIAG=1` logs each host restore as one line per event with the scheduler step and wall time
    (lease-ready, slot-start, batch-issue, batch-commit, retire, first-compute; the slot-start and first-compute lines
    carry the step the request headed the seat queue, `-1` when it never did), a restore-step line per active step (cap waiters, slots in use, issued and unissued restore rows), one line per
    `never_fit` verdict with its owners, rows and the met block, and one `dup_first_unguarded` line per unit given up early
    and then lost. That last line names the key whose loss ended the unit, whether that key was one of the early-freed
    ones (`1`, `0`, or `-1` when the loss site names no key), how many early-freed keys still have a GPU block, the
    request, the path that took the GPU twin and the stack that recorded the loss. The plans line also reports the
    waiting-last evictions by claim and queue-rank bucket, and the restore seatless-start and seat-hold counters when
    those switches are on.
  - `VLLM_MERLIN_GRAMMAR_STEP_DIAG=1` writes per-step grammar timings (see Highlights).
- **Hy4 Flash decode speed-ups, on by default on the hy4flash rows:** the hy4flash 4-card row
  (`hy4flash-quad-3090`, TP2 x PP2) turns on `MERLIN_HY4_INDEXER_FAST`, `MERLIN_HY4_SWA_WINDOW_REUSE`,
  `MERLIN_LATENT_IPC`, `MERLIN_HY4_DFLY_GRAPHS`,
  `MERLIN_HY4_INDEXER_SELECT` and `MERLIN_COLD_EXPERTS_ADAPTIVE` (that last one only with the cold-expert offload on),
  and DFly2 drafts 3 tokens instead of 5. The 4-card row also offloads cold experts by default on layers 26, 28, 30
  and 33 at hot fraction 0.25, from a calibrated profile shipped as
  `tools/merlin/profiles/expert_hot/hy4flash-p1-calibrated.json` (`MERLIN_COLD_EXPERTS=0` turns it off). The 8-card row (`hy4flash-octo-3090`) turns on the same set except
  `MERLIN_LATENT_IPC` (measured at TP2 only) and `MERLIN_COLD_EXPERTS_ADAPTIVE` (the row has no cold-expert offload).
  The TP4 DIAG row (`hy4flash-quad-3090-tp4`, new, `launch.py --profile` only) turns on none of them and offloads
  cold experts on layers 37-41 at hot fraction 0.25 from a uniform placeholder profile. `MERLIN_HY4_INDEXER_FAST`,
  `MERLIN_HY4_SWA_WINDOW_REUSE`, `MERLIN_LATENT_IPC`, `MERLIN_HY4_DFLY_GRAPHS` and `MERLIN_HY4_INDEXER_SELECT` are
  bit-identical: serial in-engine compares at temperature 0 match the stock path token for token.
  `MERLIN_HY4_SPARSE_DECODE` is opt-in: its ieee and split P modes are under accuracy qualification.
  `MERLIN_COLD_EXPERTS_ADAPTIVE` moves expert placement only: serial outputs are unchanged, and
  concurrent outputs vary run to run, as with any batch. `MERLIN_HY4_FUSED_ROUTER` is opt-in: as accurate as stock,
  not bit-identical. Export `NAME=0` to turn one off, or `SPEC_K=5` (on `launch.py`) for the earlier draft length.
- **Hy4 Flash KV pins are round byte counts with an engine fit:** the 4-card row pins 1,600,000,000 B per card
  (was 1.75 GiB) and chunks prefill at 1,024 tokens (was 2,048): 6,351 blocks of 251,904 B, an engine fit of 2 x 262K
  or 4 x 128K, 609,398 tokens measured (prefix caching on, FP8 `fp8_ds_mla`). The pin keeps at least 524 MiB free on
  every card at idle and at the warm-up peak with DFly2 at K=3 and K=7. The 8-card row (`hy4flash-octo-3090`) is configured for `max_model_len` 1,048,576 at
  10,800,000,000 B per card, an estimate of 4 x 1M (4,196,751 tokens). It is untested on hardware.
- **Bench tools you can run (no engine change):** `benchmarks/suite/run.py` runs the benches behind the published
  bench cards (single-stream decode, cold prefill, time to first token, the exact 262K row and the needle panel)
  against any OpenAI-compatible Merlin server, with the cards' prompts, output caps, validity rules and medians
  ([README](../benchmarks/suite/README.md)). `benchmarks/agentic/agentic_bench.py` runs 1, 2, 4 and 8 coding or
  research agents at once and reports output and total tok/s, prefix-cache hit share, task success and step latency,
  offline and from bundled data ([README](../benchmarks/agentic/README.md)). Both use the standard library only.
- **Tests and developer tooling (no product change):** the wheel audit requires the full member set, a valid `RECORD`
  and a scan of every member, and audits the built wheel's metadata (version, description, `Requires-Dist`,
  `Requires-Python`, no shipped test fixtures); the package description is inlined in `pyproject.toml`, so a README-only
  commit no longer changes the wheel. The knob-invariance check compares refusals and rejects incomplete checks; import
  formatting is fixed in three entrypoint files. The load-transaction
  return state in `simple_kv_offload` was renamed with no behaviour change.

### New flags and environment variables

| Name | Where | Default | What it does |
|---|---|---|---|
| `MERLIN_KV_HOST_TIER__ARENA_LOCK_TIMEOUT_S` | engine (KV RAM cache) | 900 | Seconds a rank waits for the host-wide arena lock before it stops with an error naming the file. Positive integer. |
| `MERLIN_KV_HOST_TIER__EVICT_DUPLICATES_FIRST` | engine (KV RAM cache) | **1** (was 0) | When the host cache needs room it first gives up copies the GPU still holds in its free pool, then sessions only the host holds. `0` keeps the earlier order. |
| `MERLIN_KV_HOST_TIER__EVICT_WAITING_LAST` | engine (KV RAM cache) | **1** (was 0) | When the host cache needs room it keeps the saved sessions that requests already waiting in the queue will use until last. `0` keeps the earlier order. |
| `MERLIN_KV_HOST_TIER__GUARD_REQUIRED_KEYS` | engine (KV RAM cache) | **1** (new) | With duplicates first on, a session whose host copy was given up early is also guarded on the other pages it needs that only the GPU still holds: an admission that would take them waits (at most two walks) while the session is copied again, as for the pages given up. `0` guards only the pages given up. Acts only with `MERLIN_KV_HOST_TIER__EVICT_DUPLICATES_FIRST` on. Exactly `0` or `1`. |
| `MERLIN_KV_HOST_TIER__MAX_ASSEMBLING` | engine (KV RAM cache) | **8** (was 2) | Units copied to the host at once whose landed rows are held until the unit is complete. `2` is the earlier value. |
| `MERLIN_KV_HOST_TIER__COPY_CREDITS_D` | engine (KV RAM cache) | **64** (was 32, the value of `COPY_CREDITS`) | Copy (GPU to host) rows in flight per rank. Unset, it follows `MERLIN_KV_HOST_TIER__COPY_CREDITS` when that is set explicitly and is 64 when neither is set. `32` is the earlier value. |
| `MERLIN_KV_HOST_TIER__RESTORE_START_ANY_STEP` | engine (KV RAM cache) | 0 (opt-in) | `1`: a waiting restore's copy starts on any step a restore slot is free, also while every running seat is taken, so the restored request takes the next free seat ahead of requests sent after it. Unset or `0` keeps the earlier order. Opt-in: it gains restore waits (returns reach their first token sooner) but, measured alone on the 27B at 96 GB with the KV RAM cache on, it costs about 1.9 percentage points of hit rate and adds unguarded losses. |
| `MERLIN_KV_HOST_TIER__RESTORE_CREDITS_PER_SLOT` | engine (KV RAM cache) | **1** | The restore copy budget is `COPY_CREDITS` rows per restore slot (64 by default) instead of 32 rows shared by every restore in flight. `0` shares one budget. Measured alone on the 27B at 96 GB with the KV RAM cache on, it cost no hit rate (98.90 % of the trace's ceiling, no unguarded losses). |
| `MERLIN_KV_HOST_TIER__SHARED_ROW_LONE` | engine (KV RAM cache) | 0 (experimental) | `1`: a block with more than one owner (for example the first page of a shared system prompt) is copied to the host on its own, only when the union of its owners would never fit the host cache; any union that fits fans out to the owners' members as with `0`. The owners still hold the row on landing, but a unit whose held rows are all such shared rows takes no assembling slot. Exactly `0` or `1`; not measured on GPUs. |
| `MERLIN_KV_TIER_DIAG` | engine (KV RAM cache) | off | `1` logs host-tier decisions (new in 3.0.2.2: the restore lifecycle, `never_fit` verdicts and `dup_first_unguarded` lines; see Engine). Exactly `0` or `1`. |
| `MERLIN_KV_HOST_TIER__RESTORE_SEAT_HOLD` | engine (KV RAM cache) | 0 (opt-in) | `1`: when a running seat frees while the oldest waiting request's restore copy is still in flight, the seat waits for it (one hold at a time, at most 3 s) instead of going to a request sent later, so restores keep their place in the queue. Acts only with `MERLIN_KV_HOST_TIER__RESTORE_START_ANY_STEP` on, so it carries that switch's cost. Unset or `0` keeps the earlier order. |
| `MERLIN_SKIP_NATIVE_CHECK=1` | every launcher | off | Skips the native-source and FlashInfer provenance checks, with a warning on every start. Only the exact value `1`; build-product checksums are still checked. |
| `merlin doctor --parser-selftest <checkpoint>` | `merlin doctor` | off | Round-trips a fixed reasoning and tool-call turn through the checkpoint's chat template and parsers (tokenizer files only). Takes `--reasoning-parser`, `--tool-call-parser`, `--chat-template`, `--chat-template-kwargs`. Warn-only. |
| `--sse-keep-alive-interval` | vLLM; 15 from `merlin serve` | 0 in the engine | Now also covers `/v1/messages`, `/v1/responses` and `GET /v1/responses/{id}?stream=true`. |
| `VLLM_DRAFT_BOUNDED_PLAN`, `VLLM_GDN_DECODE_FASTPATH`, `VLLM_GDN_SHARED_ALIGN_INDEX`, `VLLM_TARGET_SEQ_LENS_ASYNC` | 27B launcher, `27b-tp4-3090` with `P2P=on` | **1** (was unset) | Four-card P2P decode settings (see Highlights). Your own value is kept. |
| `VLLM_MERLIN_PREFILL_RUNS_TICK_COSTS` | Flash-Next launcher, `SPEC=dflash2` at chunk 2048 | **289.0,22.6,0.4** (was the engine default) | DFlash2's prefill-runs tick costs (see Highlights). An exported value wins. |
| `VLLM_MERLIN_STRICT_LENGTH_TABLE` | engine (tools with `"strict": true`) | **1** (new) | Applies a strict string's `maxLength` from a per-tokenizer length table instead of a grammar budget (see Highlights). `0` compiles the tag as given. Only `0` and `1`. |
| `VLLM_MERLIN_STRICT_STALL_GUARD` | engine (tool-call requests) | **1** (new) | Ends a request whose mask fills keep taking long (see Highlights) with an error. `0` turns the guard off. Only `0` and `1`. |
| `VLLM_MERLIN_STRICT_STALL_FLOOR_MS` | engine (tool-call requests) | 300 | CPU milliseconds a single mask fill must take before it counts toward the guard. A whole number from 1 to 600,000. |
| `VLLM_MERLIN_STRICT_STALL_BUDGET_MS` | engine (tool-call requests) | 5000 | Counted slow-fill milliseconds at which the guard ends the request. A whole number from 50 to 3,600,000. |
| `VLLM_MERLIN_STRICT_STALL_WINDOW` | engine (tool-call requests) | 64 | Number of a request's latest fills the guard counts over. A whole number from 1 to 100,000. |
| `VLLM_MERLIN_GRAMMAR_STEP_DIAG` | engine | off | `1` writes one NDJSON line per engine step with the accept, trim and per-row mask fill times and the GPU time between the forward pass and sampling. |
| `VLLM_MERLIN_STRICT_WS_CAP` | engine (tools with `"strict": true`) | 64 | Caps each whitespace run a strict tool call may write, between parameters and inside JSON values, at this many characters (twice that after a JSON parameter, where two runs meet). A whole number from 1 to 128: the cap bounds the parser memory and mask time a long run costs, so it cannot be turned off, and 0 or a value out of range stops the start. String values are not capped. |
| `MERLIN_REPACK_RELEASE`, `MERLIN_LOAD_PEAK_LOG`, `MERLIN_QWEN3_LITERAL_SPANS` | engine | unchanged | Now only `0` or `1`; any other value stops the start. |
| `kv_cache_capacity_tokens` | `/v1/models` | n/a | The engine's KV pool in tokens (see Engine). |
| `error` (stored response), `error` event | `/v1/responses` | n/a | A failed stored response carries its error; a failed stream ends with an `error` event. |
| `vllm:merlin_scheduler_policy_events_total` | metrics | n/a | Prefill-run and decode-first counter deltas. |
| `VLLM_SPEC_STABLE_RESIDUAL` | engine | **1** (was 0) | The underflow-safe rejection-sampler residual is on by default; `0` restores the 3.0.2.1 residual. Only `0` and `1` are accepted. |
| `MERLIN_SPEC_RESIDUAL_DIAG`, `MERLIN_SPEC_RESIDUAL_DIAG_OUT` | engine | off | Debug counters for the rejection sampler's residual draws, with an optional per-rank JSON directory. Sampled tokens are unchanged. |
| `MERLIN_HY4_INDEXER_FAST` | engine (Hy4 Flash) | **1** on `hy4flash-quad-3090` and `hy4flash-octo-3090`, 0 elsewhere | `1`: the compressed indexer's FWHT and FP8 steps run as one kernel (bit-identical) and IndexPool scoring skips tiles no query can reach (same scores). |
| `MERLIN_HY4_INDEXER_FAST2` | engine (Hy4 Flash) | 0 (experimental) | `1`: experimental gated pooling in the compressed indexer, with a different pooling reduction order. Not qualified for serving; leave it off. |
| `MERLIN_HY4_INDEXER_SELECT` | engine (Hy4 Flash) | **1** on `hy4flash-quad-3090` and `hy4flash-octo-3090`, 0 elsewhere | `1`: the IndexPool group top-k's masking, packing and merge steps run as fused kernels around the same top-k and sort. Bit-identical. |
| `MERLIN_HY4_SWA_WINDOW_REUSE` | engine (Hy4 Flash) | **1** on `hy4flash-quad-3090` and `hy4flash-octo-3090`, 0 elsewhere | `1`: the sliding-window causal rows are built once per forward and reused by the later sliding-window layers with the same window. Bit-identical. |
| `MERLIN_HY4_SPARSE_DECODE`, `MERLIN_HY4_SPARSE_DECODE_HEAD_BLOCK` | engine (Hy4 Flash) | 0 (opt-in); head block 32 when the layer has 32 or more heads | `1`: sparse MLA decode and speculative verify run in Merlin's kernel (split P by default: the softmax weights in a high and a low BF16 part; or FP32 "ieee" P). Not bit-identical to stock; the ieee and split modes are under accuracy qualification, so it stays opt-in. `HEAD_BLOCK` (16 or 32) sets heads per CTA. |
| `MERLIN_HY4_FUSED_ROUTER` | engine (Hy4 Flash) | 0 (opt-in) | `1`: for batches of up to 32 rows the router's gate projection runs in a Triton kernel (FP32 accumulation, at least as accurate as cuBLAS against an FP64 reference), then the stock top-k; larger batches use the stock path. As accurate as stock, not bit-identical (a different summation order); it chose the same experts as the stock router on every row of our tests. |
| `MERLIN_HY4_DFLY_GRAPHS` | engine (Hy4 Flash) | **1** on `hy4flash-quad-3090` and `hy4flash-octo-3090`, 0 elsewhere | `1`: the DFly2 drafter's steps are captured as full CUDA graphs instead of running eagerly. Bit-identical. |
| `MERLIN_LATENT_IPC` | engine (Hy4 Flash) | **1** on `hy4flash-quad-3090`, 0 elsewhere | `1`: the LatentMoE latent all-reduce (width 1536) also runs on the PCIe IPC all-reduce instead of falling back to NCCL. Bit-identical at TP2. Not on the 8-card row (TP4, not measured). |
| `MERLIN_HY4_FUSE_IHC` | engine (Hy4 Flash) | 0 (off) | `1`: fused iHC boundaries in the Hy4 Flash decoder layer. Bit-identical to the stock kernels (including the 256-thread launch the stock RMS norm uses for 256 or more tokens). Off by default. |
| `MERLIN_COLD_EXPERTS_ADAPTIVE`, `MERLIN_COLD_EXPERTS_ADAPTIVE_PERIOD`, `_SWAPS`, `_WINDOW`, `_MARGIN`, `_MMAX` | engine (cold-expert offload) | **1** on `hy4flash-quad-3090` when the cold-expert offload is on, 0 elsewhere; 8 / 4 / 64 / 2 / 32 | `1` (with `MERLIN_COLD_EXPERTS`): every `PERIOD` steps each offloaded layer swaps up to `SWAPS` of its most-used cold experts into the GPU slots of its least-used hot ones, by byte copy outside the CUDA graphs. Placement only: serial outputs are unchanged; concurrent outputs vary run to run, as with any batch. Swap totals are logged when they change and at shutdown. |
| `MERLIN_EXPERT_HOT_COUNTS`, `MERLIN_EXPERT_HOT_WINDOWS`, `MERLIN_EXPERT_HOT_WINDOW_STEPS`, `MERLIN_EXPERT_HOT_MMAX`, `MERLIN_EXPERT_HOT_POLL_S` | engine (calibration) | off | Count routed-expert use per layer into per-rank JSON files, for building a cold-expert profile. Calibration only; does not change outputs. |
| `DFLY` | hy4flash launcher | **1** (DFly2 on) | `0` turns the DFly2 drafter off; only `0` or `1`. The measured 4-card pool was read with DFly2 on. |
| `COLD_STAGE` | hy4flash launcher | the last PP stage | With `MERLIN_COLD_EXPERTS` on, the PP stage the named cold-expert layers must sit on (`0` to PP - 1); ignored with a note when the offload is off. The KV pin is fixed per row, so the VRAM the offload frees is headroom and the KV pool does not change. |
| `ENGRAM` | hy4flash launcher | `fp8` | `fp8` serves the FP8 Engram pack, `bf16` the BF16 Engram pack. The checkpoint's `config.json` must agree (`engram_fp8_embedding` true = FP8; false or absent = BF16), else the launcher stops with both named. Never passed to the engine, which reads the tables' dtype from the checkpoint. |
| `--engram fp8\|bf16` | `./setup.sh --model hy4flash` | `fp8` | The Engram pack to plan, check the host for (host RAM, memlock, disk) and serve; it starts the launcher with `ENGRAM` set to match. Refused on every other model. |
| `SPEC_K` | hy4flash launcher | **3** (was 5) | DFly2 draft length on the hy4flash rows, set on `tools/merlin/launch.py`. `./setup.sh` starts a row at its default and drops a `SPEC_K` export. |
| `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` | hy4flash launcher | **64** on the hy4flash rows (the engine default is 512) | MiB of IndexPool scoring logits per slice. At 64 a prefill step past about 130K tokens of context is scored in more row slices, one extra scoring pass and all-gather per layer per slice, so the prefill memory stops growing with context. Bit-identical: the same per-token selection (slice bounds are equal on every DCP rank). An exported value wins. |
| `MERLIN_MOE_REPACK_CHUNK_MB` | engine (Marlin WNA16 MoE load) | 64 | Input MiB per expert chunk when post-load processing repacks a Marlin MoE layer in place, which bounds the load peak; `0` is the stock whole-layer repack. The packed weights are the stock ones. A whole number; anything else stops the start. |
| `MERLIN_MOE_CHUNK_TOKENS` | engine (Marlin MoE) | 0 (opt-in) | `N`: a step of more than `N` tokens runs the Marlin MoE call over `N`-token slices, with its caches sized for one slice (less workspace memory). Not bit-identical to the one-call path for steps above `N`; graphs at or below `N` tokens are stock; prefill cost unmeasured. `0` is the stock path. |

### Known limits

- **A fresh install of the 3.0.2.2 wheel on the pinned lock passed** on 2026-11-21 on a 4× RTX 3090 host: a clean clone
  of tag `merlin-v3.0.2.2`, setup with no Hugging Face token and the wheel from the GitHub release; the environment check
  printed ENVIRONMENT VERIFIED, and the server booted and answered requests.
- **Hy4 Flash is new in this release.** The four-card row (`hy4flash-quad-3090`) is testing: its full-model runs
  passed on our 4 x RTX 3090 host at the 1,600,000,000 B pin (the same tokens as the stock kernels on serial prompts,
  262K prefill and decode with no out-of-memory, 13.19 ms per output token at K=3, a 609,398-token pool; the
  profile's evidence lists the decode and prefill rates), and kernel parity qualification is pending. The eight-card row (`hy4flash-octo-3090`, 4 x 1M) is untested on hardware. Hy4 Flash runs from `tools/merlin/launch.py` and `./setup.sh --model hy4flash`;
  `merlin serve` does not list it.
- **The KV RAM cache is not supported on Hy4 Flash yet.** On 4 x RTX 3090 its host copies were written but never
  restored, so it served no hits. `tools/merlin/launch.py` refuses `SWARM=1` and `MERLIN_KV_HOST_TIER_GIB` above 0 on
  every hy4flash row before the engine starts, and `./setup.sh` refuses `--kv-ram-cache` above 0 and `--swarm`.
- **The BF16 Engram pack is untested on hardware.** It needs about 198 GiB of host RAM available (118 GiB of pinned
  tables), more than our four-card host has; the Hy4 Flash figures above are the FP8 pack's.
- **Strict tool calls cost a little decode time at high concurrency** (1.03× at one stream, 1.00× at 8, 1.07× at 24
  on Flash-Next), the first request with a new bounded-string schema waits about 0.22 s longer than a repeat, and the
  first tool request after boot waits about 2.7 s longer (see Highlights). Strict stays opt-in.
- **Two value shapes in tool-call grammars are still slow, and the slow-fill guard ends them.** A string `pattern`
  that can contain `<` takes about 370 ms per mask fill, and a non-empty pattern (the `+` form) that can match spaces
  takes about 2 s per fill (measured on the CPU test host); the grammar writes both as xgrammar does (the `+` form would need thousands of states to stay
  exact). A request that keeps writing such a value reaches the guard's 5000 ms budget and ends with `Internal server
  error`; other requests continue. The guard is a backstop, not a fix.
- **DFlash2's cold prompts reach their first token about 18 to 19 % later** with the DFlash2 tick costs (see
  Highlights); `VLLM_MERLIN_PREFILL_RUNS_TICK_COSTS=139,25,1` restores the engine default.
- **The 27B `--swarm` KV RAM cache keeps its 48 GB default, and at that size it returns little on a busy trace.** On a
  144-session multi-turn agent trace on 4 × RTX 3090 (TP4, GPU pool 2,012,105 tokens), the server served from cache
  11.4 % of the trace's ceiling with the 48 GB host tier and 87.5 % with `--kv-ram-cache 96g`. At 96 GB the engine's processes peaked at
  about 121 GiB of host memory (about 73 GiB at 48 GB). These figures were measured on 2026-11-15, before the
  duplicates-first and waiting-last eviction orders became the defaults on 2026-11-18 (see Highlights).
- **With the KV RAM cache and the restore-start and seat-hold switches on, returning requests are mostly served from the host tier (opt-in).** The restore-start and seat-hold switches above (off by default; set each to `1`) with the per-slot credits (on by default) keep the queue in order: a return no longer jumps ahead while its prefix is still on the GPU, and by its turn that GPU copy has usually been reused, so it restores from host RAM. On a multi-turn agent trace on the 27B (TP4, 4 × RTX 3090, 96 GB KV RAM cache), returns were served 34 from GPU and 399 from the host tier (131 and 264 with the three switches off), and returns reached their first token sooner (p50 186 s against 260 s, p95 275 s against 358 s). The cost: measured alone on the 27B at 96 GB with the host tier on, `MERLIN_KV_HOST_TIER__RESTORE_START_ANY_STEP` costs about 1.9 percentage points of hit rate and adds unguarded losses, so it (and the seat hold, which needs it) stays off by default; unset or `0` is the earlier order. The per-slot credits alone cost nothing measurable and are on.
- **The 3.0.2.1 limits still apply** (the 20 GB rows untested on real cards, `tool_choice="auto"` and unfenced quoted
  markup, KV RAM cache restore waits), as do the 3.0.2 limits, except that inline code is now treated as code in
  tool-call markup (see Highlights).
- **The stable-residual repair is on by default** (it was off in 3.0.2.1). The failure it repairs (a rejected draft
  whose leftover distribution has no mass left in floating point) was not seen on Flash-Next or 27B TP4: 0 of 21,215
  rejections (14,132 and 7,083). With the same seeds, one request at a time, the repair changed no output token on
  either lane, and speed and the sampled GSM8K score stayed level. Other lanes (27B TP2 and TP1, ThinkingCap,
  Ornith, `SPEC=dflash2`) were not measured. `VLLM_SPEC_STABLE_RESIDUAL=0` restores the 3.0.2.1 residual.

### Docs

- Every user-facing 3.0.2.2 knob is in the table above; README Features links to it.
- SETUP gains the update steps for a checkout of a release tag and lists every folder setup writes under Uninstall;
  the README's manual install pins the checkpoint revision.
- The 27B README and reference state the KV RAM cache hit rates at 48 GB and 96 GB, the 27B reference the four-card
  P2P settings, and the Flash-Next reference the DFlash2 tick costs and the KV RAM cache lock timeout.
- A community bench card for Qwen3.8-27B on two modded RTX 3080 20 GB cards with dynamic-BAR1 P2P (2026-11-15,
  contributed by brandon-nuttall; the contributor's measurements, not the maintainers') is added, and the
  `27b-tp2-sm86-20g` row's P2P note and evidence cite it. The card and the note say that the dynamic-BAR1 driver
  (`noon-at-cgn/geforce-dynbar1-p2p`) is a patched third-party stack that Merlin does not ship or test, and that P2P
  stays off on the static-BAR1 595-era stack. The row stays untested by Merlin.
- The README credits link every handle; two names stay in NOTICE only.

## Merlin 3.0.2.1

2026-11-12. Built on vLLM 0.33.0, like 3.0.2, with the same seven models. This release fixes the KV RAM
cache slowdown on a full cache, ships the 4 × 20 GB Flash-Next family rows and changes five serving defaults: shared-prefix
checkpoints and prefill runs on Flash-Next, quoted tool calls kept as text on the Qwen3 parser, the
two-card 27B P2P levers, and Super VL's earlier turns keeping their thinking in the prompt.

### Highlights

- **The KV RAM cache no longer slows decode once it is full** (halt95/merlin-engine#11, reported by
  [jbeemer1](https://github.com/jbeemer1)).
  - **The cause:** once the host cache was full, the write-back planner rebuilt its list of eviction candidates on
    every step. One-stream decode fell from about 120 tok/s on a fresh cache to 72.6 tok/s on a full one, with the
    planner taking 78 % of the engine's step time.

  - **The fix:** the planner now keeps that list from step to step and re-derives only what changed. It picks the same
    blocks to evict as 3.0.2, with one exception: a stale pin count that could misclassify a block is fixed.
  - **Results:**
    - full cache, one stream: 72.6 → 122.3 tok/s, with the planner at 18.4 % (a fresh cache does about 120);

    - full cache, eight streams: 389–460 → 596 tok/s (two stock reference runs);

    - output tokens identical;
    - on a realistic multi-turn trace the hit rate stays at 97.4 % of what the trace can reuse, 0.25 points below
      3.0.2 and inside the run-to-run band.

    These figures come from the reporter's stress probe on 4 × RTX 3090 (thinking off, temperature 0, three
    fixed-length 800-token sends, steady-window tok/s), not the bench-card protocol. On ordinary chat output with
    thinking on, see the bench-card decode figures in the table below.
- **More KV RAM cache fixes.** None of these changes output tokens.
  - **A cancelled restore cleans up.** Before, a request cancelled while its restore waited between copy batches (or
    for its first batch) kept its GPU blocks until the server restarted, and an engine reset at that moment left the
    request waiting for good. Now an aborted request frees its blocks and a reset request recomputes. The host copies
    it read are kept.
  - **Host memory is fully reused.** Two cases left host rows that no conversation owned unavailable until a reset:
    two copies of the same block, and a row partly replaced by a newer turn. Both rows are now reclaimed.
  - **A conversation's previous turn is released once the next turn is stored,** also when the turn boundary falls
    inside an attention page. The turn just before the newest one is kept, so a retry, a regenerate or a fork of the last
    turn still restores from the cache.
  - **Admitting a new request beside a host restore no longer evicts a block that a waiting conversation needs.** The
    eviction forecast now counts the blocks the restore itself takes. This case was not seen on the shipped Flash-Next
    launch in a realistic soak.
  - **A returning conversation's restore keeps the GPU blocks it needs.** While its prefix is copied back from host
    RAM, new requests no longer take the blocks it still needs to finish its prefill. Ordinary running requests reserve
    nothing for it and are not preempted or slowed for it. A session on the streaming-input API (no shipped launcher
    uses it) leaves the restore the same room when it grows, and preempts itself if that room is all it lacks. If a restore still cannot get its blocks while nothing else runs, it goes back to the
    prefix cache and is admitted again, with no work lost, instead of waiting for good.
  - **With routed-expert capture on,** a host restore stops at the captured history, as a GPU cache hit does.
  - **Long runs with many preemptions** no longer grow a per-request table without bound.
  - **With the optional per-rank copy byte cap** (`MERLIN_KV_HOST_TIER__COPY_BYTES_D_MIB`, off by default), one
    write-back pass stays within the cap.

  Every fix above except the returning-restore one was measured over six realistic multi-turn soaks against the same
  build without them: hit rate, churn and speed are within their bands, output tokens are identical, and cached
  conversation checkpoints lost per million prompt tokens fall from about 4.4 to about 3.8.

  The returning-restore fix was soaked on its own against the previous development build over three pooled runs on the shipped swarm
  launch: hit rate (89.4 % against 89.4 %), cached conversation checkpoints lost per million prompt tokens
  (3.7 against 4.3) and output tokens were unchanged within the run-to-run band, with no reservation
  preemption or forced release recorded.
- **Flash-Next: shared-prefix checkpoints (FGPC) are on.** Sessions often open behind the same system prompt. When that
  shared prefix covers at least one 4,096-token attention block, a new session's first turn now resumes from the cached
  junction instead of recomputing the prompt.
  - **Measured on the shipped swarm launch with a ~9K shared system prompt:**
    - first turns served from the cache: 0 of 82 with FGPC off, 43 of 87 and 41 of 85 in two runs with it on;

    - speed, a long soak and output tokens are within their run-to-run bands;
    - retrieval from a junction matches a cold recompute (48 of 48 needles on both), and its output drift is no larger
      than a plain prefix-cache hit's.

  - **Where it applies:** Swift1.5 and Swift1.5-Huihui use the same launcher and get it too. The 27B family already ran
    FGPC.
  - **Turning it off:** `merlin serve <model> -- --no-enable-mamba-shared-prefix-checkpoint`.
  - **Junction ageing:** junction blocks now age like any other cached block. Before, a free junction was the first
    block taken, so under a full pool the next session often found it gone.
- **Flash-Next: a long cold prompt now takes turns with the running sessions** (halt95/merlin-engine#6 item 1, reported
  by Sudzpel). Instead of sharing every step with them, the prompt prefills in runs of 16 full 1,024-token steps, and
  between runs the sessions decode alone. How long they decode alone is a configured scheduling target (decode share
  0.30), counted in decode rounds, not a measured share of time.
  - **Measured on the reference box (4 × RTX 3090) in four runs of the shipped setting** (decode share 0.30: one on the
    first build of this change, three with the shipped default launch line; one more run at share 0.25, not the shipped
    setting, is not counted), **with three sessions decoding through a cold prefill:**
    - those sessions keep 31–38 % of their decode speed during a cold 64K–128K prefill (36–37 % at 64K, 31–38 % at
      128K), up from 14–16 % with 512-token slices alone;
    - a session that starts decoding during the prefill: first token 0.65–0.69 s, with a free session slot (0.69–0.78 s
      with slices alone);
    - the cold prompt's own first token comes later: +17 to +19 % at 64K, +12 to +14 % at 128K, +19 to +24 % at 262K;
    - the p99 gap between streamed tokens is 0.40 s in three of the four runs and 0.58 s in one where the engine showed
      no slow step (a client-side reading), against 0.23–0.35 s without the runs.
  - **Measured in the same four runs with no session decoding:**
    - three 64K prompts sent together: first token p95 34.5–34.7 s (28.3–28.9 s with slices alone);
    - a returning turn's first token, with no session decoding when it arrives: 1.0–1.2 s against 1.1–1.3 s without
      the runs once the kernels were cached; in the other two runs the returning turns met the compile pause under
      Known limits (one step stalled about 2.6–2.7 s) and the row read about 2.3 s (2.29 and 2.31 s); the previous
      build's first boot met the same pause;
    - lone prompts and prefill: within the run-to-run spread of about 1 %;
    - a single session's output is token-identical.
  - **Memory:** lowest free GPU memory over a run 943–957 MiB, against 959–971 MiB with slices alone.
  - **Where it applies:** the Flash-Next family launcher rows only (Swift1.5 and Swift1.5-Huihui use the same launcher),
    with `--spec dflash2` too on the 4 × 24 GB rows (see Fixes for its KV pin). The launcher raises `--max-num-batched-tokens` by one verify row per session slot (1,056 on four 24 GB cards), so the
    sessions never shrink a prefill step. The 27B, Super VL and Ornith launchers and a direct `vllm serve` are unchanged.
  - **Turning it off:** `PREFILL_RUNS=0` restores the plan without it (512-token slices, budget 1,024 on four 24 GB
    cards). `LPT=<n>` still sets the slice size used while no session is decoding. When `CHUNK` and the block size
    (`BLOCK_SIZE`) do not tile (neither divides the other) or `BLOCK_SIZE` is below the hybrid-state floor, the default
    switches the runs off with a note at start-up; an explicit `PREFILL_RUNS=1` refuses to start instead.
  - **Not covered:** with every session slot in use, a new prompt still waits for a slot (`SEQS`, the launcher's
    `--max-num-seqs`; 8 on four 24 GB cards).
  - `VLLM_MERLIN_DECODE_FIRST=1` (experimental) cannot be combined with this default: the launcher refuses it unless
    `PREFILL_RUNS=0`.
- **Flash-Next on four 20 GB cards (profiles included, not yet tested on real cards ⚫).** Two new rows:
  - **The rows:** `fn-quad-20g-sm86` for the RTX 3080 20GB and RTX A4500, and `fn-quad-20g-sm89` for the RTX 4000 Ada.
    Each holds one 262K session.
  - **Static cold-expert offload, on by default on these rows:**
    - on MoE layers 11, 12, 19, 20 and 37, the most-used half of each card's experts stays on the GPU;
    - the rest is kept in pinned host RAM and read over PCIe;
    - placement only, output identical.
  - **Turning it off:** `MERLIN_COLD_EXPERTS=0`. The 20 GB fit was measured only with it on.
  - **Host RAM:** the offload pins about 8 GiB of extra host RAM, which preflight's RAM check does not count.
  - **ECC:** turn it off on the RTX A4500 and RTX 4000 Ada.
  - **Evidence:** emulation only (4 × RTX 3090, each with 4 GiB held back), five emulated boots
    on 2026-11-07 and 2026-11-09, outputs identical to the earlier 20 GB run (four identity prompts).
  - **Swift1.5 and Swift1.5-Huihui** get the same two rows (`fn-swift1.5-quad-20g-sm86`, `fn-swift1.5-quad-20g-sm89`, `fn-swift1.5-huihui-quad-20g-sm86`, `fn-swift1.5-huihui-quad-20g-sm89`): same layout, pin, env and
    cold-expert profile (the three checkpoints share one config.json); the evidence is the Flash-Next emulation, and
    neither fine-tune was booted at 20 GB.

  The Qwen3.8-27B family gains 20 GB rows too, also untested ⚫: TP4 (`27b-tp4-sm86-20g`, `27b-tp4-sm89-20g`) and TP2
  (`27b-tp2-sm86-20g`, `27b-tp2-sm89-20g`). Preflight and `merlin serve --dry-run` accept `--simulate 4x3080-20g` and
  `--simulate 4x4000ada` (`2x...` for the TP2 rows).
- **Qwen3 parser: quoted tool calls stay text (on by default).** This applies to the `qwen3` parser and the parsers built
  on it, which the Flash-Next family, the 27B family and Ornith 1.5 serve with.
  - **Code blocks:** a tool call inside a fenced code block is returned as text, not as a real call.
  - **Quoted reasoning:** a tool block quoted inside reasoning that the model then closes is returned as text too.
  - **Unoffered names:** a call to a tool the request did not offer is kept as text in the field the model wrote it in,
    and it no longer ends reasoning.

  `MERLIN_QWEN3_LITERAL_SPANS=0` turns the quoting rules off (the 3.0.2 behaviour). This narrows the 3.0.2 known limit
  (see Known limits).
- **Qwen3.8-27B on two RTX 3090s with P2P on** (`27b-tp2-3090`) sets six launcher defaults: `NCCL_PROTO=Simple`,
  `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`, `VLLM_DRAFT_BOUNDED_PLAN=1`, `VLLM_GDN_DECODE_FASTPATH=1`,
  `VLLM_GDN_SHARED_ALIGN_INDEX=1` and `VLLM_TARGET_SEQ_LENS_ASYNC=1`.
  - **Results** (an A/B of these defaults, not a bench-card row; the card's figures against 3.0.2 are below): one-stream decode +16.0 % (pooled, against a 7.2 % run-to-run band); eight streams within the
    run-to-run band; outputs identical on all 28 identity checks.

  - **ThinkingCap's two-card launcher** uses the same profile, so it gets these defaults too (on 3.0.2.1 its decode is +19 % / +6 % at 4K / 131K against 3.0.2, and level at 262K (step time 29.26 ms against 29.34 ms; the 128-token rate varies with the text sent, 12 sends on the published wheel); see its bench card).
  - **Unchanged:** the other 27B rows, and this row with `P2P=off`.
- **Qwen3.8-27B captures CUDA graphs for its widest decode steps.**
  - **Four cards** (`27b-tp4-3090`; ThinkingCap's four-card launcher uses the same row): decode sizes 80 and 120, the
    steps at 16 and 24 streams. With the new graphs in use, 16 streams decode at 1,218.3 tok/s and 24 streams at
    1,332.6 tok/s (ThinkingCap: 1,202.7 and 1,321.5 tok/s). Outputs at 16 and 24 streams were compared with the previous capture list over repeated runs and
    showed no difference distinguishable from run-to-run variation; byte-identical output under concurrency is not
    claimed. The 8 MP image floor is 796 MiB on every card, counted as total minus used and sampled every 100 ms on a fresh boot with no decode before the images (the 27B checkpoint and ThinkingCap, one run each); with decode run first, the readings at one-second sampling were 798 and 796 MiB.
  - **Unchanged:** the other four-card rows keep the shipped list.
  - **Two cards** (`27b-tp2-3090`; ThinkingCap's two-card launcher uses the same row): decode size 80, the step at 16
    streams. The 8 MP image floor is 764 MiB, counted as total minus used. The other two-card rows keep the shipped
    list.
- **Nemotron 3.5 Super VL keeps earlier turns' thinking in the prompt by default.** Its chat template used to drop the
  thinking of earlier answers at every new user turn. The prompt then forked inside the previous answer, and the prefix
  cache missed from there.
  - **The change:** the launcher now passes `{"truncate_history_thinking": false}`, so returning turns hit the cache.
  - **The cost:** the returning prompt is longer (thinking included), so its first token comes later: median 0.348 s
    against 0.313 s. Returning turns are served from cache more often (80.1–80.7 % against 78.4–78.7 %), and decode is
    unchanged within run-to-run noise.

  - **Opting out:** a request's own `chat_template_kwargs` can still set `truncate_history_thinking: true`.

### Measured on Merlin 3.0.2.1

4× RTX 3090 without NVLink, P2P on, Zagitta's gpu-unlock, 220 W; runs of 2026-11-10 to 2026-11-12 (UTC). The Flash-Next 4× 24 GB, Swift1.5 and Swift1.5-Huihui cells were measured on the published wheel on 2026-11-11, except two thinking-off 8-agent cells; ThinkingCap's two-card 262K decode was re-measured on it on 2026-11-12 (12 sends); the other cells were not re-measured on it and come from the previous build of that wheel (built on 2026-11-10, before the prefill runs change), which does not have the new prefill schedule (on by default on the Flash-Next 20 GB row too, and not measured there); Super VL's thinking-off ladder on its card ran on an earlier build (2026-11-09). Columns as in 3.0.2:
- decode is one stream, thinking on (effort medium where the template has levels), median of 3 (ThinkingCap 2× at 262K: median of 12);
- 8 agents is the total of eight simultaneous follow-ups on 16K conversations.

The 20 GB row is measured on 4 × RTX 3090 that emulate 20 GB cards (4 GiB held back per card), not on real 20 GB cards.
The Flash-Next and Swift1.5-Huihui thinking-off 8-agent cells are from the previous build: their runs on the published wheel ended early (one reply stopped by itself; overlap windows of 0.25 and 0.29 s) and were not used.

| Checkpoint | GPUs | KV pool, tokens | Decode, tok/s, 4K / 131K / 262K | 262K prefill | 8 agents, tok/s, thinking on / off | GSM8K-200, thinking on / off |
|---|---|---|---|---|---|---|
| Flash-Next | 4× 24 GB | 924,993 | 174 / 188 / 192 | 6,839 tok/s | 640 / 641 | 197 / 198 |
| Flash-Next | 4× 20 GB (emulated) | 265,888 | 147 / 158 / 165 | 4,555 tok/s | n/a (pool holds 7 of 8) | n/a |
| Qwen3.8-27B | 2× | 826,689 | 248 / 197 / 160 | 1,117 tok/s | 740 / 677 | - / 194 |
| Qwen3.8-27B | 4× | 2,012,105 | 262 / 258 / 233 | 2,115 tok/s | 970 / 857 | 198 / 195 |
| Swift1.5 | 4× | 924,993 | 180 / 185 / 182 | 6,793 tok/s | 688 / 661 | 199 / 198 |
| Swift1.5-Huihui | 4× | 924,993 | 178 / 190 / 203 | 6,893 tok/s | 719 / 668 | 198 / 197 |
| Qwen3.8-27B | 1× | 271,506 | 131 / 102 / 75 | 587 tok/s | n/a (two at most) | - / 194 |
| ThinkingCap | 2× | 826,689 | 244 / 179 / 163 | 1,116 tok/s | 731 / 663 | - / 195 |
| ThinkingCap | 4× | 2,012,105 | 240 / 238 / 233 | 2,115 tok/s | 974 / 856 | 196 / 193 |
| Nemotron 3.5 Super VL | 4× | 1,856,367 | 105 / 102 / 101 | 4,193 tok/s | 444 / 417 | 196 / 194 |
| Ornith 1.5 | 4× | 894,618 | 149 / 122 / 107 | 2,284 tok/s | 516 / 484 | 195 / 191 |

The 20 GB row has no GSM8K run; the one- and two-card rows have no thinking-on GSM8K-200 run (`-`), as in 3.0.2, because it runs on the four-card boot.

Against 3.0.2:
- **Flash-Next 4× 24 GB:** Thinking on, decode +1 % / 0 % at 4K / 131K, within run-to-run spread, and 191.8 tok/s at 262K (−7 %; median of 3 sends, 191.4–200.3); thinking off, 143.6 tok/s at 262K (−6 %; 142.6–147.4); 262K prefill +1 %; eight agents −2 % in one run of 8, which is no gain or loss: the same row gave 661–697 tok/s (mean 680) over six repeated runs.
- **Qwen3.8-27B 2×:** Thinking on, decode +18 % / +7 % at 4K / 131K and 159.9 tok/s at 262K (+10 %; median of 3 sends, 153.1–165.9); thinking off, 105.1 tok/s at 262K (−2 %; 96.1–118.6); 262K prefill 0 %; eight agents +9 % in one run of 8, a short overlap window, so read it loosely (the six P2P launcher defaults above).
- **Qwen3.8-27B 4×:** Thinking on, decode +2 % / +1 % at 4K / 131K, within run-to-run spread, and 232.7 tok/s at 262K (−7 %; median of 3 sends, 230.7–252.6); thinking off, 163.3 tok/s at 262K (0 %; 163.0–165.9); 262K prefill 0 %; eight agents +3 % in one run of 8, a short overlap window, so read it loosely.
- **Qwen3.8-27B 1×:** 262K decode −2 % thinking on, +1 % off.
- **ThinkingCap 2×:** 262K decode level on step time (29.26 against 29.34 ms on, 28.72 against 28.73 ms off; 12 sends on the published wheel).
- **ThinkingCap 4×:** 262K decode +4 % thinking on, −1 % off.
- **Swift1.5:** 262K decode −2 % thinking on, +11 % off.
- **Swift1.5-Huihui:** 262K decode +5 % thinking on, −5 % off.
- **Nemotron 3.5 Super VL:** 262K decode −4 % thinking on, +9 % off.
- **Ornith 1.5:** 262K decode −4 % thinking on, +6 % off.
- **Exact-262K decode:** 191.6 tok/s (172.4–200.3) on Flash-Next and 238.1 tok/s (230.7–252.6) on the 27B 4× (median and
  range over 6 sends). These rows generate 128 tokens from a 261,888-token prompt, one stream, and each send uses a different prompt
  text. With speculative decoding the number of tokens produced per decode step depends on the text being generated, so at
  128 tokens the rate varies from send to send with the text; the bench cards give the range beside each median. Measured on
  this release on the 27B two-card layout with thinking off: the same text sent 100 times, across four server starts, gave
  identical output and 100.0–103.5 tok/s (2.783 tokens per step on every send); three other texts gave 106.9–110.3 tok/s;
  the time per decode step was flat, 27.5–27.9 ms at the client and 28.3–28.6 ms in the server. On that row the previous
  development build and this release gave identical output and the same rate (a paired difference of +0.3 to +0.5 %, inside
  the difference of about 1 % between two starts of the same build). That was measured on that one layout and thinking mode.
  On Flash-Next each decode step at exact 262K is within 2 % of 3.0.2; the published 3.0.2 figure of 207 tok/s came from
  different send texts (a repeat run of Flash-Next on 3.0.2 measured 193 tok/s, sends 184–207).

Every row is in the bench cards: [Flash-Next](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/flash-next/benchmarks/2026-11-12/BENCH-CARD.md) · [Swift1.5](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/swift1.5/benchmarks/2026-11-12/BENCH-CARD.md) · [Swift1.5-Huihui](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/swift1.5-huihui/benchmarks/2026-11-12/BENCH-CARD.md) · [Qwen3.8-27B](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/qwen38-27b/benchmarks/2026-11-12/BENCH-CARD.md) · [ThinkingCap](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/thinkingcap/benchmarks/2026-11-12/BENCH-CARD.md) · [Nemotron 3.5 Super VL](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/nemotron-super-vl/benchmarks/2026-11-12/BENCH-CARD.md) · [Ornith 1.5](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/ornith1.5/benchmarks/2026-11-12/BENCH-CARD.md).

### Before you upgrade

- **New wheel.** The wheel is `vllm-0.33.0+merlin.c56eeed392-cp313-cp313-linux_x86_64.whl`; `release/merlin-wheel.sha256` names it, so this checkout refuses the 3.0.2
  wheel. The dependency lock (`release/requirements-0.33.lock`, 223 pins) is unchanged. On the reference host, with the published wheel, Swift1.5 booted in 432 s and Swift1.5-Huihui in 412 s, each the first start of its configuration (graphs compiled, none loaded from cache). On the previous build, a later start of the four-card Flash-Next layout that loaded the cached compiled graphs was ready in 166 s against 301 s for its first start; the saving is the compile cache and graph warm-up, and weight loading was not faster (most weights were read from disk in both starts).
- **New defaults you may notice:**
  - Flash-Next family: FGPC on, `--long-prefill-token-threshold 512`, and the prefill runs, which raise
    `--max-num-batched-tokens` to 1,056 on four 24 GB cards; see Highlights for how to turn each off.
  - Qwen3 parser: fenced and quoted tool calls are returned as text; `MERLIN_QWEN3_LITERAL_SPANS=0` restores 3.0.2.
  - Super VL: earlier turns keep their thinking in the prompt.
  - 27B on two cards with `P2P=on`: an inherited `NCCL_PROTO` or `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC` is not
    used (the P2P mode sets them). Your own values of the other four switches are kept.
- **Flash-Next launchers pass two more `MERLIN_` variables through.** These launchers clear every inherited `MERLIN_`
  export except the ones they own.
  - `MERLIN_QWEN3_LITERAL_SPANS` and `MERLIN_KV_TIER_DIAG` now reach the server. Any value other than `0` or `1` stops
    the launch.
  - `MERLIN_REPACK_RELEASE` and `MERLIN_LOAD_PEAK_LOG` are still cleared there, so the engine defaults apply.
- **`KV_BYTES=auto` on the 27B** keeps the CUDA-graph memory estimate on, and the automatic KV size now leaves room for
  what the engine allocates beside the KV cache. An automatic pool can be slightly smaller than in 3.0.2. Pinned rows (the
  default) are unchanged.

### Fixes

- **DFlash2 KV pin 3,468,165,120 → 3,630,000,000 bytes, pool 789,668 → 815,203 tokens.** The prefill runs' step
  budget costs the DFlash2 drafter's sliding-window layers one block per request, which took the pool below
  3 × 262K. At the raised pin (FP32 GDN state, align-mode prefix caching) the engine fits three 262K sessions as
  before (five 131K), and the prefill runs are on with DFlash2 as on the rest of the family.
- **Flash-Next on 20 GB cards starts reliably:**
  - the pipeline-parallel and PCIe-IPC communicators are created before memory profiling, so the KV sizing sees
    their memory;
  - the allocator's cache is freed after each module's weight repack (`MERLIN_REPACK_RELEASE`, on by default);
  - the QSA top-k index buffer is shared across a stage's layers.

  None changes numerics.
- **Weight offload with Marlin MoE checkpoints works again on 0.33.** With `--cpu-offload-gb` / `--cpu-offload-params`,
  the repacked expert weights stayed on the GPU layer after layer, and the boot ran out of memory (from
  vllm#62326 in the 0.33 base). Offloaded weights now go back to host RAM.
- **`--cpu-offload-params` can name a layer.** A pattern such as `layers.3.mlp.experts` now selects layer 3 only (not
  layer 30), on the card that builds it. Existing patterns match as before.
- **Flash-Next decode top-k reads only valid positions** (port of vllm#62467). On a row whose length is not a multiple
  of 4 and that has fewer than top-k finite scores, the selection could read past the row and return an out-of-range
  index.

- **`./setup.sh` reads a four-part release heading.** The release version comes from the first `## Merlin`
  heading in this changelog, and it was cut to three parts. A four-part heading therefore gave the wrong wheel download
  URL, and the wrong version in the `./setup.sh` and `merlin pull` banners. `MERLIN_RELEASE_VERSION` still overrides it.
- **The compile-cache guard no longer stalls other ranks when it cannot set a cache aside.** If moving a faulted
  compile cache aside failed, or the check was interrupted, the process kept an exclusive lock on that cache directory
  for its whole life, so the other ranks and any other engine using the directory waited at start with no end. A failed
  move is now served as before, with the same warning, and the other ranks start; an interrupted check runs again on
  the next try.
- **No "unknown variable" warning for documented tool variables.** `MERLIN_READY_BANNER`, `MERLIN_PROFILE`,
  `MERLIN_ALLOW_SERVER_DEV_MODE` and `MERLIN_EMULATE_VRAM_CLASS` are read only by the Merlin tools, but every boot that
  followed the docs warned that they might be misspelt.
- **KV RAM cache:** see Highlights. The restore-stall warning in the tier census now fires only while restores are
  wanted; before, a cache that served every return from the GPU could trip it.

### Engine

- **Prefill runs** (`VLLM_MERLIN_PREFILL_RUNS`, off in the engine, on from the Flash-Next launcher): while a session
  decodes, a long prefill advances in runs of full chunks and then waits for a decode-only window; a short prefill (a
  new turn, a session joining late) takes its steps first while a session slot is free. The windows are counted in
  decode rounds, not timed: the runs' decisions depend only on the scheduler-visible sequence of arrivals, completions
  and cache state, not on timers. One log line per 1,000 steps counts the windows and runs.
- **New debug lines:** `MERLIN_KV_TIER_DIAG=1` logs shared-prefix junction events, one line per first-turn admission and
  one line per host eviction. Off by default; output is unchanged.
- **Boot memory report:** `MERLIN_LOAD_PEAK_LOG=1` logs per-module memory peaks for model construction, weight loading
  and post-load processing. Off by default.
- **Profile rows can be marked blocked:** preflight then refuses them with the reason, and no launcher is rendered.
  No row ships blocked.
- **Tier counters:** the KV RAM cache counters line gains `units_lost_covered_early` (evicted kept predecessors among
  `units_lost`), and the tier metrics line gains `restore_demand` and `restores_pending`; the plan counters gain `restore_refused`,
  `restore_refused_evicted`, `reservation_preemptions`, `reservation_preempt_tokens` and `restore_released`
  (parked-restore reservations).

### New flags and environment variables

| Name | Where | Default | What it does |
|---|---|---|---|
| `--enable-mamba-shared-prefix-checkpoint` (FGPC) | Flash-Next family launcher | **on** (was off) | Sibling first turns resume from the shared-prefix junction. `-- --no-enable-mamba-shared-prefix-checkpoint` turns it off. |
| `LPT=<n>` (`--long-prefill-token-threshold`) | Flash-Next family launcher | **512** (was off) | Prefill slice size for long prompts while no session is decoding (the prefill runs take over while one is); `LPT=0` turns slicing off. |
| `PREFILL_RUNS` | Flash-Next family launcher | **1** (new) | A long cold prompt takes turns with the running sessions (see Highlights). `0` turns it off and restores the step budget to `CHUNK`. Blank is unset (on). The launcher steps it aside, with a note, when `CHUNK` and `BLOCK_SIZE` do not tile (neither divides the other) or `BLOCK_SIZE` is below the hybrid-state floor; `PREFILL_RUNS=1` refuses those instead. |
| `VLLM_MERLIN_PREFILL_RUNS` | engine | off; on from the Flash-Next launcher | The engine switch behind `PREFILL_RUNS`; with it on, the engine refuses `VLLM_MERLIN_DECODE_FIRST=1`, `--prefill-schedule-interval` above 1, a step budget (`--max-num-batched-tokens` or `--max-num-scheduled-tokens`) without one verify row per session slot, a chunk or a nonzero `--long-prefill-token-threshold` below 256 tokens, and a chunk below the drafter's prefill lookahead. The launcher checks the same after your extra flags and names the knob to change. |
| `VLLM_MERLIN_DECODE_FIRST=1` | engine | off | Still experimental (see 3.0.2); cannot be combined with the prefill runs: on a Flash-Next row set `PREFILL_RUNS=0` to use it. |
| `MERLIN_QWEN3_LITERAL_SPANS` | engine (`qwen3` parser); reaches the server from every launcher | on | `0` turns the fenced-span and quoted-reasoning rules off (3.0.2 behaviour); the unoffered-name rule stays on. The Flash-Next launchers accept only `0` or `1`. |
| `MERLIN_COLD_EXPERTS=<profile.json>` | engine; checked by every launcher | off; on from the row on the 4 × 20 GB rows | Static cold-expert offload. Unset, blank or `0` is off everywhere, direct engine use included. A path replaces the row's profile. Every launcher (Flash-Next, 27B, Super VL, Ornith) checks a profile before the boot, including that it matches the checkpoint's `config.json`; on a lane other than Flash-Next, a profile that fits is noted as not measured there. A profile not tied to a checkpoint, or one checked against a checkpoint with no local `config.json`, is allowed with a warning. |
| `MERLIN_COLD_EXPERTS_LAYERS` | as above | the profile's | Comma-separated decoder layers to offload. Ignored, with a launcher note and an engine warning, when `MERLIN_COLD_EXPERTS` is off. |
| `MERLIN_COLD_EXPERTS_HOT_FRAC` | as above | the profile's | Share of each layer's experts kept on the GPU, from 0 up to but not including 1 (0 = the whole layer offloaded). Ignored, with a launcher note and an engine warning, when `MERLIN_COLD_EXPERTS` is off. |
| `REASONING_PARSER`, `TOOL_CALL_PARSER` | every launcher | the recipe's parsers | A vLLM parser name replaces the recipe's (`hf` reads the checkpoint's own `response_template`). `none` turns the parser off: the launcher leaves out the recipe's `--reasoning-parser`, or its `--tool-call-parser` and `--enable-auto-tool-choice`, and says so. An empty value is unset, with a note. |
| `GENERATION_OVERRIDE` | Flash-Next, 27B and Ornith launchers | the recipe's sampling | A JSON object for `--override-generation-config`. `none` leaves out the recipe's `--override-generation-config`, with a note when the recipe passes one. An empty value is unset, with a note. |
| `USE_CKPT_TEMPLATE` | Flash-Next and 27B launchers | on for a checkpoint of a newer model generation that the launcher does not recognise by name and that ships a chat template, with a note; off otherwise | `1`: the checkpoint's own chat template and sampling; `0`: the recipe's; blank is unset. |
| `MERLIN_REPACK_RELEASE` | engine | on | Frees the allocator's cache after each module's weight repack when at least 256 MiB is cached. `0` = stock vLLM. Cleared by the Flash-Next launchers. |
| `MERLIN_LOAD_PEAK_LOG=1` | engine | off | Logs the memory peaks of model construction, weight loading and each module's post-load processing. Cleared by the Flash-Next launchers. |
| `MERLIN_KV_TIER_DIAG=1` | engine; passed through by every launcher | off | Debug log lines for shared-prefix junctions, first turns and host evictions. Only `0` or `1`. |
| `MERLIN_EMULATE_VRAM_CLASS=<GiB>` | `merlin serve` | off | **Test only.** Matches every card as a smaller VRAM class (for example `20`), with an `EMULATION:` note. It only goes down, and it never reaches the engine. |
| `--simulate 4x3080-20g`, `--simulate 4x4000ada` | preflight, `merlin serve --dry-run` | n/a | Plan for RTX 3080 20GB or RTX 4000 Ada cards without them. |
| `--cpu-offload-params layers.N...` | vLLM | n/a | A pattern can now name one layer (see Fixes). |
| `VLLM_DRAFT_BOUNDED_PLAN`, `VLLM_GDN_DECODE_FASTPATH`, `VLLM_GDN_SHARED_ALIGN_INDEX`, `VLLM_TARGET_SEQ_LENS_ASYNC` | 27B launcher, `27b-tp2-3090` with `P2P=on` | **1** (was unset) | Two-card P2P decode levers. Your own value is kept. |

### Known limits

- **The 20 GB rows are untested on real 20 GB cards** ⚫. Their evidence is the emulation on 24 GB cards.
  - **Flash-Next:** one 262K session; eight agents do not fit the pool (it holds seven of the eight 16K follow-ups; two lost their cached prefix). The emulated `fn-quad-20g-sm86` row fits
    with at least 128 MiB reported free by nvidia-smi (`memory.free`) on every card, 8 MP images included. Over the 8 MP image rows the lowest free memory,
    counted as total minus used and sampled every 100 ms, was 955 MiB on two cards and 903 MiB on the other two on the previous build (2026-11-10; not re-measured on the published wheel), and 835 and 863 MiB in an earlier run on the previous development build: 835 to 955 MiB across the two runs, all above the 24 GB rows' 524 MiB margin.
  - **The 27B 20 GB rows** have estimated capacity only.
  - **Decode will be slower than the emulation shows** on cards with less memory bandwidth (RTX A4500, RTX 4000 Ada).
- **The Flash-Next prefill runs cost the cold prompt and the gaps between streamed tokens:**
  - **The cold prompt's own first token** comes later when sessions are running: +17 to +19 % at 64K, +12 to +14 % at
    128K, +19 to +24 % at 262K.
  - **The p99 gap between streamed tokens** is 0.40 s in three of the four runs and 0.58 s in one (a client-side
    reading; the engine showed no slow step), against 0.23–0.35 s with 512-token slices alone.
  - **Three cold 64K prompts sent together** with no session decoding reach their first token (p95) in 34.5–34.7 s,
    against 28.3–28.9 s with slices alone.
  - **A new prompt still waits for a session slot** when every slot is in use (`SEQS`, the launcher's `--max-num-seqs`).
  - **Measured on Flash-Next in four runs of the shipped setting on the reference box** (4 × RTX 3090) with three
    sessions decoding through the cold prefill; the Swift1.5 and Swift1.5-Huihui rows use the same settings and were
    not measured for this.

  `PREFILL_RUNS=0` turns the runs off.
- **After a fresh install, the first step that mixes several short prefills with decode rows can pause once for 2–3 s**
  (for example returning turns whose first tokens are being decoded)
  while its kernels compile (on the published wheel and on the previous build alike); it does not recur once the cache
  holds them.
- **The eight-agent rows are single runs** and move by several percent between identical runs (661–697 tok/s across six
  repetitions on Flash-Next). A thinking-off eight-agent row is void when any one reply ends early; that happened on
  at least one model in each run of this release, and those rows keep a figure from another run.
- **Engine: a prompt that ends within the speculative lookahead of a block boundary can stall** with a draft head of
  more than one prediction layer and more than one speculative token. Every checkpoint in this release has a one-layer head, so it cannot occur on the shipped models; 3.0.2 has it too.

- **`tool_choice="auto"` can still return quoted tool-call markup as a real call** when the quote is not fenced and is
  outside reasoning. An example block naming an offered tool, followed by the real call, is still read as a call. Send
  `tool_choice="none"` for explain-only requests. The other 3.0.2 parser limits still apply.
- **Inline code is not yet treated as code in tool-call markup.** On the Qwen3 parser, a tool call quoted in a fenced
  code block (a line that starts with three or more backticks or tildes) stays text. A call quoted in inline code
  (single backticks inside a sentence) is still read as markup.
- **Restores from the KV RAM cache can still wait, and a new request can wait for one.** Neither loses work.
  - A returning conversation's restore can still wait behind requests that were already running when it landed.
    Ordinary running requests are not preempted for it (a growing streaming-input session can preempt itself), and
    requests that arrive meanwhile queue behind it.
  - A newly arrived request that fits the free blocks, but not beside a restore that is landing, waits for that
    restore: about one restore copy, slightly longer on lanes that keep recurrent-state checkpoints.
  - The parked-session stall on the streaming-input API (a session whose input arrives in chunks, used by realtime
    speech-to-text and by no shipped launcher) is unchanged in this release.
- **The stable-residual repair for speculative decoding is off by default.** With sampling (temperature above 0), the
  rejection sampler computes the leftover distribution in plain floating point, which can lose precision when the
  draft and the target model agree closely. `VLLM_SPEC_STABLE_RESIDUAL=1`, set before `merlin serve`, computes it in
  log space instead. It changes the numerics, so output is not identical to the default. Only `0` and `1` are
  accepted.
- **Not measured on 3.0.2.1:** FGPC's shared-prefix reuse and the prefill runs on Swift1.5 and Swift1.5-Huihui (their
  decode and prefill rows ran with both on); sessions held at once, the residency panels and the 8 MP image panels other than the 20 GB row's and the 27B memory floor (carried over, dated, in each bench card).
- **The 3.0.2 limits still apply** (KV RAM cache, FIM tokens, control-marker replay, compile-cache guard), as does
  the list of items not re-checked on 3.0.2.

### Docs

- Every user-facing 3.0.2.1 knob is in the table above and in README Features; the model references cover the knobs
  specific to their model.
- The hardware matrix and How to serve gain the 20 GiB class rows. The Flash-Next, Swift1.5 and Swift1.5-Huihui
  references state FGPC on, the 512-token slices and the prefill runs.
- The cache-thrash page notes that its rules also run with the KV RAM cache.

## Merlin 3.0.2

2026-11-05. Built on vLLM 0.33.0 (943 upstream commits after 0.32.0), with the same seven models as 3.0.1. Figures in
the 3.0.2 bench table were measured for this release, except those marked as carried over.

### Highlights

- **vLLM 0.33.0 base.** torch 2.14.0 (NCCL 2.30.7), torchvision 0.29.0, Triton 3.8.0, FlashInfer 0.7.2.post1,
  humming-kernels 0.1.19, Transformers 5.20.2 and Pillow 13.0.0. The CUDA 13.0 toolkit and the sm_80/86/89 build are
  unchanged.
  - **Lanes:** every lane was re-run on 3.0.2: it booted, served a 262K request and has a new
    bench card. The KV host tier reached 98.3 % (Flash-Next) and 98.2 % (Qwen3.8-27B) of the trace's ceiling.
  - **Temperature-0 output:** the 27B (two cards) and Super VL match 3.0.1 within the variation 3.0.1 shows on its
    own. Flash-Next's output differs from 3.0.1's (new torch, Triton and FlashInfer), by less than 3.0.1's own
    difference between serving one request and eight at once.
  - **Flash-Next quality A/B against 3.0.1, same session:** GSM8K (full test set) scored 1,281 of 1,319 (97.1 %)
    against 1,276 and 1,275 (96.7 %). On nine 32K needle prompts 3.0.2 answered 4 and 3.0.1 answered 6. Every miss
    was a refusal (the needle is phrased as a secret passphrase), never a wrong answer.
- **FlashInfer sm_86 FP8 patches re-ported to 0.7.2.post1** with their switches and defaults:
  - the small-query verify tile is on only where the launcher sets `FLASHINFER_SM8X_FP8_SMALLQ=cta32` (the 27B);
  - the workload plan mode stays off unless `MERLIN_FLASHINFER_WORKLOAD_TILE=1` is set at install.
- **PLE table on NVMe (experimental).** `--ple-store disk` on the Flash-Next family reads the embedding table's rows
  from the checkpoint's files instead of holding the table in host RAM.
  - **On 3.0.2, against `ram`** (`--ple fp8`, 4× RTX 3090, one Gen4 NVMe):
    - free memory after startup is 47.8 GiB higher;
    - temperature-0 output is identical;
    - decode, warm first token and 262K are unchanged within run-to-run noise;
    - with the warm-up read off, the first request after a cold start waits longer for its first token (+51 % at 10K)
      until the page cache holds the table.
  - **On the 3.0.1 base:**
    - `--ple int6` frees 38.8 GiB;
    - the first uncached send decodes 9-11 % slower;
    - with `--kv-ram-cache 96g` the table never fully warms (about +10 % decode at 262K).

  Other disks are untested ⚫. `ram` stays the default. The server stops if a table file changes while it runs.
  Details: [How to serve](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/docs/how-to-serve.md#the-ple-table-on-nvme-experimental).
- **`--context SIZE` (experimental)** serves past 262K with YaRN built from the checkpoint's config (`merlin serve`,
  `./setup.sh`).
  - A bare `--max-model-len` above native now adds the same recipe.
  - A size above the layout's KV pool is refused.
  - The Flash-Next reference recipes were tested on the 3.0.1 base, not yet on 3.0.2.
- **Forged control tokens are encoded as text.** A chat message, tool or document that spells a control token (for
  example `<|im_end|>`) is encoded as plain text; only the chat template emits real control tokens.
  - On by default; `--no-sanitize-control-tokens` turns it off, and a request cannot.
  - `--reject-mm-with-string-template` (off by default) refuses multimodal input with a string-format template.
  - Ornith 1.5 also treats its six FIM tokens (`<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`, `<|fim_pad|>`,
    `<|repo_name|>`, `<|file_sep|>`) as control tokens.
- **`tool_choice="none"` keeps the text the model wrote** on the Qwen-family parsers (`qwen3`, `qwen3_coder`,
  `nemotron_v3` and those built on them):
  - tool-call markup comes back in the field it was written in, where before it was dropped;
  - markup inside reasoning no longer ends reasoning early.

  Details: [engine changelog](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/docs/merlin/ENGINE-CHANGELOG.md#merlin-302).
- **A Ready line, a bug-report file and client settings.**
  - `merlin serve` prints `Ready: http://HOST:PORT/v1 · model · context · key` once `/health` answers
    (`MERLIN_READY_BANNER=0` turns it off).
  - `merlin doctor --report [FILE]` writes preflight, the serve plan and the log's tail to one redacted 0600 file.
  - [Connect a client](clients.md) covers opencode, Cline/Roo, Aider and Continue.
- **Compile-cache fault guard, on by default.** After a sticky CUDA fault (illegal memory access, device-side assert,
  uncorrectable ECC), the next start moves the compile-cache directories the process used to `.merlin-quarantine/`
  and recompiles. The compiled model file is also checked against a SHA-256 sidecar. Numerics are unchanged.
  `VLLM_MERLIN_COMPILE_CACHE_GUARD=0` turns it off.

### Measured on Merlin 3.0.2

4× RTX 3090 without NVLink, P2P on, Zagitta's gpu-unlock, 220 W; runs of 2026-11-04 (Swift1.5, Swift1.5-Huihui and
ThinkingCap 2026-11-05). Columns as in 3.0.1:
- decode is one stream, thinking on (effort medium where the template has levels), median of 3;
- 8 agents is the total of eight simultaneous follow-ups on 16K conversations.

\* marks a figure carried over from the 3.0.1 card. GSM8K-200 thinking on was re-run on 3.0.2 for Swift1.5,
Swift1.5-Huihui and ThinkingCap; every other GSM8K-200 figure is carried over: thinking on from the 3.0.1 run,
thinking off from the 3.0.0 run (the weights are unchanged). For Flash-Next, the full test set was run on
3.0.2 (see Highlights).

| Checkpoint | GPUs | KV pool, tokens | Decode, tok/s, 4K / 131K / 262K | 262K prefill | 8 agents, tok/s, thinking on / off | GSM8K-200, thinking on / off |
|---|---|---|---|---|---|---|
| Flash-Next | 4x | 924,993 | 172 / 189 / 207 | 6,782 tok/s | 654 / 664\* | 197 / 199 |
| Swift1.5 | 4x | 924,993 | 181 / 187 / 186 | 6,762 tok/s | 659 / 650\* | 199 / 197 |
| Swift1.5-Huihui | 4x | 924,993 | 180 / 189 / 193 | 6,830 tok/s | 718 / 681\* | 198 / 198 |
| Qwen3.8-27B | 1x | 271,506 | 131 / 100 / 77 | 586 tok/s | n/a (two at most) | - / 195 |
| Qwen3.8-27B | 2x | 826,689 | 211 / 184 / 146 | 1,112 tok/s | 682 / 615\* | - / 194 |
| Qwen3.8-27B | 4x | 2,012,105 | 258 / 255 / 250 | 2,111 tok/s | 940 / 854\* | 198 / 197 |
| ThinkingCap | 2x | 826,689 | 205 / 169 / 160 | 1,115 tok/s | 708 / 633\* | - / 193 |
| ThinkingCap | 4x | 2,012,105 | 238 / 235 / 223 | 2,108 tok/s | 939 / 832\* | 198 / 195 |
| Nemotron 3.5 Super VL | 4x | 1,856,367 (the shipped 1M context) | 101 / 101 / 106 | 4,217 tok/s | 432\* / 432\* | 197 / 195 |
| Ornith 1.5 | 4x | 894,618 | 145 / 122 / 111 | 2,288 tok/s | 528\* / 486\* | 196 / 190 |

Against 3.0.1:
- **Super VL:** 262K decode is 14 % faster (5 % with thinking off), and cold prefill is 8-9 % faster at every depth.
- **The other lanes** are within run-to-run spread. MTP acceptance moves decode by several percent between sends
  (Flash-Next's three 262K sends ran 184-213 tok/s), so compare step time: Flash-Next's is 1.2-1.9 % shorter than
  3.0.1's in every row.
- **A few rows read 2-4 % lower,** mostly thinking-off 4K. Swift1.5-Huihui's thinking-off 262K reads 10 % lower, from
  MTP acceptance: its step time is level, and the 3.0.1 figure is inside the spread of its three 3.0.2 sends.
- **ThinkingCap's four-card 262K reads 6 % lower** with thinking on, also from MTP acceptance (4.00 against 4.27
  tokens per step; step time 19.60 against 19.56 ms). All three 3.0.2 sends read below the 3.0.1 figure; the 259K
  ladder cell reads 8 % higher.

Every row is in the bench cards:
- [Flash-Next](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/flash-next/benchmarks/2026-11-04/BENCH-CARD.md);
- [Swift1.5](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/swift1.5/benchmarks/2026-11-05/BENCH-CARD.md);
- [Swift1.5-Huihui](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/swift1.5-huihui/benchmarks/2026-11-05/BENCH-CARD.md);
- [Qwen3.8-27B](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/qwen38-27b/benchmarks/2026-11-04/BENCH-CARD.md);
- [ThinkingCap](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/thinkingcap/benchmarks/2026-11-05/BENCH-CARD.md);
- [Super VL](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/nemotron-super-vl/benchmarks/2026-11-04/BENCH-CARD.md);
- [Ornith 1.5](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/ornith1.5/benchmarks/2026-11-04/BENCH-CARD.md).

### Before you upgrade

- **New wheel and venv.** The wheel is `vllm-0.33.0+merlin.665f43d2cf-cp313-cp313-linux_x86_64.whl`, and `vllm --version`
  prints `0.33.0`; a 3.0.1 wheel does not run the 3.0.2 checkout. `./setup.sh` and `release/install-env.sh` build a new
  venv from `release/requirements-0.33.lock`; they do not upgrade one in place.
- **The first start of each model recompiles** (new torch and Triton cache keys).
  - `CACHE_ROOT` moves the cache on every launcher.
  - `VLLM_CACHE_ROOT` moves it only for the 27B.
- **`--mamba-cache-mode` has no effect on 0.33.** Prefix caching follows `--enable-prefix-caching`. The launchers still
  pass it, so the server logs one harmless deprecation warning. If you pass it yourself, drop it.
- **`merlin serve --instances N` stays in the foreground.** Ctrl+C, SIGTERM or a closed terminal stops every server,
  and if one exits the others stop. Scripts that used `--wait-ready S && next` must background it and poll `/health`.
- **New refusals:**
  - a checkpoint with missing quantization scales (wNa16, ModelOpt FP8);
  - a Flash-Next-family directory with neither the release scales file nor the verified marker. `config.json` is
    identical across the family. Pass `SCALES=<file>` (the refusal names it) or run `merlin pull` / `./setup.sh`;
  - `--tokens-only`, `--skip-tokenizer-init` and their abbreviations;
  - a request with `n` above `min(VLLM_MAX_N_SEQUENCES, max_num_seqs)` (HTTP 400).
- **The P2P mode alone sets the NCCL and IPC environment.** Multi-card profiles clear an inherited `NCCL_P2P_DISABLE`,
  `NCCL_P2P_LEVEL`, `NCCL_PROTO`, `NCCL_ALGO` and `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC`, with a note for each. Choose
  with `P2P=on|off|ipc` or `--profile`.
- **`VLLM_SERVER_DEV_MODE` is stripped** by every launcher. `MERLIN_ALLOW_SERVER_DEV_MODE=1` lets it through, with a
  warning that those routes have no API-key protection.
- **`VLLM_DRAFT_VOCAB_FILE` and `VLLM_DRAFT_VOCAB_SHA256` do nothing**: the reduced-draft-vocabulary path is removed.
- **Ornith's `serve.sh` reads peer access.**
  - `P2P=on` or `P2P=off` picks the row.
  - Otherwise the cards decide.
  - If peer access cannot be read, it stops with "set P2P=on or P2P=off".
- **Tested status follows the P2P mode.** The CMP 170HX and RTX 4090 rows (P2P-off evidence) report untested with P2P
  on.
- **The KV RAM cache "untested" note now starts above 48g** (160 GiB before). Nothing is refused.
- **Prefix-cache hashes and hit lengths are unchanged from 3.0.1** (upstream's lookahead block hashes are pinned off).

### Fixes

- **The container builds without an NVIDIA driver** (it links the toolkit's `libcuda` stub), and `MERLIN_WHEEL_URL`
  installs the release wheel instead of compiling. Found and fixed by brandon-nuttall (halt95/merlin-engine#10). They
  also qualified the 3.0.1 image on 8× RTX 3090 at `P2P=off`; the 3.0.2 image is not yet requalified.
- **A TP group of mixed cards (RTX 3090 with 3090 Ti) now boots more than once with the PCIe-IPC all-reduce.** Before,
  FlashInfer's tune cache recorded only rank 0's card name, so later boots failed. Now the ranks agree on loading it,
  and a mixed group's cache is named after its card set. Reported by
  [brandon-nuttall](https://github.com/brandon-nuttall).
- **`P2P=ipc`** (opt-in) is for Flash-Next hosts where NCCL's P2P bootstrap hangs but CUDA peer access works: NCCL
  through shared memory plus the PCIe-IPC all-reduce.
  - Refused on rows without the PCIe-IPC all-reduce, and by `merlin doctor --p2p ipc` without peer access or with
    BAR1 under 1 GiB.
  - Checked on the reference host (decode within 1 % of `P2P=on`) but not on a host with the hang, so it reports
    untested.

  Thanks to [brandon-nuttall](https://github.com/brandon-nuttall).
- **The PCIe-IPC all-reduce checks peer access across the whole TP group,** so every rank takes the same fallback.
- **Super VL with P2P on** keeps vLLM's custom all-reduce and uses `NCCL_PROTO=Simple` instead of `LL`. Output is
  identical, and a 20K prefill was about 6 % faster (torch 2.13).
- **One request can no longer stop a lane through the sampler limits.** Oversize `allowed_token_ids`, `logit_bias`,
  `bad_words` or `stop_token_ids` that bypass the HTTP frontend now fail only that request. The limits are unchanged.
- **Transient failures return HTTP 503 instead of 500:** a multimodal cache miss and, with KV connectors, a KV load
  failure under `kv_load_failure_policy=fail`.
- **Parsers:**
  - the Qwen-family parsers keep literal markers as text in non-streaming replies, as streaming already did;
  - `qwen3_coder` (also used by `nemotron_v3`, MiMo, Step3p5 and MiniCPM-V) keeps literal tags in values and
    reasoning as text, and handles truncated arguments;
  - with `validate_tool_names=True`, `qwen3_coder` drops calls to names the request did not offer.
- **Bounds and security:**
  - top-k logprob counts above the vocabulary size are rejected;
  - pending UTF-8 detokenization is bounded;
  - error-message path masking is one linear pass;
  - the structured-decisions endpoint honours `--trust-request-chat-template`.
- **Full-mode KV reuse events** no longer raise `IndexError` on a partial Mamba hit.
- **From the 0.33 merge:**
  - cuBLAS handles are created before profiling;
  - EAGLE/MTP drafts are skipped on steps where no request can use them;
  - long-context kernels use 64-bit address arithmetic, with bit-identical outputs.

### Engine

- Base: vLLM 0.33.0 (upstream commit `4ba787ec99`).
- **Pipeline-parallel decode with RecoverSSM**, with tokens unchanged by construction:
  - the commit kernels are warmed on every pipeline rank at boot, so the first commit no longer loads a Triton kernel
    mid-serve;
  - duplicate align-postprocess launches are dropped;
  - the deferred commit inputs reuse a snapshot ring.

  Not A/B-tested on their own; the bench cards include them.
- Qwen3.5-class models expose auxiliary hidden states over pipeline parallelism (EAGLE3-style drafters need this).
- Speculative verification skips random draws for all-greedy batches and skips fully masked vocabulary blocks
  (bit-identical).
- The PLE format guard accepts upstream's NVFP4 method with `uint8` tables.

### New flags and environment variables

| Name | Where | Default | What it does |
|---|---|---|---|
| `--ple-store ram\|disk` | `merlin serve`, `./setup.sh` | `ram` | **Experimental.** Where the Flash-Next PLE table lives. `PLE_WARM=0` turns the warm-up read off. |
| `--context SIZE` | `merlin serve`, `./setup.sh` | native | **Experimental.** Serves SIZE tokens (`512k` = 524,288), with YaRN past 262K. |
| `merlin doctor --report [FILE] [--log FILE] [--lines N]` | `merlin doctor` | off | One redacted bug-report file. |
| `MERLIN_READY_BANNER=0` | launcher | on | Turns the Ready line off. |
| `--sanitize-control-tokens` / `--no-sanitize-control-tokens` | vLLM | on | Encodes control tokens in chat content as text. |
| `--reject-mm-with-string-template` | vLLM | off | Refuses multimodal input with a string-format template. |
| `VLLM_MERLIN_EXTRA_CONTROL_TOKENS` | engine | empty | Extra tokens to treat as control tokens (Ornith sets its FIM tokens). |
| `VLLM_MERLIN_COMPILE_CACHE_GUARD` | engine | on | `0` turns the compile-cache fault guard off. |
| `P2P=ipc` | launcher | off | See Fixes. |
| `MERLIN_ALLOW_SERVER_DEV_MODE=1` | launcher | off | Lets `VLLM_SERVER_DEV_MODE` through. |
| `MERLIN_WHEEL_URL`, `MERLIN_PROFILE` | `container/` | empty | Install the release wheel; start `merlin serve --profile <id>` (Flash-Next family). |
| `MERLIN_LIBCUDA` | `release/install-env.sh` | empty | The toolkit's `stubs/libcuda.so`, for a source build without a driver. |
| `VLLM_MERLIN_DECODE_FIRST=1` | engine | off | **Experimental, not proven token-identical.** Keeps running sessions decoding during a long cold prefill; pair with `-- --prefill-schedule-interval N`. Measured on Flash-Next during a cold 64K-128K prefill: sessions kept 28 % of their decode speed (10 % by default), but the cold prompt's first token took twice as long. Reported by Sudzpel (halt95/merlin-engine#6). |
| `VLLM_MERLIN_PP_DECODE_BALANCE=1` | engine | off | **Experimental.** Caps decode rows per step at `ceil(decoding / pp_size)`; tokens unchanged. On the 3.0.1 base, Flash-Next TP2×PP2 measured every row within 3 % of off (no gain, no loss). |
| `VLLM_RECOVERSSM_PP_SPLIT_RECV=1` | engine | off | Rank 0 commits the deferred RecoverSSM step once the token counts arrive. Not measured. |
| `VLLM_MERLIN_QSA_SCRATCH=off\|reserve\|workspace` | engine | `off` | Lets KV sizing see the QSA indexer's scratch. Same kernels; only KV capacity moves (not measured). |
| `VLLM_SPEC_STABLE_RESIDUAL=1` | engine | off | Underflow-safe rejection-sampler residual. Changes numerics. |
| `VLLM_FLA_PACKED_DECODE_VERIFY_PARITY=1` | engine | off | Packed GDN decode normalises like verify. No shipped lane uses the packed kernel. |
| `MERLIN_MARLIN_DENSE_CFG` | engine | unset | Exact-shape W8A16 Marlin tile rules. No entry ships. |
| `MERLIN_KV_HOST_TIER__MAX_PENDING_STORE_BLOCKS`, `MERLIN_KV_HOST_TIER__FALLBACK_BOUNDARY` | engine | off | Cap on held write-back references; keep a successor's predecessor as its restore fallback. |

### Held back from 0.33

Each waits for a hit-rate or token-identity comparison:
- **Lookahead block hashes (vllm#61589)** are pinned off; they change the prefix-hash format and hit length on MTP
  lanes. `"disable_lookahead_block_hashes": false` in `--speculative-config` turns them on (unsupported).
- **DFlash and DSpark keep dropping the trailing block** (vllm#54163).
- **Small-batch split top-p (vllm#61996) stays reverted.**
- **Block verification keeps the 3.0.1 RNG keying.** `VLLM_SPEC_STEP_KEYED_RNG` opts into upstream's fix
  (vllm#61161).
- **Upstream's Ampere FP8 QSA paths** are not adopted; Merlin's own reader stays.

### Known limits

- **`tool_choice="auto"` can still return quoted tool-call markup as a real tool call (open).** Send
  `tool_choice="none"` for explain-only requests. With `response_format` and thinking on, a quoted `<tool_call>` in
  reasoning can leave the JSON in `reasoning`.
- **Only Ornith treats its FIM tokens as control tokens.** The other Qwen-family checkpoints can still have them
  forged.
- **Quoted control markers can re-encode differently on replay** (transformers#49891) when a user message spells a
  marker next to punctuation or code.
- **The compile-cache guard cannot see a fault that kills the process before Python does.**
- **The KV RAM cache limits from 3.0.1 still apply.**
- **Not re-checked on 3.0.2:** the NCCL/P2P sweep; the Triton autotune requalification; the 27B 8 MP image
  check.

### Docs

- Install lines, badges and lock references name 0.33.0, `release/requirements-0.33.lock` and FlashInfer 0.7.2.post1.
- Every model card gains a 3.0.2 bench-card section.

## Merlin 3.0.1

2026-11-02. Built on vLLM 0.32.0, with the same seven models as 3.0.0. Every figure in the 3.0.1 bench tables was re-measured for this release
with the GPU unlock and P2P on release candidates just before the final commit (see below), except rows marked
(3.0.0 run). The DFlash2 and KV RAM cache figures were measured separately on earlier builds.

### Highlights

- **KV RAM cache (experimental).** `--kv-ram-cache 24g` keeps conversation prefixes that the GPU evicts in host RAM,
  and restores them instead of recomputing them. A restore gives exactly the same output as a GPU cache hit. It works on
  the Flash-Next family (MTP drafter only) and Qwen3.8-27B. It's off by default; Ornith 1.5 accepts it but is untested.
  On Flash-Next a 262K restore takes 1.2–1.4 s instead of about 45 s to recompute. Known limits: a 262K session
  evicted during heavy prefill may be recomputed instead of restored, and host memory grows in steps over the first
  262K requests while the request history fills (bounded: about 70 MiB on Flash-Next, 280 MiB on the 27B; in our soaks
  0.18–0.38 % per hour of resident-memory growth while it fills, above the 0.1 % per hour soak limit).
- **More sessions with `--swarm` (experimental).** Raises the session cap on four RTX 3090s, with or without
  P2P: from 8 to 24 on Flash-Next, Swift1.5 and Swift1.5-Huihui, and from 24 to 32 on Qwen3.8-27B and ThinkingCap. It
  turns on a 48 GB KV RAM cache with it. Tested on Flash-Next and the 27B with P2P; Swift1.5 and Swift1.5-Huihui, and
  every model without P2P, use the same cap untested (⚫, expected to work), and the server prints a warning on the
  no-P2P rows. Default caps are unchanged, and other models and layouts don't have a swarm
  cap yet.
- **DFlash2 drafter for the Flash-Next family.** `--spec dflash2` on 4× 3090 with P2P. Decode is 5–18 % faster than MTP,
  and the server holds three 262K sessions instead of six 131K ones. MTP stays the default.
- **GPU unlock support.** [Zagitta's gpu-unlock](https://github.com/Zagitta/gpu-unlock) is documented as an optional
  host upgrade, like P2P (proposed, with before/after measurements, by Sudzpel). In a stock-versus-unlocked A/B on the reference host at 220 W it measured about 16 % faster
  prefill on Flash-Next and 29 % on Qwen3.8-27B (two cards, 262K), with decode unchanged and identical output. From 3.0.1 on, our bench numbers are
  measured with it.
- **Longer context with YaRN.** Flash-Next serves beyond 262K with a YaRN override, tested on the reference host at
  393K and 524K (MTP and DFlash2) and 917K (MTP). The 1M recipe and YaRN on the 27B are untested. Asking for more than
  262K without YaRN is now refused at startup. This applies to every model: a context longer than the model's RoPE
  table without YaRN is refused, and `VLLM_ALLOW_LONG_MAX_MODEL_LEN` no longer overrides it.
- **INT6 embedding table.** `--ple int6` loads a smaller embedding table for Flash-Next and Swift1.5, saving about
  9 GiB of host RAM per server with quality checks passed. It is one shared pack laid over your FP8 checkpoint, which
  stays untouched; `merlin verify <dir> --ple int6` checks it, and `MERLIN_PLE_PACK_DIR` points at a local copy. FP8
  stays the default. Swift1.5-Huihui is refused everywhere (setup, pull, serve and its launcher) and serves with
  `--ple fp8`, because its MTP acceptance drops too far.

### Measured on Merlin 3.0.1

4x RTX 3090 without NVLink, P2P on, Zagitta's gpu-unlock, 220 W, 2026-11-02 bench cards (runs measured 2026-11-01 to 2026-11-02 UTC). Decode: one stream, thinking on (reasoning effort medium where the checkpoint has one; the Nemotron 3.5 Super VL and Ornith 1.5 templates have no effort levels), median of 3, at a 4K / 131K prompt and the full 262,144-token context (261,888 prompt + 128 out). 8 agents: total throughput of eight simultaneous follow-ups on 16K conversations; with thinking on a 512-token follow-up may end inside the reasoning, and reasoning tokens count. GSM8K-200 is correct answers out of 200: thinking on at effort medium on this release (on four cards), thinking off from the 3.0.0 runs, as the weights are unchanged.

| Checkpoint | GPUs | KV pool, tokens | Decode, tok/s, 4K / 131K / 262K | 262K prefill | 8 agents, tok/s, thinking on / off | GSM8K-200, thinking on / off |
|---|---|---|---|---|---|---|
| Flash-Next | 4x | 924,993 | 178 / 183 / 197 | 6,803 tok/s | 677 / 664 | 197 / 199 |
| Swift1.5 | 4x | 924,993 | 176 / 186 / 186 | 6,783 tok/s | 673 / 650 | 199 / 197 |
| Swift1.5-Huihui | 4x | 924,993 | 178 / 189 / 196 | 6,866 tok/s | 703 / 681 | 198 / 198 |
| Qwen3.8-27B | 1x | 271,506 | 125 / 95 / 71 | 579 tok/s | n/a (two at most) | - / 195 |
| Qwen3.8-27B | 2x | 826,689 | 210 / 182 / 143 | 1,115 tok/s | 705 / 615 | - / 194 |
| Qwen3.8-27B | 4x | 2,012,105 | 251 / 243 / 238 | 2,101 tok/s | 954 / 854 | 198 / 197 |
| ThinkingCap | 2x | 826,689 | 203 / 162 / 160 | 1,114 tok/s | 697 / 633 | - / 193 |
| ThinkingCap | 4x | 2,012,105 | 244 / 230 / 238 | 2,099 tok/s | 952 / 832 | 198 / 195 |
| Nemotron 3.5 Super VL | 4x | 1,856,367 (the shipped 1M context) | 103 / 102 / 93 | 3,916 tok/s | 432 / 432 | 197 / 195 |
| Ornith 1.5 | 4x | 894,618 | 146 / 115 / 105 | 2,261 tok/s | 528 / 486 | 196 / 190 |

Against 3.0.0, 262K prefill is 16-17 % faster on the Flash-Next family and 27-33 % faster on the other checkpoints, and four-card 27B time to first token at 262K is 125 s (164 s in 3.0.0). The four-card 27B and ThinkingCap agent totals and the two-card 27B thinking-on total come from overlap windows under 5 s; read them loosely, as on the 3.0.0 cards. Each checkpoint's card is under `models/<checkpoint>/benchmarks/2026-11-02/`, for example [Flash-Next](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/flash-next/benchmarks/2026-11-02/BENCH-CARD.md) and [Qwen3.8-27B](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/qwen38-27b/benchmarks/2026-11-02/BENCH-CARD.md).

### Hardware

- **More hardware.** On 4× RTX 3090 without P2P, Ornith 1.5 and Flash-Next's PP4 layout are tested; Flash-Next's
  default layout and the 27B on four cards were boot-checked with `--swarm` (2026-11-01). 4× RTX 4090 and 2× / 4× CMP 170HX
  64 GB are 🟡 testing: full model runs passed on cloud-hosted cards and kernel checks are still to run, so `merlin serve`
  picks them like untested profiles. Tuning continues on all three. 4× CMP 170HX (`fn-sm80-64g-x4-pp4`) was 🟢 tested
  in 3.0.0 and moves to 🟡 testing until its kernel checks run; on a host that matches both a tested and a testing
  profile, `merlin serve` picks the tested one.
- **Flash-Next PP4 on four cards without P2P**, by name: `--profile fn-quad-3090-nop2p-pp4`. Prefill is 47–53 % faster
  and decode 14 % slower than the default TP2×PP2, which stays the default. Its KV pin is now 4.15 GiB per card: a
  906,581-token pool that holds three 262K sessions (one before), tested on the reference host on 2026-10-19.
  `--profile fn-quad-24g-sm89-pp4` is the same layout on 4× RTX 4090 without P2P, by name only and untested ⚫.
- **4× RTX 4090 prefills in 2,048-token chunks** (`fn-quad-24g-sm89`; 1,024 before). On cloud-hosted 4090s this cut the
  131K time to first token from 24.4–27.0 s to 22.5 s (about 8–20 % faster prefill), with decode unchanged. The 8 MP
  image and 262K checks ran at 1,024 and have not run at 2,048 yet; `CHUNK=1024` goes back to the checked chunk.
- **FP8 KV cache for the Flash-Next family on sm_80 (A100, A30, CMP 170HX)** as an opt-in with `KV_DTYPE=fp8`. BF16
  stays its default there (the 27B already uses FP8). Untested.
- **Host RAM for Flash-Next on four cards:** 72 GiB is the tested minimum (64 GiB ran out of memory). Startup is
  refused below about 69 GiB, plus the KV RAM cache size when it's on; with `--ple int6` the floor is about 60 GiB
  (estimated, not boot-tested). 96 GB is the reference configuration; a host with at least 92 GiB MemTotal counts as
  that class. `MERLIN_SKIP_RAM_CHECK=1` keeps a RAM refusal as a warning only (see SETUP).
- **Qwen3.8-27B on WSL2 and on cards without P2P.** On WSL2, Merlin turns on pinned memory, which the 27B,
  Nemotron 3.5 Super VL and Ornith 1.5 need for their host embedding tables, and checks for WSL before starting;
  on Flash-Next it prints how to turn it on instead. `P2P=off` selects the no-P2P layouts.

### Before you upgrade

- **The engine wheel is unchanged from 3.0.0** (no compiled-code changes in 3.0.1; the native sources changed only in comments and message text), so the wheel file is still
  `vllm-0.32.0+merlin.7002f56537-…`, and after the install `vllm --version` prints `0.32.0`; the 3.0.1 Python comes from the checkout.

- **Request limits.** `allowed_token_ids` or `logit_bias` over 1,024 entries, `bad_words` over 128 sequences or 1,024
  tokens in total, or `stop_token_ids` over 128 with `min_tokens` set now return HTTP 400 instead of crashing the
  engine. With speculative decoding, `logit_bias` is refused. Generative
  scoring takes up to 32 items and 32,768 tokens (`MERLIN_GENERATIVE_SCORING_MAX_ITEMS`, `..._MAX_TOKENS`).
- **The API key now also covers** `/tokenize`, `/detokenize` and `/generative_scoring`. `/tokenize` refuses media
  parts.
- **An explicit `VLLM_HOST_EMBED_TABLE=1` is refused at boot** on a model whose embeddings are tied or quantized
  (it used to be skipped silently): unset it or set it to `0`. Unset, the default, is unchanged, and Flash-Next is
  unaffected.
- **The first Qwen3.8-27B start recompiles**, because its compile cache moved into the install (`.vllm-cache`);
  `VLLM_CACHE_ROOT` overrides it.
- **`REDUCED_DRAFT_VOCAB` and `DRAFT_VOCAB` now stop the launch** when set (an empty value, or `REDUCED_DRAFT_VOCAB=0`,
  is accepted). Reduced draft vocabulary is gone (see Removed); unset them.
- **Thinking-off decode at 262K measured lower on five layouts:** Swift1.5 −11.4 %, Qwen3.8-27B on four cards −5.7 %
  and on two cards −2.1 %, Nemotron 3.5 Super VL −1.2 % and Flash-Next −0.4 % against 3.0.0. Step time is the same or better; the gap is MTP draft acceptance over a 128-token sample, and
  the 259K thinking-off cells read +0.8 % and +5.4 % (see the bench cards).

### Fixes

- **`/health` watches for stalls**, on by default with stats logging, one API server and one engine: it returns 503
  when the engine completes no step for 120 s with requests in flight (`VLLM_MERLIN_HEALTH_STALL_S`; `0` turns it off). A failed request logs its cause at ERROR
  and returns a clear error message.
- A single request too large for the KV cache now fails with "KV cache capacity exhausted" instead of hanging.
- The RAM check now respects memory limits set on a container or a systemd service, so a server that can't fit is
  refused before the weights load instead of being killed partway through.
- A worker that dies during startup now fails the boot instead of hanging it.
- Structured output (JSON mode, strict tools, grammars) with speculative decoding is now exact. Draft acceptance
  for these requests reads lower as a result; this is expected.
- Flash-Next refuses to run FP8 KV with a recipe's automatic scales when the checkpoint's config doesn't match them; scales you set yourself with `SCALES` aren't checked. Calibrate a new checkpoint with
  `tools/qsa_calibrate.py` and pass `SCALES=`; the calibration now records which checkpoint it was made on, and the
  launcher warns when the scales name another checkpoint or were not calibrated under the YaRN length being served.
- A Flash-Next checkpoint whose config doesn't set `mamba_ssm_dtype` now keeps its GDN state in float32, as every shipped
  checkpoint does, instead of falling back to bf16.
- Bad sampler settings are rejected with an error before the request is admitted.
- An FP8 embedding table with broken scales (NaN, infinite or zero) and incompletely packed shards are refused at
  load.
- `--skip-tokenizer-init` is refused, and Merlin notes when extra arguments override a recipe value.
- `include_reasoning=false` no longer marks reasoning finished before generation starts; structured output now waits
  for the reasoning to end.
- With thinking off, a non-streaming response now puts the whole output in `content` and reports zero reasoning
  tokens, as streaming does.
- `/v1/messages`: a `tool_result` that carries a `tool_reference` part (deferred tool search) is now rendered as
  `Tool reference: <name>` text instead of failing with HTTP 400, so a history that contains one replays.
- **A boot hang on the Flash-Next family is fixed.** A Triton kernel loading while the host n-gram table was being
  pulled could stall both first-stage ranks. Every model now preloads its boot kernels and synchronises before a
  later kernel load. Two new warnings: `Triton kernel first compiled while serving` (a kernel compiled after startup,
  which costs that request time) and `Triton preload short for ...` (fewer kernels preloaded than expected).
- A dangling link in the vLLM cache directory is caught at startup and by `merlin doctor`, and the 27B keeps its compile
  cache inside the install.
- Sessions that stop while preempted, or on a hybrid model, resume correctly from the prefix cache.
- `n > 1` requests with a large seed no longer overflow.
- `merlin serve --instances N` starts all N servers or none. With `--wait-ready SECONDS` it waits until every
  instance answers `/health` and is still running; if one dies, even after answering while others load, or misses the
  deadline, all are stopped and the command exits 1. If it cannot confirm the stopped servers are gone, it names them
  so you can stop them by hand.
- **YaRN past 262K no longer overruns the drafter.** With a YaRN override, the MTP and DFlash2 drafters kept the
  checkpoint's 262,144-position table, so a longer prompt could stop the engine. The drafter now follows
  `--max-model-len`, and the draft `max_position_embeddings` override covers every eagle-family drafter (MTP,
  DFlash, DSpark) and the text config, so drafts follow the target's YaRN table past 262K (a port of the open upstream
  PR vllm#63432). Reported by brandon-nuttall and R-omk, whose 524K recipes we then tested.
- A failed `generate()` request is always logged at ERROR, and `EngineGenerateError` carries a default message.
- The "Unknown Merlin environment variable" warning no longer fires for setup and launcher `MERLIN_*` names, and the
  per-admission `SimpleCPU tier miss` log is DEBUG unless `MERLIN_KV_HOST_TIER_CENSUS=1`.
- A clean shutdown no longer prints an `EngineDeadError` traceback.
- An always-fatal bounds-guard hit (QSA rope position, uncommitted ring) found at shutdown now fails the rank with
  exit code 1 in every guard mode, including the default `warn`.
- The host n-gram table no longer times out on a cold kernel compile and leaves no orphaned process when killed.
- `install-env.sh --verify` and `--check` work without `uv` on the PATH. With an inherited `CUDA_HOME` that has no
  `nvcc`, it now prints the refusal and exits 1 instead of failing silently, and the FlashInfer patcher checks for GNU
  `patch` before downloading anything.
- The benchmark tool counts speculative-decoding output correctly, so its reported output rate changes.
- **Fixes from upstream vLLM:**
  - top-p no longer emits token 0 when a logit is forced very high, as at the end of a thinking budget;
  - split top-p sampling fixes;
  - hybrid models no longer write state through stale block-table rows left by an earlier, larger batch;
  - hybrid prefix hits: requests sharing an already-cached prompt boundary are no longer admitted one per step;
  - resumable and streaming sessions resume correctly;
  - cuBLAS initialises before memory profiling;
  - pipeline-parallel draft tokens are gathered in order;
  - adaptive verification no longer shrinks the KV cache by its profiling activations;
  - third-party Flash-Next quantizations with quantized q/k/v and a BF16 QSA indexer (such as AWQ builds) load.

### Engine

- The MTP drafter's attention layers now apply the FP8 KV scales. Output is unchanged.
- Qwen 4 readiness: Flash-Next family model types load from HF config, and the config check names a pipeline split
  that keeps the n-gram layers on the first card.
- YaRN M-RoPE with video pruning keeps the checkpoint's original correction window; the cos/sin cache still covers
  the longer positions. No shipped profile reaches this path.
- When freeing KV blocks by yielding one session, the scheduler now picks the smallest session that covers the
  shortfall instead of the first. Output is unchanged.
- With `VLLM_HOST_EMBED_TABLE=1`, the DFlash2 drafter's codebooks also move to host memory.

### Setup and defaults

- **`./setup.sh` recommends the 27B over ThinkingCap on 4× RTX 3090** when Flash-Next doesn't fit. At the served default (reasoning
  effort medium) ThinkingCap is not faster; its earlier lead was measured at xhigh. ThinkingCap stays available with `--model 27b-thinkingcap`.
- **SSE keep-alive every 15 s** on `/v1/chat/completions` and `/v1/completions`, so idle streams survive common proxy timeouts. `-- --sse-keep-alive-interval 0`
  turns it off.
- **Cleaner `./setup.sh` output**: titled sections, aligned options and a downloads table with a total. `NO_COLOR` is
  honoured. The existing questions, their defaults and saved answers are unchanged. Two questions are new and are
  asked only where they apply: **Drafter** on Flash-Next family rows with DFlash2 (default MTP) and **Swarm mode** on
  rows with a swarm cap (default no).
- **`merlin doctor` shows each GPU's PCIe link** and the IOMMU groups.
- **`merlin doctor` reports the GPU unlock state** per card (`on`, `off`, or `unknown` with the reason) and whether the `gpu_unlock` module is loaded,
  on the GeForce Ampere and Ada cards the module supports (tested on RTX 3090; the others untested ⚫). It reads the card's registers in a short-lived child process
  with a 5 s timeout and never writes them; it needs root on the host itself, and in a container, VM or WSL2 it says to check on the host. It runs on a live
  `merlin doctor` only, not with `--dry-run`, `--simulate` or `--inventory`.
- **DFlash2 with a KV RAM cache is refused** before anything downloads. The `--spec dflash2` hint now appears only on
  layouts that can run it.
- **First serve honours `CC` and `CXX`** (setup passes the compiler it found) and uses the venv's Ninja, so a host with
  only `gcc-14`, or with no system Ninja, no longer stops at `first serve needs ...`.
- **A complete checkpoint on a read-only mount** verifies instead of crashing while writing its verified marker.
- The suggested second-server command is quoted, so it works from a checkout path with spaces.
- **`merlin verify <dir>`** re-hashes every file of a checkpoint against its published checksums. `merlin serve`
  only checks file sizes at startup, and suggests `verify` when a checkpoint hasn't been verified.
- **The Flash-Next systemd unit restarts after the engine dies** (`Restart=always`), and stops retrying after five
  failed starts within an hour.
- **Containers:** the image tag matches the source release, and the Docker example binds to `127.0.0.1` instead of
  every interface.
- **CUDA 13.x other than 13.0** is accepted for an inherited `CUDA_HOME`; 13.0 is the tested toolkit.
- **Ornith 1.5 `SEQS=`** now sizes its CUDA-graph capture to match.
- **Launcher defaults:** `VLLM_NO_USAGE_STATS=1` on the Flash-Next family and `HF_HUB_OFFLINE=1` on the 27B and
  Ornith 1.5.
- **Launcher knobs (thanks to brandon-nuttall):** `SEQS` and `MAXLEN` now also apply on Flash-Next and the 27B (the CUDA-graph capture follows
  `SEQS`, and a value off the tested row prints a note), and Flash-Next takes `PP_PARTITION` and passes
  `MERLIN_MARLIN_MOE_CFG` through. An extra `--speculative-config` after `--` (any spelling vLLM accepts: `--speculative_config`, `-sc` or `--speculative-config.KEY`) merges with the
  recipe's; changing its method or K is refused. `SPEC=none` turns speculation off for diagnosis only; it is not a serving lane.
- **Launcher checks:** `/dev/shm` is checked for free space rather than its total size; a `MODEL` and a
  `MERLIN_CHECKPOINT_DIR` that name different folders are refused; the 27B with P2P on drops an inherited
  `NCCL_P2P_DISABLE=1`; and a server on a non-loopback `HOST` warns that the API key does not guard `/invocations`
  or the ops routes.
- **Opt-in FlashInfer workload tile for the 27B** (default off): `MERLIN_FLASHINFER_WORKLOAD_TILE=1
  release/install-env.sh` applies FlashInfer patch 0002 after 0001; see the
  [patch notes](../release/patches/flashinfer-0.7.0.post1/README.md). The Flash-Next family ignores the knob and prints a note saying so.
- **`./setup.sh` takes an install lock** (`.merlin/setup.lock`): a second run in the same checkout stops with a
  message. A successful install removes only its own rollback environment and keeps older `venv-old-*` ones. A failed
  uv size probe reports the URL and an offline/proxy hint.
- **The old `scripts/serve*.sh` shims are kept through Merlin 3.0.x** (the 3.0.0 notes said the next release would
  remove them).
- **ThinkingCap containers serve as `qwen38-27b`**, as bare metal does; `SERVED=thinkingcap` gives the old name.
- The LXC `provision.sh` no longer needs `TILE_PROOF_LOG` to reuse an environment; `install-env.sh --verify` is the
  check.
- PLE offload warns when either pull-speed control is off, including a direct `vllm serve` without the launcher's
  `VLLM_E2_PLE_FAST_IDS=1` and `VLLM_E2_PLE_EARLY_REQUEST=1`.

### Removed

- `VLLM_SPEC_DRAFT_UNDER_TARGET_TOPK`, which was off by default and measured 2–2.5 % slower. Setting it prints a note
  that it is ignored.
- The reduced MTP draft vocabulary: the `REDUCED_DRAFT_VOCAB` / `DRAFT_VOCAB` switches, the bundled table and its
  builder. It was off by default in 3.0.0. Setting either switch (other than an empty value or `REDUCED_DRAFT_VOCAB=0`) now stops the launch with a
  message; `DRAFT_HEAD` still sets the draft head's precision. A direct `vllm serve` still honours
  `VLLM_DRAFT_VOCAB_FILE`; that engine path is dormant and goes in a later release.

### Docs

- The 3.0.0 Flash-Next prefill gain (+12–13 %) is now stated against v2.5.2, which it was measured against.
- The Nemotron 3.5 Super VL host-RAM embedding table is documented. `VLLM_HOST_EMBED_TABLE=0` keeps it on the GPU.
- The 3.0.0 bench cards gained 262K rows on 2026-10-22, from the same runs.

## Merlin 3.0.0

2026-10-22. Built on vLLM 0.32.0. One engine, one install and one command for all seven checkpoints, in one repository.

### In brief

- **Seven checkpoints, one engine.** Flash-Next, Swift1.5, Swift1.5-Huihui, Qwen3.8-27B, ThinkingCap and two new ones,
  Nemotron 3.5 Super VL and Ornith 1.5 (ornith-ai's Qwen3.5-122B-A10B fine-tune), each with a recipe under `models/`.
  Every one runs at its native context (262,144 tokens; Nemotron 3.5 Super VL 1,048,576) with an FP8 KV cache, MTP
  speculative decoding and vision.
- **One command.** `./setup.sh` checks the host, recommends a checkpoint and layout for your GPUs, shows every download
  with its size, installs the prebuilt engine (about 1.5 minutes, no compiling, nothing system-wide) and starts the
  server. Answers can be changed before anything downloads. Walkthrough: [How to serve](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/docs/how-to-serve.md).
- **One launcher.** `merlin serve` identifies the checkpoint and picks the largest tested layout for the cards it finds
  (`--tp`, `--profile`, `--instances N` for several servers on one host); `merlin doctor` checks the host first.
- **Prebuilt engine for Ampere and Ada.** One wheel for sm_80, sm_86 and sm_89, checked against its published sha256.
- **More hardware support.** Profiles for RTX 3090 without P2P, eight RTX 3090s, RTX 4090 (24 and 48 GB), RTX A6000 / A40,
  A100, A30 and CMP 170HX; see [Which checkpoint runs where](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/docs/how-to-serve.md#which-checkpoint-runs-where).
- **Faster prefill.** Flash-Next cold prefill 5,020 → 5,660 tok/s at 10K and 5,417 → 6,051 tok/s at 100K against
  v2.5.2 (+12–13 %); Qwen3.8-27B on four cards 2,483 → 3,009 tok/s at 10K (+21 %) against v1.3.0.
- **RecoverSSM on every checkpoint**, including 27B on four cards (pool 1,974,072 → 2,012,105 tokens) and both new
  ones, and **27B on one RTX 3090**: a 271,506-token pool, one 262K or two 131K sessions, images up to 4 MP.

### Measured on Merlin 3.0.0

4× RTX 3090 without NVLink, P2P on, 220 W, 2026-10-20 bench cards (27B one- and two-card agents/GSM8K, ThinkingCap two-card and Nemotron agents/GSM8K are from a
2026-10-17 pre-release build). Decode: one stream, thinking on, median of 3, at a
4K / 131K prompt and the full 262,144-token context (261,888 prompt + 128 out).

| Checkpoint | GPUs | KV pool, tokens | Decode, tok/s, 4K / 131K / 262K | 262K prefill | 8 agents | GSM8K-200 |
|---|---|---|---|---|---|---|
| Flash-Next | 4× | 924,993 | 168 / 170 / 184 | 5,838 tok/s | 638 tok/s | 199 |
| Swift1.5 | 4× | 924,993 | 177 / 180 / 177 | 5,834 tok/s | 643 tok/s | 197 |
| Swift1.5-Huihui | 4× | 924,993 | 187 / 188 / 189 | 5,880 tok/s | 660 | 198 |
| Qwen3.8-27B | 1× | 271,506 | 124 / 95 / 73 | 456 tok/s | n/a (two at most) | 195 |
| Qwen3.8-27B | 2× | 826,689 | 207 / 173 / 142 | 858 tok/s | 517 tok/s | 194 |
| Qwen3.8-27B | 4× | 2,012,105 | 250 / 235 / 215 | 1,596 tok/s | 752 tok/s | 197 |
| ThinkingCap | 2× | 826,689 | 198 / 182 / 165 | 860 tok/s | 502 tok/s | 193 |
| ThinkingCap | 4× | 2,012,105 | 253 / 255 / 248 | 1,594 tok/s | 733 tok/s | 195 |
| Nemotron 3.5 Super VL | 4× | 1,392,275 at 262K (1,856,367 at the shipped 1M context) | 97 / 101 / 91 | 2,951 tok/s | 429 tok/s | 195 |
| Ornith 1.5 | 4× | 894,618 | 144 / 106 / 100 | 1,704 tok/s | 468 | 190 |

Ornith 1.5 was measured on 2026-10-21 with its engine changes (uniform MoE verify on) before they merged into 3.0.0;
its bench card is [models/ornith1.5/benchmarks/2026-10-21](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/models/ornith1.5/benchmarks/2026-10-21/BENCH-CARD.md).

### New checkpoints

- **Nemotron 3.5 Super VL** (NVIDIA, 120B-A12B MoE): W4A16 routed experts with an INT4 MTP head, tensor parallel 2 ×
  pipeline parallel 2 with expert parallel on four cards, RecoverSSM on its Mamba-2 path. It serves its native
  1,048,576-token context by default (pool 1,856,367 tokens): a 1,048,052-token needle came back exact and, re-sent, was
  served from the resident cache (1,047,936 tokens cached, 3 s to first token). At a 262K context the pool held 5 × 262K
  and 9 × 131K sessions at once with 0 preemptions; needles 23/23 at 262K and 10/10 at 131K (2026-10-17 pre-release build). One image per prompt,
  downscaled to the model's native ~3.4 MP.
- **Ornith 1.5** (ornith-ai's Qwen3.5-122B-A10B fine-tune, 122B MoE): INT4 routed experts, INT4 MTP experts, INT8
  GDN projections and calibrated FP8 KV scales; tensor parallel 2 × pipeline parallel 2 with expert parallel,
  RecoverSSM, MTP K=3 with uniform MoE verify (the verify batch through one MoE graph). The INT4 MTP experts accept as the BF16 ones do (mean acceptance length 2.943 against 2.947). Pool
  894,618 tokens (3 × 262K); three ~262K prompts sent at once all came back with their needles; a recorded tool-use
  session replayed with 52/52 tool calls valid. Tested with P2P on the reference host and without P2P on a second
  4× RTX 3090 host (pool 977,838 tokens, GSM8K-200 193/200). Checkpoint about 66.4 GiB.
- **Qwen3.8-27B on one card.** The single-card layout returns, tested on an RTX 3090 with Qwen3.8-27B: pool 271,506
  tokens, decode 124 / 95 / 73 tok/s at 4K / 131K / 262K, 262K prefill 456 tok/s and, on the 2026-10-17 pre-release build, GSM8K-200 195/200 and needles 5/5 at
  131K and 12/12 at 262K. ThinkingCap serves on the same profile but was not run on one card.

### One install, one command

- **`./setup.sh`** fetches uv and a Python 3.13 into the checkout when the host has none, then checks the host and
  names the exact fix for each failure: driver R580 or later, GPUs and P2P, GCC/G++ 13 or newer, disk against the
  plan, host RAM for the model. It asks one question at a time, with Enter taking the answer it recommends for the
  hardware it found: model, layout, models folder, local or network access (with a generated API key) and port.
- **Every download shown before it starts:** the engine wheel, the 222 locked packages and the checkpoint, each with
  its size, then one confirmation. The checkpoint download resumes, is pinned to one published revision and is checked
  against the release checksums; a marker skips the full re-hash while the files are unchanged (`--rehash` forces it).
  Setup ends with `merlin doctor`, the endpoint, a curl test and the server in the foreground.
- **Re-runs and updates.** `./setup.sh` again starts with the saved answers and asks nothing; `git pull && ./setup.sh`
  reinstalls only when the wheel, lock or commit moved and never downloads the model again; a failed reinstall
  restores the previous environment. `--reconfigure`, `--yes --model M` and `--dry-run` (fetches and writes nothing)
  are there for scripted installs, and `merlin pull <model>` downloads and verifies a checkpoint without a GPU.
- **Careful with your host.** Answers are kept per model, and a folder that holds another checkpoint is refused. The
  API key is stored owner-only, shown once and never printed in commands. uv's archive is checked against its
  published sha256. Disk is budgeted per filesystem.
- **`merlin serve <checkpoint>`** identifies the checkpoint, picks the largest tested layout that fits the idle cards
  and starts the server through one launcher. Every layout is a profile; every knob (`PORT`, `HOST`, `KV_BYTES`,
  `MAX_PIXELS`, `CHUNK`, `BLOCK_SIZE`, `LPT`, ...) is an environment variable. `--dry-run` prints the resolved command.
- **Card selection follows the board.** Cards are ordered by tested model, NUMA node, host bridge and PCIe switch, read
  from `nvidia-smi topo -m`. `--instances N` cuts separate card sets over that order, each with its own ports and
  compile cache, and fills mixed hosts class by class. A layout qualified with P2P is never picked without it; the
  one-card layout and `--tp 1 --instances N` are named instead. On 4× CMP 170HX, eight agents at 16K measured 873 tok/s
  on `--tp 1 --instances 4`, 523 on two TP=2 servers and 371 on one TP=4 server.
- **`merlin doctor`** checks GPUs, driver, host RAM and shared memory, honours `GPUS` / `CUDA_VISIBLE_DEVICES`, and
  reads available memory within a container's limit. `merlin list` shows every profile with its hardware.
- **Hardware profiles** beyond the reference host: RTX 3090 without P2P, eight RTX 3090s, RTX 4090 (24 and 48 GB),
  RTX A6000 / A40, A100, A30 and CMP 170HX. 4× CMP 170HX (64 GB) is tested; the others ship untested and expected to
  work. A card below its VRAM class gets a smaller pool instead of a refusal.
- **Prebuilt wheel.** One wheel for sm_80, sm_86 and sm_89 installs without compiling. The installer accepts only the
  wheel named in the published sha256, built from the checkout's native sources; a source install builds the same three
  architectures (about 1.5 hours on 8 cores). Requirements are locked to 222 exact pins with SHA-256 hashes, with the
  CUDA 13.0 toolkit wheels. A fresh install (2026-10-21) and a from-source build (2026-10-22) passed on the reference
  host.

### Engine

- **Rebased onto vLLM 0.32.0** (an upstream release candidate, the five upstream commits of the next release candidate, then the final release's one commit,
  [a macOS-only socket-family fix](https://github.com/vllm-project/vllm/pull/62177)). Eleven earlier backports now come
  from upstream, including prefix-cache and MTP fixes, GDN metadata reuse and the 1× M-RoPE cache. The rebased engine
  was temperature-0 token- and logprob-identical to the reference build on four configurations.
- **FP8 KV cache on Ampere.** Merlin's sm_86 FP8 attention reader for Flash-Next is kept, and 27B gets the FlashInfer
  0.7.0.post1 sm_86 FP8 small-query verify tile, which restores four-card step-time parity with vLLM 0.30: inter-token
  latency at 4K / 32K / 131K 19.99 / 21.41 / 25.27 ms on two cards and 15.83 / 16.62 / 18.37 ms on four.
- **Tables in host RAM.** Flash-Next's n-gram embedding table (about 47.7 GiB) lives in system memory, one copy shared
  by every GPU. The token embedding tables of the main model and its MTP drafter are read from pinned host memory:
  frees VRAM, no speed loss (about 1.2 GiB per card on 27B at TP=2). It is now on by default for Qwen3.5 MoE too, the
  Ornith 1.5 support (`VLLM_HOST_EMBED_TABLE=0` keeps the table on the GPU).
- **RecoverSSM on every checkpoint.** [RecoverSSM](https://github.com/vllm-project/vllm/pull/58863) recovers the GDN and
  Mamba-2 state for MTP speculative decoding, on by default for all seven checkpoints.
- **Cache retention and thrash protection.** Follow-ups resume from cache on a 64-token grid. Cache-thrash fixes are on
  by default for hybrid models: cost-aware admission and session-coherent yields. Under 8 × 131K and 12 × 80K
  oversubscription, follow-up turns reused 74.7 % and 82.1 % of their prompt from cache. A cold request waits behind
  cached follow-ups only when admitting it would evict blocks they still need.
- **PCIe all-reduce.** Flash-Next on P2P hosts uses FlashInfer's PCIe all-reduce for decode and NCCL `Simple` for
  prefill, in place of vLLM's custom all-reduce with `NCCL_PROTO=LL`.
- **Marlin W8A16** replaces AllSpark for the Flash-Next INT8 DeltaNet projections.
- **Bounds guards with idle P8.** The runtime bounds guards stay on, and idle cards drop to P8: 110 W idle on four RTX
  3090s, against 446 W when the guard reader kept them awake.
- **Leaner memory use.** The prompt-logprob GPU workspace is bounded by a 256-row logits chunk (was 1,024), with the
  Flash-Next pool unchanged at 924,993 tokens. 27B shared-prefix checkpoints are evict-first, one per prefix, with no
  extra blocks held at rest. Nemotron's image preprocessor no longer opens a CUDA context on GPU 0, returning about
  260 MiB to the first card.
- **New fine-tunes run as is.** A Flash-Next-family checkpoint that ships its own FP8 KV scales is served with them
  (`SCALES=` still overrides), with no repository update.
- **Upstream protocol change.** The upstream [/v1/messages protocol change](https://github.com/vllm-project/vllm/pull/61427)
  is merged with Merlin's own edits to that endpoint.
- `use_local_argmax_reduction` works with the Flash-Next MTP drafter, contributed by
  [brandon-nuttall](https://github.com/brandon-nuttall). It is off in every shipped profile, since it needs greedy
  drafting: it gave +10–20 % eight-way aggregate decode on the contributor's eight-card rig and no gain on the
  reference layout (459 tok/s against 483 for the shipped profile).

### Per-model recipes

- **Flash-Next, Swift1.5 and Swift1.5-Huihui.** Every MTP drafter scores the full vocabulary with a BF16 draft head;
  `DRAFT_HEAD=int8` is available (6.5–7.2 % lower ms per output token at the same MTP acceptance) and planned as the
  default in a later release (3.0.1 keeps `bf16`), and no reduced draft-vocabulary table ships (`REDUCED_DRAFT_VOCAB=1` is unavailable). The Swift1.5 and Huihui launchers are
  generated from the checkpoint profile with their own KV scales, both tested on the reference host. The pool holds
  3 × 262K and 6 × 131K sessions at once, 0 preemptions, and an 8 MP image fits at the full pin. Flash-Next decode
  with thinking on is 1.4–5.8 % faster than v2.5.2 at every depth (187.4 against 177.2 tok/s at 259,587 tokens).
- **Qwen3.8-27B and ThinkingCap.** RecoverSSM on every layout, MTP K=4 with an INT4 MTP head, shared-prefix checkpoints
  on, and the 0.7.0.post1 verify tile. Four cards: pool 2,012,105 tokens (7.68 × 262K), cold prefill +15 % at 100K and
  time to first token at 255K 179.3 → 161.6 s against v1.3.0, step time unchanged. Two cards take 8 MP images (806 MiB
  worst-case free per card over a 50-image sweep, above the 524 MiB floor).
- **27B on one card at 4 MP.** The single-card layout caps images at 4 MP (4,194,304 pixels) and keeps the 262K KV
  pin, with three output-identical memory settings on by default for it alone: a 96 MiB FlashInfer workspace, the MTP
  drafter sharing the target's workspace, and the vision rotary applied in place. On an RTX 3090, 4 MP passed at one and
  two sequences and after a 262K needle with 558–563 MiB minimum free (bar 524 MiB); without the settings the card ran
  out of memory at 3 MP.
- **Nemotron 3.5 Super VL at its native 1M.** The 1,048,576-token context is the default, with RecoverSSM and MTP K=3
  at the same KV pin as the 262K pool; one full 1M session fits on four RTX 3090s, or five 262K sessions.
- **Ornith 1.5.** Two profiles, with and without P2P, both tested: `merlin serve ornith1.5 <dir>`. Uniform MoE verify is
  on (`UV=0` turns it off) and was bitwise identical to verify off at one session.

### Defaults

- **Reasoning effort `medium` on every Qwen3.8 checkpoint** (Flash-Next was `low`; Swift1.5, Swift1.5-Huihui and
  ThinkingCap were `xhigh`). A request still picks its own effort through `chat_template_kwargs`. At `medium` the MTP
  drafter lands more tokens per step than at `xhigh` and GSM8K-200 scored the same or better: Flash-Next prose 2.66
  against 2.29 and code 3.06 against 2.35; ThinkingCap prose 3.27 against 2.78 and code 3.55 against 2.65. Nemotron's
  template has no `reasoning_effort` (its own switch is `medium_effort`); Ornith 1.5's has only `enable_thinking`.
- **One chat template.** Every Flash-Next-family and Qwen3.8-27B-family recipe serves froggeric's fixed Qwen3.8 template (v22.5), which accepts system
  messages after the first turn, so coding agents keep their prefix cache across turns. `CHAT_TEMPLATE=<path>` serves
  another, `CHAT_TEMPLATE=` the checkpoint's own.
- **8 MP image cap** on every checkpoint (was 4 MP), except Nemotron (its native ~3.4 MP) and one-card 27B rows (4 MP).
- **Full-vocabulary MTP drafter** with a BF16 draft head on the Flash-Next family (`DRAFT_HEAD=bf16|int8|int4`).
  Nemotron and the 27B family use INT4 MTP heads, Ornith 1.5 INT4 MTP experts.

### Docs and repository

- **One repository.** The Merlin vLLM fork sits at the root and each checkpoint has a recipe under `models/`, every one
  at version 3.0.0; checkpoints stay on Hugging Face. One installer replaces the separate engine bundles, per-package
  patch series and compiled-ops tarball of earlier releases.
- **[How to serve](https://github.com/halt95/merlin-engine/blob/merlin-v3.0.3.0/docs/how-to-serve.md)** walks through setup end to end: the questions, talking to the server, serving on
  your network, choosing GPUs, switching models and fixing problems.
- **Bench cards** for every checkpoint, dated 2026-10-20 (Ornith 1.5: 2026-10-21): decode ladder with thinking on and
  off, exact 262K, cold prefill, sessions held at once, images, agents and GSM8K-200, with the previous release beside
  it where one exists. Earlier cards keep their original dates and toolchains.
- The README links the upstream vLLM README and documentation, with a NOTICE and a security policy.

### Fixes

- **RecoverSSM in align-mode prefix caching.** With prefix caching, RecoverSSM and MTP, a window whose accepted tokens
  crossed a block boundary could store a wrong block-boundary state (the final state was always correct), and a later
  cache hit on that block could diverge from a cold run. The boundary and final states are now stored in one pass. It
  affects earlier 27B two-card and Flash-Next releases served with prefix caching: at block size 4,096 and K=3,
  roughly 1 window in 1,365 could write such a state.
- **Engine fixes carried into 3.0.0:** the padded guard sentinel, prefix-cache keys for DCP and EAGLE, the RecoverSSM
  pipeline broadcast, the host n-gram table's boot, format validation and event lifetime, prefill logits lifetime and a
  FlashInfer staging fence.
- A prefix-cache reset that cannot complete keeps the retained follow-up prefixes.
- Sequence parallelism warns instead of refusing to start; it stays off by default.

### Upgrading

Make a fresh checkout and run `./setup.sh`: a models folder that already holds a checkpoint is checked against the
release checksums and reused rather than downloaded again. The old serve scripts (`scripts/serve-v2.5.sh` and
others) forward to the new launcher with a notice and are removed in the next release. Merlin 3.0.0 does not carry the
reduced-vocabulary INT4 draft head of an earlier, unpublished Flash-Next build.
Upgrading is recommended for anyone serving with prefix caching, for the RecoverSSM fix above. A clone of
qwen38-flash-next-3090s can point at the new name with
`git remote set-url origin https://github.com/halt95/merlin-engine.git`.

## v2.5.3

2026-10-12. Engine unchanged: Merlin engine v2.5.2.

- **New: Swift1.5-Huihui** (Flash-Next tag `v2.5.3`), Swift1.5 with huihui-ai's abliteration on its 96 dense output
  projections. It does not refuse: 29 of 278 StrongREJECT prompts refused (10.4 %). GSM8K 96.29 % against Swift1.5's
  95.98 % in the same run.
- **New: Qwen3.8-27B v1.3.0** on Merlin engine v2.5.2 plus 27B patches, two and four cards. Single-stream thinking
  decode at 4K / 32K / 128K / 255K: 206 / 198 / 172 / 144 tok/s on two cards, 258 / 249 / 238 / 226 on four.
  RecoverSSM on two cards (pool 826,689, three 262K sessions resident), pool 1,974,072 on four (seven 262K sessions).
  FlashInfer 32-row verify tile, MTP K=4, cached-token counts in every response, a per-image pixel cap.
- **New: ThinkingCap**, BottleCap AI's reasoning fine-tune of Qwen3.8-27B, served as a profile of 27B v1.3.0.
- **Qwen3.8-27B v1.3.1** (2026-10-13), documentation only: the glibc floor is 2.34 (Ubuntu 22.04, Debian 12, RHEL 9).

## v2.5.2

2026-10-12. Merlin engine v2.5.2 = v2.5.1 plus one fix.

- **Idle cards drop to P8 with the bounds guards on.** The guard reader polled every 50 ms forever, holding idle RTX
  3090s in P2: 446 W against 110 W in P8 on four cards. It now parks once the engine drains, after a final read of every
  counter, so no bounds check is lost. `VLLM_E2_GUARD_IDLE=0` restores the old behaviour. The same fix ships in
  Qwen3.8-27B v1.3.0. Thanks to the community member who reported it and proposed the first fix.
- No kernel, scheduler or numerics change; decode and prefill read as v2.5.1's within run-to-run noise.

## v2.5.1

2026-10-06. Flash-Next and Swift1.5 (tag `v2.5.1-swift1.5`). v2.5.0 was not published.

- **Agent follow-up turns resume from cache** on a 64-token grid instead of the 4,096-token block: median time to
  first token on follow-ups 0.96 s (v2.2.0: 1.56 s). With eight deep conversations at once, 92.5 % of follow-up prompt
  tokens came from cache.
- **KV pool 806,792 → 924,993 tokens (+15 %)**: six 131K or three 262K sessions resident with 0 preemptions.
- Cold prefill 5,219-5,533 tok/s from 10K to 261K, 1.0-2.8 % above v2.2.0; single-stream decode about 3 % below it.
- Transformers 5.18.0 (combining marks tokenize as upstream), up to 42 images per prompt at 4 MP each.
- GSM8K-200 198/200, structured output 80/80, the 262K needle found exactly.

## v2.2.0

2026-09-25.

- **Flash-Next** moves onto the public vLLM 0.30.0 tag plus 58 commits: a reliability release at parity with v2
  (greedy repeatability, any-rank fault detection, faster shutdown).
- **New: Swift1.5** (tag `v2.2.0-swift1.5`, 2026-09-28), the Merlin checkpoint with the 300 dense tensors Swift 1.5
  changed, its own FP8 KV scales and `xhigh` effort by default.
- **New: Qwen3.8-27B v1.0.0** (2026-09-27), the first 27B release: stock vLLM 0.30.0 plus five patches, two cards (pool
  794,351) or four (1,949,844), FP8 KV, MTP K=3, froggeric's chat template.

## v2.0.1

2026-09-18. The v2 shape plus one engine fix: structured output under concurrency.

## v2

2026-09-17. Flash-Next moves from four-way tensor parallel to **tensor parallel 2 × pipeline parallel 2** with expert
parallel, the FP8 n-gram table served over a host-mapped pull transport and the token embeddings moved into pinned
host memory. The KV pool grows from 342,912 to **806,792 tokens**: three full 262K sessions resident at once.
Single-stream decode 162 / 166 / 169 / 176 tok/s at 4K / 32K / 131K / 261K (parity with v1); prefill 10-26 % faster.

## v1

2026-09. The first Flash-Next release: vLLM 0.28.0 plus community commits and six patches, four-way tensor parallel with
expert parallel, MTP K=3, KV pool 342,912 tokens.
