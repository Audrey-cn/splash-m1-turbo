# Splash M1 Max Turbo — Qwen4-35B-A3B engineering log

[Quick start (English)](README.md#quick-start) · [快速开始（中文）](README.zh-CN.md#快速开始) · [Measure a new request / 复测方法](#6-measure-a-new-request)

## 1. Historical measurements

The [original summary](https://github.com/Audrey-cn/splash-m1-turbo/blob/8e7d823e740f9740bf9c8820819e3707b3b3d420/M1_MAX_TURBO_GUIDE.md#L9-L35) and [README table](https://github.com/Audrey-cn/splash-m1-turbo/blob/8e7d823e740f9740bf9c8820819e3707b3b3d420/README.md#L20-L33) report the following results on a single Apple M1 Max. The links preserve the record available at `8e7d823e`. The exact build for each run is unknown.

| Workload | `llama.cpp` decode (tok/s) | Turbo decode (tok/s) | Turbo tokens/cycle | Reported Turbo TTFT |
|---|---:|---:|---:|---:|
| Structured JSON (`JSON_DATA`) | ~29 | **97.2** | 5.3 | 0.2 s |
| Hermes, 64K, 20 tools, 99.9% prompt cache hit on Turbo | ~26 | **65.7–72.0** | 4.5–5.2 | 0.2 s |
| Async Python (`EN_CODE`) | ~30 | 68.4 | 3.5 | 0.2 s |
| Chinese technical analysis (`ZH_TECH`) | ~28 | 54.0–61.8 | 2.8–3.2 | 0.2 s |
| Chinese literary dialogue | ~26 | 33.3–42.9 | 1.6–2.2 | 0.2 s |

**Reading the numbers.** The 97.2 peak belongs to structured JSON. Compare 64K Hermes with its own ~26 tok/s baseline. The reported 0.2 s time to first token (TTFT) in that session includes substantial prompt reuse. Cold prefill has a [separate measurement](#4-prefill-and-system-conditions). The 128K setting caps context length. A speculative cycle can emit several tokens, so tokens/cycle and tokens/second measure different things.

**Limits.** The public record lacks the full prompts, tool schemas, precise model revisions, matched cache states for all baselines, repeat counts and per-request traces. Ranges are as reported. The two stacks differ in quantization, adapters and drafting, so the comparison cannot isolate the engine’s contribution. Independent reproduction and a controlled output-quality comparison remain open.

Other observations had no matching baseline. Two and four concurrent requests were reported at 55.1 and 67.1 tok/s respectively, with aggregation unspecified. A multimodal example took 2.43 s end to end. One example cannot establish accuracy across images and PDFs.

## 2. Configurations

- **Machine** · Apple M1 Max (Apple7, 24 GPU cores, 64 GB unified memory, 400 GB/s rated bandwidth), macOS 27.2.1, High Power Mode. The local Turbo build used Xcode 27.2 and Metal 4.
- **Starting point** · `llama.cpp` with UD-Q5_K_XL + Heretic v2 LoRA + MTP. The broader exploration recorded 26.3–30.1 tok/s. `oMLX v0.8.6rc1` with `uncen-mlx` and `affine4` KV yielded 30.1–41.6 tok/s. A 3-bit `oQ3e-mtp` trial miscounted 40 modules as 28 in one task.
- **Stock Splash** · `1.8.0-m1` on Apple7 with DFlash2, NVFP4 KV and SSD PLE streaming. The notes list 42.2 tok/s on a short input and 47.1 tok/s on a **13.7K** warm prompt. A 64K stock result is missing.
- **Turbo** · `m1-turbo`, `zonqio/Qwen4-35B-A3B-Uncen-MLX` (32.2 GB, 4.594 bpw, vision enabled), local BF16 `dflash2-qwen4-35b-a3b-uncen-v1` draft (790 MB), NVFP4 KV with `--max-context 131072`, persistent cache and the optional ANE mixer. The [64 GB launch example](./README.md) lists the flags. Its draft path is a placeholder. The original checkpoint is unavailable here.

## 3. Apple7 tile experiment

**Question.** Can the MoE column path reuse a weight load over four rows on Apple7? The two projections showed different trade-offs.

1. [`e6b8a712`](https://github.com/Audrey-cn/splash-m1-turbo/commit/e6b8a7120c88bdc3101ddfabba17a36def4628a0) tried four rows for both `gate_up` and `down`. The reported `gate_up` time rose from **23.93 to 26.07 ms** (+8.9%). The paired gate and up accumulators may increase register pressure. A spill trace would be needed to confirm that explanation.
2. [`b1d35848`](https://github.com/Audrey-cn/splash-m1-turbo/commit/b1d358485b494c281d4222af3bac89adc61d1e00) kept four rows for `down` and restored two for `gate_up`. Reported `down` time fell **12.1%**. The **whole cycle** fell from **83.08 to 76.92 ms** (−7.4%). The cycle includes the operator, so these reductions overlap.

**Check the implementation.** In [`moe_gguf_mma.metal`](./runtime/metal/kernels/shared/moe_gguf_mma.metal), find `kMoeMmaDownColumnRows = 4u` and the `g` and `u` arrays sized with `GGUF_COLUMN_ROWS`. [`Gguf.h`](./runtime/metal/abi/Gguf.h) defines that shared limit as `2u`. These sources verify the choice of tile sizes. Timing requires a hardware run.

### Upstream and ported changes

The branch builds on [incoai/splash](https://github.com/incoai/splash) and [paperniuk/splash](https://github.com/paperniuk/splash) (`apple7-m1-1.8.0`). Each row has its own measurement scope.

| Source and local commit | Change | Observation |
|---|---|---|
| incoai #1134 · [`92481813`](https://github.com/Audrey-cn/splash-m1-turbo/commit/924818132393b4bd6be2f43584c224bd9fc69a9e) | Hoist sparse softmax row invariants to tile initialization | No separate timing recorded |
| paperniuk #148 · [`1dda8b9f`](https://github.com/Audrey-cn/splash-m1-turbo/commit/1dda8b9f29e19d6711ae19e5cd906696316b6a15) | Expand NVFP4 keys in threadgroup memory | `attention_nvfp4_sparse_sgf` time −8.4% at 4K |
| paperniuk #142 · [`10c4f87a`](https://github.com/Audrey-cn/splash-m1-turbo/commit/10c4f87ae9c9f8e18d42b96b6c4975f4a01de1cf) | Optional FP16 ANE mixer | Cold 22.1K prompt, see below |
| `pr-144` port · [`d6529376`](https://github.com/Audrey-cn/splash-m1-turbo/commit/d6529376a4cd7536093c5dbf6a575c55057fa88c) | In-place routed inputs and Split-K2, retaining four-row `down` | 40 fewer `moe_gather_rows` dispatches per cycle, `1:8` step 32.99 → 32.17 ms |

## 4. Prefill and system conditions

**ANE mixer.** [`AneMixer.cpp`](./runtime/ops/AneMixer.cpp) defaults the mixer to off. With `SPLASH_ANE_MIXER=1 SPLASH_ANE_MIXER_SPLIT=0`, eligible [prefill projections](./runtime/ops/AneMixer.hpp) send only z/gate work to the ANE. A separate **22.1K cold prompt** showed TTFT of **80.84 → 74.20 s** (−8.2%, about 298 prompt tok/s). Reported additional wired memory was 0.66 GiB for split 0 and 1.32 GiB for split 1. To retest, restart with mixer off and on, keep the same prompt and draft, verify zero cache matches in each run and record actual ANE activity.

**Power and memory.** The `8:8` step rose from 54.53 to 82.98 ms in Low Power Mode, even on AC. A separate run had a Windows VM and 16.2 GB of swap. Log energy mode, other active workloads, swap and any reused cost estimates before comparing runs. Several settings changed together during troubleshooting.

**Hermes.** With `protect_first_n: 3`, `protect_last_n: 20` and 20 tools, protected messages consumed 63,893 of 65,536 tokens. The remaining 1,643 left little room for tool calls. Both `--max-context` and Hermes `context_length` were raised to 131072. The setup delegated background compression to DeepSeek Flash. Treat the recorded rate as local generation speed, separate from the time and cost of a complete agent task.

## 5. Draft and other experiments

The [MLX training script](./dev/tools/dflash2_distill/train_dflash2.py) uses local paths and expects a corpus plus captured BF16 states. The `uncen-v1` notes describe 54 on-policy trajectories (~21K tokens), capture layers `[19, 23, 27, 31, 35]`, two epochs of cosine AdamW (`lr=1.5e-5`, `wd=0.05`). Across five held-out scenarios the recorded mean rose from **2.52 to 3.08 tokens/cycle** (+22.2%), with gains on all five. This measures speculative decoding efficiency. The training inputs, checkpoint and full evaluation outputs are unavailable here.

| Trial | Historical observation |
|---|---|
| `--state-format bf16` | Reported slowdown of 32–46% |
| `--ple-memory 12G` | Reported slowdown of 11–50% |
| V8 GDN prefill (two rows/thread, block 8) | 74.2 → 82.8 s |
| `DirectSpanChain` | Within ±2% ABBA variation |
| `--verify-rows all` | 6–15% slower than `auto` |
| 300-sequence hard-label `v2`, frozen selector, 810 steps | 2.76 tokens/cycle |
| 300-sequence `v2-joint`, trainable selector | 2.94 tokens/cycle |
| `zh-ultra-500` KL distillation with a `huihui-ai` teacher on A100 | 2.70 tokens/cycle, below `v1` on all five |
| Compact Chinese vocabulary (148K → 96K) | Idea only. The draft `lm_head` took ~1.5 ms/cycle. |

**External engine cross-check (2026-12-19).** Atomic Engine 0.1.66 (`strata-poly`, AD-IQ3_S + MTP window 8 / lookup 3) was run on the same M1 Max and the same four prompts. Its engine-reported decode mean was **27.8 tok/s** against **91.7 tok/s** for the Splash `control_m0_warm` run (30.3%). The full table, measurement caveats and what was not isolated are in [Atomic Engine comparison](./dev/benchmarks/atomic-engine-ad-iq3s.md). Atomic was not adopted.

## 6. Measure a new request

For the versioned community JSON64 benchmark, including pinned public models,
offline correctness fixtures and cold/warm measurement, see
[JSON64 v1](./dev/benchmarks/json_array/README.md).

Use the [source launch instructions](./README.md) with a compatible local draft. Once the server is ready on loopback, run this **new smoke test** in another terminal. The short prompt differs from the original `JSON_DATA` and Hermes inputs.

按 README 启动后，在另一个终端执行下面的本地请求。它用于核对服务、输出与计时字段。原始提示词和草稿权重缺失，这条请求无法复现历史峰值。

```zsh
curl --noproxy '*' -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-uncen-mlx","messages":[{"role":"user","content":"Return only a JSON array of the integers 1 to 64 in ascending order."}],"temperature":0,"max_tokens":512,"enable_thinking":false,"stream":false}'
```

Check `choices[0].message.content` for the ordered array and inspect `finish_reason` before comparing rates. Keep each response. See [the API timing definitions](./docs/api.md) and [`timings_dict`](./server/metrics.py).

| Response field | Meaning for this measurement |
|---|---|
| `timings.cache_n` / `timings.prompt_n` | Cached tokens divided by full prompt tokens. Record the counts even if the second call reuses nothing. |
| `timings.prompt_ms` | Native start to first emission, excluding the initial admission queue. Measure client latency separately. |
| `timings.predicted_n`, `timings.predicted_ms` | Total completion tokens and elapsed time from first emission to finish. |
| `timings.predicted_per_second` | Decode rate excludes the entire first emission, which may contain multiple tokens. A zero can indicate an unavailable rate. |

For a comparison, record the commit, chip, RAM, OS, build tools, energy mode, target and draft hashes, launch flags, exact request and concurrency. Start each cold series with a fresh cache directory and a restarted server. Repeat the same prompt for a warm series and classify by observed cache counts. Alternate configurations, retain failures and raw responses, and publish the repeat count, median and range for each workload and cache state. Remove private prompts and credentials before sharing. For lower-level measurements see [local benchmarks](./docs/validate.md#local-benchmarks).

复测时固定输入、权重、并发和电源模式，一次只改一个变量。按实际缓存命中数区分冷、热请求。分别报告样本数、中位数、范围与失败记录，并附脱敏后的逐次结果。
