<div align="center">

# ⚡ Splash M1 Turbo (`splash-m1-turbo`)

**Push Apple M1 Max (24-core) to 97.2 tok/s on Qwen4-35B-A3B (4.6-bit + Full Vision + 128K Context)**

[![Release](https://img.shields.io/github/v/release/Audrey-cn/splash-m1-turbo?color=brightgreen&label=Release)](https://github.com/Audrey-cn/splash-m1-turbo/releases)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M1%20%2F%20M1%20Pro%20%2F%20M1%20Max%20%2F%20M1%20Ultra-black?logo=apple)](https://github.com/Audrey-cn/splash-m1-turbo)
[![Metal 4](https://img.shields.io/badge/Metal-4.0%20%2B%20ANE-blue)](https://github.com/Audrey-cn/splash-m1-turbo)
[![Context](https://img.shields.io/badge/Context-128K%20NVFP4%20KV-purple)](https://github.com/Audrey-cn/splash-m1-turbo)
[![Vision](https://img.shields.io/badge/Multimodal-Text%20%2B%20Image%20%2B%20PDF-orange)](https://github.com/Audrey-cn/splash-m1-turbo)

[📖 Full Engineering & Optimization Log (`M1_MAX_TURBO_GUIDE.md`)](./M1_MAX_TURBO_GUIDE.md) · [⬇️ Download Prebuilt Binary (`Releases`)](https://github.com/Audrey-cn/splash-m1-turbo/releases) · [🧪 MLX DFlash2 Self-Distillation Toolkit](./dev/tools/dflash2_distill)

</div>

---

## 🔥 Headline Benchmarks (Apple M1 Max 24-Core · 64 GB · macOS 27.2.1)

Measured on **Qwen4-35B-A3B (4.594 bpw MLX, 32.2 GB, full Vision intact, 128K context, High Power Mode)** — **100% mathematically lossless** (no 3-bit degradation, no vision stripping):

| Workload / Scenario | `llama.cpp` Baseline | Stock `Splash 1.8.0-m1` | **`splash-m1-turbo` + `uncen-v1`** | Speedup vs Baseline |
|---|---:|---:|---:|---:|
| **Structured JSON (`JSON_DATA`)** | ~29 tok/s | ~58 tok/s | **🚀 97.2 tok/s** (`5.3 tok/cyc`, TTFT `0.2s`) | **3.3×** |
| **Live Agent 64K Context (20 tools, 99.9% cache hit)** | ~26 tok/s | ~47 tok/s | **⚡ 65.7 – 72.0 tok/s** (`4.5–5.2 tok/cyc`, TTFT `0.2s`) | **2.5×** |
| **Python Async Code (`EN_CODE`)** | ~30 tok/s | ~42 tok/s | **⚡ 68.4 tok/s** (`3.5 tok/cyc`, TTFT `0.2s`) | **2.3×** |
| **Chinese Technical Analysis (`ZH_TECH`)** | ~28 tok/s | ~34 tok/s | **🔥 54.0 – 61.8 tok/s** (`2.8–3.2 tok/cyc`, TTFT `0.2s`) | **2.0×** |
| **Chinese Literary / Uncensored Dialogue** | ~26 tok/s | ~22–27 tok/s | **✨ 33.3 – 42.9 tok/s** (`1.6–2.2 tok/cyc`, TTFT `0.2s`) | **1.4×** |
| **Multi-Concurrency (2-way / 4-way)** | — | — | **55.1 tok/s** (2.0× linear) / **67.1 tok/s** (2.43×) | — |
| **Multimodal Vision (Image / PDF)** | — | Intact | **✅ 2.43s** end-to-end accurate recognition | 100% Intact |

> **中文简介**：本仓库是基于 [incoai/splash](https://github.com/incoai/splash) 与 [paperniuk/splash](https://github.com/paperniuk/splash) 的 **Apple7 (M1 全系) 深度自编译调优分支**。我们在 **M1 Max 24 核 + 64 GB** 上，全程坚持**“有提升就保留、有回退就回滚、绝不牺牲 4.6-bit 智商与多模态视觉”**的工程纪律，结合本地 Metal 4 算子改写、Apple Neural Engine (ANE) 异构预填充协同，以及自研 MLX 同源 `DFlash2` 自蒸馏工具链，将 35B 无审查多模态模型的本地实测吐字速度从最初的 `26~30 tok/s` 一路推至 **`68~97 tok/s`**（6.4 万上下文 20 工具实战稳跑 **`65~72 tok/s`**，首字 **`0.2s`**）。

---

## 🛠️ What's Inside `splash-m1-turbo`?

Every single patch in this branch was individually benchmarked with `decode-profile` & live serving A/B tests on real M1 Max hardware:

1. **Custom Apple7 MoE `down`-only 4-Row Register Column Tile (`b1d35848`)** — Widens `moe_expert_gguf_mma_down` column GEMV from 2 → 4 rows (`-12.1%` down pass, `-7.4%` decode cycle) while keeping `gate_up` at 2 rows to avoid Apple7 register spilling.
2. **Apple7 MoE Narrow In-Place MMA + Split-K2 (`d6529376`)** — Eliminates 40 `moe_gather_rows` dispatches per decode cycle by reading routed activations in-place + 2-partition Split-K (`1:8` single-row step down to **`32.17 ms`**).
3. **NVFP4 Sparse Attention Stage Key Expansion (`1dda8b9f`, PR `#148`)** — Expands NVFP4 keys once into threadgroup stage (`-8.4%` sparse attention at 4K).
4. **Hoisted Sparse Softmax Row Invariants (`92481813`, Upstream PR `#1134`)** — Cleaner sparse attention hot loop.
5. **Opt-in FP16 Neural Engine Prefill Offload (`10c4f87a`, PR `#142`)** — Run with `SPLASH_ANE_MIXER=1 SPLASH_ANE_MIXER_SPLIT=0` for **-8.2% Cold Prefill TTFT** (`298 tok/s` at 22.1K) with half the wired RAM (`+0.66 GiB`).
6. **Local On-Policy MLX `DFlash2` Self-Distillation Toolkit (`dev/tools/dflash2_distill/`)** — Train your own lossless, target-matched `DFlash2` draft model in **~15 minutes on Apple Silicon MLX** (`+22.2%` average `tok/cycle`, `5/5` held-out clean sweep).

All rejected/rolled-back experiments (`V8 GDN Prefill`, `gate_up` 4-row, `--state-format bf16`, `--verify-rows all`, off-policy cloud distillation) are documented transparently in [`M1_MAX_TURBO_GUIDE.md`](./M1_MAX_TURBO_GUIDE.md) so the community never wastes time repeating dead ends.

---

## 💻 Apple Silicon Compatibility Matrix

**Can you use the prebuilt Release binary directly without recompiling?**

| Chip | GPU Family | Prebuilt Binary Compatible? | Notes / Memory Recommendation |
|---|---|:-:|---|
| **M1 Max (24-core / 32-core, 64 GB)** | Apple7 | **✅ Drop-in Ready** | Full resident 35B 4.6-bit + Vision + 128K KV (**54–97 tok/s**) |
| **M1 Ultra (48-core / 64-core, 64–128 GB)** | Apple7 | **✅ Drop-in Ready** | Runtime auto-scales to core count & 800 GB/s bandwidth |
| **M1 Pro / M1 Max (32 GB)** | Apple7 | **✅ Drop-in Ready** | Use `--expert-memory` SSD streaming or a ~18–20 GB quant to avoid swap |
| **M1 / M1 Pro (16 GB)** | Apple7 | **✅ Drop-in Ready** | Same `arm64 + Apple7` binary; use smaller models (<10 GB) |
| **M2 / M3 / M4 Series** | Apple8 / 9 / 10 | **✅ Compatible** | `splash.metallib` includes all families; Apple7/8 tuned wins apply to M1/M2 |

> **Requirement**: macOS **26.4+** (Metal 4 runtime). Set macOS **Battery → Energy Mode → High Power** (or Automatic — **never Low Power Mode**, which silently throttles M1 Max GPU clocks by ~35–40% even on AC power!).

---

## 🚀 Quick Start

### Option 1: Drop-in Prebuilt Release (Zero Compilation)
1. Download `splash-1.8.0-m1-turbo-arm64-macos26.tar.gz` from [Releases](https://github.com/Audrey-cn/splash-m1-turbo/releases).
2. Replace `engine/splash` and `engine/splash.metallib` inside your `splash-1.8.0-m1-arm64-macos26` installation.
3. Launch using the included `start_splash_template.sh`:

```zsh
export SPLASH_ANE_MIXER=1
export SPLASH_ANE_MIXER_SPLIT=0
python3 -m install.launcher serve \
  --model zonqio/Qwen4-35B-A3B-Uncen-MLX \
  --model-dir /path/to/qwen4-35b-a3b-uncen-mlx \
  --draft-model /path/to/dflash2-qwen4-35b-a3b \
  --served-model-name qwen4-35b-a3b-uncen-mlx \
  --announce-served-name --offline \
  --host 127.0.0.1 --port 8000 \
  --max-context 131072 --weights auto --kv-format nvfp4 \
  --ple-memory auto --ple-file-cache on \
  --persistent-cache --cache-dir ./splash-cache \
  --thinking-token-budget 2048 --activations auto
```

### Option 2: Build From Source Locally (~15s Incremental with Xcode 27.2 + Metal 4)
```zsh
git clone -b m1-turbo https://github.com/Audrey-cn/splash-m1-turbo.git
cd splash-m1-turbo
make -j10 build/splash build/splash.metallib
```

### Option 3: Train Your Own On-Policy `DFlash2` Draft Model (MLX, ~15 Min)
See [`dev/tools/dflash2_distill/`](./dev/tools/dflash2_distill) and [`M1_MAX_TURBO_GUIDE.md`](./M1_MAX_TURBO_GUIDE.md) to capture your exact target model's `[19, 23, 27, 31, 35]` hidden states and self-distill a custom lossless draft model on Apple Silicon.

---

## 🙏 Credits & License
Built on top of [incoai/splash](https://github.com/incoai/splash) and [paperniuk/splash](https://github.com/paperniuk/splash) (`apple7-m1-1.8.0`). All upstream licenses and attributions are preserved intact.
