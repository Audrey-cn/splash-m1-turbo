<div align="center">

# ⚡ Splash M1 Turbo (`splash-m1-turbo`)

**Push Apple M1 Max (24-core) to 97.2 tok/s on Qwen4-35B-A3B (4.6-bit + Full Vision + 128K Context)**<br />
**把 Apple M1 Max（24 核）上的 Qwen4-35B-A3B（4.6-bit + 完整视觉 + 128K 上下文）推至 97.2 tok/s**

[![Release](https://img.shields.io/github/v/release/Audrey-cn/splash-m1-turbo?color=brightgreen&label=Release)](https://github.com/Audrey-cn/splash-m1-turbo/releases)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M1%20%2F%20M1%20Pro%20%2F%20M1%20Max%20%2F%20M1%20Ultra-black?logo=apple)](https://github.com/Audrey-cn/splash-m1-turbo)
[![Metal 4](https://img.shields.io/badge/Metal-4.0%20%2B%20ANE-blue)](https://github.com/Audrey-cn/splash-m1-turbo)
[![Context](https://img.shields.io/badge/Context-128K%20NVFP4%20KV-purple)](https://github.com/Audrey-cn/splash-m1-turbo)
[![Vision](https://img.shields.io/badge/Multimodal-Text%20%2B%20Image%20%2B%20PDF-orange)](https://github.com/Audrey-cn/splash-m1-turbo)

[📖 Full Engineering Log / 完整探索志](./M1_MAX_TURBO_GUIDE.md) · [⬇️ Download Prebuilt Binary / 下载成品包](https://github.com/Audrey-cn/splash-m1-turbo/releases) · [🧪 MLX DFlash2 Self-Distillation / 自蒸馏工具链](./dev/tools/dflash2_distill)

</div>

---

## 🔥 Headline Benchmarks · 核心实测战绩

> Test rig / 实测设备：**Apple M1 Max (24-core GPU · 400 GB/s · 64 GB RAM · macOS 27.2.1 · High Power Mode)**  
> Target / 主模型：**Qwen4-35B-A3B (4.594 bpw MLX, full Vision intact, 128K NVFP4 KV)** — **100% mathematically lossless（零智商妥协、零视觉阉割）**

| Workload / 评测场景 | `llama.cpp` Baseline | Stock `Splash 1.8.0-m1` | **`splash-m1-turbo` + `uncen-v1`** | Speedup / 提速 |
|---|---:|---:|---:|---:|
| **Structured JSON · 结构化输出** | ~29 tok/s | ~58 tok/s | **🚀 97.2 tok/s** (`5.3 tok/cyc`, TTFT `0.2s`) | **3.3×** |
| **Live Agent 64K Context · 6.4 万上下文 20 工具实战** | ~26 tok/s | ~47 tok/s | **⚡ 65.7 – 72.0 tok/s** (`4.5–5.2 tok/cyc`, TTFT `0.2s`) | **2.5×** |
| **Python Async Code · 异步代码生成** | ~30 tok/s | ~42 tok/s | **⚡ 68.4 tok/s** (`3.5 tok/cyc`, TTFT `0.2s`) | **2.3×** |
| **Chinese Tech Analysis · 中文技术解析** | ~28 tok/s | ~34 tok/s | **🔥 54.0 – 61.8 tok/s** (`2.8–3.2 tok/cyc`, TTFT `0.2s`) | **2.0×** |
| **Chinese Literary / Uncensored · 中文文学/无审查对白** | ~26 tok/s | ~22–27 tok/s | **✨ 33.3 – 42.9 tok/s** (`1.6–2.2 tok/cyc`, TTFT `0.2s`) | **1.4×** |
| **Multi-Concurrency · 多路并发（2 路 / 4 路）** | — | — | **55.1 tok/s** (2.0×) / **67.1 tok/s** (2.43×) | — |
| **Multimodal Vision · 图像 / PDF 多模态** | — | Intact | **✅ 2.43s** end-to-end accurate recognition | 100% 保留 |

---

## 🛠️ Key Optimizations · 核心优化清单

Every change was individually A/B verified with `decode-profile` & live serving benchmarks; every regression was rolled back and documented in [`M1_MAX_TURBO_GUIDE.md`](./M1_MAX_TURBO_GUIDE.md).  
*每一项改动均经过硬件计时与线上实测 A/B 验证；所有未胜出实验均已回滚并完整记录在探索志中，帮助社区避坑。*

1. **Apple7 MoE `down`-only 4-Row Column Tile (`b1d35848`)** — Widens `down` register column GEMV from 2 → 4 rows (`-12.1%` down pass, `-7.4%` decode cycle) while keeping `gate_up` at 2 rows to prevent register spilling.  
   *将 MoE `down` 寄存器列块从 2 行扩至 4 行（`down` 算子提速 12.1%、整周期提速 7.4%），同时保持 `gate_up` 为 2 行避免 Apple7 寄存器溢出。*
2. **Apple7 MoE Narrow In-Place MMA + Split-K2 (`d6529376`)** — Eliminates 40 `moe_gather_rows` dispatches/cycle by reading routed inputs in-place + 2-partition Split-K (`1:8` step down to **`32.17 ms`**).  
   *原地读取路由输入省去每周期 40 次 `moe_gather_rows` 拷贝，并叠加 2 分区 Split-K（单行步长压至 `32.17 ms`）。*
3. **NVFP4 Sparse Attention Key Stage Expansion (`1dda8b9f`, PR `#148`) & Hoisted Softmax Invariants (`92481813`, PR `#1134`)** — `-8.4%` sparse attention latency at 4K.  
   *NVFP4 稀疏注意力键展开进共享内存阶段（4K 稀疏注意力提速 8.4%）并外提 Softmax 行不变量。*
4. **Opt-in FP16 ANE Prefill Offload (`10c4f87a`, PR `#142`)** — `SPLASH_ANE_MIXER=1 SPLASH_ANE_MIXER_SPLIT=0` cuts 22.1K Cold TTFT by **-8.2%** (`298 tok/s`) with half the wired RAM (`+0.66 GiB`).  
   *开启 Apple 神经网络引擎（ANE）预填充协同（推荐 `SPLIT=0` 仅卸载 gates），长文冷启动提速 8.2% 且额外内存减半。*
5. **Local MLX On-Policy `DFlash2` Self-Distillation (`dev/tools/dflash2_distill/`)** — Train a lossless, target-matched `DFlash2` draft model in **~15 min on Apple Silicon MLX** (`+22.2%` average `tok/cycle`, 5/5 held-out clean sweep).  
   *附带与 Splash 字节级对齐的本地 MLX `DFlash2` 同源自蒸馏工具链，15 分钟即可为任意微调权重炼出专属无损草稿模型（平均接受率 +22.2%）。*

---

## 💻 Apple Silicon Compatibility & 32 GB Mac Recipes · 芯片兼容性与 32 GB 专属配方

The prebuilt Release binary (`arm64` + `Apple7/8/9/10` Metal 4) is **100% drop-in compatible across the entire M1/M2/M3/M4 lineup without recompiling** — Splash dynamically adapts to GPU core count and RAM at startup.  
*Release 预编译成品包在 **M1 / M1 Pro / M1 Max / M1 Ultra（以及 M2/M3/M4）** 上**完全通用，无需重新编译**，启动时自动适配核心数与内存大小。*

| Mac Configuration / 设备规格 | Drop-in Binary? | Memory Reality & Recommended Recipe / 内存实况与推荐配置 |
|---|:-:|---|
| **M1 Max 64 GB (24 / 32-core)** | **✅ Yes** | Full resident 4.6-bit (`19.7 GB` weights + `0.9 GB` vision + `0.4 GB` draft, 11 GB PLE streams from SSD) → **54–97 tok/s** |
| **M1 Ultra 64–128 GB (48 / 64-core)** | **✅ Yes** | Auto-scales to 800 GB/s memory bandwidth for even higher throughput |
| **M1 Pro / M1 Max 32 GB** | **✅ Yes** | **Two proven paths / 两条现成出路**：<br>① **4.6-bit + SSD Expert Streaming (~16–18 GB RAM)**: add `--expert-memory 12G --max-context 32768` with `ANE_PREFILL=0`<br>② **4.0-bit (`NVFP4` / `oQ4e`, ~20 GB RAM total)**: fits **100% resident** in 32 GB (M1 Max 32G: **50–90 tok/s**; M1 Pro 32G: **30–55 tok/s**!) |
| **M1 / M1 Pro 16 GB** | **✅ Yes** | Same binary; pair with smaller models (<10 GB) |

> ⚠️ **Important / 重要提醒**：Requires **macOS 26.4+ (Metal 4)**. In macOS **Battery → Energy Mode**, use **High Power** or **Automatic** — **never Low Power Mode (`powermode 1`)**, which silently throttles M1 Max GPU clocks by ~35–40% even on AC power!  
> *需要 macOS 26.4+（Metal 4）。请在系统设置 → 电池 → 能源模式中选择**高功率**或**自动**，切勿开启**低电量模式**（插电也会偷偷锁死 GPU 频率导致降速 35%~40%）。*

---

## 🚀 Quick Start · 快速上手

### 1. Prebuilt Release (Zero Compilation / 零编译开箱即用)
Download `splash-1.8.0-m1-turbo-arm64-macos26.tar.gz` from [Releases](https://github.com/Audrey-cn/splash-m1-turbo/releases) and replace `engine/splash` & `engine/splash.metallib`.

#### 64 GB Mac Launch Command (Full Resident, 128K Context)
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

#### 32 GB Mac Launch Command (4.6-bit + SSD Expert Streaming, ~16–18 GB RAM)
```zsh
export SPLASH_ANE_MIXER=0
python3 -m install.launcher serve \
  --model zonqio/Qwen4-35B-A3B-Uncen-MLX \
  --model-dir /path/to/qwen4-35b-a3b-uncen-mlx \
  --draft-model /path/to/dflash2-qwen4-35b-a3b \
  --served-model-name qwen4-35b-a3b-uncen-mlx \
  --announce-served-name --offline \
  --host 127.0.0.1 --port 8000 \
  --max-context 32768 --weights auto --kv-format nvfp4 \
  --expert-memory 12G --ple-memory auto --ple-file-cache on \
  --persistent-cache --cache-dir ./splash-cache \
  --thinking-token-budget 2048 --activations auto
```
*(Tip: Add `--language-only` on 32 GB if you don't need vision to save another `0.9 GB` RAM.)*

### 2. Build Locally From Source (~15s Incremental / 本地源码编译)
```zsh
git clone -b m1-turbo https://github.com/Audrey-cn/splash-m1-turbo.git
cd splash-m1-turbo
make -j10 build/splash build/splash.metallib
```

### 3. Train Your Own Champion `DFlash2` Draft Model (MLX / 15 分钟炼出专属草稿)
See [`dev/tools/dflash2_distill/`](./dev/tools/dflash2_distill) and [`M1_MAX_TURBO_GUIDE.md`](./M1_MAX_TURBO_GUIDE.md).

---

## 🙏 Credits & License
Built on top of [incoai/splash](https://github.com/incoai/splash) and [paperniuk/splash](https://github.com/paperniuk/splash) (`apple7-m1-1.8.0`). All upstream licenses and attributions are preserved intact.
