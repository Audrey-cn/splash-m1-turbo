<div align="center">

# ⚡ Splash M1 Turbo

**Metal tuning for Qwen4-35B-A3B on Apple M1 Max**<br />
**在 M1 Max 上优化 Qwen4-35B-A3B 的本地推理**

[![Release](https://img.shields.io/github/v/release/Audrey-cn/splash-m1-turbo?color=brightgreen&label=Release)](https://github.com/Audrey-cn/splash-m1-turbo/releases)
[Engineering log / 工程记录](./M1_MAX_TURBO_GUIDE.md) · [New measurement / 复测方法](./M1_MAX_TURBO_GUIDE.md#6-measure-a-new-request) · [Community benchmarks / 社区共测](./CONTRIBUTING.md#contribute-a-benchmark-result) · [Releases / 下载](https://github.com/Audrey-cn/splash-m1-turbo/releases)

</div>

On a 24-core M1 Max, the recorded **structured JSON peak was 97.2 tok/s**. A **64K Hermes session** with 20 tools and **99.9% prompt cache hits** decoded at **65.7–72.0 tok/s**. The 128K setting is the context limit.

在 24 核 GPU 的 M1 Max 上，**结构化 JSON 峰值为 97.2 tok/s**。**64K Hermes 会话**带 20 个工具，提示词缓存命中 **99.9%** 时解码为 **65.7–72.0 tok/s**。128K 是配置上限。

## Decode results by workload · 按任务看解码速度

Historical measurements in tok/s on one M1 Max (64 GB, macOS 27.2.1, High Power Mode). Read each row across.<br />
下表均为同一台设备的历史记录，单位为 tok/s。请按同一行比较。

| Workload / 任务 | `llama.cpp` | Stock `Splash 1.8.0-m1` | Turbo + local `uncen-v1` |
|---|---:|---:|---:|
| Structured JSON / 结构化输出 | ~29 | ~58 | **97.2** |
| Hermes 64K / 20 tools · 20 工具（Turbo 缓存命中 99.9%） | ~26 | — | **65.7–72.0** |
| Async Python / 异步代码 | ~30 | ~42 | 68.4 |
| Chinese technical analysis / 中文技术分析 | ~28 | ~34 | 54.0–61.8 |
| Chinese dialogue / 中文文学对白 | ~26 | ~22–27 | 33.3–42.9 |

- **Scope / 口径** · `llama.cpp` used UD-Q5_K_XL + Heretic v2 LoRA + MTP. Turbo used 4.594 bpw MLX with vision, NVFP4 KV and a locally distilled DFlash2 draft. These configurations differ in weights and speculation. The documented stock 47.1 tok/s run used **13.7K** warm context.<br />
  两套方案的量化、权重和推测解码配置都不同，差值无法单独归因于引擎。原版 Splash 的 47.1 tok/s 来自 **13.7K** 热缓存，故 64K 一栏留空。
- **Evidence / 证据** · [Original table](https://github.com/Audrey-cn/splash-m1-turbo/blob/8e7d823e740f9740bf9c8820819e3707b3b3d420/README.md#L20-L33) · [Original run notes](https://github.com/Audrey-cn/splash-m1-turbo/blob/8e7d823e740f9740bf9c8820819e3707b3b3d420/M1_MAX_TURBO_GUIDE.md#L9-L35). Exact prompts, per-run logs, cache state for each baseline and the local draft checkpoint are unavailable here. Independent reproduction is pending.<br />
  公开记录保留了汇总数字，缺少完整输入、逐次日志、各基线缓存状态和本地草稿权重。下方命令可用于新测量，历史数字尚待独立复现。

## Apple7 tile sizes · 为什么只把 `down` 扩至 4 行

This fork builds on [incoai/splash](https://github.com/incoai/splash) and [paperniuk/splash](https://github.com/paperniuk/splash) (`apple7-m1-1.8.0`). The [engineering log](./M1_MAX_TURBO_GUIDE.md#3-apple7-tile-experiment) traces the upstream ports and this fork’s Apple7 experiment.

| Apple7 MoE experiment / 对照 | Observed elapsed time / 记录耗时 |
|---|---|
| [Tried 4 rows for both paths / 两路均扩至 4 行](https://github.com/Audrey-cn/splash-m1-turbo/commit/e6b8a7120c88bdc3101ddfabba17a36def4628a0) | `gate_up` slowed / 变慢，23.93 → 26.07 ms |
| [Kept 4 rows for `down` only / 只保留 `down` 的 4 行](https://github.com/Audrey-cn/splash-m1-turbo/commit/b1d358485b494c281d4222af3bac89adc61d1e00) | `down` −12.1%, whole decode cycle / 完整解码周期 83.08 → 76.92 ms (−7.4%) |

The **optional ANE mixer** handles eligible **prefill** projections. In a separate 22.1K cold-prompt test, time to first token fell from 80.84 s to 74.20 s.<br />
**ANE Mixer 默认关闭**，按需分担预填充。22.1K 冷提示词实验测的是首 token 等待时间，和上表的持续解码速度分开看。

## Quick start · 从源码启动

Use an Apple Silicon Mac with macOS 26.4+, Xcode with the Metal 4 toolchain and Python 3.12–3.14. Replace both `/path/to/…` entries with [local model directories](./docs/models.md#local-model-files). The launcher builds on first use. Dependency setup may need network access even with `--offline`.<br />
在 Apple Silicon Mac 上准备 macOS 26.4+、Xcode 和 Metal 4 工具链、Python 3.12–3.14。将示例中的两个路径换成本地主模型和兼容的 DFlash2 草稿目录。首次运行会构建引擎并安装依赖，`--offline` 适用于模型获取。下方示例只监听本机。

```zsh
git clone -b m1-turbo https://github.com/Audrey-cn/splash-m1-turbo.git
cd splash-m1-turbo
```

### 64 GB · 128K limit, optional ANE mixer enabled / 开启可选的预填充协同

```zsh
export SPLASH_ANE_MIXER=1
export SPLASH_ANE_MIXER_SPLIT=0
./splash serve \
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

### 32 GB · Try expert streaming and a shorter context / 可尝试专家流式加载和较短上下文

```zsh
export SPLASH_ANE_MIXER=0
./splash serve \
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

If memory is tight, try `--language-only` to skip vision. Memory fit and speed on other configurations remain unverified.<br />
内存紧张且只用文本时可加 `--language-only`。32 GB 方案和其他芯片的表现需要在目标机器上验证。

After startup, [send a local request and inspect `timings`](./M1_MAX_TURBO_GUIDE.md#6-measure-a-new-request).<br />
启动后可[发送一条本地请求并核对计时字段](./M1_MAX_TURBO_GUIDE.md#6-measure-a-new-request)。

## Artifacts and license · 产物与许可

- [Prebuilt v1.8.0-m1-turbo](https://github.com/Audrey-cn/splash-m1-turbo/releases/tag/v1.8.0-m1-turbo) supplies engine files for a packaged install. The [source launcher](./install/launcher.py) uses `build/splash`. 预编译包提供引擎文件，模型权重需另备。
- [MLX distillation code](./dev/tools/dflash2_distill/train_dflash2.py) requires local paths, corpus and captured traces. 自蒸馏脚本需要调整本地路径并准备语料与采集数据，未附 `uncen-v1` 权重。
- [License / 许可证](./LICENSE)
