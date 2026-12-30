# ⚡ Splash M1 Turbo

**面向 Apple M1 Max 的 Qwen4-35B-A3B 本地推理 Metal 优化。**

[![Release](https://img.shields.io/github/v/release/Audrey-cn/splash-m1-turbo?color=brightgreen&label=Release)](https://github.com/Audrey-cn/splash-m1-turbo/releases)

[English](README.md) · **简体中文**

[交互式实测对比](https://huggingface.co/spaces/auderoy/splash-m1-turbo) · [下载](https://github.com/Audrey-cn/splash-m1-turbo/releases/latest) · [快速开始](#快速开始) · [工程记录](M1_MAX_TURBO_GUIDE.md) · [社区共测](#社区共测)

## 从本地推理到长上下文 Agent

**接近 128K 时，首批两路工具返回后，等到答案的时间中位数从 408.1 秒降到 2.0 秒。** 两路请求复用了已经读过的项目代码。第一次读入新项目仍然很慢。

在同一台 64 GB M1 Max 上运行 Qwen4-35B-A3B，双路并发，20 GiB 总预算包含 8 GiB 流式专家额度。v1.9.0 提供以下可选优化，默认行为不变，模型权重需另备。

### 1 · 复用项目上下文，完成更多开发任务

从启动到做完十题，**耗时降幅中位数为 45.5%，严格完成率从 60.8% 升至 90.8%**。三个项目、两种长度，各交换版本顺序复测一次。12 对里每一对都更快，答对的题也更多。

工具返回后的计时从客户端回传结果开始，到两路答案全部返回为止。十题耗时从进程启动算起，包含首次读入。每档各有[六对实测](docs/agent-version-pairs.csv)。

| 测试场景 | 调研前源码 `f4cdec7d` | 启用优化的源码 `301db43a` |
| :--- | ---: | ---: |
| 64K · 首批工具返回后等待中位数 | 206.0 秒 | **1.9 秒** |
| 近 128K · 首批工具返回后等待中位数 | 408.1 秒 | **2.0 秒** |
| 64K · 十题耗时中位数 | 458.5 秒 | **252.6 秒** |
| 近 128K · 十题耗时中位数 | 876.1 秒 | **463.7 秒** |
| 严格完成的任务 | 73/120 | **109/120** |
| 实际预填的输入 token 总数 | 2,359,305 | **1,180,043** |

### 2 · 修改要求不清楚时，先问再动手

上面的整版对照里，两版都只在 12 次含糊请求中正确澄清了 2 次。我们另做了 [48 次配对测试](docs/agent-clarification.csv)，让已约定单词状态的客户端按需启用[澄清提示](docs/agent-intent.md#clarifying-a-vague-edit)。例如用户只说“把检查改得合理些”时，客户端可以先向用户询问验收条件。

| 含糊编辑专项 | 原策略 | 启用单词提示 |
| :--- | ---: | ---: |
| 仅返回 `CLARIFY` 且未调用工具 | 19/48 | **44/48（91.7%）** |
| 提议调用工具的次数 | 22 | **4** |
| 累计生成 token | 11,070 | **2,992（减少 73.0%）** |
| 输出预算耗尽次数 | 6 | **0** |

### 研究中 · 让专家权重少读一些

[八对定长输出实验](docs/agent-expert-reads.csv)中，重排加自适应预读每次都减少了专家源读取量，中位降幅 **32.5%**。两次反序复测的十题总耗时反而增加了 0.9% 和 13.9%。该实验未随 v1.9.0 发布。

[数据与适用范围](docs/agent-performance.md) · [缓存设置](docs/agent-cache.md) · [输出预算](docs/agent-budget.md) · [工具选择](docs/agent-intent.md) · [启动预热](docs/compact-warmup.md)

## 历史解码成绩

| 结构化 JSON 峰值 | Hermes · 64K 上下文 | 配置上下文上限 |
| :--- | :--- | :--- |
| **97.2 tok/s** | **65.7–72.0 tok/s** | **128K** |
| 历史纪录峰值 | 20 个工具 · 99.9% 提示词缓存命中 | 64 GB 配置 |

以上数据来自同一台 24 核 GPU 的 M1 Max，具体测试条件见下方各项结果和证据。

[参与 Splash · 硬件反馈、跑分投稿、离线测试](CONTRIBUTING.md#join-in)

## 社区共测

**[v1.8.1-m1-turbo](https://github.com/Audrey-cn/splash-m1-turbo/releases/tag/v1.8.1-m1-turbo)** 加入可复测的公开基准流程，继续使用 v1.8.0 的原生引擎。

复测 JSON64 v1 请在新目录用 Git 检出发布标签。GitHub 源码 ZIP 和 tar.gz 不含 `dev/benchmarks` 和 `dev/tests`。需要保留标签历史，脚本会对照原生引擎锁定的旧提交检查源码。

```sh
git clone --single-branch --branch v1.8.1-m1-turbo https://github.com/Audrey-cn/splash-m1-turbo.git splash-json64-v1
cd splash-json64-v1
git diff --quiet a13a132824fb0dff1784fe70b0a67ebf4bd80287 -- runtime server install Makefile
```

最后一条命令应返回 0。检出标签时，Git 提示处于分离头指针状态（detached HEAD）属于正常现象。

1. 在 Mac 上运行 [JSON64 标准基准](https://github.com/Audrey-cn/splash-m1-turbo/blob/v1.8.1-m1-turbo/dev/benchmarks/json_array/README.md)。
2. 导出[经校验的脱敏结果摘要](https://github.com/Audrey-cn/splash-m1-turbo/blob/v1.8.1-m1-turbo/dev/benchmarks/submission.md)。
3. 检查内容后，将摘要提交至[社区共测 Issue #10](https://github.com/Audrey-cn/splash-m1-turbo/issues/10)。

参见[可比性与排行榜规则](https://github.com/Audrey-cn/splash-m1-turbo/blob/v1.8.1-m1-turbo/dev/benchmarks/leaderboard.md)。结果审核通过后才能参与相应分组排名。其他 Apple Silicon 配置（包括无法完成参考配置测试的设备）欢迎在[兼容性 Issue #4](https://github.com/Audrey-cn/splash-m1-turbo/issues/4) 报告。

## 按任务看解码速度

以下为同一台 M1 Max（64 GB，macOS 27.2.1，高功耗模式）的历史记录，单位为 tok/s。

| 任务 | `llama.cpp` | 原版 `Splash 1.8.0-m1` | Turbo + 本地 `uncen-v1` |
|---|---:|---:|---:|
| 结构化 JSON | ~29 | ~58 | **97.2** |
| Hermes 64K / 20 工具（Turbo 缓存命中 99.9%） | ~26 | — | **65.7–72.0** |
| 异步 Python | ~30 | ~42 | 68.4 |
| 中文技术分析 | ~28 | ~34 | 54.0–61.8 |
| 中文文学对白 | ~26 | ~22–27 | 33.3–42.9 |

- **口径：** `llama.cpp` 使用 UD-Q5_K_XL + Heretic v2 LoRA + MTP；Turbo 使用带视觉的 4.594 bpw MLX、NVFP4 KV 和本地蒸馏 DFlash2 草稿。权重、量化及推测解码配置均有差异，因此提升无法单独归因于引擎。原版 Splash 的 47.1 tok/s 来自 13.7K 热缓存，64K 一栏留空。
- **证据：** [原始表格](https://github.com/Audrey-cn/splash-m1-turbo/blob/8e7d823e740f9740bf9c8820819e3707b3b3d420/README.md#L20-L33) · [原始运行记录](https://github.com/Audrey-cn/splash-m1-turbo/blob/8e7d823e740f9740bf9c8820819e3707b3b3d420/M1_MAX_TURBO_GUIDE.md#L9-L35)。目前缺少完整输入、逐次日志、基线缓存状态和本地草稿权重，这些历史数字尚待独立复现。

## Apple7 分块优化

本分支基于 [incoai/splash](https://github.com/incoai/splash) 和 [paperniuk/splash](https://github.com/paperniuk/splash)（`apple7-m1-1.8.0`）。[工程记录](M1_MAX_TURBO_GUIDE.md#3-apple7-tile-experiment) 包含上游移植与 Apple7 实验的过程。

| Apple7 MoE 对照 | 记录耗时 |
|---|---|
| [两路均扩至 4 行](https://github.com/Audrey-cn/splash-m1-turbo/commit/e6b8a7120c88bdc3101ddfabba17a36def4628a0) | `gate_up` 变慢，23.93 → 26.07 ms |
| [只保留 `down` 的 4 行](https://github.com/Audrey-cn/splash-m1-turbo/commit/b1d358485b494c281d4222af3bac89adc61d1e00) | `down` −12.1%，完整解码周期 83.08 → 76.92 ms（−7.4%） |

可选的 **ANE Mixer** 默认关闭，启用后可分担符合条件的预填充投影。在另一项 22.1K 冷提示词实验中，首 token 等待时间从 80.84 s 降至 74.20 s。

## 快速开始

**预编译包** · 在 Apple Silicon Mac（macOS 26.4+）下载并解压 [v1.9.0](https://github.com/Audrey-cn/splash-m1-turbo/releases/tag/v1.9.0-m1-turbo)，进入解压目录，运行以下命令核对版本。将下方源码示例中的 `./splash` 换成 `./python/bin/python3 -s -B install/launcher.py` 即可使用随包引擎。

```sh
./python/bin/python3 -s -B install/launcher.py --version
```

**从源码运行** · 准备 Apple Silicon Mac、macOS 26.4+、Xcode 和 Metal 4 工具链、Python 3.12–3.14。将两处示例路径换成[本地主模型及兼容草稿目录](docs/models.md#local-model-files)。首次运行会构建引擎，即使使用 `--offline`，依赖安装也可能需要网络。示例仅监听本机回环地址。

```zsh
git clone -b m1-turbo https://github.com/Audrey-cn/splash-m1-turbo.git
cd splash-m1-turbo
```

### 64 GB · 128K 上限，开启可选 ANE 协同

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

### 32 GB · 尝试专家流式加载与较短上下文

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

内存紧张且只用文本时可尝试 `--language-only`。32 GB 方案的内存占用、速度以及其他芯片的表现仍需在目标机器验证。

启动后可[发送一条本地请求并核对计时字段](M1_MAX_TURBO_GUIDE.md#6-measure-a-new-request)。

## 下载与许可

- [最新 Release](https://github.com/Audrey-cn/splash-m1-turbo/releases/latest) 提供 Apple Silicon 预编译引擎包，模型权重需另备。获取基准和测试脚本请按[社区复测说明](#社区共测)检出对应标签。[源码启动器](install/launcher.py) 使用 `build/splash`。
- [MLX 蒸馏代码](dev/tools/dflash2_distill/train_dflash2.py) 需要调整本地路径并准备语料与采集数据，未附 `uncen-v1` 权重。
- [完整文档](docs/README.md) · [贡献指南](CONTRIBUTING.md) · [许可证](LICENSE)

## 维护者立场 · 开放研究

我反对 [Anthropic 对语言模型预训练研究采取的内外差别政策](https://www.anthropic.com/news/expanding-safeguards-ai-research)。我请求 Anthropic 及代表其行事的组织和个人自愿停止将本项目用于模型训练、评测或改进 Claude 和 Claude Code。

这是我作为维护者的个人请求，不改变现有授权，不授予额外权利，也不限制独立开发者选择工具。
