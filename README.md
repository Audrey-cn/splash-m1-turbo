# ⚡ Splash M1 Turbo

**Metal-tuned local inference for Qwen4-35B-A3B on Apple M1 Max.**

[![Release](https://img.shields.io/github/v/release/Audrey-cn/splash-m1-turbo?color=brightgreen&label=Release)](https://github.com/Audrey-cn/splash-m1-turbo/releases)

**English** · [简体中文](README.zh-CN.md)

[Interactive benchmarks](https://huggingface.co/spaces/auderoy/splash-m1-turbo) · [Download](https://github.com/Audrey-cn/splash-m1-turbo/releases/latest) · [Quick start](#quick-start) · [Engineering log](M1_MAX_TURBO_GUIDE.md) · [Community benchmarks](#community-benchmarks)

## From local inference to long-context agents

**Near 128K, the median wait for two answers after the first tool results fell from 408.1 seconds to 2.0 seconds.** Both requests reused project code the model had already read. Reading a new project for the first time is still expensive.

We ran Qwen4-35B-A3B on one 64 GB M1 Max with two lanes and a 20 GiB budget including 8 GiB for streamed experts. v1.9.0 includes the opt-in controls below. Defaults are unchanged. Bring your own weights.

### 1 · Reuse project context across tools

**Ten-task runs took 45.5% less time at the median, including startup. Strict completion rose from 60.8% to 90.8%.** We tested three projects at two lengths and reversed version order for the repeat. All 12 pairs finished faster with more tasks correct.

The follow-up clock starts when the client sends back the tool results and stops when both answers arrive. The ten-task clock includes startup and the initial read. Each length has [six paired runs](docs/agent-version-pairs.csv).

| Workload | Earlier source `f4cdec7d` | With opt-in controls `301db43a` |
| :--- | ---: | ---: |
| 64K · median wait after the first tool results | 206.0 s | **1.9 s** |
| Near 128K · median wait after the first tool results | 408.1 s | **2.0 s** |
| 64K · median time for ten tasks | 458.5 s | **252.6 s** |
| Near 128K · median time for ten tasks | 876.1 s | **463.7 s** |
| Strict task completions | 73/120 | **109/120** |
| Total input tokens processed by prefill | 2,359,305 | **1,180,043** |

### 2 · Ask before editing when the goal is unclear

Both builds above clarified only 2 of 12 ambiguous requests. In a [separate 48-pair test](docs/agent-clarification.csv), we enabled a [clarification reminder](docs/agent-intent.md#clarifying-a-vague-edit) for clients that already use a one-word status protocol. When asked to “make the checks more reasonable,” the client can ask what should pass before editing.

| Ambiguous edits | Original policy | One-word reminder |
| :--- | ---: | ---: |
| Returned only `CLARIFY` with no tool call | 19/48 | **44/48 (91.7%)** |
| Requests proposing a tool call | 22 | **4** |
| Total generated tokens | 11,070 | **2,992 (73.0% fewer)** |
| Output limits reached | 6 | **0** |

### Research · Read fewer expert weights

Repacking with adaptive read-ahead reduced expert source bytes in [all eight fixed-output pairs](docs/agent-expert-reads.csv), by **32.5% at the median**. The two repeats in reverse order took 0.9% and 13.9% longer end to end. This experiment is excluded from v1.9.0.

[Measurements and limitations](docs/agent-performance.md) · [Cache setup](docs/agent-cache.md) · [Output budgeting](docs/agent-budget.md) · [Tool selection](docs/agent-intent.md) · [Startup warmup](docs/compact-warmup.md)

## Historical decode measurements

| Structured JSON peak | Hermes · 64K context | Configured context limit |
| :--- | :--- | :--- |
| **97.2 tok/s** | **65.7–72.0 tok/s** | **128K** |
| Historical recorded peak | 20 tools · 99.9% prompt cache hit | 64 GB configuration |

Measurements above come from one 24-core M1 Max. See the workload results and evidence below for the measurement conditions.

[Choose a hardware report, benchmark submission or offline test](CONTRIBUTING.md#join-in)

## Community benchmarks

**[v1.8.1-m1-turbo](https://github.com/Audrey-cn/splash-m1-turbo/releases/tag/v1.8.1-m1-turbo)** introduces a repeatable public benchmark workflow using the existing v1.8.0 native engine.

For JSON64 v1, use a fresh Git checkout. The source ZIP and tar.gz omit `dev/benchmarks` and `dev/tests`. Keep the tag's history so the runner can check the source against the pinned engine commit.

```sh
git clone --single-branch --branch v1.8.1-m1-turbo https://github.com/Audrey-cn/splash-m1-turbo.git splash-json64-v1
cd splash-json64-v1
git diff --quiet a13a132824fb0dff1784fe70b0a67ebf4bd80287 -- runtime server install Makefile
```

The final command should exit with status 0. A detached HEAD is expected for a release tag.

1. Run the [JSON64 benchmark](https://github.com/Audrey-cn/splash-m1-turbo/blob/v1.8.1-m1-turbo/dev/benchmarks/json_array/README.md) on your Mac.
2. Export a [validated, privacy-safe summary](https://github.com/Audrey-cn/splash-m1-turbo/blob/v1.8.1-m1-turbo/dev/benchmarks/submission.md).
3. Share the reviewed summary in [Community Benchmark Submissions #10](https://github.com/Audrey-cn/splash-m1-turbo/issues/10).

See the [comparison and leaderboard rules](https://github.com/Audrey-cn/splash-m1-turbo/blob/v1.8.1-m1-turbo/dev/benchmarks/leaderboard.md). Results are reviewed before they qualify for ranking. Reports from other Apple Silicon configurations, including devices that cannot complete the reference profile, are welcome in [compatibility issue #4](https://github.com/Audrey-cn/splash-m1-turbo/issues/4).

## Decode results by workload

Historical measurements in tok/s on one M1 Max (64 GB, macOS 27.2.1, High Power Mode).

| Workload | `llama.cpp` | Stock `Splash 1.8.0-m1` | Turbo + local `uncen-v1` |
|---|---:|---:|---:|
| Structured JSON | ~29 | ~58 | **97.2** |
| Hermes 64K / 20 tools (Turbo cache hit 99.9%) | ~26 | — | **65.7–72.0** |
| Async Python | ~30 | ~42 | 68.4 |
| Chinese technical analysis | ~28 | ~34 | 54.0–61.8 |
| Chinese dialogue | ~26 | ~22–27 | 33.3–42.9 |

- **Scope:** `llama.cpp` used UD-Q5_K_XL + Heretic v2 LoRA + MTP. Turbo used 4.594 bpw MLX with vision, NVFP4 KV and a locally distilled DFlash2 draft. The weights, quantization and speculation differ, so the gains cannot be attributed to the engine alone. The documented stock 47.1 tok/s run used 13.7K warm context, leaving the 64K stock result unavailable.
- **Evidence:** [Original table](https://github.com/Audrey-cn/splash-m1-turbo/blob/8e7d823e740f9740bf9c8820819e3707b3b3d420/README.md#L20-L33) · [Original run notes](https://github.com/Audrey-cn/splash-m1-turbo/blob/8e7d823e740f9740bf9c8820819e3707b3b3d420/M1_MAX_TURBO_GUIDE.md#L9-L35). Exact prompts, per-run logs, baseline cache states and the local draft checkpoint are unavailable. Independent reproduction of these historical numbers is pending.

## Apple7 tile optimization

This fork builds on [incoai/splash](https://github.com/incoai/splash) and [paperniuk/splash](https://github.com/paperniuk/splash) (`apple7-m1-1.8.0`). The [engineering log](M1_MAX_TURBO_GUIDE.md#3-apple7-tile-experiment) traces the upstream ports and the Apple7 experiment.

| Apple7 MoE experiment | Observed elapsed time |
|---|---|
| [4 rows for both paths](https://github.com/Audrey-cn/splash-m1-turbo/commit/e6b8a7120c88bdc3101ddfabba17a36def4628a0) | `gate_up` slowed, 23.93 → 26.07 ms |
| [4 rows for `down` only](https://github.com/Audrey-cn/splash-m1-turbo/commit/b1d358485b494c281d4222af3bac89adc61d1e00) | `down` −12.1%, complete decode cycle 83.08 → 76.92 ms (−7.4%) |

The optional **ANE mixer** handles eligible prefill projections and is off by default. In a separate 22.1K cold-prompt experiment, time to first token fell from 80.84 s to 74.20 s.

## Quick start

**Prebuilt runtime** · On Apple Silicon with macOS 26.4+, extract [v1.9.0](https://github.com/Audrey-cn/splash-m1-turbo/releases/tag/v1.9.0-m1-turbo) and check the version from inside the extracted directory. In the source examples below, replace `./splash` with `./python/bin/python3 -s -B install/launcher.py` to use the bundled engine.

```sh
./python/bin/python3 -s -B install/launcher.py --version
```

**From source** · Use an Apple Silicon Mac with macOS 26.4+, Xcode with the Metal 4 toolchain and Python 3.12–3.14. Replace both example paths with [local model directories](docs/models.md#local-model-files). The launcher builds on first use. Dependency setup may require network access even with `--offline`. The examples listen only on loopback.

```zsh
git clone -b m1-turbo https://github.com/Audrey-cn/splash-m1-turbo.git
cd splash-m1-turbo
```

### 64 GB · 128K limit, optional ANE mixer enabled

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

### 32 GB · Expert streaming and a shorter context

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

If memory is tight and only text is needed, try `--language-only`. Memory fit and speed for the 32 GB profile and other chips still need validation on the target device.

After startup, [send a local request and inspect the timing fields](M1_MAX_TURBO_GUIDE.md#6-measure-a-new-request).

## Downloads and license

- [Latest release](https://github.com/Audrey-cn/splash-m1-turbo/releases/latest) includes the prebuilt Apple Silicon engine. Model weights are separate. For the benchmark scripts and tests, follow the [Git checkout steps](#community-benchmarks). The [source launcher](install/launcher.py) uses `build/splash`.
- [MLX distillation code](dev/tools/dflash2_distill/train_dflash2.py) requires local paths, corpus and captured traces. The `uncen-v1` checkpoint is unavailable.
- [Full documentation](docs/README.md) · [Contributing](CONTRIBUTING.md) · [License](LICENSE)

## Maintainer’s note on open research

I oppose [Anthropic’s different rules for public and internal models in LLM pretraining research](https://www.anthropic.com/news/expanding-safeguards-ai-research). I ask Anthropic and those acting on its behalf to refrain from using this project for training, evaluation, or improving Claude and Claude Code.

This is a voluntary request from the maintainer. It changes no license, grants no additional rights, and does not restrict independent developers’ choice of tools.
