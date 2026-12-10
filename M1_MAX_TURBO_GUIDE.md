# Splash M1 Max Turbo — Qwen4-35B-A3B Local Engineering & Optimization Log

This repository branch (`Audrey-cn/splash-m1-turbo`, branch `m1-turbo`) documents our end-to-end engineering journey optimizing **Qwen4-35B-A3B (4.594 bpw uncensored MLX + full multimodal vision)** on **Apple M1 Max (Apple7, 24-core GPU, 400 GB/s unified memory, 64 GB RAM, macOS 27.2.1, Metal 4)**.

All optimizations follow a strict empirical discipline: **keep only verified wins, roll back every regression, preserve 100% of intelligence (no 3-bit degradation) and full vision capabilities (`text / image / pdf`).**

---

## 1. Final Champion Performance Summary

| Scenario / Workload | Champion (`splash-m1-turbo` + `uncen-v1` + 128K) | Starting Baseline (`llama.cpp`) | Speedup |
|---|---:|---:|---:|
| **Hermes Live Agent (64K ctx, 20 tools, 99.9% cache hit)** | **65.7 – 72.0 tok/s** (`4.5–5.2 tok/cyc`, TTFT `0.2s`) | ~26 tok/s | **~2.5×** |
| **Structured JSON (`JSON_DATA`)** | **97.2 tok/s** (`5.3 tok/cyc`, TTFT `0.2s`) | ~29 tok/s | **~3.3×** |
| **Python Async Code (`EN_CODE`)** | **68.4 tok/s** (`3.5 tok/cyc`, TTFT `0.2s`) | ~30 tok/s | **~2.3×** |
| **Chinese Tech Analysis (`ZH_TECH`)** | **54.0 – 61.8 tok/s** (`2.8–3.2 tok/cyc`, TTFT `0.2s`) | ~28 tok/s | **~2.0×** |
| **Chinese Literary / Uncensored Dialogue** | **33.3 – 42.9 tok/s** (`1.6–2.2 tok/cyc`, TTFT `0.2s`) | ~26 tok/s | **~1.4×** |
| **Multi-Concurrency (2-way / 4-way)** | **55.1 tok/s** (2.0× linear) / **67.1 tok/s** (2.43×) | — | — |
| **Vision Multimodal (Image + PDF)** | **2.43s** end-to-end accurate recognition | — | Intact |

**Active Stack**:
- **Engine**: `Audrey-cn/splash-m1-turbo` (`m1-turbo`, local Xcode 27.2 + Metal 4.0 build)
- **Target Model**: `zonqio/Qwen4-35B-A3B-Uncen-MLX` (32.2 GB, 4.594 bpw mixed-precision uncensored MLX + Vision)
- **Draft Model**: Local on-policy self-distilled `DFlash2` (`dflash2-qwen4-35b-a3b-uncen-v1`, 790 MB BF16)
- **Runtime Flags**: `--max-context 131072 --weights auto --kv-format nvfp4 --ple-memory auto --ple-file-cache on --persistent-cache --thinking-token-budget 2048 --activations auto` with `SPLASH_ANE_MIXER=1 SPLASH_ANE_MIXER_SPLIT=0`

---

## 2. Engine & Architecture Progression

1. **`llama.cpp` (`UD-Q5_K_XL` + Heretic v2 LoRA + MTP)**: `26.3 – 30.1 tok/s`. Bottlenecked by slower GGUF MoE/GDN path and LoRA overhead.
2. **`oMLX v0.8.6rc1` (`uncen-mlx`, `affine4` KV)**: `30.1 – 41.6 tok/s`. Native MLX improved throughput, but lacked Splash's DFlash2 parallel block-diffusion drafter and NVFP4 sparse attention.
   - Tested 3-bit `oQ3e-mtp`: **Rejected** due to measurable reasoning degradation (miscounted 40 degraded modules as 28) without meaningful speed gain over 4.6-bit.
3. **Stock `Splash 1.8.0-m1` (Apple7)**: `42.2 tok/s` short, `47.1 tok/s` 13.7K hot. Unlocked DFlash2 + NVFP4 KV + SSD PLE streaming.
4. **Custom `splash-m1-turbo` (Metal 4 + ANE + Local Self-Distilled DFlash2)**: **54 – 97.2 tok/s** (65–72 tok/s in real 64K Hermes Agent sessions).

---

## 3. Kept Optimizations (Verified Wins on M1 Max 24-Core)

| Commit / Change | Mechanism | Measured Impact |
|---|---|---|
| `92481813` (Upstream PR `#1134`) | Hoist sparse softmax row invariants to tile init | Cleaner sparse attention inner loop |
| `b1d35848` (**Custom Apple7**) | Widen MoE `down`-only register column tile from 2 → **4 rows** (`kMoeMmaDownColumnRows = 4u`) | **`down` -12.1%**, whole decode cycle **-7.4%** (`83.08 → 76.92 ms`) |
| `1dda8b9f` (`paperniuk/splash#148`) | Expand NVFP4 sparse attention keys once into threadgroup stage | `attention_nvfp4_sparse_sgf` **-8.4%** at 4K |
| `10c4f87a` (`paperniuk/splash#142`) | Opt-in FP16 Apple Neural Engine prefill offload (`SPLASH_ANE_MIXER=1`, `SPLASH_ANE_MIXER_SPLIT=0`) | 22.1K Cold TTFT **-8.2%** (`80.84s → 74.20s`, `298 tok/s`), half the wired RAM of `SPLIT=1` (+0.66 GiB vs +1.32 GiB), and faster decode due to lower GPU thermal contention |
| `d6529376` (Ported from `pr-144` + `down` 4-row preserved) | Apple7 MoE `narrow()` in-place routed inputs (eliminates 40 `moe_gather_rows` dispatches/cycle) + Split-K2 (`Partitions=2`) | `1:8` step `32.99 → 32.17 ms`, `EN_CODE` **68.4 tok/s**, `JSON` **97.2 tok/s** |
| **Local On-Policy DFlash2 Self-Distillation (`uncen-v1`)** | Exact MLX port of DFlash2 (`dev/tools/dflash2_distill/`), trained on 54 on-policy trajectories (~21K tokens) captured via Splash `RuntimeInstrumentation::lastCapturedRows` (`[19, 23, 27, 31, 35]`), 2 epochs cosine AdamW (`lr=1.5e-5`, `wd=0.05`) | **5/5 held-out scenarios improved**: mean `tok/cycle` **`2.52 → 3.08` (+22.2%)**, `ZH_TECH` **+31.8%**, **100% lossless** |

---

## 4. Critical System & Serving Discoveries

1. **macOS Low Power Mode (`powermode 1`) Silent GPU Throttle**:
   - Even while plugged into AC power, `powermode 1` capped M1 Max GPU clocks by ~35–40%, inflating `8:8` decode step cost from **`54.53 ms` → `82.98 ms` (+53.7%)** and persisting slow `StepCosts` in `$(getconf DARWIN_USER_CACHE_DIR)/splash-ane/remembered-*`.
   - Switching to **High Power Mode (`powermode 2`)** and clearing `remembered-*` immediately unlocked **+50% to +83%** speed across all workloads.
2. **Parallels VM Swap Elimination**:
   - Suspending a background Windows 11 VM eliminated 16.2 GB of macOS swap that had been throttling unified memory bandwidth by >50%.
3. **Hermes 64K Truncation Fix (`64K → 128K`)**:
   - With `protect_first_n: 3` + `protect_last_n: 20` + 20 tool definitions, protected messages alone reached `63,893` tokens, leaving only `1,643` tokens before hitting `65,536` and truncating tool calls.
   - Raising `--max-context` and Hermes `context_length` to **`131072` (128K)** gave 65K+ tokens of output runway while keeping `0.2s` TTFT and `65–72 tok/s` via NVFP4 KV cache and offloading Hermes background compression (`auxiliary.*`) to official `DeepSeek Flash`.

---

## 5. Experiments Tried & Rolled Back (Do Not Repeat)

| Experiment | Result | Root Cause |
|---|---|---|
| Widening MoE `gate_up` register column tile to 4 rows (`e6b8a712`) | **-8.9% regression** (`23.93 → 26.07 ms`) | Apple7 register spilling (`gate_up` holds dual accumulators unlike `down`) |
| `--state-format bf16` | **-32% to -46% regression** | GDN recurrent state drift degraded DFlash2 acceptance |
| `--ple-memory 12G` | **-11% to -50% regression** | Unified memory pressure; keep `--ple-memory auto` |
| `V8 GDN Prefill` (`pr-144`, 2 rows/thread, Block=8) | **-10.4% regression** (`74.2s → 82.8s`) | `1.8.0-m1` already stages `bfloat` in TG mem (8.8 KB, full occupancy); V8 doubled register pressure and doubled barriers |
| `DirectSpanChain` (`linear_gguf_sgmatrix.metal`) | Neutral (±2% ABBA noise) | Rolled back to keep diff minimal |
| `--verify-rows all` vs `auto` | **-6% to -15% slower** than `auto` | `auto` dynamically trims low-probability tail rows |
| 300-seq hard-label `v2` (810 steps, frozen `candidate_selector`) | `2.76 tok/cyc` vs `v1` `3.08 tok/cyc` | Hard-label over-sharpening drifted from frozen `candidate_selector` codebooks |
| 300-seq joint `v2-joint` (unfrozen `candidate_selector`) | `2.94 tok/cyc` (beat frozen `v2`, still below `v1`) | 127M sparse codebook params need 10K+ sequences; 300 seqs is too small for sparse codebook updates |
| Cloud Colab A100 80GB KL distillation (`zh-ultra-500`) using `huihui-ai` teacher | `2.70 tok/cyc` vs `v1` `3.08 tok/cyc` (**0/5**) | **Off-policy teacher mismatch**: `huihui-ai` vs local `zonqio` hidden-state & token drift; on-policy distillation against the exact served target (`uncen-v1`) is decisive |
| Compact Chinese Draft Vocabulary (`148K → 96K`) | Not implemented | Profiler showed draft `lm_head` is only ~1.5 ms/cycle (<1% potential gain) |

---

## 6. Local Build & Launch Quick Reference

```zsh
# Local Xcode 27.2 + Metal 4 incremental build (~10–25s)
make -j10 build/splash build/splash.metallib

# Recommended launch environment (M1 Max 24-core, 64 GB, High Power Mode)
export SPLASH_ANE_MIXER=1
export SPLASH_ANE_MIXER_SPLIT=0
python3 -m install.launcher serve \
  --model zonqio/Qwen4-35B-A3B-Uncen-MLX \
  --model-dir /path/to/qwen4-35b-a3b-uncen-mlx \
  --draft-model /path/to/dflash2-qwen4-35b-a3b-uncen-v1 \
  --served-model-name qwen4-35b-a3b-uncen-mlx \
  --announce-served-name --offline \
  --host 127.0.0.1 --port 8000 \
  --max-context 131072 --weights auto --kv-format nvfp4 \
  --ple-memory auto --ple-file-cache on \
  --persistent-cache --cache-dir /path/to/splash-cache \
  --thinking-token-budget 2048 --activations auto
```
