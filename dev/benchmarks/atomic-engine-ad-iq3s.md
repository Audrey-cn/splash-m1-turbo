# Atomic Engine 0.1.66 (AD-IQ3_S) against `control_m0_warm`

Measured on 2026-12-19 on the M1 Max used for the [engineering log](../../M1_MAX_TURBO_GUIDE.md):
Apple M1 Max (24 GPU cores), 64 GiB, macOS 27.2.1 (26B131), High Power Mode.
This is a single-day cross-check, not an ABBA comparison or a quality evaluation.

## Result

The same four greedy prompts used by the local `bench_suffix.py` harness, 512-token cap,
temperature 0, thinking off. Splash rows are the `control_m0_warm` run (after the
"Reply with OK." warmup). Atomic rows use one fresh `strata-poly` process per scenario;
its decode rate is the engine-reported rate, which excludes model load and prefill.

| Workload | Splash prompt/out | Splash tok/s | Atomic prompt/out | Atomic decode tok/s | Atomic / Splash |
|---|---:|---:|---:|---:|---:|
| `1_code_edit` | 443 / 420 | 131.8 | 442 / 512 | 39.3 | 29.8% |
| `2_json_copy` | 372 / 476 | 103.0 | 371 / 477 | 20.5 | 19.9% |
| `3_en_code_fresh` | 70 / 512 | 88.1 | 69 / 512 | 27.2 | 30.9% |
| `4_zh_tech` | 85 / 331 | 44.0 | 84 / 326 | 24.4 | 55.5% |
| **Mean** | | **91.7** | | **27.8** | **30.3%** |

Splash `control_m0_warm` summary from the harness: `total=1739 tok in 21.14s |
weighted=82.3 tok/s | mean=91.7 tok/s`. Atomic summary: mean engine-reported decode
27.8 tok/s over 1,827 output tokens.

The outputs are not equivalent: the tokenizers differ (prompts tokenize to 442/371/69/84
in Atomic versus 443/372/70/85 in Splash), and `1_code_edit` hit Atomic's 512-token
length cap while Splash stopped at 420. No output-quality comparison was made.

## What each side measured

- **Splash.** `splash-1.8.0-m1` serving `zonqio/Qwen4-35B-A3B-Uncen-MLX` with the local
  BF16 `dflash2` draft, NVFP4 KV, 128K limit, persistent cache, 20 GiB memory budget,
  8 GiB expert memory. `bench_suffix.py` posts to `/v1/chat/completions` with
  `temperature: 0.0`, `max_tokens: 512`, `enable_thinking: false`. Its tok/s is
  `completion_tokens / request wall time`, so it includes prefill and the first
  emission on a server that is already loaded, and excludes model load.
- **Atomic.** Atomic Engine `0.1.66` (`strata-poly`, Metal, build
  `d277d266335a0e17669434d5dc4e5824cc26752a`), model
  `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` AD-IQ3_S (two shards,
  31,088,349,664 bytes total). Prompts were wrapped with Atomic's Qwen4 chat template,
  sent as token IDs (`--tokens ID,...`) with `--max-new 512 --max-context 131072
  --window 8 --lookup 3`. There is no temperature flag in this CLI (greedy default).
  Each scenario ran in a fresh process. Model load took 34.7–42.2 s per process and is
  excluded from the engine-reported decode rate.

Atomic engine diagnostics for the `3_en_code_fresh` diagnostic run: 10,496 of 10,496
routed experts resident in VRAM (15.4 GiB), CPU experts 0.0 ms/token, router wait
4.0 ms/token, KV `fp16`, 269 of 352 MTP guessed tokens accepted (76.4%). Atomic
reported prefill of 6.5–29.9 tok/s across the four scenarios.

## Measurement pitfall

The first Atomic run computed tok/s as output tokens divided by full process wall time.
That produced 6.8 / 8.8 / 9.7 / 5.7 tok/s, because each process spent 35–42 s loading
the 29 GiB GGUF before decoding. The engine's own stderr line
`generated N tokens X tok/s (length)` gives the decode rate excluding load; those are
the 27.8 mean numbers above. This measurement error is why early intermediate numbers
should not be used.

## What is not established

- The two stacks use different quantizations, adapters/drafts, chat wrappers and
  tokenizers, so the ratio does not isolate the engine from the model files.
- Splash's row includes prefill inside the request wall time while Atomic's row excludes
  prefill; the prompts are short (69–443 tokens), so the prefill contribution is small
  but not zero.
- Only a single warm run per configuration is recorded here; no repeated median/range,
  ABBA alternation, energy-mode sweep, or concurrent-load test was run.
- The 76.4% MTP suffix guess acceptance was observed in one diagnostic run; it did not
  translate into a competitive decode rate, and no suffix-lookup change was ported to
  Splash from it.
- BasinKV sparse offload, DFlash2 auto-selection, and the other `strata-poly` options
  were not enabled; KV was `fp16` in these runs.
- Atomic was not adopted. Its observed prefill rate is far below what an agent-sized
  prompt needs, and the retained candidate ideas are untested follow-ups, not results.
