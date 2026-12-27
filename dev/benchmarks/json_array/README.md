# JSON64 v1 community benchmark

The workload is the exact local smoke request in [the M1 Max engineering log](../../../M1_MAX_TURBO_GUIDE.md#6-measure-a-new-request). It measures correctness and decode speed on a small deterministic JSON generation task. The historical model, local draft and original 97.2 tok/s workload are different from this profile.

## Public reproducibility profile

| Parameter | JSON64 v1 |
| --- | --- |
| Target | [mlx-community/Qwen4-35B-A3B-4bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/8f55c0174eea7d6ee46ccaefdc1b59b219800209), MLX 4-bit, Apache-2.0 |
| Draft | [incoai/Qwen4-35B-A3B-DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c5a9152602aa9af9165e518f1df3aa09688217fe), released BF16 draft, Apache-2.0 |
| Engine | [M1 Turbo v1.8.0-m1-turbo](https://github.com/Audrey-cn/splash-m1-turbo/releases/tag/v1.8.0-m1-turbo), source commit `a13a132824fb0dff1784fe70b0a67ebf4bd80287` |
| Workload | JSON array, integers 1 through 64, ascending, temperature 0, thinking off, 512 completion tokens, one request at a time |
| Memory | 22 GiB engine budget, 8 GiB streamed expert store, 1 GiB PLE row cache, PLE file cache off |
| Context and math | 4096 tokens, NVFP4 KV, int8 cached states, auto weights, BF16 activations, verify all speculative rows, language only, ANE mixer off |
| Cache | persistent prefix cache on (2 GiB limit), new empty directory and process for each cold request, identical follow-up for warm |

The alias `qwen4-35b-a3b-uncen-mlx` in [request.json](request.json) preserves the exact engineering-log wire request. The server announces this alias while serving the public target listed above. [profile.json](profile.json) pins every target and draft weight shard by size and SHA-256, the configuration/tokenizer files by Git blob ID or LFS SHA-256, the exact release engine and Metal library, request SHA-256 and launch options. No weights are distributed by this repository.

This first profile is intentionally bounded for a shared M-series machine. Allow at least 40 GB free SSD space for the ~33 GB model download and additional runtime/cache files. Test the 22 GiB engine budget only where the available GPU working set and host memory permit it. A 64 GB M1 Max is the initial target machine. A different RAM size, quantization, context, memory budget, or ANE/vision setting requires a separate configuration and measurements. Compare only runs with matched settings; the historical peak cannot be reconstructed from this workload.

## Get the public benchmark

Use the [Git checkout commands](../../../README.md#community-benchmarks)
for the v1.8.1-m1-turbo tag. GitHub source archives exclude `dev/benchmarks`
and `dev/tests`. Keep the commit history so Git can compare the checkout
with the v1.8.0 engine's pinned source commit. A depth-one clone lacks that
ancestor. Keep any experimental checker in a separate checkout.

## 1. Verify the checker offline

No GPU, weights or Python libraries beyond the standard library are required for these checks.

```sh
python3.12 dev/benchmarks/json_array/benchmark.py check dev/benchmarks/json_array/fixtures/pass.json
python3.12 dev/benchmarks/json_array/benchmark.py check dev/benchmarks/json_array/fixtures/duplicate.json
python3.12 -m unittest dev.tests.tools.test_json64_benchmark -v
```

The second command must return exit status 1. The checker requires a normally stopped single completion, a valid JSON array and precisely 64 integers in order. Floating-point equivalents, booleans, prose, duplicates, missing entries, and truncated completions fail.

## 2. Prepare an isolated local engine and models

Use a fresh checkout containing this workload, on Apple Silicon macOS 26.4+ and Python 3.12–3.14. The Python server and installer must correspond to the pinned engine. The runner checks the server, installer, runtime and Makefile against the release commit. Keep the standard release archive and a separate model folder.

```zsh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r install/requirements.txt

# Download the exact release into a new directory.
mkdir -p benchmark-downloads
gh release download v1.8.0-m1-turbo -R Audrey-cn/splash-m1-turbo \
  -D benchmark-downloads -p splash-1.8.0-m1-turbo-arm64-macos26.tar.gz
(
  cd benchmark-downloads
  printf '%s\n' '2227d79b45ccd5b787775d1dceaa0b014c35442e5022067c5d29de8c1f44089e  splash-1.8.0-m1-turbo-arm64-macos26.tar.gz' | shasum -a 256 -c
  tar -xzf splash-1.8.0-m1-turbo-arm64-macos26.tar.gz
  cd splash-1.8.0-m1-turbo-arm64-macos26
  shasum -a 256 -c SHA256SUMS.txt
)
# Only in this fresh checkout.
mkdir -p build
cp -n benchmark-downloads/splash-1.8.0-m1-turbo-arm64-macos26/engine/splash build/splash
cp -n benchmark-downloads/splash-1.8.0-m1-turbo-arm64-macos26/engine/splash.metallib build/splash.metallib

# Use public anonymous downloads and pin the revisions.
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
.venv/bin/hf download mlx-community/Qwen4-35B-A3B-4bit \
  --revision 8f55c0174eea7d6ee46ccaefdc1b59b219800209 \
  --local-dir /path/to/benchmark-models/target
.venv/bin/hf download incoai/Qwen4-35B-A3B-DFlash2 \
  --revision c5a9152602aa9af9165e518f1df3aa09688217fe \
  --local-dir /path/to/benchmark-models/draft
```

The benchmark verifies the downloaded weight and configuration digests before starting the offline local installer. The runner rejects a mismatched engine/metallib. The pinned release archive contains the native engine and its library; use the matching source checkout for the Python serving code. A different source build can be tested using its own versioned profile and recorded build identity.

If Hugging Face downloads are unavailable, the
[ModelScope mirror](https://modelscope.cn/models/mlx-community/Qwen4-35B-A3B-4bit)
at commit `40ce256aaa190ebdccc9b04cdacebfd1c1617181` has the same target
weight and configuration files. Verify every file against the original
profile, including the tokenizer and weight digests, before measuring.

## 3. Measure five cold/warm pairs

Connect AC power, record the power mode, close competing workloads if practical, and keep the power configuration constant throughout the run. Start with nominal thermal state. The strict gate requires nominal thermal state at every recorded trial start and normal memory-pressure evidence at the recorded checkpoints; measurements under elevated thermal state remain available for diagnosis. The runner records allowlisted hardware/OS/power/memory details, process startup time and build identity. It opens a new loopback port for each trial, only sends the versioned synthetic request, and owns the process group it stops.

```zsh
.venv/bin/python dev/benchmarks/json_array/benchmark.py run \
  --target /path/to/benchmark-models/target \
  --draft /path/to/benchmark-models/draft \
  --output /path/to/new-local-json64-run
```

Use a new output directory each time. A pilot can use `--pairs 1` and a separate directory, which will fail the minimum sample requirement by design.

One cold attempt uses a fresh prefix-cache directory and restarted server. “Cold” here means zero **observed prompt-cache tokens**, rather than a cold SSD filesystem cache or first-ever Metal shader compilation. The follow-up is eligible for the warm group only if `cache_n > 0` and the total prompt count is valid. A repeated request reporting zero cache tokens is retained as an uncached repeat. If this short workload does not produce five valid warm trials, report the missing warm result and investigate cache behavior without changing the prompt or relabeling misses.

The output includes:

- `run.json`: configuration, hashes, request, host information, server identity and start/exit records.
- `attempts.jsonl`: all submitted requests, raw response or failure, correctness, observed cache counts, server timing values and client elapsed time.
- `summary.json`: median and min/max of valid, available `timings.predicted_per_second` samples for each observed cache group, failures, unavailable rates, and whether there are at least five valid timed samples in both groups.
- `prepare.log`, `server-*.log` and separate cache directories for diagnosis.

A zero, missing, non-finite or negative decode rate is marked unavailable. Only correct answers with valid observed cache state and a positive rate enter the throughput statistic. The non-streaming request reports full client elapsed time and server prompt time. Client time to first content is not measured by this workload.

Recalculate the summary independently:

```sh
python3.12 dev/benchmarks/json_array/benchmark.py summarize /path/to/new-local-json64-run/attempts.jsonl
```

### Inspect raw counters in this development checkout

The historical release tag keeps its original CLI. In this checkout,
`summarize` rechecks saved responses and leaves the input files unchanged.
Use one file per workload, engine build and run. For archived measurements
with unknown counter semantics, inspect the evidence locally.

```sh
python3.12 dev/benchmarks/json_array/benchmark.py summarize /path/to/attempts.jsonl \
  --prompt-n-kind auto --show-counts
```

| Input | Meaning |
| --- | --- |
| `prompt_n`, `cache_n` | Original timing counters, preserved verbatim |
| `prompt_tokens` | Total input from `usage.prompt_tokens` |
| `cached_tokens` | Reused input, cross-checked against reported cache counters |
| `processed_tokens` | Total minus reused, checked against `metrics.prefill.tokens` when present |
| `prompt_n_kind` | `total`, `processed`, `same` when reuse is zero, or `unknown` on insufficient or contradictory evidence |

For a 41-token request with 32 reused tokens, 1.8 reports `prompt_n=41`
and 1.9 reports `prompt_n=9`. Both process 9 tokens. Counter magnitudes
alone cannot identify the convention. Automatic inspection and the
`processed` contract require an independent total. Missing or contradictory
counts are marked `unknown` and excluded from timing groups. The default
`total` contract retains support for older v1 timing-only records.
A file containing both conventions is rejected in automatic mode.
A zero-cache response supplies no version evidence.

Both public profiles and the submission exporter retain the v1 total-input
contract. For local 1.9 measurements use a separately named profile and
workload, its own verified release pins and `"prompt_n_kind": "processed"`.
Keep these measurements separate from v1 submissions. Use
`--prompt-n-kind processed` to check such a file against its declared contract.
The counts describe cache use only. Output correctness, rate availability,
sample requirements, identity checks and review still apply.

### Compare the eligibility of two local runs

```sh
.venv/bin/python -m dev.benchmarks.json_array.comparison RUN_A RUN_B --group-a cold --group-b cold
.venv/bin/python -m dev.benchmarks.json_array.comparison RUN_A RUN_B --group-a warm --group-b warm
```

The gate rechecks the actual saved responses, model and engine provenance,
request/workload identity, launch settings, local Mac/OS/power evidence,
separate cache directories, observed prompt-cache counts and completion
token counts. Both groups need at least five valid samples and nominal thermal-state evidence. It emits
`MISMATCH` or `INSUFFICIENT` and returns 1 when a comparison cannot be
admitted. A passing gate means the recorded configuration and samples are
comparable on the same Mac; a timing verdict requires a controlled performance
analysis. Earlier runs that did not record the local device pseudonym remain
insufficient for this same-machine check. Keep that pseudonym in local
records, outside public results.

## Structured-output comparison (separate workload)

Some models wrap the answer in Markdown fences even with the exact instruction
to emit JSON. Those attempts fail the primary JSON64 v1 checker. The independent
[JSON64 schema request](request.schema.json) asks the same question while using
Splash's strict JSON Schema grammar to enforce an array of 64 integers. The
grammar controls the format and count only. The checker still requires the
actual integers 1 through 64 in order.

Use its own [profile](profile.schema.json) and output directory:

```sh
.venv/bin/python dev/benchmarks/json_array/benchmark.py run \
  --profile dev/benchmarks/json_array/profile.schema.json \
  --request dev/benchmarks/json_array/request.schema.json \
  --target /path/to/benchmark-models/target \
  --draft /path/to/benchmark-models/draft \
  --output /path/to/new-local-json64-schema-run
```

Report grammar-constrained results under `json64-schema-v1`. The original
plain-request results remain under `json64-v1`.

Keep failures and discarded pilots as separate raw records. Before posting benchmark evidence, share the profile identity, exact source and engine identity, chip/RAM/OS, power mode, recorded cache counts, valid sample count, median and range. The local logs and run directory may contain local filesystem paths. Ask a second operator to repeat the same pinned recipe on compatible hardware before claiming independent reproduction.

Use the [local submission exporter](../submission.md) to produce a small,
schema-validated JSON preview. Review that file before manually sharing it.

See [Contributing](../../../CONTRIBUTING.md#contribute-a-benchmark-result)
for the community submission workflow and the separate compatibility reports.
