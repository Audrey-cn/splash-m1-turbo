# Contributing

Issues are welcome here: bugs, model requests, and questions about running
Splash on your machine. Include the Splash version, the Mac and macOS version,
and the model you were serving.

## Join in

已有相同场景时，直接在对应讨论补充结果。English and Chinese are welcome. Check for an active PR first. Leave out private paths, tokens, prompts and raw logs.

| What you can try | Where | What helps |
| --- | --- | --- |
| M1 or M2 compatibility · 设备兼容 | [#4](https://github.com/Audrey-cn/splash-m1-turbo/issues/4) | Give chip, memory, macOS, Splash version, model and first failure or success. 无需完整跑分。 |
| JSON64 results · 提交成绩 | [#10](https://github.com/Audrey-cn/splash-m1-turbo/issues/10) | Follow the README export steps and inspect the summary before posting. 只提交检查过的摘要，审核后才可能入榜。 |
| Benchmark design · 方法讨论 | [#2](https://github.com/Audrey-cn/splash-m1-turbo/issues/2) | Name one variable, how to hold it fixed and why it affects comparison. 说明哪些结果不宜比较。 |

**No Apple Silicon or model weights?** After the Python setup below, run `.venv/bin/python -B -m unittest dev.tests.tools.test_community_leaderboard` from the repository root. Try a synthetic tie or withdrawal and compare the ranks. 离线夹具不能作为真机成绩提交。

## Open a pull request

Create a branch from `m1-turbo` and select **Audrey-cn/splash-m1-turbo**
with **base: m1-turbo** when opening a PR. For a larger change, open an
issue first so we can agree on the approach. Describe the change, list the
checks you ran and flag anything you could not test.

## Choose the right checks

For benchmark tooling, run these suites from the repository root with Python
3.12. Install the pinned JSON Schema validator in a local environment. The
checks operate on fixtures without downloading weights or running inference.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -c install/requirements.txt jsonschema
.venv/bin/python -B -m unittest dev.tests.tools.test_abba dev.tests.tools.test_serving_benchmark dev.tests.tools.test_json64_benchmark dev.tests.tools.test_benchmark_submission dev.tests.tools.test_community_leaderboard
```

- On a supported Apple Silicon Mac with the Metal toolchain, `make check`
  covers source checks, native CPU and Metal tests, native builds, Python
  and the desktop app. It needs no model weights.
- For model-dependent behavior, follow [Validate](docs/validate.md) with
  compatible local weights. Report the hardware, model and workload used.
  A successful fixture run or build alone cannot establish inference
  correctness or throughput.

[The documentation](docs/README.md) covers building from source, configuration,
the API, the models Splash loads, its internals and the test suite.

## Contribute a benchmark result

- Follow the [pinned JSON64 recipe](dev/benchmarks/json_array/README.md)
  on a compatible Apple Silicon Mac. The structured-output recipe is the
  first leaderboard workload. Keep plain-request results distinct.
- Export and validate the [submission summary](dev/benchmarks/submission.md).
  Inspect the JSON locally before deciding to share it. Keep raw run
  directories, process logs, local device identifiers and model paths private.
- In the designated community benchmark issue, attach only the reviewed JSON
  summary and include the public Mac configuration, workload and whether you
  consent to GitHub username credit. A successful upload is a submission for
  review. The [leaderboard rules](dev/benchmarks/leaderboard.md) explain when
  a result becomes eligible and how corrections and withdrawals work.
- Compatibility reports are welcome even when a device cannot complete the
  reference profile. Describe the public configuration, the attempted profile
  and the limitation in the compatibility issue. Such reports help establish
  the supported hardware range and are kept outside the ranking.

## Engineering rules

- Clean and general: one rule for every case, no special cases, flags or
  hacks; a change deletes the mechanism it supersedes.
- A fixed rule with measured feedback first; an estimator only after an A/B
  shows it beats a simple baseline.
- Tests assert behaviour, not implementation.
- Comments give the rule, its reason and one number, and cite nothing outside
  the repository.
- Five layers, each depending only on those below it. The frontend (`server/`,
  `splash`, `install/`, `app/`: HTTP APIs, chat templates, tool calls, the
  installer and the app) reaches the engine through the wire protocol alone.
  The engine (`runtime/engine/`: requests, scheduling, memory, cache) uses the
  model through its interface headers alone, except engine assembly
  (`Bootstrap`, `NativeArguments`, `RuntimeResources`, `StreamedMemoryPlan`),
  the one part that builds the concrete model. The model (`runtime/model/`:
  architectures, formats, weights and the runtime that encodes commands), ops
  (`runtime/ops/`: operators and their kernel selection), and kernels
  (`runtime/metal/`, `*.metal`: Metal shaders and their ABI) follow.
- `make architecture-check` enforces these; its exception lists only shrink.
