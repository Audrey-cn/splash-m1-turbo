# Contributing

Issues are welcome here: bugs, model requests, and questions about running
Splash on your machine. Include the Splash version, the Mac and macOS version,
and the model you were serving.

## Open a pull request

Create a branch from `m1-turbo` and select **Audrey-cn/splash-m1-turbo**
with **base: m1-turbo** when opening a PR. For a larger change, open an
issue first so we can agree on the approach. Describe the change, list the
checks you ran and flag anything you could not test.

## Choose the right checks

For benchmark tooling, run these two suites from the repository root with
Python 3.12 (use your local interpreter name). They use local sockets and
subprocesses to test comparison logic and serving fixtures without downloading
weights or running inference.

```sh
python3.12 -B -m unittest dev.tests.tools.test_abba dev.tests.tools.test_serving_benchmark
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
