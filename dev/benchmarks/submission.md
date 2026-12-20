# Local benchmark submission format v1

The exporter reads a benchmark run directory and creates one new JSON file
that can be reviewed before sharing. See the [v1 schema](submission.schema.json)
and the [synthetic example](submission.example.json). The example is
explicitly marked synthetic and is ineligible for community ranking.

## Export and validate

Run these commands locally from the project checkout. The project Python
environment includes the optional JSON Schema validator. No model, GPU,
network access or login is required.

For a JSON64 run created by the [versioned benchmark](json_array/README.md):

```sh
.venv/bin/python -m dev.benchmarks.submission json64 RUN_DIRECTORY --output ./json64-submission.json
.venv/bin/python -m dev.benchmarks.submission validate ./json64-submission.json
```

For a [serving benchmark](../../docs/validate.md#serving-benchmark) with files
named LABEL.meta.json, LABEL.events.jsonl or per-concurrency event files:

```sh
.venv/bin/python -m dev.benchmarks.submission serving RUN_DIRECTORY --label LABEL --output ./serving-submission.json
.venv/bin/python -m dev.benchmarks.submission validate ./serving-submission.json
```

The destination must be a new file. Existing files are refused. Source
records are read directly without rewriting them. Validation checks the
schema, finite JSON syntax, and arithmetic consistency of the reported trial
counts and rates. It does not attest to the origin of a result or substitute
for review of its measurements.

## What is included

- Public chip, GPU core count, RAM, macOS version/build and power source/mode.
  The power-mode value is the recorded numeric macOS setting, where available.
- Fixed workload identifier and revision digest, allowlisted numeric workload
  parameters, release/build and content digests, target/draft fingerprints.
- Typed performance configuration such as context, memory budgets,
  quantization, attention/KV formats, concurrency, vision and ANE state.
  Unknown or unverified values are represented as null.
- Per-attempt cache counts, timing values, token counts, correctness and
  standardized failure categories. Client elapsed/first-content latency
  stays separate from decode throughput. A non-streaming request has no
  client first-content latency measurement.
- Counts, medians and ranges of eligible decode samples within each intended
  cold/warm workload group. Failed, unchecked and warm-up records remain
  visible. An observed cache mismatch is excluded from that group's speed
  samples. Invalid or unavailable values are represented as null and cannot
  enter the speed calculation.
- Local evidence flags, coarse thermal state (`nominal`, `non_nominal`, or
  `unknown`) and missing comparison fields. Only a verified public JSON64
  recipe with normal memory-pressure evidence, nominal thermal state at trial
  startup, the other required evidence and at least five eligible
  samples in a group can enter that group's manual review. A recorded result
  remains a self-reported measurement until reviewed.

For generic serving workloads the events contain timing measurements but
do not establish semantic output correctness. Their records are retained
with unchecked correctness. A failed round reported as an aggregate event
is retained as such rather than inventing per-request outcomes. The first
community leaderboard is scoped to the public JSON64 workload.

## Privacy and sharing

The exporter constructs a new object from an explicit field allowlist.
It parses only known enums, constrained digest/version formats and bounded
numeric values. Arbitrary identifiers (including a model argument that is
a local filesystem path), hostnames, serial numbers, the local device
pseudonym, environment or command-line text, paths, process snapshots, raw
failure messages, prompts and answer text are excluded. Recognized runtime
switches are reduced to typed values. Unknown nested input fields are
ignored. Raw source responses are processed locally to check correctness.

Open the generated JSON in a local text editor and verify that its public
hardware specifications, configuration, cache groups, trial counts,
failure categories and statistics are appropriate to share. Review the
`missing_fields` and `eligible_groups_for_review` lists. The device
pseudonym used by same-Mac comparison remains in the original private
records; older records may lack this evidence and be exported with
insufficient-evidence flags. Older summary files without thermal-state
evidence remain readable and need to be exported again from their raw records
before leaderboard admission. A schema-valid export alone cannot establish
eligibility for ranking.

If satisfied, attach only the reviewed JSON summary to the appropriate
repository discussion or issue manually. There is no uploader or online
endpoint in this tool. Keep the original raw run directory for local
diagnosis, and use a new file if a correction is necessary.

For the local reviewer workflow, repeat-submission detection and grouped
ranking, see [Community leaderboard v1](leaderboard.md).
