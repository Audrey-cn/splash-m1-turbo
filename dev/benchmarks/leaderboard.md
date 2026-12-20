# Local community leaderboard v1

The leaderboard is generated from reviewed [v1 submission summaries](submission.md).
It produces a deterministic Markdown table, a standalone HTML preview, and a
machine-readable board with relative links to the schema-validated summaries.
It currently supports the public JSON64 recipe. The preview includes a local
review ledger and is intended for maintainers to inspect before publication.

## Review a submission

Use the project Python environment with JSON Schema support. Keep the review
manifest and sanitized JSON files in a local working directory. The commands
below are examples; `run-a.json` must be an actual exported summary.

```sh
.venv/bin/python -m dev.benchmarks.submission validate submissions/run-a.json
.venv/bin/python -m dev.benchmarks.leaderboard review \
  --manifest review.json --submissions submissions \
  --id run-a --file run-a.json --status pending
```

Check that the submitter used the public workload recipe and can substantiate
its version, engine build, weight fingerprints, device, settings, observed
cache state and correctness evidence. Inspect failure counts, all eligible
trials, and the missing-fields list. Compare against already reviewed records
and request a fresh run when results or origin are uncertain. The schema and
arithmetic checks cannot independently establish who produced a measurement.

After reviewing the evidence, change the status to `approved` or `rejected`:

```sh
.venv/bin/python -m dev.benchmarks.leaderboard review \
  --manifest review.json --submissions submissions \
  --id run-a --status approved
```

Add `--credit GITHUB_USERNAME` only with the submitter's explicit opt-in.
The ledger binds each decision to the canonical SHA-256 of the exact summary
content. An approved summary must still satisfy the automated admission rules
when the board is regenerated. Keep review operations serialized.

## Ranking and duplicate detection

- Each group has the same engine version, engine content/build fingerprints,
  workload identifier and revision, target/draft weight fingerprints, typed
  runtime settings (including quantization, KV format, context, concurrency,
  vision and ANE), observed cache state and actual prompt, cached and output
  token counts. A source-only documentation commit does not split a group when
  its engine bytes and other comparison fields remain unchanged.
- A complete recorded JSON64 submission needs at least five valid trials in
  each admitted group, verified local evidence and all comparison fields.
  Incorrect, failed, unchecked, warm-up and cache-mismatched observations
  are excluded from scoring. Counts and ranges remain visible.
- Each public hardware configuration includes chip, GPU cores, RAM, macOS
  version/build and power source/mode. Independent reviewed repetitions for
  this configuration are pooled, then the decode-rate median is computed
  over all valid trials. The range and count describe this pooled data.
- Groups with two or more distinct configurations are ranked by the decode
  median at two decimal places, using competition ranks for ties. A group
  with one configuration shows an observation with no rank. Empty groups
  show an invitation to contribute. Client latency is a separate metric.
- For a given comparable group and hardware configuration, identical valid
  trial fingerprints (all exported measurement fields except the trial label)
  identify repeat submissions even when trials are reordered or renumbered.
  Partial overlap excludes the duplicate contribution for that group.
  Identical trials inside one run are also rejected. Approved records are
  processed in stable identifier order. Automated detection covers exact
  measurement overlap; a reviewer must investigate suspiciously altered
  measurements or inconsistent claimed hardware before approving them.
- Synthetic records, incomplete runs and unsupported workloads cannot score.
  Synthetic fixtures exercise behavior only in the test suite.

## Withdrawal and correction

On a removal request or when an error is discovered, withdraw the existing
entry and regenerate into a fresh output directory. If a corrected summary
is supplied, use a new filename and identifier, check its evidence again,
then explicitly link it to the withdrawn entry.

```sh
.venv/bin/python -m dev.benchmarks.leaderboard review \
  --manifest review.json --submissions submissions \
  --id run-a --status withdrawn
.venv/bin/python -m dev.benchmarks.leaderboard review \
  --manifest review.json --submissions submissions \
  --id run-a-corrected --file run-a-corrected.json \
  --status approved --replaces run-a
```

Withdrawn summaries are omitted from the generated output and their pinned
content is blocked from re-entry. When retention is authorized, keep the
withdrawn sanitized summary locally so reordered trial overlap can also be
checked. Rebuild and replace previously shared artifacts when applicable.

## Generate and inspect

```sh
.venv/bin/python -m dev.benchmarks.leaderboard build \
  --manifest review.json --submissions submissions --output leaderboard-preview
python3 -m http.server 8000 --bind 127.0.0.1 --directory leaderboard-preview
```

Open `http://127.0.0.1:8000/`. The output directory must be new. Preview
`Leaderboard.md` for the table format that GitHub can render, and inspect
`board.json` for the full comparison keys and review outcomes. The HTML
has no external asset dependencies or upload endpoint. The local output
contains a review ledger including pending and rejected sanitized records;
review all generated files and permitted credit before any public use.
