# Compact warmup for streamed models

Set `SPLASH_COMPACT_WARMUP=1` in the environment of a **new native engine**
to measure a 1,024-row prefill during startup. The default is unchanged.
Unset the variable and start a new engine to revert. Running servers do
not read this setting again.

The shorter pass is opt-in for two GPU lanes with streamed weights and
room for the usual 2,048-row pass. Other configurations, including Neural
Engine split setup, keep the full pass. The engine still prepares pipelines
for the full chunk and draft rebuild. Row classes, decode widths, composite
state restore, the memory audit and the serving command limit are unchanged.

Check `warmup.prefill_1024` on `GET /status` and the startup log
`Independent prefill warmup: 1024 rows`. A normal start continues to
report `warmup.prefill_2048`. Check readiness and the first uncached
response separately. A shorter startup does not reduce the work needed to
read a new prompt. Compare identical inputs and verify no extra pipelines
were created while serving before enabling this for another model.
