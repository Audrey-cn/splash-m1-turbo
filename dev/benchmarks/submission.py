"""Export a local benchmark as an inspectable, privacy-safe JSON summary."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import statistics
import sys
from pathlib import Path

from dev.benchmarks.json_array import benchmark, comparison
from dev.benchmarks.serving import check

VERSION = 1
WORKLOADS = ("json64-v1", "json64-schema-v1")
SERVING = ("churn", "ttft", "serve1", "warm", "agent", "edit")
SCHEMA = Path(__file__).with_name("submission.schema.json")
GROUPS = ("cold", "warm", "unknown")
NUMBER_LIMIT = 10**12


class LocalArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        # Argument values may themselves contain private paths or credentials.
        self.exit(2, "ERROR: invalid arguments. See --help.\n")


def mapping(value):
    return value if isinstance(value, dict) else {}


def number(value):
    if type(value) in (int, float) and 0 <= value <= NUMBER_LIMIT:
        return value
    return None


def integer(value, upper=NUMBER_LIMIT):
    return value if type(value) is int and 0 <= value <= upper else None


def digits(value, upper=NUMBER_LIMIT):
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,12}", value):
        value = int(value)
    return integer(value, upper)


def pattern(value, expression):
    return value if isinstance(value, str) and re.fullmatch(expression, value) else None


def choice(value, allowed):
    return value if isinstance(value, str) and value in allowed else None


def boolean(value):
    return value if type(value) is bool else None


def digest(value, length=64):
    return pattern(value, r"[a-f0-9]{" + str(length) + "}")


def positive(value):
    value = number(value)
    return value if value is not None and value > 0 else None


def public_hardware(host, environment):
    chip = pattern(host.get("chip"), r"Apple M[1-9][0-9]?(?: (?:Pro|Max|Ultra))?")
    memory = pattern(host.get("memory"), r"[1-9][0-9]{0,3} GB")
    gpus = host.get("gpu")
    cores = None
    if isinstance(gpus, list) and len(gpus) == 1:
        cores = digits(mapping(gpus[0]).get("sppci_cores"), 256)
    os_info = host.get("macos")
    version = build = None
    if isinstance(os_info, str):
        for line in os_info.splitlines():
            if line.startswith("ProductVersion:"):
                version = pattern(
                    line.split(":", 1)[1].strip(), r"[0-9]{1,3}(?:\.[0-9]{1,3}){1,2}"
                )
            elif line.startswith("BuildVersion:"):
                build = pattern(
                    line.split(":", 1)[1].strip(), r"[0-9]{1,3}[A-Z][0-9]{1,6}[a-z]?"
                )
    source = host.get("power_source", environment.get("power_source"))
    if isinstance(source, list) and len(source) == 1:
        source = source[0]
    source = (
        {
            "Now drawing from 'AC Power'": "ac",
            "Now drawing from 'Battery Power'": "battery",
        }.get(source)
        if isinstance(source, str)
        else None
    )
    mode = None
    section = None
    power = host.get("power_mode", environment.get("power_settings"))
    if isinstance(power, list):
        for line in power:
            if not isinstance(line, str):
                continue
            if line in ("AC Power:", "Battery Power:"):
                section = "ac" if line == "AC Power:" else "battery"
            elif source and section == source:
                match = re.fullmatch(r"powermode\s+([0-3])", line.strip())
                if match:
                    mode = int(match[1])
    return {
        "chip": chip,
        "gpu_cores": cores or None,
        "memory_gib": int(memory.split()[0])
        if memory and int(memory.split()[0]) <= 4096
        else None,
        "macos_version": version,
        "macos_build": build,
        "power_source": source,
        "power_mode": mode,
    }


def option_values(raw):
    """Extract only explicitly understood option values; never export tokens."""
    try:
        tokens = shlex.split(raw) if isinstance(raw, str) else raw
    except ValueError:
        return {}
    if not isinstance(tokens, list) or any(not isinstance(t, str) for t in tokens):
        return {}
    values = {}
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.startswith("--"):
            name, sep, value = token.partition("=")
            if not sep:
                value = True
                if index + 1 < len(tokens) and not tokens[index + 1].startswith("--"):
                    index += 1
                    value = tokens[index]
            values[name] = value if name not in values else None
        index += 1
    return values


def size_bytes(value):
    match = (
        re.fullmatch(r"([1-9][0-9]{0,5})([KMG])", value)
        if isinstance(value, str)
        else None
    )
    if not match:
        return None
    return integer(int(match[1]) * 1024 ** ("KMG".index(match[2]) + 1))


def context(value):
    if isinstance(value, str) and re.fullmatch(r"[1-9][0-9]{0,6}[KM]?", value):
        scale = {"K": 1024, "M": 1000000}.get(value[-1], 1)
        count = int(value[:-1] if scale != 1 else value) * scale
        return integer(count, 1048576)
    return None


def settings(profile, args, environment, language_only=None):
    opts = option_values(args)
    env = mapping(environment)
    quant = (
        {
            "MLX 4-bit target; published BF16 DFlash2 draft": "mlx_affine_4bit",
        }.get(profile.get("quantization"))
        if isinstance(profile.get("quantization"), str)
        else None
    )
    vision = boolean(profile.get("vision"))
    if vision is None and type(language_only) is bool:
        vision = not language_only
    n = integer(profile.get("concurrency"), 256)
    if n is None:
        n = digits(opts.get("--max-concurrent-requests"), 256)
    ane = env.get("SPLASH_ANE_MIXER")
    return {
        "quantization": quant,
        "context_tokens": context(opts.get("--max-context")),
        "kv_format": choice(opts.get("--kv-format"), ("nvfp4", "int8", "bf16")),
        "concurrency": n or None,
        "vision": vision,
        "ane_mixer": {"0": False, "1": True}.get(ane) if isinstance(ane, str) else None,
        "ane_split": digits(env.get("SPLASH_ANE_MIXER_SPLIT"), 64),
        "weights_mode": choice(opts.get("--weights"), ("auto", "original")),
        "activations": choice(opts.get("--activations"), ("auto", "bf16")),
        "cached_states": choice(opts.get("--cached-states"), ("int8", "bf16")),
        "verify_rows": choice(opts.get("--verify-rows"), ("auto", "all")),
        "persistent_cache": True if opts.get("--persistent-cache") is True else None,
        "ple_file_cache": choice(opts.get("--ple-file-cache"), ("on", "off")),
        "max_memory_bytes": size_bytes(opts.get("--max-memory")),
        "expert_memory_bytes": size_bytes(opts.get("--expert-memory")),
        "ple_memory_bytes": size_bytes(opts.get("--ple-memory")),
        "cache_limit_bytes": size_bytes(opts.get("--max-cache-disk")),
        "thinking_token_budget": digits(opts.get("--thinking-token-budget"), 1048576),
    }


def build_digest(value):
    return (
        digest(value[4:])
        if isinstance(value, str) and value.startswith("src-")
        else None
    )


def engine_info(meta, release):
    result = {
        "version": pattern(
            release.get("tag"),
            r"v[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}(?:-m1(?:-turbo)?)?",
        ),
        "build_sha256": build_digest(release.get("build_id") or meta.get("build_id")),
        "binary_sha256": digest(meta.get("engine_sha256") or meta.get("binary_sha256")),
        "metallib_sha256": digest(meta.get("metallib_sha256")),
        "source_commit": digest(meta.get("source_commit") or meta.get("commit"), 40),
    }
    return result


def safe_json_models(run, profile):
    result = {}
    for role in ("target", "draft"):
        try:
            problems = []
            verified = comparison.model_fields(run, profile, role, problems)
        except (ValueError, TypeError, KeyError, AttributeError):
            verified = None
        result[f"{role}_sha256"] = digest(verified.get("files")) if verified else None
        result[f"{role}_revision"] = (
            digest(verified.get("revision"), 40) if verified else None
        )
    return result


def trial(index, phase, counts, times, correctness, failure, eligible=False):
    cache = "unknown"
    prompt, cached = counts["prompt_tokens"], counts["cached_tokens"]
    if prompt is not None and cached is not None and prompt > 0 and cached <= prompt:
        cache = "cold" if cached == 0 else "warm"
    return {
        "trial": index,
        "phase": phase,
        "observed_cache": cache,
        "correctness": correctness,
        "failure": failure,
        "eligible": eligible,
        **counts,
        **times,
    }


def json_trial(index, row):
    row = mapping(row)
    phase = choice(row.get("phase"), ("cold", "warm")) or "unknown"
    response = mapping(row.get("response"))
    timings = mapping(response.get("timings"))
    count_fields = {
        "prompt_tokens": "prompt_n",
        "cached_tokens": "cache_n",
        "completion_tokens": "predicted_n",
    }
    time_fields = {
        "prompt_ms": "prompt_ms",
        "decode_ms": "predicted_ms",
        "decode_tok_s": "predicted_per_second",
    }
    counts = {name: integer(timings.get(key)) for name, key in count_fields.items()}
    times = {name: number(timings.get(key)) for name, key in time_fields.items()}
    invalid = any(
        timings.get(key) is not None and counts[name] is None
        for name, key in count_fields.items()
    ) or any(
        timings.get(key) is not None and times[name] is None
        for name, key in time_fields.items()
    )
    elapsed = number(row.get("client_elapsed_s"))
    if row.get("client_elapsed_s") is not None and elapsed is None:
        invalid = True
    times["client_elapsed_ms"] = number(elapsed * 1000) if elapsed is not None else None
    if elapsed is not None and times["client_elapsed_ms"] is None:
        invalid = True
    times["client_ttft_ms"] = None
    times["decode_tok_s"] = positive(times["decode_tok_s"])
    correct = bool(response) and benchmark.check_response(response) is None
    # Use the same exact-response and observed-cache rules as the local benchmark.
    # The public v1 recipe pins total-input timings. Never publish a newer
    # processed-token count as the complete prompt length.
    assessed = (
        benchmark.evaluate(response, phase, prompt_n_kind="total")
        if not invalid
        else {}
    )
    counts["prompt_tokens"] = integer(assessed.get("prompt_tokens"))
    failure = None
    if not response:
        failure = "request_failed"
    elif not correct:
        failure = "incorrect_output"
    elif invalid:
        failure = "invalid_number"
    elif assessed.get("cache_class") != phase or phase == "unknown":
        failure = "cache_state_mismatch"
    elif not positive(assessed.get("decode_tok_s")):
        failure = "unavailable_rate"
    return trial(
        index,
        phase,
        counts,
        times,
        "correct" if correct else "incorrect" if response else "unknown",
        failure,
        failure is None,
    )


def serving_trial(index, row):
    row = mapping(row)
    kind = row.get("kind")
    warmup = kind == "warmup" or (kind == "warm" and row.get("discarded") is True)
    failed = kind in ("http_error", "unanswered", "round_failed")
    counts = {
        "prompt_tokens": integer(row.get("prompt")),
        "cached_tokens": integer(row.get("cached")),
        "completion_tokens": integer(row.get("out")),
    }
    ttft = number(row.get("ttft_ms"))
    if ttft is None:
        seconds = number(row.get("ttft"))
        ttft = number(seconds * 1000) if seconds is not None else None
    elapsed = number(row.get("total_ms"))
    if elapsed is None and kind == "done":
        start, end = number(row.get("start")), number(row.get("t"))
        if start is not None and end is not None and end >= start:
            elapsed = number((end - start) * 1000)
    rate = positive(row.get("decode_tps"))
    per_token = positive(row.get("decode_ms_per_token"))
    if rate is None and per_token is not None:
        rate = positive(1000 / per_token)
    times = {
        "prompt_ms": number(row.get("prompt_ms")),
        "decode_ms": None,
        "decode_tok_s": rate,
        "client_elapsed_ms": elapsed,
        "client_ttft_ms": ttft,
    }
    invalid = any(
        row.get(source) is not None and counts[key] is None
        for key, source in (
            ("prompt_tokens", "prompt"),
            ("cached_tokens", "cached"),
            ("completion_tokens", "out"),
        )
    ) or any(
        row.get(key) is not None and number(row[key]) is None
        for key in (
            "ttft_ms",
            "ttft",
            "total_ms",
            "decode_tps",
            "decode_ms_per_token",
            "prompt_ms",
            "start",
            "t",
        )
    )
    failure = (
        "request_failed"
        if failed
        else "invalid_number"
        if invalid
        else "warmup"
        if warmup
        else "unchecked_correctness"
    )
    return trial(
        index,
        "warmup" if warmup else "unknown",
        counts,
        times,
        "unknown" if failed else "unchecked",
        failure,
    )


def group_summary(trials):
    result = {}
    for group in GROUPS:
        rows = [
            t
            for t in trials
            if (t["phase"] if t["phase"] in ("cold", "warm") else t["observed_cache"])
            == group
        ]
        rates = [t["decode_tok_s"] for t in rows if t["eligible"]]
        result[group] = {
            "attempts": len(rows),
            "valid": len(rates),
            "warmups": sum(t["failure"] == "warmup" for t in rows),
            "unchecked": sum(t["failure"] == "unchecked_correctness" for t in rows),
            "failed_or_unavailable": sum(
                t["failure"] not in (None, "warmup", "unchecked_correctness")
                for t in rows
            ),
            "median_tok_s": statistics.median(rates) if rates else None,
            "min_tok_s": min(rates) if rates else None,
            "max_tok_s": max(rates) if rates else None,
        }
    return result


def known_recipe(run, profile):
    for suffix in ("", ".schema"):
        recipe = benchmark.read_json(benchmark.HERE / f"profile{suffix}.json")
        request = benchmark.read_json(benchmark.HERE / f"request{suffix}.json")
        if (
            profile == recipe
            and run.get("request") == request
            and run.get("request_sha256") == recipe["request_sha256"]
        ):
            return recipe
    return None


def workload_parameters(run, scenario):
    if scenario == "json64":
        return {"pairs": integer(run.get("requested_pairs"), 10000)}
    options = mapping(run.get("workload_options"))
    fields = {
        "churn": ("minutes", "base", "step", "order"),
        "ttft": ("levels", "rounds"),
        "serve1": ("sizes", "samples"),
        "warm": ("sizes", "trial"),
        "agent": ("conversations", "turns", "turn_tokens", "gap"),
        "edit": ("conversations", "turns", "turn_tokens", "gap"),
    }
    result = {"request_seconds": number(options.get("request_seconds"))}
    for field in fields.get(scenario, ()):
        value = options.get(field)
        if field in ("order", "levels", "sizes"):
            result[field] = (
                value
                if isinstance(value, list)
                and len(value) <= 256
                and all(integer(item, 1048576) is not None for item in value)
                else None
            )
        elif field in ("minutes", "gap"):
            result[field] = number(value)
        else:
            result[field] = integer(value, 1048576)
    return result


def make_summary(
    kind,
    workload,
    revision,
    parameters,
    engine,
    models,
    hardware,
    settings_,
    trials,
    verified_recipe,
    local_checks,
    device_evidence,
    complete,
    failure_kind=None,
    thermal_state="unknown",
):
    summary = {
        "schema_version": VERSION,
        "record_kind": "recorded",
        "benchmark_type": kind,
        "workload": workload,
        "workload_sha256": revision,
        "workload_parameters": parameters,
        "engine": engine,
        "models": models,
        "hardware": hardware,
        "settings": settings_,
        "run_status": "complete" if complete else "incomplete",
        "run_failure": None
        if complete
        else choice(failure_kind, ("server", "request", "client")) or "incomplete",
        "trials": trials,
        "groups": group_summary(trials),
    }
    missing = [
        name for name in ("workload", "workload_sha256") if summary[name] is None
    ]
    if not device_evidence:
        missing.append("local_device_evidence")
    for section in ("engine", "models", "hardware", "settings", "workload_parameters"):
        missing.extend(
            f"{section}.{name}" for name, val in summary[section].items() if val is None
        )
    eligible = [
        group
        for group in ("cold", "warm")
        if verified_recipe
        and complete
        and not missing
        and local_checks.get(group)
        and summary["groups"][group]["valid"] >= 5
    ]
    summary["review"] = {
        "public_recipe_verified": verified_recipe,
        "thermal_state": thermal_state,
        "local_evidence": {
            group: bool(local_checks.get(group)) for group in ("cold", "warm")
        },
        "missing_fields": sorted(missing),
        "eligible_groups_for_review": eligible,
        "manual_review_required": True,
    }
    return summary


def export_json64(run, attempts):
    run = mapping(run)
    profile = mapping(run.get("profile"))
    known = known_recipe(run, profile)
    trials = [json_trial(index, row) for index, row in enumerate(attempts, 1)]
    checks = {}
    for group in ("cold", "warm"):
        try:
            fields, problems, _ = comparison.evidence(run, attempts, group)
            checks[group] = not problems and bool(fields.get("machine_id"))
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
            checks[group] = False
    all_trials = run.get("trial_records")
    complete = (
        isinstance(all_trials, list)
        and bool(all_trials)
        and all(mapping(t).get("server_exit") == 0 for t in all_trials)
        and len(trials) == len(all_trials) * 2
    )
    return make_summary(
        "json64",
        choice(profile.get("workload"), WORKLOADS),
        digest(known["request_sha256"]) if known else None,
        workload_parameters(run, "json64"),
        engine_info(run, mapping(profile.get("release"))),
        safe_json_models(run, profile),
        public_hardware(mapping(run.get("host_before")), {}),
        settings(profile, profile.get("server_args"), profile.get("environment")),
        trials,
        known is not None,
        checks,
        bool(digest(mapping(run.get("host_before")).get("machine_id"))),
        complete,
        thermal_state=comparison.thermal_evidence(all_trials),
    )


def export_serving(run, events, complete):
    run = mapping(run)
    installed = mapping(run.get("installed_identity"))
    scenario = choice(run.get("scenario"), SERVING)
    kept = {
        "done",
        "request",
        "warm",
        "warmup",
        "http_error",
        "unanswered",
        "round_failed",
    }
    rows = [
        row
        for row in events
        if isinstance(mapping(row).get("kind"), str) and row["kind"] in kept
    ]
    return make_summary(
        "serving",
        f"serving-{scenario}" if scenario else None,
        digest(run.get("client_digest")),
        workload_parameters(run, scenario),
        engine_info(run, {}),
        {
            "target_sha256": digest(installed.get("target")),
            "draft_sha256": digest(installed.get("draft")),
            "target_revision": digest(installed.get("target_revision"), 40),
            "draft_revision": digest(installed.get("draft_revision"), 40),
        },
        public_hardware(
            mapping(run.get("public_hardware")), mapping(run.get("machine_evidence"))
        ),
        settings(
            {}, run.get("server_args"), run.get("runtime_env"), run.get("language_only")
        ),
        [serving_trial(index, row) for index, row in enumerate(rows, 1)],
        False,
        {},
        bool(digest(mapping(run.get("machine_evidence")).get("machine_id"))),
        complete,
        run.get("failure"),
    )


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def read_serving(directory, label):
    if not pattern(label, r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,99}"):
        raise ValueError("invalid label")
    meta_path = directory / f"{label}.meta.json"
    meta = benchmark.read_json(meta_path)
    files = check.run_files(directory, label, "events")
    events = [row for path in files for row in read_jsonl(path)]
    out = directory / f"{label}.out"
    complete = (
        out.is_file()
        and out.read_text().rstrip().endswith("DONE")
        and meta.get("complete") is True
    )
    return meta, events, complete


def summary_consistent(document):
    """Check the internal arithmetic after schema validation."""
    trials = document["trials"]
    if [row["trial"] for row in trials] != list(range(1, len(trials) + 1)):
        return False
    for row in trials:
        if not row["eligible"]:
            continue
        prompt = row["prompt_tokens"]
        cached = row["cached_tokens"]
        if (
            document["benchmark_type"] != "json64"
            or row["phase"] != row["observed_cache"]
            or prompt is None
            or cached is None
            or not 0 <= cached <= prompt
            or prompt == 0
            or row["observed_cache"] != ("cold" if cached == 0 else "warm")
            or not row["completion_tokens"]
            or not positive(row["decode_ms"])
        ):
            return False
    if group_summary(trials) != document["groups"]:
        return False
    review = document["review"]
    return all(
        document["record_kind"] == "recorded"
        and document["run_status"] == "complete"
        and review["public_recipe_verified"]
        and review.get("thermal_state", "nominal") == "nominal"
        and not review["missing_fields"]
        and review["local_evidence"][group]
        and document["groups"][group]["valid"] >= 5
        for group in review["eligible_groups_for_review"]
    )


def main(argv=None):
    parser = LocalArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="kind", required=True)
    for kind in ("json64", "serving"):
        export = commands.add_parser(kind)
        export.add_argument("directory", type=Path)
        if kind == "serving":
            export.add_argument("--label", required=True, help="Serving run label")
        export.add_argument("--output", type=Path, required=True)
    validate = commands.add_parser(
        "validate", help="validate a local summary against the versioned schema"
    )
    validate.add_argument("file", type=Path)
    args = parser.parse_args(argv)
    if args.kind == "validate":
        try:
            import jsonschema

            validator = jsonschema.Draft202012Validator(benchmark.read_json(SCHEMA))
            document = benchmark.read_json(args.file)
            # Python's JSON parser accepts NaN/Infinity; the exchange format doesn't.
            json.dumps(document, allow_nan=False)
            valid = validator.is_valid(document) and summary_consistent(document)
        except (ImportError, OSError, ValueError, TypeError, RecursionError):
            valid = False
        if not valid:
            print(
                "ERROR: summary validation failed or validator unavailable.",
                file=sys.stderr,
            )
            return 1
        print("PASS: summary matches the v1 schema and internal totals.")
        return 0
    try:
        if args.kind == "json64":
            run, attempts = comparison.read_run(args.directory)
            summary = export_json64(run, attempts)
        else:
            run, events, complete = read_serving(args.directory, args.label)
            summary = export_serving(run, events, complete)
        # Construct the complete JSON before creating a new file. Never overwrite
        # an existing destination or an input record.
        payload = json.dumps(summary, indent=2, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8") as output:
            output.write(payload)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
        RecursionError,
    ):
        print(
            "ERROR: unable to read, validate, or create a new summary.", file=sys.stderr
        )
        return 1
    print("Export created locally. Inspect the JSON before sharing it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
