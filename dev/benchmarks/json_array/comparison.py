"""Admit two local JSON64 measurements to a same-Mac comparison.

This checks provenance and sample eligibility. It does not calculate a speed
verdict or rank measurements from different Macs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dev.benchmarks.comparability import (
    canonical_digest,
    compare_fields,
    sha256_evidence,
)
from dev.benchmarks.json_array import benchmark

HOST_FIELDS = (
    "model",
    "chip",
    "memory",
    "gpu",
    "macos",
    "power_source",
    "power_mode",
    "python",
)


def model_fields(run, profile, role, problems):
    model = profile.get(role) or {}
    verified = run.get(f"{role}_verified") or {}
    weights = verified.get("weights")
    metadata = verified.get("metadata")
    if not weights or not metadata or not model.get("weights"):
        problems.append(f"INSUFFICIENT {role}: missing verified files")
        return None
    if weights != model["weights"]:
        problems.append(f"MISMATCH {role}: verified weights differ from profile")
        return None
    expected = {entry["file"] for entry in model.get("metadata", [])}
    actual = {entry["file"]: entry["sha256"] for entry in metadata}
    if (
        not expected
        or not expected <= actual.keys()
        or any(not sha256_evidence(actual[name]) for name in expected)
    ):
        problems.append(f"INSUFFICIENT {role}: missing verified metadata")
        return None
    return {
        "repository": model.get("repository"),
        "revision": model.get("revision"),
        "files": canonical_digest(
            {
                "weights": weights,
                "metadata": {name: actual[name] for name in sorted(expected)},
            }
        ),
    }


def thermal_evidence(trials):
    if not isinstance(trials, list) or not trials:
        return "unknown"
    states = [
        row.get("thermal_state") if isinstance(row, dict) else None for row in trials
    ]
    if any(state in ("fair", "serious", "critical") for state in states):
        return "non_nominal"
    return "nominal" if all(state == "nominal" for state in states) else "unknown"


def evidence(run, attempts, group):
    """Re-evaluate the actual replies rather than trust the saved summary."""
    problems = []
    profile = run.get("profile") or {}
    host = run.get("host_before") or {}
    trial_records = run.get("trial_records") or []
    machine_id = sha256_evidence(host.get("machine_id"))
    host_config = {key: host.get(key) for key in HOST_FIELDS}
    if any(value is None for value in host_config.values()):
        problems.append("INSUFFICIENT host configuration")
    for current in [
        run.get("host_after") or {},
        *[row.get("host_before") or {} for row in trial_records],
    ]:
        if any(current.get(key) != host.get(key) for key in HOST_FIELDS):
            problems.append("MISMATCH host configuration changed during run")
            break
        if machine_id and current.get("machine_id") != machine_id:
            problems.append("MISMATCH machine identity changed during run")
            break
        if current.get("memory_pressure") != "1":
            problems.append("INSUFFICIENT normal memory-pressure evidence")
            break
    release = profile.get("release") or {}
    if not (
        run.get("server_source_matches_release") is True
        and run.get("engine_sha256") == release.get("engine_sha256")
        and run.get("metallib_sha256") == release.get("metallib_sha256")
        and release.get("build_id")
    ):
        problems.append("INSUFFICIENT engine identity or release verification")
    if not trial_records or any(
        row.get("server_exit") != 0 or row.get("build_id") != release.get("build_id")
        for row in trial_records
    ):
        problems.append("INSUFFICIENT completed, identity-verified server trials")
    thermal = thermal_evidence(trial_records)
    if thermal == "non_nominal":
        problems.append("MISMATCH non-nominal thermal state")
    elif thermal == "unknown":
        problems.append("INSUFFICIENT trial thermal state")

    request = run.get("request")
    request_sha = sha256_evidence(run.get("request_sha256"))
    if (
        not request_sha
        or request_sha != profile.get("request_sha256")
        or not isinstance(request, dict)
    ):
        problems.append("INSUFFICIENT versioned request identity")
        request = None
    elif request.get("stream") is not False:
        problems.append("MISMATCH request streaming mode")

    group_rows = [row for row in attempts if row.get("phase") == group]
    trial_ids = [row.get("trial") for row in trial_records]
    attempt_ids = [row.get("trial") for row in group_rows]
    if (
        len(set(trial_ids)) != len(trial_ids)
        or set(trial_ids) != set(attempt_ids)
        or len(attempt_ids) != len(trial_ids)
    ):
        problems.append("INSUFFICIENT unique corresponding trial attempts")
    cache_dirs = {row.get("trial"): row.get("cache") for row in trial_records}
    if (
        not all(cache_dirs.values())
        or len(set(cache_dirs.values())) != len(trial_records)
        or any(
            row.get("cache_dir") != cache_dirs.get(row.get("trial"))
            for row in group_rows
        )
    ):
        problems.append("INSUFFICIENT separate cache directories for trials")
    try:
        counter = benchmark.profile_prompt_n_kind(profile)
    except (KeyError, TypeError, ValueError):
        problems.append("MISMATCH engine and prompt_n profile")
        counter = None
    # A cold response alone cannot distinguish the two timing contracts.
    # Check the whole run before admitting even a cold-only comparison.
    for attempt in attempts:
        observed = benchmark.evaluate(attempt.get("response"), attempt.get("phase"))[
            "prompt_n_kind"
        ]
        if observed in ("total", "processed") and observed != counter:
            problems.append("MISMATCH prompt_n contract within run")
            break
    eligible = []
    for row in group_rows:
        checked = benchmark.evaluate(row.get("response"), group, prompt_n_kind=counter)
        if (
            checked["correct"]
            and checked["cache_class"] == group
            and checked["decode_tok_s"] is not None
        ):
            eligible.append(checked)
    if len(eligible) < 5:
        problems.append(f"INSUFFICIENT {group} valid samples: {len(eligible)}/5")
    if len(eligible) != len(group_rows):
        problems.append(f"MISMATCH {group} contains failed or ineligible attempts")

    fields = {
        "machine_id": machine_id,
        "host_configuration": host_config,
        "workload": profile.get("workload"),
        "profile_id": profile.get("id"),
        "request_sha256": request_sha,
        "request": request,
        "target": model_fields(run, profile, "target", problems),
        "draft": model_fields(run, profile, "draft", problems),
        "engine": release.get("build_id"),
        "release_tag": release.get("tag"),
        "prompt_n_kind": counter,
        "engine_sha256": sha256_evidence(run.get("engine_sha256")),
        "metallib_sha256": sha256_evidence(run.get("metallib_sha256")),
        "server_args": profile.get("server_args"),
        "environment": profile.get("environment"),
        "concurrency": profile.get("concurrency"),
        "requested_pairs": run.get("requested_pairs"),
        "vision": profile.get("vision"),
        "quantization": profile.get("quantization"),
        "cache_group": group,
        "observed_cache_counts": sorted(
            (r["cached_tokens"], r["prompt_tokens"], r["processed_tokens"])
            for r in eligible
        )
        if eligible
        else None,
        "completion_token_counts": sorted(r["predicted_n"] for r in eligible)
        if eligible
        else None,
    }
    return fields, problems, len(eligible)


def compare(a, a_attempts, a_group, b, b_attempts, b_group):
    left, left_problems, left_count = evidence(a, a_attempts, a_group)
    right, right_problems, right_count = evidence(b, b_attempts, b_group)
    problems, _ = compare_fields([left, right], ["A", "B"], ((0,), (1,)))
    problems.extend(f"A: {problem}" for problem in left_problems)
    problems.extend(f"B: {problem}" for problem in right_problems)
    return {
        "comparable": not problems,
        "problems": problems,
        "valid_samples": {"A": left_count, "B": right_count},
    }


def read_run(directory: Path):
    metadata = benchmark.read_json(directory / "run.json")
    attempts = [
        json.loads(line)
        for line in (directory / "attempts.jsonl").read_text().splitlines()
        if line
    ]
    return metadata, attempts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--group-a", choices=("cold", "warm"), default="cold")
    parser.add_argument("--group-b", choices=("cold", "warm"), default="cold")
    args = parser.parse_args(argv)
    try:
        a, ar = read_run(args.a)
        b, br = read_run(args.b)
    except (OSError, ValueError):
        print(
            json.dumps(
                {
                    "comparable": False,
                    "problems": ["INSUFFICIENT readable run metadata and attempts"],
                }
            )
        )
        return 1
    try:
        result = compare(a, ar, args.group_a, b, br, args.group_b)
    except (KeyError, TypeError, ValueError, AttributeError):
        result = {
            "comparable": False,
            "problems": ["INSUFFICIENT malformed comparison fields"],
        }
    print(json.dumps(result, indent=2))
    return int(not result["comparable"])


if __name__ == "__main__":
    raise SystemExit(main())
