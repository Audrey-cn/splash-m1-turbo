"""Versioned, sequential JSON64 benchmark for a local Splash server."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import signal
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
if not __package__:
    sys.path.insert(0, str(TREE))

from dev.benchmarks.comparability import machine_identity  # noqa: E402

API_KEY = "splash-json64-local"
EXPECTED = list(range(1, 65))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    Path(path).write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_response(response):
    """Validate the completed API response, including its finish reason."""
    if not isinstance(response, dict):
        return "response is not a JSON object"
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        return "expected exactly one choice"
    choice = choices[0]
    if not isinstance(choice, dict) or choice.get("finish_reason") != "stop":
        return "completion did not stop normally"
    message = choice.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        return "missing textual completion"
    try:
        values = json.loads(content)
    except ValueError:
        return "completion is not a JSON array"
    if not isinstance(values, list) or any(type(value) is not int for value in values):
        return "expected only JSON integers"
    if values != EXPECTED:
        return "expected integers 1 through 64 exactly once, in order"
    return None


def nonnegative_int(value):
    return type(value) is int and value >= 0


def positive_rate(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def profile_prompt_n_kind(profile):
    """Declare the counter contract before scoring a run, independent of its replies."""
    tag = profile["release"]["tag"]
    if not isinstance(tag, str) or not tag:
        raise ValueError("missing release tag")
    version = tag.removeprefix("v").split("-", 1)[0].split(".")
    family = version[:2]
    kind = profile.get("prompt_n_kind", "total")
    if kind not in ("total", "processed"):
        raise ValueError("profile must pin total or processed prompt_n")
    if profile.get("workload") in ("json64-v1", "json64-schema-v1") or profile.get(
        "id"
    ) in (
        "qwen4-json64-mlx4-dflash2-streamed-v1",
        "qwen4-json64-schema-mlx4-dflash2-streamed-v1",
    ):
        if tag != "v1.8.0-m1-turbo" or kind != "total":
            raise ValueError("the public v1 workloads require their 1.8 engine")
    if kind == "processed" and not (profile.get("id") and profile.get("workload")):
        raise ValueError("processed timings require a separate workload and profile")
    if (family == ["1", "8"] and kind != "total") or (
        family == ["1", "9"] and kind != "processed"
    ):
        raise ValueError("profile prompt_n contract conflicts with the engine release")
    return kind


def _prompt_counts(response, raw, cached, kind):
    if not nonnegative_int(raw) or not nonnegative_int(cached):
        raise ValueError("missing or invalid prompt_n/cache_n")
    usage = response.get("usage", {})
    metrics = response.get("metrics", {})
    if not isinstance(usage, dict) or not isinstance(metrics, dict):
        raise ValueError("invalid usage or metrics")
    # Older timing-only fixtures are supported on the original v1 path.
    # A new interpretation always requires an independent prompt total.
    if "usage" not in response and kind == "total":
        total = raw
    else:
        total = usage.get("prompt_tokens")
    if not nonnegative_int(total) or not total or cached > total:
        raise ValueError("missing or invalid independent prompt total")
    processed = total - cached
    if "total_tokens" in usage:
        completion, combined = usage.get("completion_tokens"), usage["total_tokens"]
        if not (
            nonnegative_int(completion)
            and nonnegative_int(combined)
            and total + completion == combined
        ):
            raise ValueError("conflicting usage token totals")
    for container, section, field, expected in (
        (usage, "prompt_tokens_details", "cached_tokens", cached),
        (metrics, "cache", "matched_tokens", cached),
        (metrics, "prefill", "tokens", processed),
    ):
        if section in container:
            record = container[section]
            value = record.get(field) if isinstance(record, dict) else None
            if not nonnegative_int(value) or value != expected:
                raise ValueError(f"missing or conflicting {section}.{field}")
    if raw not in (total, processed):
        raise ValueError("prompt_n disagrees with both total and processed counts")
    observed = "same" if not cached else "total" if raw == total else "processed"
    if kind != "auto" and observed not in ("same", kind):
        raise ValueError("prompt_n disagrees with the declared counter contract")
    return total, processed, observed


def evaluate(response, phase, *, prompt_n_kind=None):
    """Infer counts from usage, retaining the 1.8 fallback for timing-only v1 data."""
    error = check_response(response)
    data = response if isinstance(response, dict) else {}
    timings = data.get("timings")
    if not isinstance(timings, dict):
        timings = {}
    cached, prompt = timings.get("cache_n"), timings.get("prompt_n")
    if prompt_n_kind is None:
        prompt_n_kind = "auto" if "usage" in data or "metrics" in data else "total"
    if prompt_n_kind not in ("total", "processed", "auto"):
        raise ValueError("invalid prompt_n contract")
    cache_class = "unknown"
    count_error = None
    try:
        total, processed, observed = _prompt_counts(data, prompt, cached, prompt_n_kind)
    except ValueError as exc:
        total = processed = None
        observed = "unknown"
        count_error = str(exc)
    else:
        if phase == "cold":
            cache_class = "cold" if cached == 0 else "unexpected-cache"
        elif phase == "warm":
            cache_class = "warm" if cached > 0 else "uncached-repeat"
    rate = timings.get("predicted_per_second")
    predicted_count = timings.get("predicted_n")
    predicted_ms = timings.get("predicted_ms")
    usable_rate = (
        positive_rate(rate)
        and nonnegative_int(predicted_count)
        and predicted_count > 0
        and positive_rate(predicted_ms)
    )
    return {
        "correct": error is None,
        "error": error,
        "cache_class": cache_class,
        "cache_n": cached,
        "prompt_n": prompt,
        "prompt_n_kind": observed,
        "prompt_count_error": count_error,
        "prompt_tokens": total,
        "cached_tokens": cached if total is not None else None,
        "processed_tokens": processed,
        "predicted_n": predicted_count,
        "predicted_ms": predicted_ms,
        "prompt_ms": timings.get("prompt_ms"),
        "decode_tok_s": rate if usable_rate else None,
    }


def summarize(records, minimum=5):
    kinds = {r.get("prompt_n_kind") for r in records} & {"total", "processed"}
    if len(kinds) > 1:
        raise ValueError("mixed prompt_n contracts require separate runs")
    groups = {}
    for group in ("cold", "warm"):
        matching = [r for r in records if r.get("cache_class") == group]
        valid = [r for r in matching if r.get("correct")]
        rates = [
            r["decode_tok_s"] for r in valid if positive_rate(r.get("decode_tok_s"))
        ]
        groups[group] = {
            "observed": len(matching),
            "correct": len(valid),
            "rates_available": len(rates),
            "rates_unavailable": len(valid) - len(rates),
            "median_tok_s": statistics.median(rates) if rates else None,
            "min_tok_s": min(rates) if rates else None,
            "max_tok_s": max(rates) if rates else None,
        }
    return {
        "total_attempts": len(records),
        "incorrect_or_failed": sum(not r.get("correct") for r in records),
        "uncached_repeats": sum(
            r.get("cache_class") == "uncached-repeat" for r in records
        ),
        "unexpected_or_unknown_cache": sum(
            r.get("cache_class") in ("unknown", "unexpected-cache") for r in records
        ),
        "minimum_valid_rate_samples_per_group": minimum,
        "groups": groups,
        "sample_requirement_met": all(
            group["rates_available"] >= minimum for group in groups.values()
        ),
    }


def verify_model(root, definition):
    actual = {path.relative_to(root).as_posix() for path in root.glob("*.safetensors")}
    expected = {entry["file"] for entry in definition["weights"]}
    if actual != expected:
        raise ValueError(f"weight files differ for {definition['repository']}")
    fingerprints = []
    for entry in definition["weights"]:
        path = root / entry["file"]
        if path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"weight verification failed: {entry['file']}")
        fingerprints.append(entry)
    # Also identify the configuration and tokenizer files actually consumed.
    metadata = []
    for entry in definition.get("metadata", []):
        path = root / entry["file"]
        content = path.read_bytes()
        if len(content) != entry["bytes"]:
            raise ValueError(f"metadata size verification failed: {entry['file']}")
        if "sha256" in entry:
            actual = hashlib.sha256(content).hexdigest()
            expected = entry["sha256"]
        else:
            prefix = f"blob {len(content)}\0".encode()
            actual = hashlib.sha1(prefix + content).hexdigest()
            expected = entry["git_blob_sha1"]
        if actual != expected:
            raise ValueError(f"metadata verification failed: {entry['file']}")
    for path in sorted(root.iterdir()):
        if path.is_file() and path.suffix in (".json", ".jinja", ".txt"):
            metadata.append({"file": path.name, "sha256": sha256(path)})
    if not (root / "config.json").is_file():
        raise ValueError(f"missing config.json for {definition['repository']}")
    return {"weights": fingerprints, "metadata": metadata}


def http_json(port, path, payload=None, timeout=15):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        }
        connection.request(
            "POST" if payload is not None else "GET",
            path,
            body=json.dumps(payload).encode() if payload is not None else None,
            headers=headers,
        )
        response = connection.getresponse()
        raw = response.read().decode("utf-8", errors="replace")
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {raw[:1000]}")
        return json.loads(raw)
    finally:
        connection.close()


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def host_info():
    def command(*args):
        try:
            return subprocess.check_output(args, text=True, timeout=20).strip()
        except (OSError, subprocess.SubprocessError):
            return None

    # Only allowlisted hardware/environment properties, no serial or UUID.
    report = command(
        "system_profiler", "SPHardwareDataType", "SPDisplaysDataType", "-json"
    )
    hardware = json.loads(report) if report else {}
    cpu = next(iter(hardware.get("SPHardwareDataType", [])), {})
    gpus = hardware.get("SPDisplaysDataType", [])
    cpu_samples = (command("ps", "-Ao", "%cpu=") or "").split()
    cpu_percent = sorted(
        (
            float(sample)
            for sample in cpu_samples
            if sample.replace(".", "", 1).isdigit()
        ),
        reverse=True,
    )
    return {
        "machine_id": machine_identity(),
        "model": cpu.get("machine_model"),
        "chip": cpu.get("chip_type"),
        "memory": cpu.get("physical_memory"),
        "gpu": [
            {key: gpu.get(key) for key in ("sppci_model", "sppci_cores")}
            for gpu in gpus
        ],
        "macos": command("sw_vers"),
        "power_source": (command("pmset", "-g", "batt") or "").splitlines()[:1],
        "power_mode": [
            line.strip()
            for line in (command("pmset", "-g", "custom") or "").splitlines()
            if "powermode" in line or "Power:" in line
        ],
        "swap": command("sysctl", "-n", "vm.swapusage"),
        "busiest_process_cpu_percent": cpu_percent[:5],
        "memory_pressure": command(
            "sysctl", "-n", "kern.memorystatus_vm_pressure_level"
        ),
        "python": sys.version.split()[0],
        "xcode": command("xcodebuild", "-version"),
    }


def wait_ready(process, port, timeout):
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        if process.poll() is not None:
            raise RuntimeError(f"server exited {process.returncode} before ready")
        try:
            http_json(port, "/ready", timeout=5)
            status = http_json(port, "/status", timeout=5)
            pid = status.get("instance", {}).get("pid")
            if type(pid) is not int or os.getpgid(pid) != process.pid:
                raise RuntimeError(
                    "status PID does not belong to the server started for this trial"
                )
            build_id = status.get("identity", {}).get("cache", {}).get("build_id")
            if not build_id:
                raise RuntimeError("server did not report its build identity")
            return {
                "startup_s": time.monotonic() - start,
                "build_id": build_id,
                "thermal_state": status.get("thermal_state"),
            }
        except (OSError, http.client.HTTPException, ValueError):
            time.sleep(1)
        except RuntimeError as error:
            if str(error).startswith("HTTP "):
                time.sleep(1)
            else:
                raise
    raise TimeoutError("server did not become ready")


def stop_server(process):
    """Signal only the subprocess group created for this trial."""
    for sent, timeout in (
        (signal.SIGINT, 30),
        (signal.SIGTERM, 15),
        (signal.SIGKILL, 10),
    ):
        if process.poll() is not None:
            break
        try:
            os.killpg(process.pid, sent)
        except ProcessLookupError:
            return process.poll()
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            continue
    return process.poll()


def run(args):
    profile = read_json(args.profile)
    counter = profile_prompt_n_kind(profile)
    request_file = args.request.resolve()
    request = read_json(request_file)
    request_digest = sha256(request_file)
    if request_digest != profile["request_sha256"]:
        raise ValueError("request does not match the versioned profile")
    if request.get("stream"):
        raise ValueError("this workload requires the versioned non-streaming request")
    out = args.output.resolve()
    target, draft = args.target.resolve(), args.draft.resolve()
    if any(out == root or root in out.parents for root in (target, draft)):
        raise ValueError("output cannot be stored in a model directory")
    out.mkdir(parents=True, exist_ok=False)
    counts = args.pairs if args.pairs is not None else profile["cache_trials"]
    engine = TREE / "build" / "splash"
    metallib = TREE / "build" / "splash.metallib"
    source_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=TREE, text=True
    ).strip()
    metadata = {
        "profile": profile,
        "request": request,
        "request_sha256": request_digest,
        "requested_pairs": counts,
        "source_commit": source_commit,
        "host_before": host_info(),
        "engine_sha256": sha256(engine),
        "metallib_sha256": sha256(metallib),
        "trial_records": [],
    }
    write_json(out / "run.json", metadata)
    records = []
    try:
        subprocess.run(
            [
                "git",
                "diff",
                "--quiet",
                profile["release"]["commit"],
                "--",
                "runtime",
                "server",
                "install",
                "Makefile",
            ],
            cwd=TREE,
            check=True,
        )
        metadata["server_source_matches_release"] = True
        if metadata["engine_sha256"] != profile["release"]["engine_sha256"]:
            raise ValueError("engine is not the pinned release binary")
        if metadata["metallib_sha256"] != profile["release"]["metallib_sha256"]:
            raise ValueError("metallib is not the pinned release library")
        metadata["target_verified"] = verify_model(target, profile["target"])
        metadata["draft_verified"] = verify_model(draft, profile["draft"])
        write_json(out / "run.json", metadata)
        environment = {**os.environ, **profile["environment"]}
        for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            environment.pop(key, None)
        environment.update(
            HF_HUB_OFFLINE="1",
            HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            SPLASH_DATA_DIR=str(out / "splash-data"),
        )
        # Use the checkout's own offline installer to assemble the verified
        # local weights, then start its server with the pinned release engine.
        with (out / "prepare.log").open("w") as log:
            prepared = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "install.local",
                    "--models",
                    str(out / "assembled"),
                    "--language-only",
                    "--draft-model",
                    str(draft),
                    str(target),
                ],
                cwd=TREE,
                env=environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=log,
                check=True,
            )
        model_root = Path(prepared.stdout.strip()).resolve()
        if out not in model_root.parents or not model_root.is_dir():
            raise RuntimeError("installer did not return an isolated model directory")
        build_id = None
        for index in range(1, counts + 1):
            port = free_port()
            cache = out / f"cache-{index:02d}"
            cache.mkdir()
            trial = {"trial": index, "cache": cache.name, "host_before": host_info()}
            metadata["trial_records"].append(trial)
            command = [
                sys.executable,
                "-m",
                "server.server",
                str(model_root),
                "--model",
                profile["target"]["repository"],
                "--binary",
                str(engine),
                "--served-model-name",
                request["model"],
                "--announce-served-name",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--api-key",
                API_KEY,
                "--no-webui",
                "--cache-dir",
                str(cache),
                *profile["server_args"],
            ]
            with (out / f"server-{index:02d}.log").open("w") as log:
                process = subprocess.Popen(
                    command,
                    cwd=TREE,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    trial.update(wait_ready(process, port, args.ready_timeout))
                    if trial["build_id"] != profile["release"]["build_id"]:
                        raise RuntimeError(
                            "server build does not match the pinned release"
                        )
                    if build_id is None:
                        build_id = trial["build_id"]
                    elif build_id != trial["build_id"]:
                        raise RuntimeError("server build changed between trials")
                    for phase in ("cold", "warm"):
                        record = {
                            "trial": index,
                            "phase": phase,
                            "cache_dir": cache.name,
                        }
                        start = time.monotonic()
                        try:
                            response = http_json(
                                port,
                                "/v1/chat/completions",
                                request,
                                args.request_timeout,
                            )
                            record["response"] = response
                            record.update(
                                evaluate(response, phase, prompt_n_kind=counter)
                            )
                        except (
                            RuntimeError,
                            ValueError,
                            OSError,
                            http.client.HTTPException,
                        ) as error:
                            record.update(
                                correct=False, cache_class="unknown", error=str(error)
                            )
                        record["client_elapsed_s"] = time.monotonic() - start
                        records.append(record)
                        with (out / "attempts.jsonl").open("a") as attempts:
                            attempts.write(json.dumps(record, allow_nan=False) + "\n")
                        print(
                            f"trial {index} {phase}: {record.get('cache_class')} "
                            f"correct={record.get('correct')} tok/s={record.get('decode_tok_s')}",
                            flush=True,
                        )
                        if "response" not in record:
                            # The request might still be active. Restart before
                            # the next cold attempt instead of issuing another.
                            break
                except (RuntimeError, OSError) as error:
                    trial["error"] = str(error)
                    raise
                finally:
                    trial["server_exit"] = stop_server(process)
                    write_json(out / "run.json", metadata)
        return (
            0
            if summarize(records, profile["min_valid_each"])["sample_requirement_met"]
            else 1
        )
    finally:
        metadata["host_after"] = host_info()
        write_json(out / "run.json", metadata)
        write_json(out / "summary.json", summarize(records, profile["min_valid_each"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "check", help="validate a saved response without a model"
    )
    check.add_argument("response", type=Path)
    summary = commands.add_parser("summarize")
    summary.add_argument("attempts", type=Path)
    summary.add_argument(
        "--prompt-n-kind",
        choices=("total", "processed", "auto"),
        default="total",
        help="total for pinned v1, processed for 1.9, auto for offline diagnosis",
    )
    summary.add_argument(
        "--show-counts",
        action="store_true",
        help="include per-response counter evidence",
    )
    bench = commands.add_parser("run")
    bench.add_argument("--profile", type=Path, default=HERE / "profile.json")
    bench.add_argument("--request", type=Path, default=HERE / "request.json")
    bench.add_argument("--target", type=Path, required=True)
    bench.add_argument("--draft", type=Path, required=True)
    bench.add_argument("--output", type=Path, required=True)
    bench.add_argument("--pairs", type=int, help="override only for a labelled pilot")
    bench.add_argument("--ready-timeout", type=int, default=900)
    bench.add_argument("--request-timeout", type=int, default=300)
    args = parser.parse_args()
    if args.command == "check":
        error = check_response(read_json(args.response))
        print(error or "PASS: exact JSON array 1..64")
        return int(error is not None)
    if args.command == "summarize":
        records = []
        with args.attempts.open(encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                saved = json.loads(line)
                phase = saved.get("phase")
                checked = evaluate(
                    saved.get("response"), phase, prompt_n_kind=args.prompt_n_kind
                )
                records.append({"trial": saved.get("trial"), "phase": phase, **checked})
        try:
            result = summarize(records)
        except ValueError as exc:
            parser.error(str(exc))
        if args.show_counts:
            fields = (
                "trial",
                "phase",
                "prompt_n",
                "cache_n",
                "prompt_n_kind",
                "prompt_tokens",
                "cached_tokens",
                "processed_tokens",
                "prompt_count_error",
                "cache_class",
            )
            result["counts"] = [{k: r[k] for k in fields} for r in records]
        print(json.dumps(result, indent=2))
        return 0
    if args.pairs is not None and args.pairs < 1:
        parser.error("--pairs must be positive")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
