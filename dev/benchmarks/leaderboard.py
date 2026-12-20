"""Generate a locally reviewed, workload-specific community leaderboard."""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import tempfile
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from dev.benchmarks import submission
from dev.benchmarks.comparability import canonical_digest

TEMPLATE = Path(__file__).with_name("leaderboard.html")
STATUSES = ("pending", "approved", "rejected", "withdrawn")
GROUPS = ("cold", "warm")
ID_PATTERN = r"[a-z0-9][a-z0-9_-]{0,63}"
FILE_PATTERN = r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,100}\.json"
CREDIT_PATTERN = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def valid_id(value):
    return isinstance(value, str) and re.fullmatch(ID_PATTERN, value) is not None


def valid_file(value):
    return isinstance(value, str) and re.fullmatch(FILE_PATTERN, value) is not None


def valid_credit(value):
    return value is None or (
        isinstance(value, str) and re.fullmatch(CREDIT_PATTERN, value) is not None
    )


def read_manifest(path, *, allow_new=False):
    if allow_new and not path.exists():
        return {"version": 1, "entries": []}
    data = read_json(path)
    if (
        not isinstance(data, dict)
        or set(data) != {"version", "entries"}
        or type(data["version"]) is not int
        or data["version"] != 1
        or not isinstance(data["entries"], list)
    ):
        raise ValueError("invalid review manifest")
    ids = set()
    for entry in data["entries"]:
        if (
            not isinstance(entry, dict)
            or set(entry) != {"id", "file", "sha256", "status", "credit", "replaces"}
            or not valid_id(entry.get("id"))
            or entry["id"] in ids
            or not valid_file(entry.get("file"))
            or entry.get("status") not in STATUSES
            or not valid_credit(entry.get("credit"))
            or (entry.get("replaces") is not None and not valid_id(entry["replaces"]))
            or (
                entry.get("sha256") is not None
                and not submission.digest(entry["sha256"])
            )
            or (entry["status"] == "approved" and not entry.get("sha256"))
        ):
            raise ValueError("invalid review entry")
        ids.add(entry["id"])
    for entry in data["entries"]:
        if entry["replaces"] is not None and (
            entry["replaces"] == entry["id"] or entry["replaces"] not in ids
        ):
            raise ValueError("invalid replacement reference")
    return data


def read_submission(directory, filename):
    """Read a single schema-valid public export, never a raw run directory."""
    if not valid_file(filename):
        return None, "invalid_file"
    try:
        import jsonschema
    except ImportError:
        raise RuntimeError("the project JSON Schema validator is required") from None
    path = directory / filename
    try:
        # Symlinks to private/raw records are not a submission input.
        if path.is_symlink() or not path.is_file():
            return None, "missing_file"
        document = read_json(path)
        json.dumps(document, allow_nan=False)
        validator = jsonschema.Draft202012Validator(read_json(submission.SCHEMA))
        if not validator.is_valid(document) or not submission.summary_consistent(
            document
        ):
            return None, "invalid_summary"
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
        RecursionError,
    ):
        return None, "invalid_summary"
    return document, None


def group_attempts(doc, phase):
    return [
        row
        for row in doc["trials"]
        if (row["phase"] if row["phase"] in GROUPS else row["observed_cache"]) == phase
    ]


def group_key(doc, phase, tokens):
    prompt, cached, completion = tokens
    # A source checkout's documentation commit does not change engine bytes.
    engine = {
        key: value for key, value in doc["engine"].items() if key != "source_commit"
    }
    return {
        "engine": engine,
        "workload": doc["workload"],
        "workload_sha256": doc["workload_sha256"],
        "models": doc["models"],
        "settings": doc["settings"],
        "cache": phase,
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "completion_tokens": completion,
    }


def candidate(doc, phase, entry):
    review = doc["review"]
    if review.get("thermal_state") != "nominal":
        return None, "thermal_evidence_required"
    if (
        doc["record_kind"] != "recorded"
        or doc["benchmark_type"] != "json64"
        or doc["workload"] not in submission.WORKLOADS
        or doc["run_status"] != "complete"
        or not review["public_recipe_verified"]
        or not review["local_evidence"][phase]
        or review["missing_fields"]
        or phase not in review["eligible_groups_for_review"]
    ):
        return None, "ineligible"
    engine_key = {
        key: value for key, value in doc["engine"].items() if key != "source_commit"
    }
    if (
        any(
            value is None
            for section in (engine_key, doc["models"], doc["hardware"], doc["settings"])
            for value in section.values()
        )
        or not doc["workload_sha256"]
    ):
        return None, "missing_comparison_fields"
    attempts = group_attempts(doc, phase)
    valid = [row for row in attempts if row["eligible"]]
    if len(valid) < 5:
        return None, "insufficient_samples"
    if any(
        row["correctness"] != "correct"
        or row["failure"] is not None
        or row["phase"] != phase
        or row["observed_cache"] != phase
        or submission.positive(row["decode_tok_s"]) is None
        for row in valid
    ):
        return None, "invalid_eligible_samples"
    counts = {
        (row["prompt_tokens"], row["cached_tokens"], row["completion_tokens"])
        for row in valid
    }
    if len(counts) != 1 or any(value is None for value in next(iter(counts))):
        return None, "mixed_token_counts"
    key = group_key(doc, phase, next(iter(counts)))
    group_id = canonical_digest(key)
    hardware_id = canonical_digest(doc["hardware"])
    # Trial numbers are labels, not measurement identity. Reordering or
    # renumbering identical measurements cannot create a second submission.
    fingerprints = [
        canonical_digest(
            {field: value for field, value in row.items() if field != "trial"}
        )
        for row in valid
    ]
    if len(set(fingerprints)) != len(fingerprints):
        return None, "duplicate_samples_within_run"
    return {
        "id": entry["id"],
        "credit": entry["credit"],
        "replaces": entry.get("replaces"),
        "group_id": group_id,
        "group": key,
        "config_id": hardware_id,
        "hardware": doc["hardware"],
        "attempts": attempts,
        "valid": valid,
        "sample_ids": fingerprints,
    }, None


def exact_stats(values):
    return {
        "median": statistics.median(values) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def displayed_rate(value):
    return Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def rank_candidates(candidates, withdrawn=()):
    """Aggregate reviewed repetitions by hardware configuration, then rank."""
    blocked = {}
    for item in withdrawn:
        revoked = blocked.setdefault(item["group_id"], {})
        revoked[item["id"]] = set(item["sample_ids"])
    used, groups, rejected = {}, {}, []
    for item in sorted(candidates, key=lambda x: (x["id"], x["group_id"])):
        key = item["group_id"]
        samples = set(item["sample_ids"])
        if any(
            samples & revoked
            for old_id, revoked in blocked.get(key, {}).items()
            if old_id != item.get("replaces")
        ):
            rejected.append((item["id"], item["group"]["cache"], "withdrawn_duplicate"))
            continue
        if samples & used.get(key, set()):
            rejected.append(
                (item["id"], item["group"]["cache"], "duplicate_submission")
            )
            continue
        used.setdefault(key, set()).update(samples)
        group = groups.setdefault(
            item["group_id"],
            {"id": item["group_id"], "key": item["group"], "configs": {}},
        )
        config = group["configs"].setdefault(
            item["config_id"],
            {
                "id": item["config_id"],
                "hardware": item["hardware"],
                "attempts": [],
                "valid": [],
                "sources": [],
            },
        )
        config["attempts"].extend(item["attempts"])
        config["valid"].extend(item["valid"])
        config["sources"].append(
            {
                "id": item["id"],
                "credit": item["credit"],
                "valid": len(item["valid"]),
                "attempts": len(item["attempts"]),
                "decode": exact_stats([r["decode_tok_s"] for r in item["valid"]]),
            }
        )
    result = []
    for group in sorted(
        groups.values(),
        key=lambda g: (g["key"]["workload"], g["key"]["cache"], g["id"]),
    ):
        configs = []
        for config in group["configs"].values():
            rates = [row["decode_tok_s"] for row in config["valid"]]
            elapsed = [
                row["client_elapsed_ms"]
                for row in config["valid"]
                if row["client_elapsed_ms"] is not None
            ]
            first = [
                row["client_ttft_ms"]
                for row in config["valid"]
                if row["client_ttft_ms"] is not None
            ]
            configs.append(
                {
                    "id": config["id"],
                    "hardware": config["hardware"],
                    "valid": len(rates),
                    "attempts": len(config["attempts"]),
                    "failed": sum(
                        r["failure"] not in (None, "warmup") for r in config["attempts"]
                    ),
                    "warmups": sum(
                        r["failure"] == "warmup" for r in config["attempts"]
                    ),
                    "decode": exact_stats(rates),
                    "client_elapsed_ms": exact_stats(elapsed),
                    "client_ttft_ms": exact_stats(first),
                    "rates": rates,
                    "sources": config["sources"],
                }
            )
        configs.sort(key=lambda c: (-displayed_rate(c["decode"]["median"]), c["id"]))
        previous, rank = None, None
        for index, config in enumerate(configs, 1):
            rounded = displayed_rate(config["decode"]["median"])
            if rounded != previous:
                rank = index
            config["rank"] = rank if len(configs) > 1 else None
            previous = rounded
        result.append({"id": group["id"], "key": group["key"], "configs": configs})
    return result, rejected


def review_counts(doc):
    return {
        "attempts": len(doc["trials"]),
        "valid": sum(row["eligible"] for row in doc["trials"]),
        "failures": sum(
            row["failure"] not in (None, "warmup") for row in doc["trials"]
        ),
        "missing_fields": doc["review"]["missing_fields"],
        "eligible_groups": doc["review"]["eligible_groups_for_review"],
        "thermal_state": doc["review"].get("thermal_state", "unknown"),
        "workload": doc["workload"],
    }


def build_board(manifest, directory):
    """Validate review pins, group approved measurements and record exclusions."""
    accepted, withdrawn, reviews, documents = [], [], [], {}
    entries = {item["id"]: item for item in manifest["entries"]}
    revoked_pins = {
        item["sha256"]
        for item in entries.values()
        if item["status"] == "withdrawn" and item["sha256"]
    }
    for entry in sorted(entries.values(), key=lambda x: x["id"]):
        review = {
            "id": entry["id"],
            "status": entry["status"],
            "credit": entry["credit"] if entry["status"] != "withdrawn" else None,
            "replaces": entry["replaces"],
            "summary": False,
            "reasons": [],
            "accepted_groups": [],
        }
        reviews.append(review)
        document, error = read_submission(directory, entry["file"])
        if error:
            review["reasons"].append(error)
            continue
        pin = canonical_digest(document)
        if entry["sha256"] != pin:
            review["reasons"].append("content_changed")
            continue
        if entry["status"] == "withdrawn":
            for phase in GROUPS:
                item, _ = candidate(document, phase, entry)
                if item:
                    withdrawn.append(item)
            review["reasons"].append("withdrawn")
            continue
        # All visible summaries pass the privacy schema and are pinned.
        documents[entry["id"]] = document
        review["summary"] = True
        review.update(review_counts(document))
        if entry["status"] != "approved":
            review["reasons"].append(
                "pending_review"
                if entry["status"] == "pending"
                else "rejected_by_review"
            )
            continue
        if pin in revoked_pins:
            review["reasons"].append("withdrawn_duplicate")
            continue
        if entry["replaces"] and entries[entry["replaces"]]["status"] != "withdrawn":
            review["reasons"].append("replacement_requires_withdrawal")
            continue
        if document["record_kind"] != "recorded":
            review["reasons"].append("synthetic")
            continue
        for phase in GROUPS:
            item, reason = candidate(document, phase, entry)
            if item:
                accepted.append(item)
            else:
                review["reasons"].append(phase + ":" + reason)
    groups, duplicates = rank_candidates(accepted, withdrawn)
    by_id = {review["id"]: review for review in reviews}
    for entry_id, phase, reason in duplicates:
        by_id[entry_id]["reasons"].append(phase + ":" + reason)
    for group in groups:
        for config in group["configs"]:
            for source in config["sources"]:
                by_id[source["id"]]["accepted_groups"].append(group["key"]["cache"])
    return {"version": 1, "groups": groups, "reviews": reviews}, documents


def markdown(board, *, reviewed_only=False):
    lines = [
        "# Splash M1 Turbo · Community benchmark",
        "",
        "Ranks are within a comparable group only."
        if reviewed_only
        else "Local preview. Review required before publishing. Ranks are within a comparable group only.",
        "",
    ]
    if not board["groups"]:
        lines += [
            "No reviewed comparable measurements yet. Contribute a verified public JSON64 result.",
            "",
        ]
    for group in board["groups"]:
        key = group["key"]
        lines += [
            f"## {key['workload']} · {key['cache']} · {group['id'][:10]}",
            "",
            f"{key['engine']['version']} · target {key['models']['target_sha256'][:12]} · draft {key['models']['draft_sha256'][:12]}",
            f"Context {key['settings']['context_tokens']} · {key['settings']['kv_format']} KV · concurrency {key['settings']['concurrency']}",
            f"Cached {key['cached_tokens']}/{key['prompt_tokens']} · completion {key['completion_tokens']} tokens",
            "",
        ]
        if len(group["configs"]) == 1:
            lines += [
                "One eligible configuration. Shown as an observation until another comparable configuration arrives.",
                "",
            ]
        lines += [
            "| Rank | Chip / GPU / RAM | macOS / power | Decode median tok/s | Range | Valid / attempts | Failed / warmups | Client elapsed ms | Reviewed summaries |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for row in group["configs"]:
            hardware = row["hardware"]
            sources = ", ".join(
                f"[{s['id']}](summaries/{s['id']}.json)"
                + (f" (@{s['credit']})" if s["credit"] else "")
                for s in row["sources"]
            )
            elapsed = row["client_elapsed_ms"]["median"]
            lines.append(
                f"| {row['rank'] or '—'} | {hardware['chip']} / {hardware['gpu_cores']} / {hardware['memory_gib']} GB"
                f" | {hardware['macos_version']} / {hardware['power_source']} {hardware['power_mode']}"
                f" | {row['decode']['median']:.2f} | {row['decode']['min']:.2f}–{row['decode']['max']:.2f}"
                f" | {row['valid']}/{row['attempts']} | {row['failed']}/{row['warmups']} | {f'{elapsed:.1f}' if elapsed is not None else '—'} | {sources} |"
            )
        lines.append("")
    if reviewed_only:
        return "\n".join(lines) + "\n"
    lines += [
        "## Local review ledger",
        "",
        "| Submission | Review | Valid / attempts | Admitted groups | Notes |",
        "| --- | --- | ---: | --- | --- |",
    ]
    for review in board["reviews"]:
        label = (
            f"[{review['id']}](summaries/{review['id']}.json)"
            if review["summary"]
            else review["id"]
        )
        counts = f"{review['valid']}/{review['attempts']}" if review["summary"] else "—"
        notes = list(review["reasons"])
        if review["summary"] and review.get("thermal_state") != "nominal":
            notes.append("thermal_state=" + review.get("thermal_state", "unknown"))
        lines.append(
            f"| {label} | {review['status']} | {counts} | {', '.join(review['accepted_groups']) or '—'} | {', '.join(notes) or '—'} |"
        )
    return "\n".join(lines) + "\n"


def render(manifest, directory, output, *, reviewed_only=False):
    board, documents = build_board(manifest, directory)
    output.mkdir(parents=True, exist_ok=False)
    links = output / "summaries"
    links.mkdir()
    admitted = {item["id"] for item in board["reviews"] if item["accepted_groups"]}
    for name, document in documents.items():
        if not reviewed_only or name in admitted:
            write_json(links / (name + ".json"), document)
    (output / "Leaderboard.md").write_text(
        markdown(board, reviewed_only=reviewed_only), encoding="utf-8"
    )
    if reviewed_only:
        return board
    write_json(output / "board.json", board)
    # Escape script termination even though summary fields already have a schema.
    embedded = (
        json.dumps(board, ensure_ascii=False, allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    html = TEMPLATE.read_text(encoding="utf-8").replace("<!-- BOARD_DATA -->", embedded)
    (output / "index.html").write_text(html, encoding="utf-8")
    return board


def update_review(args):
    manifest = read_manifest(args.manifest, allow_new=True)
    entries = {item["id"]: item for item in manifest["entries"]}
    old = entries.get(args.id)
    if not valid_id(args.id) or not valid_credit(args.credit):
        raise ValueError("invalid review identifier or author credit")
    filename = args.file or (old and old["file"])
    if not valid_file(filename):
        raise ValueError("a submission filename is required")
    if old and old["status"] == "withdrawn" and args.status != "withdrawn":
        raise ValueError("use a new ID for a withdrawn submission correction")
    if old and filename != old["file"]:
        raise ValueError("use a new ID for a corrected submission")
    replaces = args.replaces or (old and old["replaces"])
    if replaces and (replaces == args.id or replaces not in entries):
        raise ValueError("invalid correction reference")
    credit = args.credit if args.credit is not None else (old and old["credit"])
    if args.status == "withdrawn" and old:
        pin = old["sha256"]
    else:
        doc, error = read_submission(args.submissions, filename)
        pin = canonical_digest(doc) if doc is not None else None
        if old and old["sha256"] and pin != old["sha256"]:
            raise ValueError("review contents changed; use a new ID for a correction")
        if args.status == "approved":
            if error or not any(
                candidate(doc, phase, {"id": args.id, "credit": credit})[0]
                for phase in GROUPS
            ):
                raise ValueError("submission is not eligible for approval")
            if replaces and entries[replaces]["status"] != "withdrawn":
                raise ValueError("withdraw the replaced entry before approval")
    entries[args.id] = {
        "id": args.id,
        "file": filename,
        "sha256": pin,
        "status": args.status,
        "credit": credit,
        "replaces": replaces,
    }
    manifest["entries"] = sorted(entries.values(), key=lambda entry: entry["id"])
    # The reviewer explicitly changes a chosen local ledger; update atomically.
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=args.manifest.parent, delete=False, encoding="utf-8"
    ) as temp:
        json.dump(manifest, temp, indent=2)
        temp.write("\n")
    os.replace(temp.name, args.manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("build", "review"):
        sub = commands.add_parser(action)
        sub.add_argument("--manifest", type=Path, required=True)
        sub.add_argument("--submissions", type=Path, required=True)
        if action == "build":
            sub.add_argument("--output", type=Path, required=True)
            sub.add_argument(
                "--reviewed-only",
                action="store_true",
                help="Write only Markdown and admitted summaries for manual publication review",
            )
        else:
            sub.add_argument("--id", required=True)
            sub.add_argument("--file")
            sub.add_argument("--status", choices=STATUSES, required=True)
            sub.add_argument(
                "--credit", help="Optional GitHub username with explicit consent"
            )
            sub.add_argument(
                "--replaces", help="ID of a withdrawn submission being corrected"
            )
    args = parser.parse_args(argv)
    try:
        if args.command == "review":
            update_review(args)
            print("Local review ledger updated.")
        else:
            board = render(
                read_manifest(args.manifest),
                args.submissions,
                args.output,
                reviewed_only=args.reviewed_only,
            )
            print(f"Local preview created: {len(board['groups'])} comparable groups.")
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
        print(
            "ERROR: invalid local review, submission, or preview destination.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
