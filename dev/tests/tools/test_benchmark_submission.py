"""Model-free submission export, privacy and schema checks."""

import copy
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dev.benchmarks import submission
from dev.benchmarks.json_array import benchmark

SECRET = "SENTINEL-secret-do-not-share"
DEVICE = "4" * 64


def json64_fixture():
    profile = benchmark.read_json(benchmark.HERE / "profile.schema.json")
    host = {
        "machine_id": DEVICE,
        "chip": "Apple M1 Max",
        "model": "MacBookPro18,2",
        "memory": "64 GB",
        "gpu": [{"sppci_cores": "24"}],
        "macos": "ProductVersion:\t27.2.1\nBuildVersion:\t26B131",
        "power_source": ["Now drawing from 'AC Power'"],
        "power_mode": ["AC Power:", "powermode 1"],
        "python": "3.12.15",
        "memory_pressure": "1",
    }
    run = {
        "profile": profile,
        "request": benchmark.read_json(benchmark.HERE / "request.schema.json"),
        "request_sha256": profile["request_sha256"],
        "requested_pairs": 5,
        "host_before": copy.deepcopy(host),
        "host_after": copy.deepcopy(host),
        "source_commit": "d" * 40,
        "server_source_matches_release": True,
        "engine_sha256": profile["release"]["engine_sha256"],
        "metallib_sha256": profile["release"]["metallib_sha256"],
        "trial_records": [
            {
                "trial": i,
                "cache": f"cache-{i}",
                "host_before": copy.deepcopy(host),
                "server_exit": 0,
                "thermal_state": "nominal",
                "build_id": profile["release"]["build_id"],
            }
            for i in range(1, 6)
        ],
    }
    for role in ("target", "draft"):
        run[f"{role}_verified"] = {
            "weights": copy.deepcopy(profile[role]["weights"]),
            "metadata": [
                {"file": entry["file"], "sha256": "b" * 64}
                for entry in profile[role]["metadata"]
            ],
        }
    attempts = []
    for i in range(1, 6):
        for phase in ("cold", "warm"):
            response = benchmark.read_json(benchmark.HERE / "fixtures" / "pass.json")
            response["timings"]["cache_n"] = 0 if phase == "cold" else 15
            attempts.append(
                {
                    "trial": i,
                    "phase": phase,
                    "cache_dir": f"cache-{i}",
                    "response": response,
                    "client_elapsed_s": 4.0,
                }
            )
    return run, attempts


def inspect_no_secret(test, document):
    serialized = json.dumps(document, allow_nan=False)
    for forbidden in (
        SECRET,
        DEVICE,
        "/Users/",
        "private-host.local",
        "SERIAL-PRIVATE",
        "raw generated text",
        "sk-",
    ):
        test.assertNotIn(forbidden, serialized)


class SubmissionTests(unittest.TestCase):
    def test_known_recipe_valid_and_groups_correct(self):
        run, rows = json64_fixture()
        result = submission.export_json64(run, rows)
        self.assertEqual(
            result["review"]["eligible_groups_for_review"], ["cold", "warm"]
        )
        self.assertEqual(result["review"]["missing_fields"], [])
        self.assertEqual(result["groups"]["cold"]["valid"], 5)
        self.assertEqual(result["groups"]["warm"]["median_tok_s"], 50.0)
        self.assertTrue(result["review"]["manual_review_required"])
        self.assertEqual(result["hardware"]["chip"], "Apple M1 Max")
        self.assertEqual(result["settings"]["context_tokens"], 4096)
        self.assertEqual(result["settings"]["ane_mixer"], False)
        self.assertIsNone(result["trials"][0]["client_ttft_ms"])
        inspect_no_secret(self, result)

    def test_processed_prompt_n_cannot_be_exported_under_v1(self):
        run, rows = json64_fixture()
        for cached in (8, 32):
            with self.subTest(cached=cached):
                response = rows[1]["response"]
                response["timings"].update(cache_n=cached, prompt_n=41 - cached)
                response["usage"] = {"prompt_tokens": 41}
                response["metrics"] = {"prefill": {"tokens": 41 - cached}}
                result = submission.export_json64(run, rows)
                self.assertEqual(result["review"]["eligible_groups_for_review"], [])
                self.assertEqual(result["groups"]["warm"]["valid"], 4)
                trial = result["trials"][1]
                self.assertIsNone(trial["prompt_tokens"])
                self.assertFalse(trial["eligible"])
                self.assertEqual(trial["failure"], "cache_state_mismatch")
                inspect_no_secret(self, result)

    def test_non_nominal_thermal_measurements_are_preserved_but_not_admitted(self):
        run, rows = json64_fixture()
        run["trial_records"][0]["thermal_state"] = "fair"
        result = submission.export_json64(run, rows)
        self.assertEqual(result["groups"]["cold"]["valid"], 5)
        self.assertEqual(result["groups"]["warm"]["valid"], 5)
        self.assertEqual(result["review"]["thermal_state"], "non_nominal")
        self.assertEqual(result["review"]["eligible_groups_for_review"], [])

    def test_privacy_allowlist_and_untrusted_identifiers(self):
        run, rows = json64_fixture()
        path = "/Users/" + SECRET + "/models/private-weight"
        run.update(
            raw_prompt=SECRET,
            hostname="private-host.local",
            serial="SERIAL-PRIVATE",
            model_root=path,
            environment={"API_KEY": "sk-" + SECRET},
            ps=[{"command": path}],
            unexpected={"deep": [SECRET]},
        )
        for item in [
            run["host_before"],
            run["host_after"],
            *[t["host_before"] for t in run["trial_records"]],
        ]:
            item.update(
                hostname="private-host.local",
                serial="SERIAL-PRIVATE",
                arbitrary={"name": SECRET},
            )
        run["host_before"]["chip"] = "Apple M1 Max " + SECRET
        run["profile"]["id"] = SECRET
        run["profile"]["workload"] = SECRET
        run["profile"]["target"]["repository"] = path
        run["profile"]["draft"]["repository"] = "sk-" + SECRET + "/draft"
        run["profile"]["server_args"] += [
            "--api-key",
            "sk-" + SECRET,
            "--cache-dir",
            path,
        ]
        run["profile"]["environment"]["SECRET"] = SECRET
        run["profile"]["quantization"] = SECRET
        run["profile"]["release"]["tag"] = "v1.2.3-" + SECRET
        run["request"]["messages"][0]["content"] = SECRET
        run["source_commit"] = path
        rows[0]["response"]["choices"][0]["message"]["content"] = (
            "raw generated text " + SECRET
        )
        rows[0]["error"] = path
        rows[0]["response"]["unknown"] = {"nested": [SECRET, path]}
        result = submission.export_json64(run, rows)
        inspect_no_secret(self, result)
        self.assertIsNone(result["hardware"]["chip"])
        self.assertIsNone(result["engine"]["version"])
        self.assertIsNone(result["settings"]["quantization"])
        self.assertEqual(result["trials"][0]["failure"], "incorrect_output")
        self.assertEqual(result["review"]["eligible_groups_for_review"], [])

    def test_failed_missing_and_invalid_number_trials_preserved(self):
        run, rows = json64_fixture()
        rows[0]["response"]["timings"]["predicted_per_second"] = math.inf
        rows[1]["response"]["timings"]["prompt_ms"] = -5
        rows[2]["response"]["timings"]["predicted_per_second"] = 0
        rows[3]["response"]["timings"].pop("predicted_per_second")
        rows[4].pop("response")
        rows[4]["error"] = SECRET
        rows[5]["response"]["choices"][0]["finish_reason"] = "length"
        result = submission.export_json64(run, rows)
        self.assertEqual(len(result["trials"]), 10)
        self.assertEqual(
            [t["failure"] for t in result["trials"][:6]],
            [
                "invalid_number",
                "invalid_number",
                "unavailable_rate",
                "unavailable_rate",
                "request_failed",
                "incorrect_output",
            ],
        )
        self.assertIsNone(result["trials"][0]["decode_tok_s"])
        self.assertIsNone(result["trials"][1]["prompt_ms"])
        self.assertEqual(result["groups"]["cold"]["valid"], 2)
        self.assertEqual(result["groups"]["warm"]["valid"], 2)
        self.assertEqual(result["review"]["eligible_groups_for_review"], [])
        inspect_no_secret(self, result)

    def test_legacy_missing_machine_evidence(self):
        run, rows = json64_fixture()
        for host in [
            run["host_before"],
            run["host_after"],
            *[t["host_before"] for t in run["trial_records"]],
        ]:
            host.pop("machine_id")
        result = submission.export_json64(run, rows)
        self.assertEqual(result["groups"]["cold"]["valid"], 5)
        self.assertFalse(result["review"]["local_evidence"]["cold"])
        self.assertIn("local_device_evidence", result["review"]["missing_fields"])
        self.assertEqual(result["review"]["eligible_groups_for_review"], [])

    def test_serving_export_keeps_failures_and_warmups_without_raw_details(self):
        path = "/Users/" + SECRET + "/local-model"
        meta = {
            "scenario": "churn",
            "model": path,
            "draft": "sk-" + SECRET + "/draft",
            "server_args": f"--max-context 4096 --kv-format nvfp4 --api-key 'sk-{SECRET}' --cache-dir '{path}'",
            "runtime_env": {"SECRET": SECRET, "SPLASH_ANE_MIXER": "1"},
            "build_id": "src-" + "a" * 64,
            "binary_sha256": "c" * 64,
            "installed_identity": {"target": "f" * 64, "draft": "b" * 64},
            "client_digest": "2" * 64,
            "machine_evidence": {"machine_id": DEVICE},
            "ps": [{"command": path}],
            "failure": path,
            "hostname": "private-host.local",
        }
        events = [
            {"kind": "start", "model": path, "prompt": SECRET},
            {
                "kind": "done",
                "prompt": 32,
                "cached": 0,
                "out": 100,
                "decode_tps": 20,
                "ttft": 0.2,
                "t": 6,
                "start": 1,
                "text": "raw generated text",
            },
            {"kind": "http_error", "body": SECRET, "tag": path},
            {"kind": "unanswered", "error": SECRET},
            {"kind": "round_failed", "failures": [SECRET, path]},
            {"kind": "warmup", "prompt": 32, "cached": 16, "out": 1},
            {"kind": "warm", "discarded": True, "prompt": 32, "cached": 16},
            {"kind": "request", "ttft_ms": -1, "prompt": 32, "cached": 16},
        ]
        result = submission.export_serving(meta, events, False)
        inspect_no_secret(self, result)
        self.assertEqual(len(result["trials"]), 7)
        self.assertEqual(result["trials"][0]["decode_tok_s"], 20)
        self.assertEqual(result["trials"][0]["correctness"], "unchecked")
        self.assertEqual(
            [t["failure"] for t in result["trials"][1:]],
            ["request_failed"] * 3 + ["warmup"] * 2 + ["invalid_number"],
        )
        self.assertEqual(result["run_failure"], "incomplete")
        self.assertIn("hardware.chip", result["review"]["missing_fields"])
        self.assertEqual(result["review"]["eligible_groups_for_review"], [])

    def test_cli_refuses_overwrite_and_error_diagnostics_redacted(self):
        run, rows = json64_fixture()
        run["unexpected"] = SECRET
        with tempfile.TemporaryDirectory(prefix="private-") as tmp:
            root = Path(tmp)
            (root / "run.json").write_text(json.dumps(run))
            (root / "attempts.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n"
            )
            initial = (root / "run.json").read_bytes()
            attempts_initial = (root / "attempts.jsonl").read_bytes()
            output = root / "summary.json"
            with (
                mock.patch("sys.stdout", new_callable=io.StringIO) as out,
                mock.patch("sys.stderr", new_callable=io.StringIO) as err,
            ):
                self.assertEqual(
                    submission.main(["json64", str(root), "--output", str(output)]), 0
                )
                self.assertEqual(
                    submission.main(
                        ["json64", str(root), "--output", str(root / "run.json")]
                    ),
                    1,
                )
                self.assertEqual(
                    submission.main(["json64", str(root), "--output", str(output)]), 1
                )
                self.assertEqual((root / "run.json").read_bytes(), initial)
                self.assertEqual(
                    (root / "attempts.jsonl").read_bytes(), attempts_initial
                )
                (root / "attempts.jsonl").write_text("invalid JSON " + SECRET)
                self.assertEqual(
                    submission.main(
                        ["json64", str(root), "--output", str(root / "other.json")]
                    ),
                    1,
                )
                self.assertNotIn(SECRET, out.getvalue() + err.getvalue())
                self.assertNotIn(str(root), out.getvalue() + err.getvalue())
            inspect_no_secret(self, json.loads(output.read_text()))

    def test_serving_cli_reads_events_and_reports_incomplete_without_secret(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = {
                "scenario": "churn",
                "complete": False,
                "failure": "server",
                "error": SECRET,
                "model": "/Users/" + SECRET,
            }
            (root / "local.meta.json").write_text(json.dumps(meta))
            (root / "local.events.jsonl").write_text(
                json.dumps({"kind": "unanswered", "error": SECRET}) + "\n"
            )
            (root / "local.out").write_text(SECRET)
            output = root / "submission.json"
            with (
                mock.patch("sys.stdout", new_callable=io.StringIO) as out,
                mock.patch("sys.stderr", new_callable=io.StringIO) as err,
            ):
                self.assertEqual(
                    submission.main(
                        [
                            "serving",
                            str(root),
                            "--label",
                            "local",
                            "--output",
                            str(output),
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    submission.main(
                        [
                            "serving",
                            str(root),
                            "--label",
                            "../" + SECRET,
                            "--output",
                            str(root / "bad.json"),
                        ]
                    ),
                    1,
                )
                self.assertNotIn(SECRET, out.getvalue() + err.getvalue())
            result = json.loads(output.read_text())
            self.assertEqual(result["run_failure"], "server")
            self.assertEqual(result["trials"][0]["failure"], "request_failed")
            inspect_no_secret(self, result)

    def test_schema_rejects_unexpected_fields_and_example_validates(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("optional project JSON Schema validator is not installed")
        schema = benchmark.read_json(submission.SCHEMA)
        validator = jsonschema.Draft202012Validator(schema)
        jsonschema.Draft202012Validator.check_schema(schema)
        example = benchmark.read_json(
            submission.SCHEMA.with_name("submission.example.json")
        )
        self.assertTrue(validator.is_valid(example))
        run, rows = json64_fixture()
        doc = submission.export_json64(run, rows)
        self.assertTrue(validator.is_valid(doc))
        doc["hardware"]["hostname"] = SECRET
        self.assertFalse(validator.is_valid(doc))
        doc["hardware"].pop("hostname")
        doc["trials"][0]["decode_tok_s"] = -10
        self.assertFalse(validator.is_valid(doc))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.json"
            doc["hardware"]["hostname"] = SECRET
            path.write_text(json.dumps(doc))
            with (
                mock.patch("sys.stdout", new_callable=io.StringIO) as out,
                mock.patch("sys.stderr", new_callable=io.StringIO) as err,
            ):
                self.assertEqual(submission.main(["validate", str(path)]), 1)
                self.assertNotIn(SECRET, out.getvalue() + err.getvalue())

    def test_arguments_and_nonfinite_schema_validation_do_not_echo_input(self):
        with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            with self.assertRaises(SystemExit):
                submission.main([SECRET])
            self.assertNotIn(SECRET, err.getvalue())
        try:
            import jsonschema  # noqa: F401
        except ImportError:
            return
        run, rows = json64_fixture()
        result = submission.export_json64(run, rows)
        result["trials"][0]["decode_tok_s"] = float("nan")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps(result))
            with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                self.assertEqual(submission.main(["validate", str(path)]), 1)
                self.assertNotIn(str(path), err.getvalue())

    def test_summary_arithmetic_cannot_be_silently_changed(self):
        run, rows = json64_fixture()
        summary = submission.export_json64(run, rows)
        self.assertTrue(submission.summary_consistent(summary))
        modified = copy.deepcopy(summary)
        modified["groups"]["cold"]["median_tok_s"] = 999
        self.assertFalse(submission.summary_consistent(modified))
        modified = copy.deepcopy(summary)
        modified["trials"][0]["cached_tokens"] = 15
        self.assertFalse(submission.summary_consistent(modified))
        modified = copy.deepcopy(summary)
        modified["record_kind"] = "synthetic"
        self.assertFalse(submission.summary_consistent(modified))


if __name__ == "__main__":
    unittest.main()
