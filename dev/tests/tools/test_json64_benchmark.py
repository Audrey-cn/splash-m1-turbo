"""Offline checks for the community JSON64 workload and aggregation."""

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from dev.benchmarks.json_array import benchmark, comparison


class Json64BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.valid = benchmark.read_json(benchmark.HERE / "fixtures" / "pass.json")

    def test_versioned_request_matches_guide(self):
        request = benchmark.read_json(benchmark.HERE / "request.json")
        self.assertEqual(
            request,
            {
                "model": "qwen4-35b-a3b-uncen-mlx",
                "messages": [
                    {
                        "role": "user",
                        "content": "Return only a JSON array of the integers 1 to 64 in ascending order.",
                    }
                ],
                "temperature": 0,
                "max_tokens": 512,
                "enable_thinking": False,
                "stream": False,
            },
        )
        profile = benchmark.read_json(benchmark.HERE / "profile.json")
        self.assertEqual(
            profile["request_sha256"],
            benchmark.sha256(benchmark.HERE / "request.json"),
        )

    def test_public_fixtures(self):
        for path in (benchmark.HERE / "fixtures").glob("*.json"):
            with self.subTest(path=path.name):
                result = benchmark.check_response(benchmark.read_json(path))
                self.assertEqual(result is None, path.stem == "pass")

    def test_schema_workload_is_separate_and_pinned(self):
        raw = benchmark.read_json(benchmark.HERE / "request.json")
        schema_request = benchmark.read_json(benchmark.HERE / "request.schema.json")
        grammar = schema_request.pop("response_format")
        self.assertEqual(raw, schema_request)
        self.assertEqual(
            grammar["json_schema"]["schema"],
            {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": 64,
                "maxItems": 64,
            },
        )
        plain_profile = benchmark.read_json(benchmark.HERE / "profile.json")
        schema_profile = benchmark.read_json(benchmark.HERE / "profile.schema.json")
        self.assertNotEqual(schema_profile["workload"], plain_profile["workload"])
        self.assertNotEqual(schema_profile["id"], plain_profile["id"])
        for field in ("target", "draft", "server_args", "environment", "release"):
            self.assertEqual(schema_profile[field], plain_profile[field])
        self.assertEqual(
            schema_profile["request_sha256"],
            benchmark.sha256(benchmark.HERE / "request.schema.json"),
        )

    def test_reject_wrong_order_and_extra_number(self):
        for values in (
            [2, 1, *range(3, 65)],
            list(range(1, 66)),
            list(range(0, 64)),
            list(map(str, range(1, 65))),
        ):
            response = copy.deepcopy(self.valid)
            response["choices"][0]["message"]["content"] = json.dumps(values)
            self.assertIsNotNone(benchmark.check_response(response))

    def test_incomplete_or_missing_choice(self):
        self.assertIsNotNone(benchmark.check_response({}))
        response = copy.deepcopy(self.valid)
        response["choices"][0].pop("finish_reason")
        self.assertIsNotNone(benchmark.check_response(response))

    def test_cache_classification_is_observed(self):
        self.assertEqual(benchmark.evaluate(self.valid, "cold")["cache_class"], "cold")
        self.assertEqual(
            benchmark.evaluate(self.valid, "warm")["cache_class"], "uncached-repeat"
        )
        response = copy.deepcopy(self.valid)
        response["timings"]["cache_n"] = 12
        self.assertEqual(benchmark.evaluate(response, "warm")["cache_class"], "warm")
        self.assertEqual(
            benchmark.evaluate(response, "cold")["cache_class"], "unexpected-cache"
        )
        response["timings"]["cache_n"] = 31
        self.assertEqual(benchmark.evaluate(response, "warm")["cache_class"], "unknown")
        response["timings"]["cache_n"] = True
        self.assertEqual(benchmark.evaluate(response, "warm")["cache_class"], "unknown")

    def test_unavailable_rate_is_never_zero_performance(self):
        for rate in (None, 0, -1, float("inf"), float("nan"), True, "42"):
            response = copy.deepcopy(self.valid)
            response["timings"]["predicted_per_second"] = rate
            record = benchmark.evaluate(response, "cold")
            self.assertTrue(record["correct"])
            self.assertIsNone(record["decode_tok_s"])
        self.assertEqual(benchmark.evaluate(self.valid, "cold")["decode_tok_s"], 50.0)
        response = copy.deepcopy(self.valid)
        response["timings"]["predicted_ms"] = 0
        self.assertIsNone(benchmark.evaluate(response, "cold")["decode_tok_s"])

    def test_weight_and_tokenizer_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weight = root / "model.safetensors"
            weight.write_bytes(b"fixture weights")
            config = root / "config.json"
            config.write_bytes(b"{}")
            profile = {
                "repository": "fixture/model",
                "weights": [
                    {
                        "file": weight.name,
                        "bytes": weight.stat().st_size,
                        "sha256": benchmark.sha256(weight),
                    }
                ],
                "metadata": [
                    {
                        "file": config.name,
                        "bytes": 2,
                        "git_blob_sha1": hashlib.sha1(b"blob 2\0{}").hexdigest(),
                    }
                ],
            }
            self.assertEqual(
                benchmark.verify_model(root, profile)["weights"], profile["weights"]
            )
            config.write_bytes(b"[]")
            with self.assertRaisesRegex(ValueError, "metadata verification failed"):
                benchmark.verify_model(root, profile)
            config.write_bytes(b"{}")
            (root / "extra.safetensors").touch()
            with self.assertRaisesRegex(ValueError, "weight files differ"):
                benchmark.verify_model(root, profile)

    def test_summary_excludes_wrong_answers_and_uncached_repeats(self):
        rows = (
            [
                {"cache_class": "cold", "correct": True, "decode_tok_s": rate}
                for rate in [30, 10, 50, 40, 20]
            ]
            + [
                {"cache_class": "warm", "correct": True, "decode_tok_s": rate}
                for rate in [60, 65, 70, 75, 80]
            ]
            + [
                {"cache_class": "cold", "correct": False, "decode_tok_s": 9999},
                {"cache_class": "warm", "correct": True, "decode_tok_s": None},
                {
                    "cache_class": "uncached-repeat",
                    "correct": True,
                    "decode_tok_s": 900,
                },
                {"cache_class": "unknown", "correct": False},
            ]
        )
        result = benchmark.summarize(rows)
        self.assertTrue(result["sample_requirement_met"])
        self.assertEqual(result["groups"]["cold"]["median_tok_s"], 30)
        self.assertEqual(result["groups"]["warm"]["median_tok_s"], 70)
        self.assertEqual(result["groups"]["warm"]["rates_unavailable"], 1)
        self.assertEqual(result["groups"]["warm"]["max_tok_s"], 80)
        self.assertEqual(result["incorrect_or_failed"], 2)
        self.assertEqual(result["uncached_repeats"], 1)
        self.assertFalse(benchmark.summarize(rows[1:])["sample_requirement_met"])


class Json64ComparisonTests(unittest.TestCase):
    def fixture(self):
        profile = benchmark.read_json(benchmark.HERE / "profile.schema.json")
        request = benchmark.read_json(benchmark.HERE / "request.schema.json")
        host = {
            "machine_id": "a" * 64,
            "model": "MacBookPro18,2",
            "chip": "Apple M1 Max",
            "memory": "64 GB",
            "gpu": [{"cores": 24}],
            "macos": "27.2.1",
            "power_source": "AC",
            "power_mode": ["powermode 1"],
            "python": "3.12.15",
            "memory_pressure": "1",
        }
        run = {
            "profile": profile,
            "request": request,
            "request_sha256": profile["request_sha256"],
            "requested_pairs": 5,
            "host_before": host.copy(),
            "host_after": host.copy(),
            "server_source_matches_release": True,
            "engine_sha256": profile["release"]["engine_sha256"],
            "metallib_sha256": profile["release"]["metallib_sha256"],
            "trial_records": [
                {
                    "trial": i,
                    "cache": f"cache-{i}",
                    "host_before": host.copy(),
                    "server_exit": 0,
                    "build_id": profile["release"]["build_id"],
                    "thermal_state": "nominal",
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
                response = benchmark.read_json(
                    benchmark.HERE / "fixtures" / "pass.json"
                )
                response["timings"]["cache_n"] = 0 if phase == "cold" else 15
                attempts.append(
                    {
                        "trial": i,
                        "phase": phase,
                        "cache_dir": f"cache-{i}",
                        "response": response,
                    }
                )
        return run, attempts

    def test_same_profile_and_cache_class_pass(self):
        a, ar = self.fixture()
        b, br = self.fixture()
        for phase in ("cold", "warm"):
            result = comparison.compare(a, ar, phase, b, br, phase)
            self.assertTrue(result["comparable"], result["problems"])
            self.assertEqual(result["valid_samples"], {"A": 5, "B": 5})

    def test_counter_contract_checks_the_other_half_of_the_pair(self):
        a, ar = self.fixture()
        b, br = self.fixture()
        response = br[1]["response"]
        response["usage"] = {"prompt_tokens": 45}
        # 30 new tokens plus 15 reused. A size heuristic would admit this as v1.
        for phase in ("cold", "warm"):
            result = comparison.compare(a, ar, phase, b, br, phase)
            self.assertFalse(result["comparable"])
            self.assertIn(
                "B: MISMATCH prompt_n contract within run", result["problems"]
            )

    def test_separate_processed_contract_uses_normalized_counts(self):
        a, ar = self.fixture()
        b, br = self.fixture()
        b["profile"].update(
            id="private-test", workload="private-json64", prompt_n_kind="processed"
        )
        b["profile"]["release"]["tag"] = "1.9.2-m1"
        for r in br:
            resp = r["response"]
            resp["usage"] = {"prompt_tokens": 30}
            resp["timings"]["prompt_n"] -= resp["timings"]["cache_n"]
        fields, problems, valid = comparison.evidence(b, br, "warm")
        self.assertEqual(problems, [])
        self.assertEqual(valid, 5)
        self.assertEqual(fields["observed_cache_counts"], [(15, 30, 15)] * 5)
        self.assertFalse(comparison.compare(a, ar, "cold", b, br, "cold")["comparable"])

    def test_elevated_thermal_state_is_not_comparable(self):
        a, ar = self.fixture()
        b, br = self.fixture()
        for trial in b["trial_records"]:
            trial["thermal_state"] = "fair"
        result = comparison.compare(a, ar, "cold", b, br, "cold")
        self.assertFalse(result["comparable"])
        self.assertIn("B: MISMATCH non-nominal thermal state", result["problems"])
        self.assertEqual(result["valid_samples"], {"A": 5, "B": 5})

    def test_old_device_record_and_different_cache_are_refused(self):
        a, ar = self.fixture()
        b, br = self.fixture()
        result = comparison.compare(a, ar, "cold", b, br, "warm")
        self.assertIn("MISMATCH cache_group: A and B differ", result["problems"])
        b["host_before"].pop("machine_id")
        result = comparison.compare(a, ar, "cold", b, br, "cold")
        self.assertFalse(result["comparable"])
        self.assertTrue(any("INSUFFICIENT machine_id" in p for p in result["problems"]))

    def test_bad_answer_and_mismatched_verified_model_are_refused(self):
        a, ar = self.fixture()
        b, br = self.fixture()
        br[0]["response"] = benchmark.read_json(
            benchmark.HERE / "fixtures" / "fenced.json"
        )
        result = comparison.compare(a, ar, "cold", b, br, "cold")
        self.assertFalse(result["comparable"])
        self.assertEqual(result["valid_samples"]["B"], 4)
        b["target_verified"]["weights"][0]["sha256"] = "f" * 64
        result = comparison.compare(a, ar, "cold", b, br, "cold")
        self.assertTrue(any("verified weights differ" in p for p in result["problems"]))

    def test_request_and_workload_changes_are_refused(self):
        a, ar = self.fixture()
        b, br = self.fixture()
        b["profile"] = benchmark.read_json(benchmark.HERE / "profile.json")
        b["request"] = benchmark.read_json(benchmark.HERE / "request.json")
        b["request_sha256"] = b["profile"]["request_sha256"]
        result = comparison.compare(a, ar, "cold", b, br, "cold")
        self.assertFalse(result["comparable"])
        self.assertIn("MISMATCH workload: A and B differ", result["problems"])
        self.assertIn("MISMATCH request_sha256: A and B differ", result["problems"])


if __name__ == "__main__":
    unittest.main()
