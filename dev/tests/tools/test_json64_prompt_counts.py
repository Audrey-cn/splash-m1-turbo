"""Offline checks of JSON64 token evidence and the checkout instructions."""

import copy
import io
import json
import shutil
import subprocess
import sys
import tarfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from dev.benchmarks.json_array import benchmark as bench


def sample(raw, total=41, cache=32):
    response = bench.read_json(bench.HERE / "fixtures/pass.json")
    response["timings"].update(prompt_n=raw, cache_n=cache)
    response["usage"] = {
        "prompt_tokens": total,
        "prompt_tokens_details": {"cached_tokens": cache},
    }
    response["metrics"] = {
        "prefill": {"tokens": total - cache},
        "cache": {"matched_tokens": cache},
    }
    return response


class PromptCounts(unittest.TestCase):
    def test_raw_semantics_and_cache_order(self):
        for total, cached in ((41, 32), (100, 8), (41, 41)):
            for kind, raw in (("total", total), ("processed", total - cached)):
                with self.subTest(kind=kind, raw=raw):
                    response = sample(raw, total, cached)
                    original = copy.deepcopy(response)
                    row = bench.evaluate(response, "warm", prompt_n_kind="auto")
                    self.assertEqual(row["cache_class"], "warm")
                    self.assertEqual(row["prompt_n_kind"], kind)
                    self.assertEqual(row["prompt_n"], raw)
                    self.assertEqual(row["cache_n"], cached)
                    self.assertEqual(row["prompt_tokens"], total)
                    self.assertEqual(row["cached_tokens"], cached)
                    self.assertEqual(row["processed_tokens"], total - cached)
                    self.assertEqual(response, original)

    def test_zero_reuse_cannot_identify_dialect(self):
        response = sample(41, cache=0)
        for phase, group in (("cold", "cold"), ("warm", "uncached-repeat")):
            row = bench.evaluate(response, phase, prompt_n_kind="auto")
            self.assertEqual(row["prompt_n_kind"], "same")
            self.assertEqual(row["cache_class"], group)
        self.assertEqual(
            bench.evaluate(sample(9), "cold", prompt_n_kind="auto")["cache_class"],
            "unexpected-cache",
        )

    def test_declared_dialect_must_match(self):
        for raw, expected in ((9, "total"), (41, "processed")):
            row = bench.evaluate(sample(raw), "warm", prompt_n_kind=expected)
            self.assertEqual(row["cache_class"], "unknown")
            self.assertIsNotNone(row["prompt_count_error"])
            self.assertTrue(row["correct"])
        with self.assertRaises(ValueError):
            bench.evaluate(sample(41), "warm", prompt_n_kind="typo")

    def test_insufficient_evidence_and_legacy_rule(self):
        response = sample(41)
        del response["usage"], response["metrics"]
        legacy = bench.evaluate(response, "warm", prompt_n_kind="total")
        self.assertEqual(legacy["cache_class"], "warm")
        for raw in (41, 9):
            response["timings"]["prompt_n"] = raw
            row = bench.evaluate(response, "warm", prompt_n_kind="auto")
            self.assertEqual(row["cache_class"], "unknown")

    def test_conflicts_and_malformed_evidence(self):
        for path, bad in (
            ("timings.prompt_n", 10),
            ("timings.cache_n", 30),
            ("usage.prompt_tokens", 40),
            ("usage.prompt_tokens_details.cached_tokens", 31),
            ("metrics.prefill.tokens", 10),
            ("metrics.cache.matched_tokens", 31),
            ("usage", []),
            ("usage.prompt_tokens_details", []),
            ("metrics.prefill", "9"),
            ("metrics.cache", []),
        ):
            for replacement in (bad, None, False, -1, 9.0):
                with self.subTest(path=path, replacement=replacement):
                    response = sample(9)
                    obj = response
                    *parents, key = path.split(".")
                    for parent in parents:
                        obj = obj[parent]
                    obj[key] = replacement
                    row = bench.evaluate(response, "warm", prompt_n_kind="auto")
                    self.assertEqual(row["cache_class"], "unknown")
                    self.assertIsNotNone(row["prompt_count_error"])
                    self.assertIsNone(row["prompt_tokens"])
                    self.assertFalse(
                        bench.summarize([row] * 5)["groups"]["warm"]["observed"]
                    )

    def test_usage_total_must_agree_when_present(self):
        response = sample(9)
        response["usage"].update(completion_tokens=192, total_tokens=233)
        self.assertEqual(bench.evaluate(response, "warm")["cache_class"], "warm")
        response["usage"]["total_tokens"] = 232
        self.assertEqual(bench.evaluate(response, "warm")["cache_class"], "unknown")

    def test_version_evidence_does_not_relax_answer_checks(self):
        response = sample(9)
        response["choices"][0]["message"]["content"] = "[]"
        row = bench.evaluate(response, "warm", prompt_n_kind="auto")
        self.assertFalse(row["correct"])
        self.assertEqual(row["cache_class"], "warm")
        self.assertEqual(bench.summarize([row] * 5)["groups"]["warm"]["correct"], 0)

    def test_required_counts_and_independent_usage(self):
        for field in ("prompt_n", "cache_n"):
            response = sample(9)
            del response["timings"][field]
            self.assertEqual(bench.evaluate(response, "warm")["cache_class"], "unknown")
        for field in ("prompt_tokens", "prompt_tokens_details"):
            response = sample(9)
            if field == "prompt_tokens":
                del response["usage"][field]
            else:
                del response["usage"][field]["cached_tokens"]
            self.assertEqual(bench.evaluate(response, "warm")["cache_class"], "unknown")
        response = sample(9)
        del response["metrics"]
        self.assertEqual(bench.evaluate(response, "warm")["prompt_tokens"], 41)
        del response["usage"]
        self.assertEqual(bench.evaluate(response, "warm")["cache_class"], "unknown")

    def test_profiles_and_mixed_timing_contracts(self):
        profile = bench.read_json(bench.HERE / "profile.schema.json")
        self.assertEqual(bench.profile_prompt_n_kind(profile), "total")
        profile["release"]["tag"] = "1.9.2-m1"
        profile["prompt_n_kind"] = "processed"
        with self.assertRaises(ValueError):
            bench.profile_prompt_n_kind(profile)
        profile.update(id="separate-local-test", workload="local-only")
        self.assertEqual(bench.profile_prompt_n_kind(profile), "processed")
        profile["prompt_n_kind"] = "total"
        with self.assertRaises(ValueError):
            bench.profile_prompt_n_kind(profile)
        with self.assertRaisesRegex(ValueError, "mixed"):
            bench.summarize([bench.evaluate(sample(n), "warm") for n in (41, 9)])

    def test_cli_rechecks_evidence_even_when_saved_class_is_stale(self):
        saved = {"phase": "warm", "cache_class": "unknown", "response": sample(9)}
        output = io.StringIO()
        args = [
            "benchmark.py",
            "summarize",
            "example.jsonl",
            "--prompt-n-kind",
            "auto",
            "--show-counts",
        ]
        with (
            patch.object(sys, "argv", args),
            patch.object(Path, "open", return_value=io.StringIO(json.dumps(saved))),
            redirect_stdout(output),
        ):
            self.assertEqual(bench.main(), 0)
        result = json.loads(output.getvalue())
        self.assertEqual(result["groups"]["warm"]["correct"], 1)
        self.assertEqual(result["counts"][0]["prompt_n"], 9)
        self.assertEqual(result["counts"][0]["processed_tokens"], 9)
        self.assertEqual(result["counts"][0]["prompt_tokens"], 41)


class ArchiveRecipe(unittest.TestCase):
    def test_checkout_has_benchmarks_while_git_archives_omit_them(self):
        if not shutil.which("git") or not (bench.TREE / ".git").exists():
            self.skipTest("needs a Git checkout")
        for extension in ("tar", "zip"):
            with self.subTest(extension=extension):
                paths = ("README.md", "dev/benchmarks", "dev/tests")
                data = subprocess.check_output(
                    ["git", "archive", "--format=" + extension, "HEAD", "--", *paths],
                    cwd=bench.TREE,
                )
                if extension == "tar":
                    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                        members = archive.getnames()
                else:
                    with zipfile.ZipFile(io.BytesIO(data)) as archive:
                        members = archive.namelist()
                self.assertIn("README.md", members)
                self.assertFalse(any(m.startswith(paths[1:]) for m in members))
        pin = bench.read_json(bench.HERE / "profile.json")["release"]["commit"]
        for name in ("README.md", "README.zh-CN.md"):
            readme = (bench.TREE / name).read_text()
            self.assertIn("git clone --single-branch --branch v1.8.1-m1-turbo ", readme)
            self.assertIn("git diff --quiet " + pin, readme)
            self.assertNotIn("](dev/benchmarks/", readme)
            self.assertIn(
                "/blob/v1.8.1-m1-turbo/dev/benchmarks/json_array/README.md", readme
            )
