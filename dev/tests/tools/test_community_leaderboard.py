"""Model-free, synthetic-only tests for the reviewed leaderboard."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dev.benchmarks import leaderboard, submission
from dev.benchmarks.comparability import canonical_digest
from dev.tests.tools.test_benchmark_submission import json64_fixture


def synthetic_summary(rates, *, chip="Apple M1 Max", gpu=24, ram=64, offset=0):
    """Temporary simulated recorded-format submission; never a community score."""
    run, rows = json64_fixture()
    for host in [
        run["host_before"],
        run["host_after"],
        *[t["host_before"] for t in run["trial_records"]],
    ]:
        host["chip"] = chip
        host["gpu"] = [{"sppci_cores": str(gpu)}]
        host["memory"] = f"{ram} GB"
    for row in rows:
        index = row["trial"] - 1
        value = rates[index] if row["phase"] == "cold" else rates[index] + 10
        row["response"]["timings"]["predicted_per_second"] = value
        row["response"]["timings"]["predicted_ms"] = 2000 + 10 * index + offset
        row["client_elapsed_s"] = (3000 + 11 * index + offset) / 1000
    return submission.export_json64(run, rows)


def entry(identifier, doc=None, status="approved", replaces=None):
    return {
        "id": identifier,
        "file": identifier + ".json",
        "sha256": canonical_digest(doc) if doc is not None else None,
        "status": status,
        "credit": None,
        "replaces": replaces,
    }


def eligible(doc, identifier, phase="cold", replaces=None):
    item, reason = leaderboard.candidate(
        doc, phase, entry(identifier, doc, replaces=replaces)
    )
    if reason:
        raise AssertionError(reason)
    return item


class RankingTests(unittest.TestCase):
    def test_two_device_configs_tie_and_third_rank(self):
        a = synthetic_summary([80, 82, 84, 86, 88], chip="Apple M1 Max", gpu=24)
        b = synthetic_summary(
            [82, 83, 84, 85, 86], chip="Apple M2 Max", gpu=30, offset=100
        )
        c = synthetic_summary([70, 71, 72, 73, 74], chip="Apple M1 Pro", gpu=16)
        groups, rejected = leaderboard.rank_candidates(
            [
                eligible(a, "synthetic-a"),
                eligible(b, "synthetic-b"),
                eligible(c, "synthetic-c"),
            ]
        )
        self.assertFalse(rejected)
        self.assertEqual(len(groups), 1)
        self.assertEqual([row["rank"] for row in groups[0]["configs"]], [1, 1, 3])
        self.assertEqual(
            [row["decode"]["median"] for row in groups[0]["configs"]], [84, 84, 72]
        )

    def test_same_configuration_repetitions_are_one_observation(self):
        a = synthetic_summary([80, 82, 84, 86, 88])
        b = synthetic_summary([81, 83, 85, 87, 89], offset=100)
        groups, rejected = leaderboard.rank_candidates(
            [eligible(a, "synthetic-a"), eligible(b, "synthetic-b")]
        )
        self.assertEqual(rejected, [])
        configs = groups[0]["configs"]
        self.assertEqual(len(configs), 1)
        self.assertIsNone(configs[0]["rank"])
        self.assertEqual(configs[0]["valid"], 10)
        self.assertEqual(configs[0]["decode"]["median"], 84.5)
        self.assertEqual(len(configs[0]["sources"]), 2)

    def test_workload_configuration_cache_and_model_groups_do_not_mix(self):
        a = synthetic_summary([80, 82, 84, 86, 88])
        base = eligible(a, "synthetic-base")
        for field, value in [
            ("kv_format", "int8"),
            ("context_tokens", 32768),
            ("quantization", "different"),
            ("ane_mixer", True),
            ("concurrency", 2),
            ("vision", True),
            ("expert_memory_bytes", 9),
        ]:
            with self.subTest(field=field):
                b = copy.deepcopy(a)
                b["settings"][field] = value
                groups, _ = leaderboard.rank_candidates(
                    [base, eligible(b, "synthetic-change")]
                )
                self.assertEqual(len(groups), 2)
        for section, field, value in [
            ("engine", "build_sha256", "e" * 64),
            ("models", "target_sha256", "a" * 64),
            ("models", "draft_sha256", "b" * 64),
        ]:
            b = copy.deepcopy(a)
            b[section][field] = value
            self.assertNotEqual(
                base["group_id"], eligible(b, "synthetic-change")["group_id"]
            )
        b = copy.deepcopy(a)
        b["workload_sha256"] = "3" * 64
        self.assertNotEqual(
            base["group_id"], eligible(b, "synthetic-change")["group_id"]
        )
        self.assertNotEqual(
            base["group_id"], eligible(a, "synthetic-warm", "warm")["group_id"]
        )

    def test_missing_fields_failures_and_empty_groups(self):
        a = synthetic_summary([80, 82, 84, 86, 88])
        b = copy.deepcopy(a)
        b["settings"]["kv_format"] = None
        item, reason = leaderboard.candidate(b, "cold", entry("synthetic-missing", b))
        self.assertIsNone(item)
        self.assertEqual(reason, "missing_comparison_fields")
        # Simulate an extra failed attempt, which remains visible but cannot score.
        b = copy.deepcopy(a)
        failure = copy.deepcopy(b["trials"][0])
        failure.update(
            trial=11,
            eligible=False,
            correctness="incorrect",
            failure="incorrect_output",
            decode_tok_s=9999,
        )
        b["trials"].append(failure)
        b["groups"] = submission.group_summary(b["trials"])
        group, rejected = leaderboard.rank_candidates(
            [eligible(b, "synthetic-failure")]
        )
        row = group[0]["configs"][0]
        self.assertEqual(row["valid"], 5)
        self.assertEqual(row["attempts"], 6)
        self.assertEqual(row["failed"], 1)
        self.assertEqual(row["decode"]["median"], 84)
        self.assertFalse(rejected)
        self.assertIn(
            "Contribute a verified public JSON64 result",
            leaderboard.markdown({"groups": [], "reviews": []}),
        )

    def test_duplicate_and_partial_overlap_cannot_inflate_samples(self):
        a = synthetic_summary([80, 82, 84, 86, 88])
        b = copy.deepcopy(a)
        b["trials"].reverse()
        for i, row in enumerate(b["trials"], 1):
            row["trial"] = i
        c = synthetic_summary([80, 90, 91, 92, 93])
        groups, rejected = leaderboard.rank_candidates(
            [
                eligible(a, "synthetic-a"),
                eligible(b, "synthetic-b"),
                eligible(c, "synthetic-c"),
            ]
        )
        self.assertEqual(groups[0]["configs"][0]["valid"], 5)
        self.assertEqual([r[2] for r in rejected], ["duplicate_submission"] * 2)
        b = copy.deepcopy(a)
        b["trials"][2] = copy.deepcopy(b["trials"][0])
        b["trials"][2]["trial"] = 3
        item, reason = leaderboard.candidate(b, "cold", entry("synthetic-repeated", b))
        self.assertIsNone(item)
        self.assertEqual(reason, "duplicate_samples_within_run")

    def test_copied_trials_cannot_create_another_hardware_rank(self):
        a = synthetic_summary([80, 82, 84, 86, 88])
        b = copy.deepcopy(a)
        b["hardware"]["chip"] = "Apple M2 Max"
        b["hardware"]["gpu_cores"] = 30
        groups, rejected = leaderboard.rank_candidates(
            [eligible(a, "synthetic-a"), eligible(b, "synthetic-copy")]
        )
        self.assertEqual(len(groups[0]["configs"]), 1)
        self.assertIsNone(groups[0]["configs"][0]["rank"])
        self.assertEqual(rejected[0][2], "duplicate_submission")

    def test_old_or_elevated_thermal_evidence_cannot_be_ranked(self):
        doc = synthetic_summary([80, 82, 84, 86, 88])
        doc["review"].pop("thermal_state")
        item, reason = leaderboard.candidate(doc, "cold", entry("synthetic-old", doc))
        self.assertIsNone(item)
        self.assertEqual(reason, "thermal_evidence_required")
        doc["review"]["thermal_state"] = "non_nominal"
        item, reason = leaderboard.candidate(doc, "cold", entry("synthetic-hot", doc))
        self.assertIsNone(item)
        self.assertEqual(reason, "thermal_evidence_required")

    def test_withdrawn_samples_only_explicitly_replaced(self):
        a = synthetic_summary([80, 82, 84, 86, 88])
        withdrawn = eligible(a, "synthetic-old")
        groups, rejected = leaderboard.rank_candidates(
            [eligible(a, "synthetic-copy")], [withdrawn]
        )
        self.assertEqual(groups, [])
        self.assertEqual(rejected[0][2], "withdrawn_duplicate")
        corrected = copy.deepcopy(a)
        corrected["engine"]["source_commit"] = "a" * 40
        groups, rejected = leaderboard.rank_candidates(
            [eligible(corrected, "synthetic-new", replaces="synthetic-old")],
            [withdrawn],
        )
        self.assertEqual(len(groups), 1)
        self.assertFalse(rejected)


class LocalReviewTests(unittest.TestCase):
    def setUp(self):
        try:
            import jsonschema  # noqa: F401
        except ImportError:
            self.skipTest("project JSON Schema validator unavailable")
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = self.root / "review.json"

    def save(self, identifier, doc):
        leaderboard.write_json(self.root / f"{identifier}.json", doc)

    def review(self, identifier, status, *extra):
        return leaderboard.main(
            [
                "review",
                "--manifest",
                str(self.manifest),
                "--submissions",
                str(self.root),
                "--id",
                identifier,
                "--status",
                status,
                *extra,
            ]
        )

    def test_review_pin_pending_synthetic_withdrawal_and_correction(self):
        doc = synthetic_summary([80, 82, 84, 86, 88])
        self.save("synthetic-first", doc)
        self.save("synthetic-pending", synthetic_summary([70, 71, 72, 73, 74]))
        self.assertEqual(
            self.review(
                "synthetic-first", "approved", "--file", "synthetic-first.json"
            ),
            0,
        )
        self.assertEqual(
            self.review(
                "synthetic-pending", "pending", "--file", "synthetic-pending.json"
            ),
            0,
        )
        manifest = leaderboard.read_manifest(self.manifest)
        board, documents = leaderboard.build_board(manifest, self.root)
        self.assertEqual(len(board["groups"]), 2)
        self.assertEqual(board["groups"][0]["configs"][0]["valid"], 5)
        self.assertEqual(len(board["groups"][0]["configs"]), 1)
        self.assertIn("synthetic-pending", documents)
        self.assertEqual(self.review("synthetic-first", "withdrawn"), 0)
        with mock.patch("sys.stderr"):
            self.assertEqual(self.review("synthetic-first", "approved"), 1)
        board, documents = leaderboard.build_board(
            leaderboard.read_manifest(self.manifest), self.root
        )
        self.assertEqual(board["groups"], [])
        self.assertNotIn("synthetic-first", documents)
        corrected = copy.deepcopy(doc)
        corrected["engine"]["source_commit"] = "a" * 40
        self.save("synthetic-corrected", corrected)
        self.assertEqual(
            self.review(
                "synthetic-corrected",
                "approved",
                "--file",
                "synthetic-corrected.json",
                "--replaces",
                "synthetic-first",
            ),
            0,
        )
        board, _ = leaderboard.build_board(
            leaderboard.read_manifest(self.manifest), self.root
        )
        self.assertEqual(board["groups"][0]["configs"][0]["valid"], 5)
        changed = copy.deepcopy(corrected)
        changed["engine"]["source_commit"] = "b" * 40
        self.save("synthetic-corrected", changed)
        board, docs = leaderboard.build_board(
            leaderboard.read_manifest(self.manifest), self.root
        )
        self.assertEqual(board["groups"], [])
        self.assertNotIn("synthetic-corrected", docs)
        self.assertIn(
            "content_changed",
            next(
                r["reasons"]
                for r in board["reviews"]
                if r["id"] == "synthetic-corrected"
            ),
        )

    def test_synthetic_marker_never_enters_live_board_and_approval_rejected(self):
        doc = synthetic_summary([80, 82, 84, 86, 88])
        doc["record_kind"] = "synthetic"
        doc["review"]["eligible_groups_for_review"] = []
        self.save("synthetic-demo", doc)
        with mock.patch("sys.stderr"):
            self.assertEqual(
                self.review(
                    "synthetic-demo", "approved", "--file", "synthetic-demo.json"
                ),
                1,
            )
        manifest = {"version": 1, "entries": [entry("synthetic-demo", doc)]}
        board, _ = leaderboard.build_board(manifest, self.root)
        self.assertEqual(board["groups"], [])
        self.assertIn("synthetic", board["reviews"][0]["reasons"])

    def test_reviewed_only_output_excludes_unadmitted_records(self):
        good = synthetic_summary([80, 82, 84, 86, 88])
        other = synthetic_summary([90, 91, 92, 93, 94], offset=100)
        entries = []
        for identifier, doc, status in [
            ("synthetic-a", good, "approved"),
            ("synthetic-copy", good, "approved"),
            ("synthetic-pending", other, "pending"),
            ("synthetic-rejected", other, "rejected"),
            ("synthetic-withdrawn", other, "withdrawn"),
        ]:
            self.save(identifier, doc)
            entries.append(entry(identifier, doc, status))
        output = self.root / "reviewed-only"
        leaderboard.render(
            {"version": 1, "entries": entries}, self.root, output, reviewed_only=True
        )
        files = sorted(
            str(p.relative_to(output)) for p in output.rglob("*") if p.is_file()
        )
        self.assertEqual(files, ["Leaderboard.md", "summaries/synthetic-a.json"])
        markdown = (output / "Leaderboard.md").read_text()
        self.assertIn("synthetic-a", markdown)
        self.assertNotIn("Local review ledger", markdown)
        for item in entries[1:]:
            self.assertNotIn(item["id"], markdown)

    def test_deterministic_markdown_and_html_preview(self):
        a = synthetic_summary([80, 82, 84, 86, 88])
        b = synthetic_summary([90, 91, 92, 93, 94], chip="Apple M2 Max", gpu=30)
        self.save("synthetic-a", a)
        self.save("synthetic-b", b)
        entries = [entry("synthetic-a", a), entry("synthetic-b", b)]
        manifest = {"version": 1, "entries": entries}
        a_board, _ = leaderboard.build_board(manifest, self.root)
        b_board, _ = leaderboard.build_board(
            {"version": 1, "entries": entries[::-1]}, self.root
        )
        self.assertEqual(a_board, b_board)
        output = self.root / "preview"
        leaderboard.render(manifest, self.root, output)
        self.assertEqual(
            (output / "Leaderboard.md").read_text(), leaderboard.markdown(a_board)
        )
        html = (output / "index.html").read_text()
        self.assertIn('id="board-data"', html)
        self.assertNotIn("<!-- BOARD_DATA -->", html)
        self.assertTrue((output / "summaries/synthetic-a.json").is_file())


if __name__ == "__main__":
    unittest.main()
