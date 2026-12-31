import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from install import launcher, prewarm
from server.metrics import cache_summary


class Profiles(unittest.TestCase):
    def options(self, *flags):
        args = launcher.parse_args(["serve", "--model", "test/model", *flags])
        return args, launcher._server(args, Path("model"), Path("record"))[1]

    def test_profiles_and_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            args, env = self.options()
            self.assertFalse(args.persistent_cache)
            self.assertIsNone(args.max_memory)
            self.assertIsNone(args.expert_memory)
            for name in (
                "STABLE_TOOLS",
                "REQUIRE_FULL_OUTPUT",
                "ADAPTIVE_BRANCH_CACHE",
            ):
                self.assertNotIn("SPLASH_" + name, env)
            for size, memory, experts in [(64, 20, 8), (32, 24, 6)]:
                args, env = self.options("--profile", f"agent-{size}g")
                self.assertTrue(args.persistent_cache)
                self.assertEqual(args.max_memory, memory * 1024**3)
                self.assertEqual(args.expert_memory, experts * 1024**3)
                for name in (
                    "STABLE_TOOLS",
                    "REQUIRE_FULL_OUTPUT",
                    "ADAPTIVE_BRANCH_CACHE",
                ):
                    self.assertEqual(env["SPLASH_" + name], "1")

    def test_overrides_on_both_sides(self):
        args, env = self.options(
            "--max-memory",
            "22G",
            "--no-stable-tools",
            "--profile=agent-32g",
            "--expert-memory",
            "auto",
            "--no-require-full-output",
            "--no-adaptive-branch-cache",
            "--no-persistent-cache",
        )
        self.assertEqual(args.max_memory, 22 * 1024**3)
        self.assertIsNone(args.expert_memory)
        self.assertFalse(args.persistent_cache)
        for name in ("STABLE_TOOLS", "REQUIRE_FULL_OUTPUT", "ADAPTIVE_BRANCH_CACHE"):
            self.assertEqual(env["SPLASH_" + name], "0")


class Prewarm(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        for name in (
            "b",
            "a",
            "skip",
            "node_modules/x",
            "ignored/skip",
            "ignored/keep",
        ):
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(name)
        (self.root / ".gitignore").write_text("skip\nignored/*\n!ignored/keep\n")
        (self.root / "binary").write_bytes(b"\0")
        (self.root / "link").symlink_to("a")

    def test_collection(self):
        prompt, count = prewarm.collect(self.root, 1024)
        self.assertEqual(count, 4)
        self.assertLess(prompt.index("--- a "), prompt.index("--- b "))
        self.assertIn("--- ignored/keep ", prompt)
        self.assertEqual(prewarm.collect(self.root, 1024), (prompt, count))
        self.assertLessEqual(len(prewarm.collect(self.root, 32)[0].encode()), 32)

    def invoke(self, *flags):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(launcher.main(["prewarm", str(self.root), *flags]), 0)
        return out.getvalue()

    @patch("install.prewarm.request")
    @patch("os.getloadavg")
    def test_gates_and_request(self, load, request):
        self.assertIn("Dry run: 4 files", self.invoke("--dry-run"))
        load.return_value = (2, 0, 0)
        self.assertIn("Skipped", self.invoke("--max-load", "1"))
        request.assert_not_called()
        load.return_value = (1, 0, 0)
        request.return_value = {
            "ready": True,
            "scheduler": {"queued": 1},
            "instance": {"model": "test"},
        }
        self.assertIn("Skipped", self.invoke())
        self.assertEqual(request.call_count, 1)
        request.return_value["scheduler"]["queued"] = 0
        self.invoke("--url", "http://localhost:9123/", "--model", "alias")
        url, body = request.call_args.args
        self.assertEqual(url, "http://localhost:9123/v1/chat/completions")
        self.assertEqual(body["model"], "alias")
        self.assertEqual(body["max_tokens"], 1)
        self.assertEqual(
            body["messages"][0]["content"], prewarm.collect(self.root, 32768)[0]
        )

    @patch("install.prewarm.request")
    @patch("os.getloadavg")
    def test_unready_and_load_change(self, load, request):
        load.return_value = (0, 0, 0)
        request.return_value = {"ready": False}
        with patch("sys.stderr", io.StringIO()):
            self.assertEqual(launcher.main(["prewarm", str(self.root)]), 1)
        request.assert_called_once()
        request.reset_mock()
        request.return_value = {"ready": True, "instance": {"model": "test"}}
        load.side_effect = [(0, 0, 0), (2, 0, 0)]
        self.assertIn("Skipped", self.invoke())
        request.assert_called_once()

    def test_utf8_cap(self):
        (self.root / ".gitignore").write_text("*\n!a\n")
        (self.root / "a").write_text("你好")
        prompt, count = prewarm.collect(self.root, len(b"\n--- a ---\n") + 4)
        self.assertEqual((prompt, count), ("\n--- a ---\n你好"[:-1], 1))


class CacheSummary(unittest.TestCase):
    def test_ratio_and_hint(self):
        for prompt, cached, ratio, hint in [
            (0, 0, 0, False),
            (8191, 0, 0, False),
            (8192, 0, 0, True),
            (10000, 1000, 0.1, False),
            (10000, 10000, 1, False),
        ]:
            summary = cache_summary(prompt, cached)
            self.assertEqual(summary["cache_hit_ratio"], ratio)
            self.assertEqual("cache_hint" in summary, hint)
