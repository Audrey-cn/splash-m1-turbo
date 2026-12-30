import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dev.tests import gpu_idle


class GPUIdleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.check = gpu_idle.GPUCheck(Path(tmp.name) / "gpu.jsonl")

    def test_delta_and_transient_utilization(self):
        busy = dict(device=1, recovery=3, utilization=[100, 100, 100])
        low = dict(busy, utilization=[7, 2, 3])
        rows = [low, busy, low, low, low, dict(low, recovery=4)]
        with patch.object(gpu_idle, "sample", side_effect=rows), patch.object(
            gpu_idle.time, "sleep"
        ):
            self.check.idle("before")
            with self.assertRaisesRegex(RuntimeError, "recovered"):
                self.check.check("after")

    def test_sustained_busy_timeout(self):
        busy = dict(device=1, recovery=0, utilization=[100, 100, 100])
        with patch.object(gpu_idle, "sample", return_value=busy), patch.object(
            gpu_idle.time, "monotonic", side_effect=[0, 46, 46]
        ):
            with self.assertRaisesRegex(RuntimeError, "idle"):
                self.check.idle("after")
