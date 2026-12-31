"""Read Apple GPU counters without submitting work or changing display power."""

import json
import plistlib
import subprocess
import time
from pathlib import Path


def sample():
    data = subprocess.check_output(
        ["/usr/sbin/ioreg", "-a", "-r", "-l", "-c", "AGXAccelerator"], timeout=5
    )
    devices = plistlib.loads(data)
    if len(devices) != 1:
        raise RuntimeError("expected one Apple GPU for this benchmark")
    device = devices[0]
    stats = device["PerformanceStatistics"]
    busy = [stats[f"{name} Utilization %"] for name in ("Device", "Renderer", "Tiler")]
    if not all(0 <= value <= 100 for value in busy):
        raise ValueError("invalid Apple GPU utilization")
    return dict(
        time=time.time(),
        device=device["IORegistryEntryID"],
        recovery=stats["recoveryCount"],
        utilization=busy,
    )


class GPUCheck:
    """One baseline for a whole series. Never attempt a reset on failure."""

    def __init__(self, path: Path):
        self.path = path
        self.baseline = None
        self.next_sample = 0.0

    def check(self, phase="running"):
        if phase == "running" and time.monotonic() < self.next_sample:
            return
        row = sample()
        with self.path.open("a") as out:
            print(json.dumps(dict(phase=phase, **row)), file=out)
        self.next_sample = time.monotonic() + 8
        current = row["device"], row["recovery"]
        if self.baseline is None:
            self.baseline = current
        if current != self.baseline:
            raise RuntimeError(
                f"GPU changed or recovered during {phase}, see {self.path}"
            )
        return max(row["utilization"])

    def idle(self, phase):
        # Allow desktop work, but require a sustained drop after the job exits.
        deadline = time.monotonic() + 45
        quiet = 0
        while True:
            quiet = quiet + 1 if self.check(phase) < 85 else 0
            if quiet == 3:
                return
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"GPU did not return to idle during {phase}, see {self.path}"
                )
            time.sleep(2)
