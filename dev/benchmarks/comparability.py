"""Local provenance and admission checks shared by performance benchmarks."""

from __future__ import annotations

import hashlib
import json
import plistlib
import subprocess
import uuid


def machine_identity() -> str | None:
    """Identify the same physical Mac locally without storing its raw UUID.

    This pseudonym is for local comparisons, not public submissions.
    """
    try:
        data = subprocess.check_output(
            ["ioreg", "-a", "-rd1", "-c", "IOPlatformExpertDevice"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        identity = uuid.UUID(plistlib.loads(data)[0]["IOPlatformUUID"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError):
        return None
    if identity.int == 0:
        return None
    return hashlib.sha256(b"splash-local-machine-v1\0" + identity.bytes).hexdigest()


def sha256_evidence(value):
    if (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    ):
        return value
    return None


def local_environment():
    def command(*args):
        try:
            return subprocess.check_output(args, text=True, timeout=5).strip()
        except (OSError, subprocess.SubprocessError):
            return None

    source = command("pmset", "-g", "batt")
    power = command("pmset", "-g", "custom")
    return {
        "machine_id": machine_identity(),
        "os_build": command("sw_vers", "-buildVersion"),
        "power_source": source.splitlines()[0] if source else None,
        "power_settings": [
            line.strip()
            for line in power.splitlines()
            if "powermode" in line or "Power:" in line
        ]
        if power
        else None,
    }


def public_hardware():
    """Capture only hardware specifications needed in benchmark records."""
    try:
        data = json.loads(
            subprocess.check_output(
                [
                    "system_profiler",
                    "SPHardwareDataType",
                    "SPDisplaysDataType",
                    "-json",
                ],
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
        )
        hardware = data["SPHardwareDataType"][0]
        displays = data["SPDisplaysDataType"]
        macos = subprocess.check_output(["sw_vers"], text=True, timeout=5)
        return {
            "chip": hardware.get("chip_type"),
            "memory": hardware.get("physical_memory"),
            "gpu": [{"sppci_cores": gpu.get("sppci_cores")} for gpu in displays],
            "macos": macos.strip(),
        }
    except (
        OSError,
        subprocess.SubprocessError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
    ):
        return None


def canonical_digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def compare_fields(rows, labels, groups, permitted=()):
    """Return diagnostics and observed declared differences.

    Required evidence has a value in every row; None denotes insufficient
    evidence. Even a declared difference must be stable within each group.
    """
    problems, differences = [], []
    fields = sorted(set().union(*(row.keys() for row in rows)))
    for field in fields:
        values = [row.get(field) for row in rows]
        missing = [label for label, value in zip(labels, values) if value is None]
        if missing:
            problems.append(f"INSUFFICIENT {field}: missing from {', '.join(missing)}")
            continue
        a, b = ([values[i] for i in group] for group in groups)
        if any(value != a[0] for value in a[1:]) or any(
            value != b[0] for value in b[1:]
        ):
            problems.append(f"MISMATCH {field}: differs within A or B")
        elif a[0] != b[0]:
            if field in permitted:
                differences.append(field)
            else:
                problems.append(f"MISMATCH {field}: A and B differ")
    if permitted and not differences:
        problems.append("MISMATCH declared difference: no declared setting changed")
    return problems, differences
