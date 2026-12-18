# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Thread and core control, and the machine record every report carries."""

import os
import platform
import resource
import subprocess
import sys
import threading
from collections.abc import Mapping
from pathlib import Path


PROC = Path("/proc")
SYSFS_CPU = Path("/sys/devices/system/cpu")


def single_thread_env() -> dict[str, str]:
    """Return the environment variables that keep a child process to one compute thread and off the GPU."""
    return {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }


def require_single_thread_env(environ: Mapping[str, str] | None = None) -> None:
    """Raise RuntimeError naming every variable of `single_thread_env()` that the environment lacks."""
    environ = os.environ if environ is None else environ
    wrong = [name for name, value in single_thread_env().items() if environ.get(name) != value]
    if wrong:
        raise RuntimeError(
            f"not a single-thread process: set {', '.join(wrong)} before Python starts "
            "(`python -m openvad_bench` does this for its children)"
        )


def pin(cpu: int) -> None:
    """Set the affinity of every thread in /proc/self/task to {cpu} and check each."""
    if sys.platform != "linux":
        raise RuntimeError("pinning needs Linux")
    tids = [int(entry.name) for entry in (PROC / "self" / "task").iterdir()]
    for tid in tids:
        try:
            os.sched_setaffinity(tid, {cpu})
        except ProcessLookupError:  # the thread exited between the listing and now
            continue
    for tid in tids:
        try:
            got = os.sched_getaffinity(tid)
        except ProcessLookupError:
            continue
        if got != {cpu}:
            raise AssertionError(f"thread {tid} is allowed on {sorted(got)}, not only on cpu {cpu}")


def peak_rss_mb() -> float:
    """Return the peak resident set size of this process in MB (ru_maxrss is KiB on Linux, bytes on macOS)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024


def _cpuinfo() -> dict[str, str]:
    """The key-value pairs of the first processor block of /proc/cpuinfo."""
    block: dict[str, str] = {}
    for line in (PROC / "cpuinfo").read_text().splitlines():
        if not line.strip():
            break
        key, _, value = line.partition(":")
        block[key.strip()] = value.strip()
    return block


def _sysctl(name: str) -> str | None:
    """Return `sysctl -n name` on macOS, or None when it fails."""
    try:
        out = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _mac_flags() -> list[str]:
    """The `sysctl hw.optional` features that are 1 on macOS."""
    try:
        out = subprocess.run(["sysctl", "hw.optional"], capture_output=True, text=True, timeout=5, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return sorted(line.split(":")[0].removeprefix("hw.optional.") for line in out.splitlines() if line.endswith(": 1"))


def _commit() -> str | None:
    """Return `git rev-parse HEAD` of the repository holding this file, or None."""
    try:
        out = subprocess.run(
            ["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def machine_record() -> dict:
    """Return the report fields of docs/project/notes/build-and-hardware.md as a JSON-serialisable dict."""
    linux = sys.platform == "linux"
    info = _cpuinfo() if linux else {}
    governors = (
        sorted({p.read_text().strip() for p in SYSFS_CPU.glob("cpufreq/policy*/scaling_governor")}) if linux else []
    )
    boost_file = SYSFS_CPU / "cpufreq" / "boost"  # shortcut: AMD and acpi-cpufreq only, intel_pstate reports null
    return {
        "machine": platform.node(),
        "cpu_model": info.get("model name") or _sysctl("machdep.cpu.brand_string") or platform.processor() or None,
        "kernel": platform.release(),
        "python": platform.python_version(),
        "flags": info.get("flags", "").split() if linux else _mac_flags(),
        "governor": governors or None,
        "boost": boost_file.read_text().strip() == "1" if linux and boost_file.is_file() else None,
        "commit": _commit(),
        "threads": sum(1 for _ in (PROC / "self" / "task").iterdir()) if linux else threading.active_count(),
        "pinning": sorted(os.sched_getaffinity(0)) if linux else None,
        "load_average": list(os.getloadavg()),
    }
