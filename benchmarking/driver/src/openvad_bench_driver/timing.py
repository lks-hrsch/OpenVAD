# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Time one system at one chunk size: warm-up, then runs that rotate over cores."""

import argparse
import gc
import json
import os
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .hold import buffering_delay
from .machine import machine_record, pin
from .protocol import Detector, Pair
from .run import load_audio_checked, load_detector, load_manifest, manifest_rate
from .stream import _event, chunk_bounds


CPU_WALL_LIMIT = 1.05

# Module attributes so that tests can script the clocks; _timed_pass binds _clock_ns to a local.
_clock_ns = time.perf_counter_ns
_wall_seconds = time.perf_counter
_cpu_seconds = time.process_time
_thread_seconds = time.thread_time


class TimingError(RuntimeError):
    """A timed run broke the rules: other outputs than the warm-up, or more CPU time than one thread can use."""


class _EmptyDetector:
    """Returns nothing: what is left is the driver's own loop and clock overhead."""

    def reset(self, sample_rate: int) -> None:
        """Do nothing."""

    def push(self, chunk: np.ndarray) -> list[Pair]:
        """Return no pair."""
        return []

    def flush(self) -> list[Pair]:
        """Return no pair."""
        return []

    def meta(self) -> dict:
        """Return no keys."""
        return {}


def _timed_pass(detector: Detector, chunks: list[list[np.ndarray]], sample_rate: int, core: int):
    """Pin to `core`, push every file once with gc off; return (outputs, push_ns, flush_ns, cpu_s, wall_s, thread_s)."""
    pin(core)
    clock = _clock_ns
    push_ns = np.empty(sum(len(c) for c in chunks), np.int64)
    flush_ns = 0
    outputs: list[tuple] = []
    gc_was_on = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        thread0 = _thread_seconds()  # encloses the process CPU interval, so one thread never reads below it
        cpu0, wall0 = _cpu_seconds(), _wall_seconds()
        i = 0
        for file_index, file_chunks in enumerate(chunks):
            detector.reset(sample_rate)  # outside the clock
            pushed = 0
            for chunk in file_chunks:
                t0 = clock()
                pairs = detector.push(chunk)
                t1 = clock()
                push_ns[i] = t1 - t0
                i += 1
                pushed += len(chunk)
                outputs.extend((file_index, pushed, end, prob) for end, prob in pairs)
            t0 = clock()
            pairs = detector.flush()
            t1 = clock()
            flush_ns += t1 - t0
            outputs.extend((file_index, pushed, end, prob) for end, prob in pairs)
        cpu, wall = _cpu_seconds() - cpu0, _wall_seconds() - wall0
        thread = _thread_seconds() - thread0
    finally:
        if gc_was_on:
            gc.enable()
    return outputs, push_ns, flush_ns, cpu, wall, thread


def _percentiles(push_ns: np.ndarray) -> dict[str, int]:
    """Return push_ns_p50, push_ns_p99 and push_ns_max of an array of push times in ns."""
    p50, p99 = np.percentile(push_ns, [50, 99], method="higher")
    return {"push_ns_p50": int(p50), "push_ns_p99": int(p99), "push_ns_max": int(push_ns.max())}


def _require_causal(meta: dict) -> None:
    """Refuse a non-causal system."""
    if not meta["causal"]:
        raise ValueError("the system is not causal: a whole-file system has no speed figure")


def time_system(
    detector_factory: Callable[[], Detector],
    files: list[np.ndarray],
    sample_rate: int,
    chunk_samples: int,
    cores: list[int],
    runs: int = 10,
) -> dict:
    """Time `runs` passes over `files`, pinned to cores[i % len(cores)], and return the timing.json fields."""
    if not files or not cores or runs < 1:
        raise ValueError("time_system needs files, cores and at least one run")
    chunks = [[f[o : o + n] for o, n in chunk_bounds(len(f), chunk_samples)] for f in files]
    audio_seconds = sum(len(f) for f in files) / sample_rate
    detector = detector_factory()
    meta = detector.meta()
    _require_causal(meta)

    reference, *_ = _timed_pass(detector, chunks, sample_rate, cores[0])  # warm-up
    if not reference:  # a latency of lookahead_ms alone would look like a result
        raise TimingError("the warm-up emitted no pair: there is nothing to time")
    previous_end: dict[int, int] = {}  # the timed passes bypass stream_file, so its pair rules are applied here
    events = []
    for file_index, emit, end, prob in reference:
        events.append(_event((end, prob), emit, previous_end.get(file_index, 0), causal=True))
        previous_end[file_index] = events[-1].end_sample
    entries, pushes = [], []
    for i in range(runs):
        core = cores[i % len(cores)]
        outputs, push_ns, flush_ns, cpu, wall, thread = _timed_pass(detector, chunks, sample_rate, core)
        if outputs != reference:
            raise TimingError(f"run {i} on core {core} gave other outputs than the warm-up")
        if cpu > CPU_WALL_LIMIT * wall:
            raise TimingError(
                f"run {i} on core {core} used {cpu:.3f} s of CPU in {wall:.3f} s of wall time: not one thread"
            )
        if cpu > CPU_WALL_LIMIT * thread:  # threads sharing the one pinned core never exceed wall time
            raise TimingError(
                f"run {i} on core {core} used {cpu:.3f} s of CPU, {thread:.3f} s on the calling thread: not one thread"
            )
        seconds = (int(push_ns.sum()) + flush_ns) / 1e9
        entries.append(
            {"core": core, "seconds": seconds, "wall_seconds": wall, "cpu_seconds": cpu, "rtf": seconds / audio_seconds}
            | _percentiles(push_ns)
        )
        pushes.append(push_ns)

    empty_rtf = []
    for i in range(runs):
        _, push_ns, flush_ns, *_ = _timed_pass(_EmptyDetector(), chunks, sample_rate, cores[i % len(cores)])
        empty_rtf.append((int(push_ns.sum()) + flush_ns) / 1e9 / audio_seconds)

    rtf = np.array([e["rtf"] for e in entries])
    return {
        **meta,
        "runs": entries,
        "rtf_mean": float(rtf.mean()),
        "rtf_std": float(rtf.std(ddof=1)) if runs > 1 else 0.0,
        **_percentiles(np.concatenate(pushes)),
        "audio_seconds": audio_seconds,
        "warmup_core": cores[0],
        "outputs_identical": True,
        "empty_detector_rtf_mean": float(np.mean(empty_rtf)),
        "algorithmic_latency_ms": buffering_delay(events) * 1000 / sample_rate + meta["lookahead_ms"],
    }


def cmd_time(args: argparse.Namespace) -> int:
    """Run `time_system` on every file of the manifest and write timing.json atomically."""
    rows = load_manifest(args.manifest)
    detector = load_detector(args.adapter, args.system, args.weights_dir)
    _require_causal(detector.meta())  # a bad row fails before gigabytes of audio are read
    rate = manifest_rate(args.manifest)
    # all audio is in memory before the clock starts
    files = [load_audio_checked(args.cache, row, rate) for row in rows]
    result = time_system(
        lambda: detector,
        files,
        rate,
        args.chunk_samples,
        args.cores,
        args.runs,
    )
    result["system"] = args.system
    # every file under --weights-dir (the driver cannot tell a pinned file from a stray one); null when there is none
    weights = [p for p in Path(args.weights_dir).rglob("*") if p.is_file()]
    result["weights_bytes"] = sum(p.stat().st_size for p in weights) if weights else None
    result |= machine_record()
    result["pinning"] = sorted({run["core"] for run in result["runs"]})  # machine_record() sees the last pass only
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True))
    os.replace(tmp, out)
    return 0
