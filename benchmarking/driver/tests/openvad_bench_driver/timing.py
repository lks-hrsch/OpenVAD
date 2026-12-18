# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import gc
import itertools
import json
import os
import sys
import threading
import time

import numpy as np
import pytest

from driver_support import (
    ScriptedDetector,
    WindowDetector,
    cli_argv,
    default_meta,
    install_adapter,
    make_dataset,
    scripted_clock,
)
from openvad_bench_driver import __main__ as cli
from openvad_bench_driver import timing
from openvad_bench_driver.protocol import PairError
from openvad_bench_driver.timing import TimingError, time_system


SR = 16_000
FILE = [np.full(1600, 0.4, np.float32)]  # 0.1 s of audio; chunk 512 gives 4 pushes (512, 512, 512, 64) and a flush
linux_only = pytest.mark.skipif(sys.platform != "linux", reason="Linux only")


@pytest.fixture
def calm_cpu(monkeypatch):
    """Passes of a few microseconds are too short for process CPU time to be compared with wall time."""
    monkeypatch.setattr(timing, "_cpu_seconds", lambda: 0.0)


@pytest.fixture
def pins(monkeypatch):
    """Record the cores that time_system pins to instead of pinning."""
    seen: list[int] = []
    monkeypatch.setattr(timing, "pin", seen.append)
    return seen


def factory(detector=None):
    detector = detector or WindowDetector(512)
    return lambda: detector


def test_runs_rotate_over_cores(calm_cpu, pins):
    result = time_system(factory(), FILE, SR, 512, [3, 7], runs=3)
    assert pins == [3, 3, 7, 3, 3, 7, 3]  # warm-up, three runs, three empty-detector passes
    assert [run["core"] for run in result["runs"]] == [3, 7, 3]
    assert result["warmup_core"] == 3


@linux_only
def test_runs_are_really_pinned_to_their_core(calm_cpu, restore_affinity):
    cores = sorted(restore_affinity)[:2]
    seen: list[set[int]] = []

    class Spy(WindowDetector):
        def push(self, chunk):
            seen.append(os.sched_getaffinity(0))
            return super().push(chunk)

    result = time_system(factory(Spy(512)), FILE, SR, 512, cores, runs=2)
    assert {frozenset(s) for s in seen} == {frozenset({c}) for c in cores}
    assert [run["core"] for run in result["runs"]] == [cores[i % len(cores)] for i in range(2)]


def test_only_push_and_flush_are_timed(calm_cpu, pins):
    class SlowReset(WindowDetector):
        def reset(self, sample_rate):
            time.sleep(0.1)
            super().reset(sample_rate)

    result = time_system(factory(SlowReset(512)), FILE, SR, 512, [0], runs=2)
    for run in result["runs"]:
        assert run["seconds"] < 0.05
        assert run["wall_seconds"] >= 0.1  # the pass wall clock includes the reset


def test_the_clock_is_read_twice_per_push_and_flush_and_nowhere_else(calm_cpu, pins, monkeypatch):
    reads: list[int] = []
    monkeypatch.setattr(timing, "_clock_ns", lambda: reads.append(0) or len(reads))
    time_system(factory(), FILE, SR, 512, [0], runs=2)
    assert len(reads) == 2 * (4 + 1) * (1 + 2 + 2)  # (4 pushes + flush) x (warm-up + 2 runs + 2 empty passes)


def test_chunks_are_cut_before_the_first_clock_read(calm_cpu, pins, monkeypatch):
    log: list[str] = []
    real_bounds = timing.chunk_bounds
    monkeypatch.setattr(timing, "chunk_bounds", lambda n, c: log.append("cut") or real_bounds(n, c))
    monkeypatch.setattr(timing, "_clock_ns", lambda: log.append("tick") or len(log))
    time_system(factory(), FILE * 3, SR, 512, [0], runs=1)
    assert log[:3] == ["cut", "cut", "cut"]
    assert "cut" not in log[3:]


def test_statistics_against_hand_computed_values(calm_cpu, pins, monkeypatch):
    """One file of 0.1 s; each pass has five timed calls (four pushes, one flush)."""
    passes = [[1] * 5, [200_000] * 5, [400_000] * 5, [600_000] * 5, [100] * 5, [100] * 5, [100] * 5]
    monkeypatch.setattr(timing, "_clock_ns", scripted_clock(passes))
    result = time_system(factory(), FILE, SR, 512, [0], runs=3)
    assert result["audio_seconds"] == 0.1
    seconds = [run["seconds"] for run in result["runs"]]
    assert seconds == pytest.approx([1e-3, 2e-3, 3e-3])  # five calls of 200 us, 400 us, 600 us
    assert [run["rtf"] for run in result["runs"]] == pytest.approx([0.01, 0.02, 0.03])
    for run, ns in zip(result["runs"], [200_000, 400_000, 600_000], strict=True):
        assert (run["push_ns_p50"], run["push_ns_p99"], run["push_ns_max"]) == (ns, ns, ns)
    assert result["rtf_mean"] == pytest.approx(0.02)
    assert result["rtf_std"] == pytest.approx(0.01)  # sample standard deviation of 0.01, 0.02, 0.03
    # twelve pushes: four each of 200, 400 and 600 us; "higher" percentiles take index 6 and 11 of the sorted twelve
    assert (result["push_ns_p50"], result["push_ns_p99"], result["push_ns_max"]) == (400_000, 600_000, 600_000)
    assert result["empty_detector_rtf_mean"] == pytest.approx(5e-6)  # five calls of 100 ns over 0.1 s
    assert result["outputs_identical"] is True


def test_rtf_is_seconds_over_audio(calm_cpu, pins):
    result = time_system(factory(), FILE * 2, SR, 512, [0], runs=2)
    assert result["audio_seconds"] == pytest.approx(0.2)
    for run in result["runs"]:
        assert run["rtf"] == pytest.approx(run["seconds"] / 0.2)


def test_result_keys_and_the_detector_meta(calm_cpu, pins):
    result = time_system(
        factory(WindowDetector(512, meta=default_meta(system="x", lookahead_ms=30.0))), FILE, SR, 512, [0], runs=2
    )
    timing_keys = {"rtf_mean", "rtf_std", "push_ns_p50", "push_ns_p99", "push_ns_max", "audio_seconds", "warmup_core"}
    assert timing_keys | {"runs", "outputs_identical", "empty_detector_rtf_mean", "algorithmic_latency_ms"} <= set(
        result
    )
    run_keys = {"core", "seconds", "wall_seconds", "cpu_seconds", "rtf", "push_ns_p50", "push_ns_p99", "push_ns_max"}
    assert set(result["runs"][0]) == run_keys
    assert "runtime" in result  # the detector's meta() is merged in flat
    assert result["system"] == "x"


def test_algorithmic_latency_is_buffering_delay_plus_lookahead(calm_cpu, pins):
    detector = WindowDetector(512, meta=default_meta(lookahead_ms=30.0))
    result = time_system(factory(detector), [np.zeros(3200, np.float32)], SR, 160, [0], runs=1)
    assert result["algorithmic_latency_ms"] == 8.0 + 30.0  # pair end 512 emitted at 640: 128 samples = 8 ms


def test_the_factory_is_called_once(calm_cpu, pins):
    calls = []
    time_system(lambda: calls.append(1) or WindowDetector(512), FILE, SR, 512, [0], runs=3)
    assert calls == [1]


def test_outputs_must_be_identical(calm_cpu, pins):
    class Changing(WindowDetector):
        def _prob(self, lo, hi):
            return 0.5 if len(self.resets) == 1 else 0.75  # the warm-up gives 0.5, every later pass 0.75

    with pytest.raises(TimingError, match=r"run 0 on core 4 gave other outputs than the warm-up"):
        time_system(factory(Changing(512)), FILE, SR, 512, [4], runs=3)


def test_gc_is_off_in_every_pass_and_back_on_afterwards(calm_cpu, pins):
    states: list[bool] = []

    class Probe(WindowDetector):
        def push(self, chunk):
            states.append(gc.isenabled())
            return super().push(chunk)

    assert gc.isenabled()
    time_system(factory(Probe(512)), FILE, SR, 512, [0], runs=2)
    assert states
    assert not any(states)
    assert gc.isenabled()


def test_gc_is_back_on_after_a_failed_run(calm_cpu, pins):
    class Changing(WindowDetector):
        def _prob(self, lo, hi):
            return 0.5 if len(self.resets) == 1 else 0.75

    with pytest.raises(TimingError):
        time_system(factory(Changing(512)), FILE, SR, 512, [0], runs=2)
    assert gc.isenabled()


def test_more_cpu_time_than_wall_time_fails_the_run(pins, monkeypatch):
    ticks = itertools.count(0, 10)  # every read of the CPU clock jumps 10 s while the pass takes microseconds
    monkeypatch.setattr(timing, "_cpu_seconds", lambda: float(next(ticks)))
    with pytest.raises(TimingError, match="wall time: not one thread"):
        time_system(factory(), FILE, SR, 512, [0], runs=2)


def test_a_single_thread_pass_stays_within_the_cpu_limit(pins):
    class Spin(WindowDetector):
        def push(self, chunk):
            end = time.perf_counter_ns() + 10_000_000  # 10 ms of busy work per push
            while time.perf_counter_ns() < end:
                pass
            return super().push(chunk)

    result = time_system(factory(Spin(512)), FILE, SR, 512, [0], runs=2)
    for run in result["runs"]:
        assert run["cpu_seconds"] <= timing.CPU_WALL_LIMIT * run["wall_seconds"]
        assert run["seconds"] >= 0.04  # four pushes of 10 ms


@linux_only
def test_a_busy_helper_thread_fails_the_run_even_on_one_core(restore_affinity):
    """On one core the process cannot use more CPU time than wall time, so only the own-thread check sees this."""

    def burn():
        end = time.thread_time_ns() + 10_000_000  # 10 ms of CPU, whatever the machine's speed or load
        while time.thread_time_ns() < end:
            pass

    class Helper(WindowDetector):
        def push(self, chunk):
            worker = threading.Thread(target=burn)
            worker.start()
            worker.join()
            return super().push(chunk)

    with pytest.raises(TimingError, match="on the calling thread: not one thread"):
        time_system(factory(Helper(512)), FILE, SR, 512, [min(restore_affinity)], runs=1)


@pytest.mark.parametrize(
    ("files", "cores", "runs"), [([], [0], 1), (FILE, [], 1), (FILE, [0], 0)], ids=["no files", "no cores", "no runs"]
)
def test_impossible_arguments_are_refused(files, cores, runs):
    with pytest.raises(ValueError, match="needs files, cores and at least one run"):
        time_system(factory(), files, SR, 512, cores, runs)


def test_a_system_that_emits_no_pair_is_refused(calm_cpu, pins):
    with pytest.raises(TimingError, match="emitted no pair"):
        time_system(factory(), [np.zeros(100, np.float32)], SR, 512, [0], runs=1)  # shorter than one window


def test_a_non_causal_system_is_refused(calm_cpu, pins):
    detector = WindowDetector(512, meta=default_meta(causal=False))
    with pytest.raises(ValueError, match="not causal"):
        time_system(factory(detector), FILE, SR, 512, [0], runs=1)
    assert detector.resets == []


@pytest.mark.parametrize(
    ("script", "flush_pairs", "message"),
    [
        ([[(1000, 0.5)]], [], "past emit_sample"),
        ([[(512, float("nan"))]], [], "not a finite number"),
        ([[(512, 0.5)], [(100, 0.5)]], [], "before the previous end_sample"),
        ([], [(2000, 0.5)], "past emit_sample"),
    ],
    ids=["future audio", "nan prob", "end goes back", "future audio at flush"],
)
def test_pairs_that_break_the_driver_rules_are_refused(calm_cpu, pins, script, flush_pairs, message):
    with pytest.raises(PairError, match=message):
        time_system(factory(ScriptedDetector(script, flush_pairs)), FILE, SR, 512, [0], runs=1)


SPECS = [("a", 1600, 10, 0.4), ("b", 3200, 20, 0.2)]


def time_argv(data, out, weights):
    return cli_argv(
        "time",
        adapter="fake_adapter",
        system="fake",
        manifest=data.manifest,
        cache=data.cache,
        weights_dir=weights,
        chunk_samples=512,
        cores="0,1",
        runs=2,
        out=out,
    )


def test_time_command_uses_the_manifest_rate(calm_cpu, pins, one_thread, monkeypatch, tmp_path):
    data = make_dataset(tmp_path, SPECS, sample_rate=8_000)
    detector = WindowDetector(512)
    install_adapter(monkeypatch, "fake_adapter", detector)
    out = tmp_path / "timing.json"
    assert cli.main(time_argv(data, out, tmp_path / "w")) == 0
    assert json.loads(out.read_text())["audio_seconds"] == pytest.approx(0.6)  # 4800 samples at 8 kHz, not 0.3 s
    assert set(detector.resets) == {8_000}


def test_time_command_writes_timing_json(calm_cpu, pins, one_thread, monkeypatch, tmp_path):
    data = make_dataset(tmp_path, SPECS)
    install_adapter(monkeypatch, "fake_adapter", WindowDetector(512, meta=default_meta(system="adapter-own")))
    (tmp_path / "w").mkdir()
    (tmp_path / "w" / "model.bin").write_bytes(b"abc")
    out = tmp_path / "timing" / "fake" / "512" / "run1" / "timing.json"
    assert cli.main(time_argv(data, out, tmp_path / "w")) == 0
    result = json.loads(out.read_text())
    assert result["system"] == "fake"  # the row name of --system, not the adapter's own meta()["system"]
    assert result["weights_bytes"] == 3
    assert result["audio_seconds"] == pytest.approx(0.3)  # 4800 samples
    assert [run["core"] for run in result["runs"]] == [0, 1]
    assert result["pinning"] == [0, 1]  # every core of the rotation, not the affinity at write time
    assert {"system", "machine", "cpu_model", "governor", "boost", "pinning", "commit"} <= set(result)
    assert "co_running" not in result  # the front adds it once the child has exited
    assert not list(out.parent.glob("*.tmp"))


@pytest.mark.parametrize("directory", ["empty", "missing"])
def test_time_command_of_a_system_without_weights_records_null_bytes(
    calm_cpu, pins, one_thread, monkeypatch, tmp_path, directory
):
    data = make_dataset(tmp_path, SPECS)
    install_adapter(monkeypatch, "fake_adapter", WindowDetector(512))
    out = tmp_path / "timing.json"
    if directory == "empty":
        (tmp_path / "w").mkdir()
    assert cli.main(time_argv(data, out, tmp_path / "w")) == 0
    assert json.loads(out.read_text())["weights_bytes"] is None  # not 0: that would read as a result


def test_time_command_sums_every_file_under_the_weights_directory(calm_cpu, pins, one_thread, monkeypatch, tmp_path):
    data = make_dataset(tmp_path, SPECS)
    install_adapter(monkeypatch, "fake_adapter", WindowDetector(512))
    (tmp_path / "w" / "sub").mkdir(parents=True)
    (tmp_path / "w" / "model.bin").write_bytes(b"abc")
    (tmp_path / "w" / "sub" / "extra.bin").write_bytes(b"de")  # the driver cannot tell a pinned file from a stray one
    out = tmp_path / "timing.json"
    assert cli.main(time_argv(data, out, tmp_path / "w")) == 0
    assert json.loads(out.read_text())["weights_bytes"] == 5


@pytest.mark.parametrize(
    ("meta", "systems", "message"),
    [(default_meta(causal=False), None, "not causal"), (default_meta(), {"other": {}}, "no system 'fake'")],
    ids=["non-causal row", "unknown row name"],
)
def test_time_command_refuses_a_bad_row_before_reading_audio(one_thread, monkeypatch, tmp_path, meta, systems, message):
    data = make_dataset(tmp_path, SPECS)
    install_adapter(monkeypatch, "fake_adapter", WindowDetector(512, meta=meta), systems=systems)

    def no_read(cache, row, sample_rate):
        raise AssertionError(f"read {row['file_id']} before the row was checked")

    monkeypatch.setattr(timing, "load_audio_checked", no_read)
    with pytest.raises(ValueError, match=message):
        cli.main(time_argv(data, tmp_path / "timing.json", tmp_path / "w"))


def test_time_command_refuses_a_process_that_is_not_single_thread(pins, monkeypatch, tmp_path, capsys):
    data = make_dataset(tmp_path, SPECS)
    install_adapter(monkeypatch, "fake_adapter", WindowDetector(512))
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    assert cli.main(time_argv(data, tmp_path / "timing.json", tmp_path / "w")) == 2
    assert not (tmp_path / "timing.json").exists()
