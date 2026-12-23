# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from adapters_support import make_row, write_adapter, write_manifest_stub
from fakes_support import FakeLauncher, FakeProc, make_jobs, no_sleep
from openvad_bench import schedule
from openvad_bench.datasets import Dataset
from openvad_bench.paths import cache_dir, prepared_dir, runs_dir
from openvad_bench.schedule import (
    CHUNK_SAMPLES,
    DRIVER_ROOT,
    Job,
    bench_lock,
    check_cache,
    child_env,
    current_run_id,
    discard_runs,
    driver_command,
    driver_pids,
    job_memory_mb,
    launch_job,
    pending_jobs,
    plan_jobs,
    predict_command,
    read_mem_available_mb,
    require_no_drivers,
    row_rate,
    run_group,
    run_id,
    run_jobs,
    spawn,
    split_missing_weights,
    sync_environments,
)
from openvad_bench.systems import load_rows, weights_dir
from openvad_bench_driver import single_thread_env, source_digest


def test_chunk_ms_maps_to_samples_at_16_khz():
    assert CHUNK_SAMPLES == {32: 512, 20: 320, 10: 160}


def test_ten_ms_is_160_samples():
    assert CHUNK_SAMPLES[10] == 160


@pytest.fixture
def native_8k(monkeypatch):
    """The registry of `schedule` (the module that binds it, see datasets.py) plus one dataset of native 8 kHz audio."""
    entry = Dataset("librivad-small-8k-native", "librivad-small", 8_000, "8k-native", True, False)
    monkeypatch.setattr(schedule, "DATASETS", schedule.DATASETS | {entry.name: entry})
    return entry.name


def two_rate_rows(adapters: Path):
    """`silero` at the native 16 kHz and `silero-8k`, which declares its rate in the variant."""
    write_adapter(adapters, "silero", rows=[("silero", "{}"), ("silero-8k", "{ rate = 8000 }")])
    return load_rows(adapters)


# run_id


def test_row_rate_defaults_to_16_khz():
    assert row_rate(make_row()) == 16_000
    assert row_rate(make_row(variant={"other": 1})) == 16_000
    assert row_rate(make_row(variant={"rate": 8_000})) == 8_000


def test_run_id_changes_with_each_hashed_input():
    row = make_row()
    base: dict[str, Any] = {
        "manifest_sha256": "m" * 64,
        "chunk_samples": 512,
        "sample_rate": 16_000,
        "row": row,
        "lock_sha256": "l" * 64,
        "adapter_digest": "a" * 64,
        "driver_digest": "d" * 64,
    }
    changes: dict[str, dict[str, Any]] = {
        "manifest": {"manifest_sha256": "n" * 64},
        "chunk": {"chunk_samples": 320},
        "rate": {"sample_rate": 8_000},
        "name": {"row": replace(row, name="silero2")},
        "version": {"row": replace(row, version="6.4")},
        "weights": {"row": replace(row, weights_sha256="cd" * 32)},
        "lock": {"lock_sha256": "k" * 64},
        "adapter": {"adapter_digest": "b" * 64},
        "driver": {"driver_digest": "e" * 64},
    }
    reference = run_id(**base)
    changed = {key: run_id(**(base | change)) for key, change in changes.items()}
    assert len(reference) == 64
    assert run_id(**base) == reference
    assert reference not in changed.values()
    assert len(set(changed.values())) == len(changes)


def test_run_id_ignores_chunk_for_non_causal():
    row = make_row("pyannote", causal=False)
    ids = {run_id("m" * 64, chunk, 16_000, row, "l" * 64, "a" * 64, "d" * 64) for chunk in (None, 512, 320)}
    assert len(ids) == 1


def test_current_run_id_hashes_the_files_on_disk(tmp_path):
    adapters = tmp_path / "adapters"
    adapter = write_adapter(adapters, "silero")
    write_manifest_stub("librivad-medium", b"m1")
    row = load_rows(adapters)[0]
    assert (DRIVER_ROOT / "src" / "openvad_bench_driver").is_dir()

    first = current_run_id(row, "librivad-medium", 512)
    assert first == run_id(
        hashlib.sha256(b"m1").hexdigest(),
        512,
        16_000,
        row,
        hashlib.sha256((adapter / "uv.lock").read_bytes()).hexdigest(),
        source_digest(adapter),
        source_digest(DRIVER_ROOT),
    )
    (adapter / "src" / "openvad_adapter_silero" / "__init__.py").write_text("CHANGED = 1\n")
    second = current_run_id(row, "librivad-medium", 512)
    (adapter / "uv.lock").write_text("another lock\n")
    third = current_run_id(row, "librivad-medium", 512)
    write_manifest_stub("librivad-medium", b"m2")
    fourth = current_run_id(row, "librivad-medium", 512)
    assert len({first, second, third, fourth}) == 4

    # the condition datasets are rendered at 16 kHz, so their ids hash 16 000 too
    write_manifest_stub("librivad-medium-8k", b"m3")
    assert current_run_id(row, "librivad-medium-8k", 512) == run_id(
        hashlib.sha256(b"m3").hexdigest(),
        512,
        16_000,
        row,
        hashlib.sha256((adapter / "uv.lock").read_bytes()).hexdigest(),
        source_digest(adapter),
        source_digest(DRIVER_ROOT),
    )


def test_a_row_without_model_source_keeps_the_id_it_had():
    # stored runs are found by this hash: a change of it predicts every row again
    row = make_row()
    parts = ["m", "512", "16000", "silero", "1.0", "ab" * 32, "l", "a", "d"]
    assert run_id("m", 512, 16_000, row, "l", "a", "d") == hashlib.sha256("\0".join(parts).encode()).hexdigest()


def test_current_run_id_hashes_the_model_source(tmp_path):
    adapters = tmp_path / "adapters"
    write_adapter(adapters, "openvad")
    write_manifest_stub("librivad-medium")
    plain = load_rows(adapters)[0]
    model = tmp_path / "model"
    (model / "src" / "openvad").mkdir(parents=True)
    (model / "src" / "openvad" / "model.py").write_text("STRIDE = 256\n")
    row = replace(plain, model_source=model)

    first = current_run_id(row, "librivad-medium", 512)
    assert first != current_run_id(plain, "librivad-medium", 512)
    assert first == current_run_id(row, "librivad-medium", 512)
    (model / "src" / "openvad" / "model.py").write_text("STRIDE = 128\n")
    assert current_run_id(row, "librivad-medium", 512) != first


def test_current_run_id_hashes_the_dataset_rate(tmp_path, native_8k):
    adapters = tmp_path / "adapters"
    adapter = write_adapter(adapters, "silero")
    row = load_rows(adapters)[0]
    for dataset in (native_8k, "librivad-small"):  # the same manifest bytes: only the rate differs
        write_manifest_stub(dataset, b"m")

    at_8_khz = current_run_id(row, native_8k, 256)
    assert at_8_khz == run_id(
        hashlib.sha256(b"m").hexdigest(),
        256,
        8_000,
        row,
        hashlib.sha256((adapter / "uv.lock").read_bytes()).hexdigest(),
        source_digest(adapter),
        source_digest(DRIVER_ROOT),
    )
    assert at_8_khz != current_run_id(row, "librivad-small", 256)


def test_run_id_hashes_the_row_weights_sha256(tmp_path):
    adapters = tmp_path / "adapters"
    write_adapter(adapters, "vit", rows=[("vit", "{}"), ("vit-concat", "{}", {"weights_sha256": "cd" * 32})])
    write_manifest_stub("librivad-medium")
    plain, concat = load_rows(adapters)
    renamed = replace(concat, name=plain.name)  # the name is hashed too, so only the weights hash may differ
    assert current_run_id(renamed, "librivad-medium", 512) != current_run_id(plain, "librivad-medium", 512)
    assert current_run_id(concat, "librivad-medium", 512) != current_run_id(plain, "librivad-medium", 512)
    same = replace(renamed, weights_sha256=plain.weights_sha256)
    assert current_run_id(same, "librivad-medium", 512) == current_run_id(plain, "librivad-medium", 512)


def test_missing_lock_is_refused(tmp_path):
    adapters = tmp_path / "adapters"
    adapter = write_adapter(adapters, "silero")
    write_manifest_stub("librivad-medium")
    (adapter / "uv.lock").unlink()
    with pytest.raises(SystemExit, match=r"silero: no uv\.lock; run: uv lock --project .*silero"):
        current_run_id(load_rows(adapters)[0], "librivad-medium", 512)


def test_unprepared_dataset_is_refused_at_planning(tmp_path):
    adapters = tmp_path / "adapters"
    write_adapter(adapters, "silero")
    with pytest.raises(SystemExit, match="librivad-medium: no manifest; run: just bench-prepare librivad-medium"):
        plan_jobs(load_rows(adapters), ["librivad-medium"], [512])


# planning


def test_plan_jobs_is_row_x_dataset_x_chunk_with_non_causal_once(tmp_path):
    adapters = tmp_path / "adapters"
    write_adapter(adapters, "pyannote", causal=False)
    write_adapter(adapters, "silero")
    write_manifest_stub("librivad-medium", b"a")
    write_manifest_stub("openvad-medium", b"b")
    rows = load_rows(adapters)
    jobs = plan_jobs(rows, ["librivad-medium", "openvad-medium", "librivad-medium"], [512, 320, 512])
    assert [(job.row.name, job.dataset, job.chunk_samples) for job in jobs] == [
        ("pyannote", "librivad-medium", None),
        ("pyannote", "openvad-medium", None),
        ("silero", "librivad-medium", 512),
        ("silero", "librivad-medium", 320),
        ("silero", "openvad-medium", 512),
        ("silero", "openvad-medium", 320),
    ]
    job = jobs[2]
    assert job.run_id == current_run_id(job.row, "librivad-medium", 512)
    assert job.out_dir == runs_dir() / "silero" / job.run_id
    assert job.manifest == prepared_dir("librivad-medium") / "manifest.parquet"
    assert job.weights_dir == weights_dir(job.row)
    assert job.label == "silero:librivad-medium:512"
    assert jobs[0].label == "pyannote:librivad-medium:file"
    assert len({job.run_id for job in jobs}) == 6


def test_plan_jobs_pairs_rows_with_datasets_of_their_own_rate(tmp_path, native_8k):
    rows = two_rate_rows(tmp_path / "adapters")
    for dataset in ("librivad-small", native_8k):
        write_manifest_stub(dataset, dataset.encode())
    jobs = plan_jobs(rows, ["librivad-small", native_8k], [512])
    assert [(job.row.name, job.dataset) for job in jobs] == [
        ("silero", "librivad-small"),
        ("silero-8k", native_8k),
    ]


def test_plan_jobs_halves_the_chunk_at_8_khz(tmp_path, native_8k):
    rows = two_rate_rows(tmp_path / "adapters")
    for dataset in ("librivad-small", native_8k):
        write_manifest_stub(dataset, dataset.encode())
    jobs = plan_jobs(rows, ["librivad-small", native_8k], [512, 320])
    assert [(job.row.name, job.dataset, job.chunk_samples) for job in jobs] == [
        ("silero", "librivad-small", 512),
        ("silero", "librivad-small", 320),
        ("silero-8k", native_8k, 256),
        ("silero-8k", native_8k, 160),
    ]
    for job in jobs:  # the run id is built from the converted chunk, at the dataset's rate
        assert job.run_id == current_run_id(job.row, job.dataset, job.chunk_samples)
        assert job.out_dir == runs_dir() / job.row.name / job.run_id
    assert len({job.run_id for job in jobs}) == 4


def test_plan_jobs_plans_nothing_for_a_row_without_a_dataset_of_its_rate(tmp_path):
    adapters = tmp_path / "adapters"  # no manifest is written: a skipped pair is not even looked at
    write_adapter(adapters, "silero", rows=[("silero-8k", "{ rate = 8000 }")])
    write_adapter(adapters, "pyannote", rows=[("pyannote-8k", "{ rate = 8000 }")], causal=False)
    assert plan_jobs(load_rows(adapters), ["librivad-medium", "openvad-medium", "librivad-medium-8k"], [512, 320]) == []


def test_finished_runs_are_reused_unless_forced(tmp_path):
    jobs = make_jobs(3, 100, tmp_path)
    jobs[1].out_dir.mkdir(parents=True)
    (jobs[1].out_dir / "meta.json").write_text("{}")
    assert [job.finished for job in jobs] == [False, True, False]
    assert pending_jobs(jobs, force=False) == [jobs[0], jobs[2]]
    assert pending_jobs(jobs, force=True) == jobs


def test_a_run_without_meta_is_pending_and_resumes(tmp_path):
    job = make_jobs(1, 100, tmp_path)[0]
    (job.out_dir / "predictions").mkdir(parents=True)
    (job.out_dir / "predictions" / "part-0000.parquet").write_bytes(b"x")
    assert pending_jobs([job], force=False) == [job]
    assert (job.out_dir / "predictions" / "part-0000.parquet").exists()  # not discarded without force


def test_force_discards_partial_and_finished_runs(tmp_path):
    done, partial, fresh = make_jobs(3, 100, tmp_path)
    (done.out_dir / "predictions").mkdir(parents=True)
    (done.out_dir / "meta.json").write_text("{}")
    (partial.out_dir / "predictions").mkdir(parents=True)
    (partial.out_dir / "predictions" / "part-0000.parquet").write_bytes(b"x")
    discard_runs([done, partial, fresh])
    assert not done.out_dir.exists()
    assert not partial.out_dir.exists()
    assert not fresh.out_dir.exists()


def test_a_failed_removal_is_not_swallowed(tmp_path):
    (job,) = make_jobs(1, 100, tmp_path)
    job.out_dir.parent.mkdir(parents=True)
    job.out_dir.write_text("not a directory")
    with pytest.raises(NotADirectoryError):
        discard_runs([job])


def test_a_half_removed_run_is_not_finished(tmp_path, monkeypatch):
    (job,) = make_jobs(1, 100, tmp_path)
    job.out_dir.mkdir(parents=True)
    (job.out_dir / "meta.json").write_text("{}")

    def broken_rmtree(path):
        raise OSError("share gone")

    monkeypatch.setattr(shutil, "rmtree", broken_rmtree)
    with pytest.raises(OSError, match="share gone"):
        discard_runs([job])
    assert not job.finished


def test_a_discard_stopped_after_the_rename_leaves_no_run_to_resume(tmp_path, monkeypatch):
    (job,) = make_jobs(1, 100, tmp_path)
    (job.out_dir / "predictions").mkdir(parents=True)
    (job.out_dir / "predictions" / "part-0000.parquet").write_bytes(b"old")

    def stopped(path):
        raise KeyboardInterrupt

    monkeypatch.setattr(shutil, "rmtree", stopped)
    with pytest.raises(KeyboardInterrupt):
        discard_runs([job])
    assert not job.out_dir.exists()  # a rerun without --force starts from nothing, not from the old parts
    assert (job.out_dir.with_name(f"{job.run_id}.discard") / "predictions" / "part-0000.parquet").is_file()


def test_the_leftover_of_a_stopped_discard_does_not_block_the_next_one(tmp_path):
    (job,) = make_jobs(1, 100, tmp_path)
    leftover = job.out_dir.with_name(f"{job.run_id}.discard")
    leftover.mkdir(parents=True)
    (leftover / "old").write_bytes(b"x")
    job.out_dir.mkdir()
    (job.out_dir / "meta.json").write_text("{}")
    discard_runs([job])
    assert not job.out_dir.exists()
    assert not leftover.exists()


def test_missing_weights_skip_with_message(tmp_path):
    adapters = tmp_path / "adapters"
    write_adapter(adapters, "silero")  # needs weights, none fetched; its directory exists but is empty
    write_adapter(adapters, "ten")  # needs weights, fetched below
    write_adapter(adapters, "webrtc", needs_weights=False, weights_sha256="none")
    silero, ten, webrtc = load_rows(adapters)
    weights_dir(silero).mkdir(parents=True)
    weights_dir(ten).mkdir(parents=True)
    (weights_dir(ten) / "model.bin").write_bytes(b"w")
    runnable, messages = split_missing_weights([silero, ten, webrtc])
    assert [row.name for row in runnable] == ["ten", "webrtc"]
    assert messages == [f"skipping silero: no weights in {weights_dir(silero)}; run: just bench-fetch silero"]


def test_missing_cache_refuses_to_start(monkeypatch):
    monkeypatch.setattr(schedule, "missing_cache", lambda dataset: ["a", "b"] if dataset == "openvad-medium" else [])
    check_cache(["librivad-medium"])
    message = (
        f"openvad-medium: 2 cached audio files are missing or changed (the cache {cache_dir()} is temporary); "
        "run: just bench-prepare openvad-medium"
    )
    with pytest.raises(SystemExit, match=re.escape(message)):
        check_cache(["librivad-medium", "openvad-medium"])


def test_read_mem_available_mb(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       32455984 kB\nMemFree:         1000000 kB\nMemAvailable:   14336000 kB\n")
    assert read_mem_available_mb(meminfo) == 14_000


# scheduler


def test_memory_bound_allows_exactly_two_jobs(tmp_path):
    # 14,000 - 2,048 = 11,952 MB budget: two 4,000 MB jobs fit (8,000), three do not (12,000).
    jobs = make_jobs(6, 4_000, tmp_path)
    launcher = FakeLauncher()
    results = run_jobs(jobs, list(range(12)), 14_000, launch=launcher, sleep=no_sleep)
    assert max(launcher.concurrent_at_start) == 2
    assert [name for name, _, _ in launcher.launched] == [job.row.name for job in jobs]  # first in, first out
    assert sorted(result.job.row.name for result in results) == sorted(job.row.name for job in jobs)
    assert [result.returncode for result in results] == [0] * 6


def test_a_job_needs_its_declared_peak_and_what_the_longest_file_adds(tmp_path):
    adapters = tmp_path / "adapters"
    write_adapter(adapters, "marblenet", causal=False)
    write_adapter(adapters, "pyannote", causal=False)
    write_adapter(adapters, "silero")
    manifest = write_manifest_stub("librivad-medium")
    pl.DataFrame({"n_samples": [100, 2**20]}).write_parquet(manifest)  # the longest: 65.5 s, 4 MB as float32
    jobs = plan_jobs(load_rows(adapters), ["librivad-medium"], [512])
    assert [job_memory_mb(job) - job.row.peak_rss_mb for job in jobs] == [45, 9, 8]


def test_the_memory_of_a_job_is_what_the_caller_says_it_is(tmp_path):
    launcher = FakeLauncher()
    run_jobs(
        make_jobs(4, 100, tmp_path), [0, 1, 2, 3], 14_000,
        memory_mb=lambda job: 9_000, launch=launcher, sleep=no_sleep,
    )  # fmt: skip
    assert max(launcher.concurrent_at_start) == 1


def test_cpu_bound_gives_every_running_job_its_own_cpu(tmp_path):
    jobs = make_jobs(6, 100, tmp_path)
    launcher = FakeLauncher()
    run_jobs(jobs, [0, 1, 1, 2], 100_000, launch=launcher, sleep=no_sleep)
    assert max(launcher.concurrent_at_start) == 3
    assert [cpu for _, cpu, _ in launcher.launched] == [0, 1, 2, 0, 1, 2]
    for in_use in launcher.cpus_in_use_at_start:
        assert len(set(in_use)) == len(in_use)


def test_job_larger_than_budget_is_refused(tmp_path):
    (job,) = make_jobs(1, 4_000, tmp_path)
    launcher = FakeLauncher()
    message = "sys0:librivad-medium:512 needs 4000 MB but only 2952 MB are free after the 2048 MB margin"
    with pytest.raises(SystemExit, match=message):
        run_jobs([job], [0], 5_000, launch=launcher, sleep=no_sleep)
    assert launcher.launched == []


def test_no_cpus_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no cpus"):
        run_jobs(make_jobs(1, 100, tmp_path), [], 10_000, launch=FakeLauncher(), sleep=no_sleep)


def test_a_failed_job_does_not_stop_the_others(tmp_path):
    jobs = make_jobs(3, 100, tmp_path)
    launcher = FakeLauncher(polls_to_finish=2, codes={"sys1": 3})
    results = run_jobs(jobs, [0, 1], 10_000, launch=launcher, sleep=no_sleep)
    outcome = sorted((result.job.row.name, result.returncode) for result in results)
    assert outcome == [("sys0", 0), ("sys1", 3), ("sys2", 0)]


def test_interrupt_terminates_running_children(tmp_path):
    jobs = make_jobs(2, 100, tmp_path)
    launcher = FakeLauncher(polls_to_finish=99)
    sleeps: list[float] = []

    def interrupting_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_jobs(jobs, [0, 1], 10_000, launch=launcher, sleep=interrupting_sleep)
    assert [proc.terminated for proc in launcher.procs] == [True, True]


def test_a_launch_error_terminates_the_running_children(tmp_path):
    launcher = FakeLauncher(polls_to_finish=99)

    def failing_launch(job: Job, cpu: int) -> FakeProc:
        if launcher.launched:
            raise OSError("uv not found")
        return launcher(job, cpu)

    with pytest.raises(OSError, match="uv not found"):
        run_jobs(make_jobs(2, 100, tmp_path), [0, 1], 10_000, launch=failing_launch, sleep=no_sleep)
    assert [proc.terminated for proc in launcher.procs] == [True]


class StubbornProc(FakeProc):
    """Ignores SIGTERM: only `kill` ends it."""

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        if not self.killed:
            assert timeout is not None  # a wait without a timeout would hang here
            raise subprocess.TimeoutExpired("job", timeout)
        return -9


def test_a_child_that_ignores_sigterm_is_killed(tmp_path):
    proc = StubbornProc(99)

    def interrupting_sleep(_: float) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_jobs(make_jobs(1, 100, tmp_path), [0], 10_000, launch=lambda job, cpu: proc, sleep=interrupting_sleep)
    assert proc.terminated
    assert proc.killed


def _interrupted(_: float) -> None:
    raise KeyboardInterrupt


def test_the_children_share_one_grace_period(tmp_path, monkeypatch):
    clock = [0.0]
    given: list[float] = []
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    class Deaf(StubbornProc):
        def wait(self, timeout: float | None = None) -> int:
            if not self.killed and timeout is not None:  # the time this wait takes
                given.append(timeout)
                clock[0] += timeout
            return super().wait(timeout)

    jobs = make_jobs(2, 100, tmp_path)
    with pytest.raises(KeyboardInterrupt):
        run_jobs(jobs, [0, 1], 10_000, launch=lambda job, cpu: Deaf(99), sleep=_interrupted)
    assert given == [10.0, 0.0]


def test_an_interrupt_during_terminate_still_kills_every_child(tmp_path):
    class Interrupting(StubbornProc):
        def terminate(self) -> None:
            raise KeyboardInterrupt

    procs = [Interrupting(99), StubbornProc(99)]
    started = iter(procs)
    with pytest.raises(KeyboardInterrupt):
        run_jobs(make_jobs(2, 100, tmp_path), [0, 1], 10_000, launch=lambda job, cpu: next(started), sleep=_interrupted)
    assert [proc.killed for proc in procs] == [True, True]


# launching


def test_child_env_sets_one_thread_and_drops_virtualenv_variables():
    base = {
        "PATH": "/bin",
        "HF_TOKEN": "t",
        "VIRTUAL_ENV": "/x/.venv",
        "UV_PROJECT_ENVIRONMENT": "/shared/venv",  # absolute: would put every adapter into one environment
        "OMP_NUM_THREADS": "24",
    }
    env = child_env(base)
    assert env["PATH"] == "/bin"
    assert env["HF_TOKEN"] == "t"
    assert "VIRTUAL_ENV" not in env
    assert "UV_PROJECT_ENVIRONMENT" not in env
    assert single_thread_env().items() <= env.items()
    assert env["OMP_NUM_THREADS"] == "1"
    assert child_env(base, one_thread=False)["OMP_NUM_THREADS"] == "24"


def test_driver_command_runs_the_driver_in_the_adapter_environment():
    row = make_row("silero", adapter_dir=Path("/a/silero"))
    assert driver_command(row, "fetch", "--weights-dir", "/w") == [
        "uv", "run", "--project", "/a/silero", "--locked", "python", "-m", "openvad_bench_driver",
        "fetch", "--adapter", "openvad_adapter_silero", "--weights-dir", "/w",
    ]  # fmt: skip


def test_predict_command_for_a_causal_and_a_non_causal_job(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENVAD_BENCH_CACHE", str(tmp_path / "cache"))
    causal, whole = make_jobs(2, 100, tmp_path)
    whole = replace(whole, chunk_samples=None)
    expected_tail = lambda job, chunk: [  # noqa: E731
        "predict", "--adapter", job.row.module, "--system", job.row.name,
        "--manifest", str(tmp_path / "manifest.parquet"), "--cache", str(tmp_path / "cache"),
        "--out", str(job.out_dir), "--chunk-samples", chunk, "--weights-dir", str(job.weights_dir),
    ]  # fmt: skip
    prefix = ["uv", "run", "--project", str(causal.row.adapter_dir), "--locked", "python", "-m", "openvad_bench_driver"]
    assert predict_command(causal) == prefix + expected_tail(causal, "512")
    prefix = ["uv", "run", "--project", str(whole.row.adapter_dir), "--locked", "python", "-m", "openvad_bench_driver"]
    assert predict_command(whole) == prefix + expected_tail(whole, "none")


@pytest.mark.skipif(sys.platform != "linux", reason="Linux only")
def test_spawn_pins_the_child_to_one_cpu_and_passes_the_env(tmp_path):
    before = os.sched_getaffinity(0)
    cpu = max(before)
    log = tmp_path / "child.log"
    code = (
        "import os; "
        "print(sorted(os.sched_getaffinity(0)), os.environ['OMP_NUM_THREADS'], os.readlink('/proc/self/fd/0'))"
    )
    read, write = os.pipe()  # under pytest's capture fd 0 is already /dev/null: give the child something to inherit
    saved = os.dup(0)
    os.dup2(read, 0)
    try:
        proc = spawn([sys.executable, "-c", code], cpu, log, {**os.environ, "OMP_NUM_THREADS": "1"})
        assert proc.wait(timeout=60) == 0
    finally:
        os.dup2(saved, 0)
        for fd in (saved, read, write):
            os.close(fd)
    assert os.sched_getaffinity(0) == before
    assert log.read_text().strip() == f"[{cpu}] 1 /dev/null"


@pytest.mark.skipif(sys.platform != "linux", reason="Linux only")
def test_spawn_restores_the_affinity_when_the_start_fails(tmp_path, monkeypatch):
    before = os.sched_getaffinity(0)
    cpu = max(before)
    masks: list[set[int]] = []
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, mask: masks.append(set(mask)))
    with pytest.raises(FileNotFoundError):
        spawn([str(tmp_path / "no-such-command")], cpu, tmp_path / "child.log", {})
    assert masks == [{cpu}, before]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux only")
def test_a_spawned_child_leads_its_own_process_group(tmp_path):
    proc = spawn(
        [sys.executable, "-c", "import time; time.sleep(60)"], min(os.sched_getaffinity(0)), tmp_path / "l", {}
    )
    assert isinstance(proc, subprocess.Popen)
    try:
        assert os.getpgid(proc.pid) == proc.pid
    finally:
        proc.kill()
        proc.wait(timeout=30)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux only")
def test_run_group_returns_the_exit_code_of_a_group_leader_without_stdin():
    code = (
        "import os, sys; "
        "sys.exit(3 if (os.getpgrp(), os.readlink('/proc/self/fd/0')) == (os.getpid(), '/dev/null') else 4)"
    )
    read, write = os.pipe()
    saved = os.dup(0)
    os.dup2(read, 0)
    try:
        assert run_group([sys.executable, "-c", code], os.environ) == 3
    finally:
        os.dup2(saved, 0)
        for fd in (saved, read, write):
            os.close(fd)


def test_launch_job_logs_into_the_run_directory(tmp_path, monkeypatch):
    seen: dict[str, Any] = {}

    def fake_spawn(command, cpu, log, env):
        seen.update(command=command, cpu=cpu, log=log, env=env)
        return FakeProc(1)

    monkeypatch.setattr(schedule, "spawn", fake_spawn)
    (job,) = make_jobs(1, 100, tmp_path)
    launch_job(job, 3)
    assert job.out_dir.is_dir()
    assert seen["command"] == predict_command(job)
    assert seen["cpu"] == 3
    assert seen["log"] == job.out_dir / "predict.log"
    assert seen["env"]["OMP_NUM_THREADS"] == "1"
    assert "VIRTUAL_ENV" not in seen["env"]


def test_sync_environments_runs_uv_sync_once_per_adapter(tmp_path, monkeypatch):
    calls: list[tuple[list[str], dict[str, str]]] = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs["env"]))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    a, b = tmp_path / "a", tmp_path / "b"
    sync_environments([b, a, b])
    assert [command for command, _ in calls] == [
        ["uv", "sync", "--project", str(a), "--locked", "--quiet"],
        ["uv", "sync", "--project", str(b), "--locked", "--quiet"],
    ]
    assert all("VIRTUAL_ENV" not in env for _, env in calls)


def test_a_failed_sync_names_the_adapter(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 2))
    with pytest.raises(SystemExit, match=r"a: uv sync failed \(exit 2\); is uv\.lock current\? run: uv lock --project"):
        sync_environments([tmp_path / "a"])


# lock


def fake_proc(root: Path, commands: dict[str, list[str] | None]) -> Path:
    """A /proc with the given command lines (NUL separated, as the kernel shows them); None is a vanished process."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "self").mkdir()  # not a pid
    for pid, argv in commands.items():
        (root / pid).mkdir()
        if argv is not None:
            (root / pid / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
    return root


DRIVER = ["python", "-m", "openvad_bench_driver", "predict", "--system", "silero"]


def test_driver_pids_finds_the_uv_and_the_driver_of_a_leftover_run(monkeypatch, tmp_path):
    monkeypatch.setattr(
        schedule,
        "PROC",
        fake_proc(
            tmp_path / "proc",
            {
                "100": ["uv", "run", "--project", "a", "--locked", *DRIVER],
                "105": DRIVER,
                "110": ["python", "-m", "openvad_bench", "run"],  # the front itself
                "111": ["pytest", "benchmarking/driver/tests/openvad_bench_driver/run.py"],  # only the name matches
                "112": ["nvim", "benchmarking/driver/src/openvad_bench_driver/run.py"],
                "113": [],  # a kernel thread has no command line
                "114": None,  # gone between the listing and the read
            },
        ),
    )
    assert driver_pids() == [100, 105]


def test_require_no_drivers_names_the_pids(monkeypatch, tmp_path):
    monkeypatch.setattr(schedule, "PROC", fake_proc(tmp_path / "proc", {"7": DRIVER, "9": ["uv", "run", *DRIVER]}))
    with pytest.raises(SystemExit, match=r"still running \(pids 7, 9\).*kill 7 9"):
        require_no_drivers()
    monkeypatch.setattr(schedule, "PROC", fake_proc(tmp_path / "quiet", {"7": ["bash"]}))
    require_no_drivers()


def test_bench_lock_refuses_a_second_holder():
    with bench_lock("run"), pytest.raises(SystemExit) as refused, bench_lock("speed"):
        pass
    assert "run (pid " in str(refused.value)
    assert ".bench.lock" in str(refused.value)


def test_bench_lock_is_released_on_exit():
    with bench_lock("run"):
        pass
    with bench_lock("speed"):
        pass


def test_a_stale_lock_file_does_not_block():
    path = runs_dir() / ".bench.lock"
    path.parent.mkdir(parents=True)
    path.write_text("run (pid 1)")  # left by a process that was killed: nobody holds the flock any more
    with bench_lock("speed"):
        assert path.read_text().startswith("speed (pid ")
