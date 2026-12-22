# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Run ids, job planning and the pinned, memory-bounded scheduler of the prediction jobs."""

import fcntl
import hashlib
import os
import shutil
import signal
import subprocess
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Protocol

import polars as pl

import openvad_bench_driver
from openvad_bench.datasets import DATASETS
from openvad_bench.paths import cache_dir, prepared_dir, runs_dir
from openvad_bench.prepare import missing_cache
from openvad_bench.systems import Row, weights_dir
from openvad_bench_driver import single_thread_env, source_digest
from openvad_bench_driver.digest import file_sha256


SAMPLE_RATE = 16_000
CHUNK_SAMPLES = {32: 512, 20: 320, 10: 160}  # chunk length in ms -> samples at 16 kHz
DEFAULT_CHUNK_MS = (32, 20)  # what a bare run and speed use; 10 is opt-in (for the latency comparison)
# whole-file rows: how their memory grows, in MB per second of audio, measured up to 900 s (ViT) and 1,800 s (others)
GROWTH_MB_PER_S = {"librivad-vit": 1.9, "librivad-vit-concat": 1.9, "marblenet": 0.7, "pyannote": 0.14}
# rows that cannot hold the one file of 19.9 h: over 100 GB (ViT) and about 50 GB
TOO_LONG = {"picovoice": ("librivad-vit", "librivad-vit-concat", "marblenet")}
PROC = Path("/proc")  # a test points it elsewhere
KILL_AFTER_SECONDS = 10.0  # between SIGTERM and SIGKILL when a run is stopped
DRIVER_ROOT = Path(openvad_bench_driver.__file__).resolve().parents[2]


def lock_sha256(adapter_dir: Path) -> str:
    path = adapter_dir / "uv.lock"
    if not path.is_file():
        raise SystemExit(f"{adapter_dir.name}: no uv.lock; run: uv lock --project {adapter_dir}")
    return file_sha256(path)


def manifest_digest(dataset: str) -> str:
    path = prepared_dir(dataset) / "manifest.parquet"
    if not path.is_file():
        raise SystemExit(f"{dataset}: no manifest; run: just bench-prepare {dataset}")
    return file_sha256(path)


def run_id(
    manifest_sha256: str,
    chunk_samples: int | None,
    sample_rate: int,
    row: Row,
    lock_sha256: str,
    adapter_digest: str,
    driver_digest: str,
    model_digest: str | None = None,
) -> str:
    """Hash of everything that can change a prediction; a non-causal row sees whole files, so no chunk."""
    chunk = "" if chunk_samples is None or not row.causal else str(chunk_samples)
    parts = [
        manifest_sha256,
        chunk,
        str(sample_rate),
        row.name,
        row.version,
        row.weights_sha256,
        lock_sha256,
        adapter_digest,
        driver_digest,
    ]
    if model_digest is not None:  # appended only where there is one, so every other row keeps its id
        parts.append(model_digest)
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def current_run_id(row: Row, dataset: str, chunk_samples: int | None) -> str:
    """`chunk_samples` counts samples at the dataset's rate, which is the rate hashed."""
    return run_id(
        manifest_digest(dataset),
        chunk_samples,
        DATASETS[dataset].rate,
        row,
        lock_sha256(row.adapter_dir),
        source_digest(row.adapter_dir),
        source_digest(DRIVER_ROOT),
        None if row.model_source is None else source_digest(row.model_source),
    )


def row_rate(row: Row) -> int:
    """The sample rate a row is fed at: `rate` in its variant, else the native 16 kHz."""
    return row.variant.get("rate", SAMPLE_RATE)


@dataclass(frozen=True)
class Job:
    row: Row
    dataset: str
    chunk_samples: int | None
    run_id: str
    manifest: Path
    out_dir: Path
    weights_dir: Path

    @property
    def label(self) -> str:
        return f"{self.row.name}:{self.dataset}:{'file' if self.chunk_samples is None else self.chunk_samples}"

    @property
    def finished(self) -> bool:
        return (self.out_dir / "meta.json").is_file()


def plan_jobs(rows: list[Row], datasets: list[str], chunks: Sequence[int]) -> list[Job]:
    """A pair is planned only when the row's rate is the dataset's and the dataset's files fit the row (TOO_LONG);
    `chunks` count samples at 16 kHz and are converted to the dataset's rate (512 to 256 at 8 kHz) before the run id
    is built."""
    jobs = []
    for row in rows:
        for dataset in dict.fromkeys(datasets):
            rate = DATASETS[dataset].rate
            if row_rate(row) != rate or row.name in TOO_LONG.get(dataset, ()):
                continue
            for chunk in dict.fromkeys(c * rate // SAMPLE_RATE for c in chunks) if row.causal else [None]:
                run = current_run_id(row, dataset, chunk)
                manifest = prepared_dir(dataset) / "manifest.parquet"
                jobs.append(Job(row, dataset, chunk, run, manifest, runs_dir() / row.name / run, weights_dir(row)))
    return jobs


def pending_jobs(jobs: list[Job], force: bool) -> list[Job]:
    return [job for job in jobs if force or not job.finished]


def discard_runs(jobs: list[Job]) -> None:
    for job in jobs:
        trash = job.out_dir.with_name(f"{job.out_dir.name}.discard")
        if trash.exists():  # left by a discard that was stopped
            shutil.rmtree(trash)
        if job.out_dir.exists():
            # the rename is atomic: a removal stopped half way leaves no run at its name, so nothing resumes old parts
            job.out_dir.rename(trash)
            shutil.rmtree(trash)


def split_missing_weights(rows: list[Row]) -> tuple[list[Row], list[str]]:
    """The rows that can run, and one message for each row whose weights are not fetched."""
    runnable, messages = [], []
    for row in rows:
        directory = weights_dir(row)
        if row.needs_weights and not (directory.is_dir() and any(directory.iterdir())):
            messages.append(f"skipping {row.name}: no weights in {directory}; run: just bench-fetch {row.name}")
        else:
            runnable.append(row)
    return runnable, messages


def check_cache(datasets: list[str]) -> None:
    for dataset in datasets:
        if missing := missing_cache(dataset):
            raise SystemExit(
                f"{dataset}: {len(missing)} cached audio files are missing or changed "
                f"(the cache {cache_dir()} is temporary); run: just bench-prepare {dataset}"
            )


def read_mem_available_mb(meminfo: Path = Path("/proc/meminfo")) -> int:
    for line in meminfo.read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise ValueError(f"{meminfo}: no MemAvailable line")


def child_env(base: Mapping[str, str] | None = None, *, one_thread: bool = True) -> dict[str, str]:
    env = dict(base if base is not None else os.environ)
    # either one would point `uv --project` away from the adapter's own environment
    env.pop("VIRTUAL_ENV", None)
    env.pop("UV_PROJECT_ENVIRONMENT", None)
    if one_thread:
        env.update(single_thread_env())
    return env


def driver_command(row: Row, verb: str, *args: str) -> list[str]:
    return [
        *("uv", "run", "--project", str(row.adapter_dir), "--locked"),
        *("python", "-m", "openvad_bench_driver", verb, "--adapter", row.module),
        *args,
    ]


def predict_command(job: Job) -> list[str]:
    return driver_command(
        job.row,
        "predict",
        *("--system", job.row.name),
        *("--manifest", str(job.manifest)),
        *("--cache", str(cache_dir())),
        *("--out", str(job.out_dir)),
        *("--chunk-samples", "none" if job.chunk_samples is None else str(job.chunk_samples)),
        *("--weights-dir", str(job.weights_dir)),
    )


class Proc(Protocol):
    def poll(self) -> int | None: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...

    def wait(self, timeout: float | None = None) -> int: ...


class _GroupLeader(subprocess.Popen[bytes]):
    """A child that leads its own process group; `kill` ends the whole group, so also a driver below `uv`."""

    def kill(self) -> None:
        with suppress(ProcessLookupError):  # nothing of the group is left
            os.killpg(self.pid, signal.SIGKILL)


def spawn(command: Sequence[str], cpu: int, log: Path, env: Mapping[str, str]) -> Proc:
    """Start a child that is pinned to `cpu` before it runs, appending its output to `log`."""
    old = os.sched_getaffinity(0)
    # the child inherits the calling thread's affinity; preexec_fn is unsafe in a front with polars threads
    os.sched_setaffinity(0, {cpu})
    try:
        with log.open("ab") as handle:
            return _GroupLeader(
                command, env=dict(env), stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                start_new_session=True,
            )  # fmt: skip
    finally:
        os.sched_setaffinity(0, old)


def stop_children(procs: Sequence[Proc]) -> None:
    """SIGTERM (`uv` forwards it), one grace period for all of them, then kill each group."""
    try:
        for proc in procs:
            proc.terminate()
        deadline = time.monotonic() + KILL_AFTER_SECONDS
        for proc in procs:
            with suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=max(0.0, deadline - time.monotonic()))
    finally:  # a second Ctrl-C ends the grace period; the children are in their own sessions and get none of it
        for proc in procs:
            proc.kill()  # also after a clean exit of `uv`: its group may still hold a driver
        for proc in procs:
            proc.wait()


def run_group(command: Sequence[str], env: Mapping[str, str]) -> int:
    """Run a command to its end in its own process group, which is taken down whole when the front is stopped."""
    proc = _GroupLeader(command, env=dict(env), stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        return proc.wait()
    except BaseException:
        stop_children([proc])
        raise


def launch_job(job: Job, cpu: int) -> Proc:
    job.out_dir.mkdir(parents=True, exist_ok=True)
    return spawn(predict_command(job), cpu, job.out_dir / "predict.log", child_env())


def sync_environments(adapter_dirs: Iterable[Path]) -> None:
    """`uv sync` every adapter, one after the other, so that first-time syncs of parallel jobs never race."""
    for directory in sorted(set(adapter_dirs)):
        code = subprocess.run(
            ["uv", "sync", "--project", str(directory), "--locked", "--quiet"],
            env=child_env(one_thread=False),
            check=False,
        ).returncode
        if code:
            raise SystemExit(
                f"{directory.name}: uv sync failed (exit {code}); "
                f"is uv.lock current? run: uv lock --project {directory}"
            )


def job_memory_mb(job: Job) -> int:
    """The declared peak of the row, which is measured on short files, plus what the dataset's longest file adds: the
    two float32 copies the driver holds while it hashes, or the measured growth of the row where that is more."""
    longest = pl.scan_parquet(job.manifest).select(pl.col("n_samples").max()).collect().item()
    growth = GROWTH_MB_PER_S.get(job.row.name, 0.0) * longest / DATASETS[job.dataset].rate
    return job.row.peak_rss_mb + int(max(2 * longest * 4 / 2**20, growth))


@dataclass(frozen=True)
class JobResult:
    job: Job
    returncode: int


def run_jobs(
    jobs: list[Job],
    cpus: list[int],
    mem_available_mb: int,
    margin_mb: int = 2048,
    *,
    memory_mb: Callable[[Job], int] = lambda job: job.row.peak_rss_mb,
    launch: Callable[[Job, int], Proc] = launch_job,
    sleep: Callable[[float], None] = time.sleep,
    poll_seconds: float = 0.5,
) -> list[JobResult]:
    """Run the jobs first in, first out, one cpu each, while their peak memory fits.

    `mem_available_mb` is one snapshot taken at the start; it is not read again while jobs run.
    """
    budget = mem_available_mb - margin_mb
    needs = [memory_mb(job) for job in jobs]
    for job, need in zip(jobs, needs, strict=True):  # strict FIFO would wait forever for a job that never fits
        if need > budget:
            raise SystemExit(
                f"{job.label} needs {need} MB but only {budget} MB are free after the {margin_mb} MB margin"
            )
    if not cpus:
        raise ValueError("no cpus to run on")
    pending = deque(zip(jobs, needs, strict=True))
    free = sorted(set(cpus))
    running: list[tuple[Job, int, int, Proc]] = []
    results: list[JobResult] = []
    try:
        while pending or running:
            for entry in list(running):  # reap first, so a finished job frees its cpu and memory this round
                job, _, cpu, proc = entry
                code = proc.poll()
                if code is None:
                    continue
                running.remove(entry)
                free = sorted([*free, cpu])
                results.append(JobResult(job, code))
            used = sum(need for _, need, _, _ in running)
            while pending and free and used + pending[0][1] <= budget:
                job, need = pending.popleft()
                cpu = free.pop(0)
                running.append((job, need, cpu, launch(job, cpu)))
                used += need
            if pending or running:
                sleep(poll_seconds)
    except BaseException:  # Ctrl-C, a stop signal or an error
        stop_children([proc for *_, proc in running])
        raise
    return results


def driver_pids() -> list[int]:
    """The processes running `-m openvad_bench_driver`: the `uv` that started one and the driver below it."""
    pids = []
    for entry in PROC.iterdir():
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:  # not a pid directory, or gone since the listing
            continue
        if (b"-m", b"openvad_bench_driver") in pairwise(argv):
            pids.append(int(entry.name))
    return sorted(pids)


def require_no_drivers() -> None:
    """Refuse while a driver of an earlier run is alive (the lock cannot see one whose front was killed)."""
    if pids := driver_pids():
        named = " ".join(map(str, pids))
        raise SystemExit(
            f"driver processes of an earlier run are still running (pids {', '.join(map(str, pids))}); "
            f"a killed front leaves them behind. Stop them (kill {named}) and start again"
        )


@contextmanager
def bench_lock(what: str, path: Path | None = None) -> Iterator[None]:
    """Hold an exclusive lock, so that two bench commands never share the machine."""
    path = path or runs_dir() / ".bench.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder = path.read_text().strip() or "another bench command"
            raise SystemExit(f"{holder} is running (lock {path}); wait for it or stop it") from None
        os.ftruncate(fd, 0)
        os.write(fd, f"{what} (pid {os.getpid()})".encode())
        yield
    finally:
        os.close(fd)  # closing drops the flock; a killed process drops it too, so nothing is ever stale
