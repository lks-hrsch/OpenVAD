# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Fake child processes and launchers: no process is started, time is counted in polls."""

from collections.abc import Callable
from pathlib import Path

from adapters_support import make_row
from openvad_bench.schedule import Job


def no_sleep(_: float) -> None:
    return None


class FakeProc:
    """A child whose `poll` returns None until the `polls_to_finish`-th call, then `code` (and runs
    `on_finish` once)."""

    def __init__(self, polls_to_finish: int = 1, code: int = 0, on_finish: Callable[[], None] | None = None) -> None:
        self.left = polls_to_finish
        self.code = code
        self.on_finish = on_finish
        self.done = False
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        if self.done:
            return self.code
        self.left -= 1
        if self.left > 0:
            return None
        self.done = True
        if self.on_finish is not None:
            self.on_finish()
        return self.code

    def terminate(self) -> None:
        self.terminated = True
        self.done = True

    def kill(self) -> None:
        self.killed = True
        self.done = True

    def wait(self, timeout: float | None = None) -> int:
        return self.code


class FakeLauncher:
    """Records how many fake children were alive at each start, and on which cpus."""

    def __init__(self, polls_to_finish: int = 3, codes: dict[str, int] | None = None) -> None:
        self.polls_to_finish = polls_to_finish
        self.codes = codes or {}  # row name -> exit code of its children
        self.launched: list[tuple[str, int, FakeProc]] = []  # (row name, cpu, proc)
        self.concurrent_at_start: list[int] = []
        self.cpus_in_use_at_start: list[list[int]] = []

    @property
    def procs(self) -> list[FakeProc]:
        return [proc for _, _, proc in self.launched]

    def __call__(self, job: Job, cpu: int) -> FakeProc:
        alive = [(c, proc) for _, c, proc in self.launched if not proc.done]
        self.concurrent_at_start.append(len(alive) + 1)
        self.cpus_in_use_at_start.append(sorted([c for c, _ in alive] + [cpu]))
        proc = FakeProc(self.polls_to_finish, self.codes.get(job.row.name, 0))
        self.launched.append((job.row.name, cpu, proc))
        return proc


def make_jobs(count: int, peak_rss_mb: int, root: Path, *, causal: bool = True) -> list[Job]:
    """`count` jobs of distinct rows `sys0`, `sys1`, ... under `root`, no file behind them."""
    jobs = []
    for i in range(count):
        row = make_row(f"sys{i}", peak_rss_mb=peak_rss_mb, causal=causal)
        run = f"{i:064x}"
        jobs.append(
            Job(
                row=row,
                dataset="librivad-medium",
                chunk_samples=512 if causal else None,
                run_id=run,
                manifest=root / "manifest.parquet",
                out_dir=root / "runs" / row.name / run,
                weights_dir=root / "models" / row.name,
            )
        )
    return jobs
