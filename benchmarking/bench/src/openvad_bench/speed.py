# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The speed campaign: a unit is one system at one chunk size; two lanes (one per L3 group) share one queue."""

import json
import os
import time
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from openvad_bench import schedule, systems, topology
from openvad_bench.datasets import ACCURACY_DATASETS
from openvad_bench.paths import cache_dir, prepared_dir, timing_dir
from openvad_bench.systems import Row
from openvad_bench.topology import Core


TIMING_DATASET = "librivad-small"  # the whole official test set, 6.7 h (owner, 2026-12-04)
DEFAULT_RUNS = 10
RAW = "timing.raw.json"  # what the driver writes; `timing.json` appears only after the front added its keys


@dataclass(frozen=True)
class Unit:
    row: Row
    chunk_samples: int
    run_id: str
    manifest: Path
    out_dir: Path
    weights_dir: Path

    @property
    def label(self) -> str:
        return f"{self.row.name}@{self.chunk_samples}"

    @property
    def timing(self) -> Path:
        return self.out_dir / "timing.json"

    def due(self, runs: int = 0) -> bool:
        """Whether the unit has no `timing.json`, or one with fewer than `runs` timed runs."""
        return not self.timing.is_file() or len(json.loads(self.timing.read_text())["runs"]) < runs


@dataclass(frozen=True)
class UnitResult:
    unit: Unit
    returncode: int
    wall_seconds: float


def plan_units(rows: list[Row], chunks: Sequence[int]) -> list[Unit]:
    units = []
    for row in rows:
        if not row.causal:  # a whole-file system has no speed figure (spec)
            continue
        if schedule.row_rate(row) != schedule.SAMPLE_RATE:  # nor has a native 8 kHz row
            continue
        for chunk in dict.fromkeys(chunks):  # as plan_jobs: two units never share a directory
            run = schedule.current_run_id(row, TIMING_DATASET, chunk)
            out_dir = timing_dir() / row.name / str(chunk) / run
            manifest = prepared_dir(TIMING_DATASET) / "manifest.parquet"
            units.append(Unit(row, chunk, run, manifest, out_dir, systems.weights_dir(row)))
    return units


def lanes(cores: list[Core]) -> list[list[int]]:
    groups = [group for _, group in sorted(topology.timing_cores(cores).items()) if group]
    if not groups:
        raise SystemExit("no timing cores: every L3 group has at most one physical core")
    return groups


def predict_run_ids(row: Row, chunk: int) -> list[str]:
    """The current prediction runs of a row at a chunk size on the prepared accuracy datasets (what the speed table's
    peak memory comes from; runs of an older manifest, adapter or driver do not count). A row that runs at 8 kHz has
    none: the accuracy datasets are 16 kHz and it has no timing."""
    if schedule.row_rate(row) != schedule.SAMPLE_RATE:
        return []
    return [
        schedule.current_run_id(row, dataset, chunk)
        for dataset in ACCURACY_DATASETS
        if (prepared_dir(dataset) / "manifest.parquet").is_file()
    ]


def time_command(unit: Unit, cores: list[int], runs: int) -> list[str]:
    return schedule.driver_command(
        unit.row, "time", "--system", unit.row.name, "--manifest", str(unit.manifest), "--cache", str(cache_dir()),
        "--weights-dir", str(unit.weights_dir), "--chunk-samples", str(unit.chunk_samples),
        "--cores", ",".join(str(core) for core in cores), "--runs", str(runs), "--out", str(unit.out_dir / RAW),
    )  # fmt: skip


def launch_unit(unit: Unit, cores: list[int], runs: int) -> schedule.Proc:
    unit.out_dir.mkdir(parents=True, exist_ok=True)
    (unit.out_dir / RAW).unlink(missing_ok=True)  # a killed attempt may have left one
    # Starts on the lane's first core, so its start-up (imports, audio load) stays in its own L3 group; the driver
    # then pins every timed run to a core of the list.
    return schedule.spawn(time_command(unit, cores, runs), cores[0], unit.out_dir / "time.log", schedule.child_env())


@dataclass
class _Active:
    unit: Unit
    proc: schedule.Proc
    started: float
    co_running: str | None  # the other unit running when this one started, and nothing that started later
    load_average: list[float]


def finish_unit(unit: Unit, lane: int, co_running: str | None, load_average: Sequence[float]) -> int:
    raw = unit.out_dir / RAW
    if not raw.is_file():
        return 1
    try:
        timing = json.loads(raw.read_text())
    except ValueError:  # the driver writes it atomically, so this is a driver fault: that unit fails, the rest go on
        return 1
    timing |= {"co_running": co_running, "lane": lane, "load_average_at_start": list(load_average)}
    temporary = unit.timing.with_name("timing.json.tmp")
    temporary.write_text(json.dumps(timing, indent=2, sort_keys=True))
    # `timing.json` marks the unit as done, so it must appear whole or not at all
    os.replace(temporary, unit.timing)
    raw.unlink()
    return 0


def run_campaign(
    units: list[Unit],
    lane_cores: list[list[int]],
    runs: int,
    *,
    launch: Callable[[Unit, list[int], int], schedule.Proc] = launch_unit,
    sleep: Callable[[float], None] = time.sleep,
    poll_seconds: float = 5.0,
    clock: Callable[[], float] = time.monotonic,
    load_average: Callable[[], Sequence[float]] = os.getloadavg,
    report: Callable[[str], None] = print,
) -> list[UnitResult]:
    pending = deque(units)
    active: dict[int, _Active] = {}
    results: list[UnitResult] = []
    estimated = False

    def reap(lane: int, code: int) -> None:
        nonlocal estimated
        entry = active.pop(lane)
        if code == 0:
            code = finish_unit(entry.unit, lane, entry.co_running, entry.load_average)
        wall = clock() - entry.started
        results.append(UnitResult(entry.unit, code, wall))
        if code != 0:  # now: a stop at the end of the evening must not drop it
            report(f"failed: {entry.unit.label} (exit {code}); log: {entry.unit.out_dir / 'time.log'}")
        elif not estimated:
            estimated = True
            left = len(pending) + len(active)
            if left:
                hours = left * wall / len(lane_cores) / 3600
                report(
                    f"first unit {entry.unit.label}: {wall:.0f} s wall; {left} units left, "
                    f"about {hours:.1f} h at this pace"
                )

    try:
        while pending or active:
            for lane in list(active):  # reap first: a lane that ended takes the next unit in this very round
                code = active[lane].proc.poll()
                if code is not None:
                    reap(lane, code)
            free = [lane for lane in range(len(lane_cores)) if lane not in active]
            assigned = {lane: pending.popleft() for lane in free[: len(pending)]}
            labels = {lane: entry.unit.label for lane, entry in active.items()}
            labels |= {lane: unit.label for lane, unit in assigned.items()}
            # everything that runs from now on counts, including the other unit that starts in this round
            for lane, unit in assigned.items():
                others = sorted(label for other, label in labels.items() if other != lane)
                load = list(load_average())
                proc = launch(unit, lane_cores[lane], runs)
                active[lane] = _Active(unit, proc, clock(), ",".join(others) or None, load)
            if pending or active:
                sleep(poll_seconds)
    except BaseException:
        # Ctrl-C, a stop signal or an error: no orphans (SIGTERM, then the whole group is killed). A child that ended
        # since the last poll is reaped first, so that its finished unit is kept; the units in flight stay unfinished.
        with suppress(Exception):  # best effort: an unfinished unit is only done again
            for lane in list(active):
                if (code := active[lane].proc.poll()) is not None:
                    reap(lane, code)
        schedule.stop_children([entry.proc for entry in active.values()])
        raise
    return results
