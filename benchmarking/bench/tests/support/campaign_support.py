# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Fake lane children for the speed campaign. No process starts; time is counted in polls."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from adapters_support import make_row
from fakes_support import FakeProc
from openvad_bench import topology
from openvad_bench.speed import RAW, Unit
from openvad_bench.topology import Core


def raw_timing(system: str, runs: int) -> dict[str, Any]:
    """What the driver's `time --out` leaves behind: no `co_running`, `lane` or `load_average_at_start` yet."""
    return {
        "system": system,
        "runs": [
            {"core": 1 + i % 5, "seconds": 300.0, "wall_seconds": 301.0, "cpu_seconds": 300.0, "rtf": 0.0123,
             "push_ns_p50": 21000, "push_ns_p99": 40000, "push_ns_max": 900000}
            for i in range(runs)
        ],
        "rtf_mean": 0.0123, "rtf_std": 0.0004,
        "push_ns_p50": 21000, "push_ns_p99": 40000, "push_ns_max": 900000,
        "audio_seconds": 24480.0, "warmup_core": 1, "outputs_identical": True,
        "empty_detector_rtf_mean": 0.0001, "weights_bytes": 2_300_000, "algorithmic_latency_ms": 32.0,
        "governor": ["performance"], "boost": True,
    }  # fmt: skip


def make_units(root: Path, names: Sequence[str], chunks: Sequence[int] = (512,)) -> list[Unit]:
    """Row-major units of causal rows called `names` under `root`; no file behind them."""
    units = []
    for name in names:
        row = make_row(name)
        for chunk in chunks:
            run = f"{len(units):064x}"
            units.append(
                Unit(row, chunk, run, root / "manifest.parquet", root / "timing" / name / str(chunk) / run, root / name)
            )
    return units


@dataclass(frozen=True)
class Start:
    label: str
    cores: list[int]
    runs: int
    alive: list[str]  # the units whose fake child was still running when this one started


class FakeCampaign:
    """`launch` for `run_campaign`: each fake child ends after `polls[row name]` polls (default 2) with
    `codes[row name]` (default 0), writing its `timing.raw.json` unless `write_raw` is false (a row in `corrupt`
    leaves a file that is not JSON)."""

    def __init__(
        self,
        polls: dict[str, int] | None = None,
        codes: dict[str, int] | None = None,
        write_raw: bool = True,
        corrupt: Sequence[str] = (),
    ) -> None:
        self.polls = polls or {}
        self.codes = codes or {}
        self.write_raw = write_raw
        self.corrupt = corrupt
        self.started: list[Start] = []
        self.procs: list[FakeProc] = []
        self._running: list[tuple[Unit, FakeProc]] = []

    def __call__(self, unit: Unit, cores: list[int], runs: int) -> FakeProc:
        alive = [other.label for other, proc in self._running if not proc.done]
        self.started.append(Start(unit.label, list(cores), runs, alive))
        code = self.codes.get(unit.row.name, 0)

        def finish() -> None:
            if code == 0 and self.write_raw:
                text = "{not json" if unit.row.name in self.corrupt else json.dumps(raw_timing(unit.row.name, runs))
                (unit.out_dir / RAW).write_text(text)

        unit.out_dir.mkdir(parents=True, exist_ok=True)
        proc = FakeProc(self.polls.get(unit.row.name, 2), code, finish)
        self.procs.append(proc)
        self._running.append((unit, proc))
        return proc


def two_ccds(monkeypatch) -> None:
    """The 7900X: cpus 0 to 5 on L3 group 0, 6 to 11 on group 1, so the lanes are 1 to 5 and 7 to 11."""
    cores = [Core(i, i, 0 if i < 6 else 1) for i in range(12)]
    monkeypatch.setattr(topology, "physical_cores", lambda *_: cores)
