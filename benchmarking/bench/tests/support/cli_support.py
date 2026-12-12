# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""A whole scene for the command-line tests: adapters, prepared datasets and a fake launcher. No process is started
and no sysfs is read; every number is the one the scene sets."""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from adapters_support import write_adapter
from fakes_support import FakeProc
from openvad_bench import __main__ as cli
from openvad_bench import schedule, score, systems, topology
from openvad_bench.paths import data_dir
from openvad_bench.schedule import Job
from openvad_bench.topology import Core
from prepared_support import FakeFile, librivad_files, openvad_files, perfect, write_prepared, write_run


# Adapter directories in sorted order: pyannote (not causal), silero, webrtc (two rows, binary, no weights).
ADAPTERS: dict[str, dict[str, Any]] = {
    "pyannote": {"causal": False},
    "silero": {},
    "webrtc": {
        "needs_weights": False,
        "binary": True,
        "rows": [("webrtc-m0", "{}"), ("webrtc-m3", "{ mode = 3 }")],
    },
}


def default_datasets() -> dict[str, list[FakeFile]]:
    return {
        "librivad-medium": librivad_files(("Babble", "Noise1"), (0,)),
        "openvad-medium": openvad_files(),
        "librivad-small": librivad_files(("Babble",), (0,)),
    }


@dataclass
class Scene:
    adapters: Path
    files: dict[str, list[FakeFile]]
    codes: dict[str, int] = field(default_factory=dict)  # row name -> exit code of its fake children
    missing: list[str] = field(default_factory=list)  # what `missing_cache` reports
    mem_mb: int = 14_000
    run_code: int = 0  # exit code of the fake `run_group` (fetch, verify)
    launched: list[tuple[Job, int]] = field(default_factory=list)  # (job, cpu) of every fake child
    finished_at_launch: list[bool] = field(default_factory=list)  # `job.finished` at the moment of each launch
    synced: list[list[Path]] = field(default_factory=list)
    commands: list[tuple[list[str], dict[str, str]]] = field(default_factory=list)  # (command, env) of run_group
    scored: list[tuple[str, str]] = field(default_factory=list)  # (row name, dataset) handed to `score_run`


def make_scene(
    monkeypatch,
    tmp_path: Path,
    adapters: dict[str, dict[str, Any]] | None = None,
    datasets: dict[str, list[FakeFile]] | None = None,
    cpus: tuple[int, ...] = (1, 2, 3, 4),
) -> Scene:
    """Adapters under `tmp_path/adapters` (weights present unless a spec says `"weights": False`), the prepared
    datasets, and every outside call of the front replaced: sysfs, `/proc/meminfo`, `uv`, child processes, sleeping."""
    root = tmp_path / "adapters"
    for name, spec in (ADAPTERS if adapters is None else adapters).items():
        fields = dict(spec)
        has_weights = fields.pop("weights", True)
        rows = fields.pop("rows", None)
        write_adapter(root, name, rows, **fields)
        if fields.get("needs_weights", True) and has_weights:
            weights = data_dir() / "models" / name
            weights.mkdir(parents=True)
            (weights / "model.bin").write_bytes(b"weights")
    files = default_datasets() if datasets is None else datasets
    for dataset, dataset_files in files.items():
        write_prepared(dataset, dataset_files)
    scene = Scene(root, files)

    def launch(job: Job, cpu: int) -> FakeProc:
        scene.launched.append((job, cpu))
        scene.finished_at_launch.append(job.finished)
        job.out_dir.mkdir(parents=True, exist_ok=True)
        code = scene.codes.get(job.row.name, 0)

        def finish() -> None:  # the driver writes `meta.json` last, so a failed child leaves no finished run
            if code == 0:
                write_run(
                    job.out_dir, files[job.dataset], perfect,
                    system=job.row.name, chunk_samples=job.chunk_samples, causal=job.row.causal, manifest=job.manifest,
                )  # fmt: skip

        return FakeProc(1, code, finish)

    def run(command: list[str], env: dict[str, str]) -> int:
        scene.commands.append((list(command), dict(env)))
        return scene.run_code

    real_score = score.score_run

    def counting_score(run_dir: Path, prepared: score.Prepared, row: Any, **kwargs: Any):
        scene.scored.append((row.name, prepared.dataset))
        return real_score(run_dir, prepared, row, **kwargs)

    monkeypatch.setattr(systems, "ADAPTERS_ROOT", root)
    monkeypatch.setattr(topology, "physical_cores", lambda *_: [Core(i, cpu, 0) for i, cpu in enumerate(cpus)])
    monkeypatch.setattr(schedule, "sync_environments", lambda dirs: scene.synced.append(sorted(dirs)))
    monkeypatch.setattr(schedule, "missing_cache", lambda dataset: list(scene.missing))
    monkeypatch.setattr(schedule, "read_mem_available_mb", lambda *_: scene.mem_mb)
    monkeypatch.setattr(schedule, "launch_job", launch)
    monkeypatch.setattr(score, "score_run", counting_score)
    monkeypatch.setattr(schedule, "run_group", run)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    (tmp_path / "proc").mkdir()  # no driver of another lane or campaign on this machine can refuse a test
    monkeypatch.setattr(schedule, "PROC", tmp_path / "proc")
    monkeypatch.setattr(cli, "require_linux", lambda: None)
    monkeypatch.setattr(cli, "machine_record", lambda: {"governor": ["performance"]})  # no sysfs, no git
    monkeypatch.setattr(cli, "RESAMPLES", 20)
    return scene
