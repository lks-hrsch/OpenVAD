# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The extra `meta.json` fields of a benchmark run: runtime versions, upstream and pin, upsampling."""

import json
import math
import os
import re
import sys
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from openvad_bench.paths import prepared_dir, runs_dir
from openvad_bench.schedule import Job, plan_jobs
from openvad_bench.systems import Row
from openvad_bench_driver.digest import file_sha256


# path-sourced; its version is the repository commit, already in `commit`
DRIVER_PACKAGE = "openvad-bench-driver"
UPSAMPLING_KEY = "upsampling"  # manifest metadata written by prepare: "none" or INTERPOLATE_2X
RESAMPLER_DELAY_KEY = "resampler_delay_ms"  # decimal string, written with INTERPOLATE_2X
INTERPOLATE_2X = "interpolate_2x"


def _normalise(name: str) -> str:
    """PEP 503, without the `packaging` dependency."""
    return re.sub(r"[-_.]+", "-", name).lower()


def runtime_versions(adapter_dir: Path) -> dict[str, str]:
    """Normalised name -> version for every package that `[project] dependencies` of adapter_dir/pyproject.toml
    names directly (the driver excluded) plus numpy, with the version read from adapter_dir/uv.lock. A package with
    several lock entries (torch: `2.11.0` on macOS, `2.11.0+cpu` on Linux) lists them sorted, joined by ' | '.
    Raises ValueError naming every package the lock has no entry with a version for."""
    specs = tomllib.loads((adapter_dir / "pyproject.toml").read_text())["project"]["dependencies"]
    wanted = {"numpy"}
    for spec in specs:
        match = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", spec)
        if match is None:
            raise ValueError(f"{adapter_dir / 'pyproject.toml'}: no package name in dependency {spec!r}")
        wanted.add(_normalise(match.group()))
    wanted.discard(DRIVER_PACKAGE)
    locked: dict[str, set[str]] = {}
    lock = adapter_dir / "uv.lock"
    for package in tomllib.loads(lock.read_text()).get("package", []):
        if "version" in package:  # uv omits it for a path package with a dynamic version
            locked.setdefault(_normalise(package["name"]), set()).add(package["version"])
    missing = sorted(wanted - locked.keys())
    if missing:
        raise ValueError(f"{lock}: no entry with a version for {', '.join(missing)}")
    return {name: " | ".join(sorted(locked[name])) for name in sorted(wanted)}


def add_static_fields(run_dir: Path, row: Row, manifest: Path) -> list[str]:
    """Add upstream, pin, runtime_versions, upsampling (and resampler_delay_ms when upsampling is interpolate_2x) to
    run_dir/meta.json, never overwriting a key already there; return the keys added (empty: nothing written).
    `upsampling` is "none" when the manifest metadata has no such key. The write is atomic (meta.json.tmp, then
    os.replace) with the driver's serialisation, and a failure leaves meta.json untouched.
    Raises ValueError when meta.json is not a JSON object, meta['manifest_sha256'] is not file_sha256(manifest) or the
    delay is not a finite number."""
    path = run_dir / "meta.json"
    meta = json.loads(path.read_text())
    if not isinstance(meta, dict):
        raise ValueError(f"{path}: meta.json is not a JSON object")
    if meta.get("manifest_sha256") != file_sha256(manifest):
        raise ValueError(f"{path}: manifest_sha256 is not the digest of {manifest}")
    recorded = pl.read_parquet_metadata(manifest)
    fields = {
        "upstream": row.upstream,
        "pin": row.pin,
        "runtime_versions": runtime_versions(row.adapter_dir),
        UPSAMPLING_KEY: recorded.get(UPSAMPLING_KEY, "none"),
    }
    if meta.get(UPSAMPLING_KEY, fields[UPSAMPLING_KEY]) == INTERPOLATE_2X:  # a kept value wins
        try:
            delay = float(recorded[RESAMPLER_DELAY_KEY])
        except (KeyError, ValueError):
            delay = math.nan
        if not math.isfinite(delay):
            raise ValueError(f"{manifest}: {INTERPOLATE_2X} needs a finite number as {RESAMPLER_DELAY_KEY}")
        fields[RESAMPLER_DELAY_KEY] = delay
    added = [key for key in fields if key not in meta]
    if added:
        tmp = path.with_name("meta.json.tmp")
        tmp.write_text(json.dumps(meta | {key: fields[key] for key in added}, indent=2, sort_keys=True))
        os.replace(tmp, path)
    return added


def complete_runs(jobs: Sequence[Job]) -> None:
    """add_static_fields for every finished job of the plan, with the manifest its run id covers, so that a run left by
    a stopped or failed command gets the keys with the next command. A job without meta.json is left alone. A run
    whose meta.json or manifest disagrees with its id (ValueError, OSError) is left as it is and reported with one
    warning on stderr, so that scoring still happens."""
    for job in jobs:
        if not job.finished:
            continue
        try:
            add_static_fields(job.out_dir, job.row, job.manifest)
        except (ValueError, OSError) as error:  # JSONDecodeError is a ValueError
            reason = str(error).replace("\n", " ")
            print(
                f"warning: static fields not added to {job.out_dir}: {reason}; check its meta.json, or rerun it with: "
                f"just bench --system {job.row.name} --dataset {job.dataset} --force",
                file=sys.stderr,
            )


@dataclass(frozen=True)
class BackfillReport:
    updated: list[Path]  # run directories that gained keys
    current: int  # finished current run directories that already had every key
    skipped: list[Path]  # directories under runs/<row>/ that are not the current run id of any planned job


def backfill_meta(rows: list[Row], datasets: list[str], chunks: Sequence[int]) -> BackfillReport:
    """Run add_static_fields on every finished run whose directory name is today's run id of a row, dataset and chunk
    (so its sources are the ones on disk and the lock read now is the one it ran with). A dataset without a prepared
    manifest is left out with a message. An unfinished run is left alone and counted nowhere. Every other directory
    directly under runs/<row>/ is in `skipped`, except hidden ones and those ending `.discard`. Nothing is caught: a
    corrupt meta.json or a lock that lacks a package stops the backfill with its error."""
    prepared = []
    for dataset in dict.fromkeys(datasets):
        if (prepared_dir(dataset) / "manifest.parquet").is_file():
            prepared.append(dataset)
        else:
            print(f"skipping {dataset}: no manifest; run: just bench-prepare {dataset}", file=sys.stderr)
    jobs = plan_jobs(rows, prepared, list(chunks))
    updated: list[Path] = []
    current = 0
    for job in jobs:
        if not job.finished:
            continue
        if add_static_fields(job.out_dir, job.row, job.manifest):
            updated.append(job.out_dir)
        else:
            current += 1
    skipped = []
    for row in rows:
        known = {job.run_id for job in jobs if job.row.name == row.name}
        row_dir = runs_dir() / row.name
        for path in sorted(row_dir.iterdir()) if row_dir.is_dir() else []:
            ignored = path.name.startswith(".") or path.name.endswith(".discard")
            if path.is_dir() and path.name not in known and not ignored:
                skipped.append(path)
    return BackfillReport(updated, current, skipped)
