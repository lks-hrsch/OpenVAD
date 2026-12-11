# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The extra `meta.json` fields of a benchmark run: runtime versions, upstream and pin, upsampling."""

import json
import math
import os
import re
import tomllib
from pathlib import Path

import polars as pl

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
        raise ValueError(f"{lock}: no entry for {', '.join(missing)}")
    return {name: " | ".join(sorted(locked[name])) for name in sorted(wanted)}


def add_static_fields(run_dir: Path, row: Row, manifest: Path) -> list[str]:
    """Add upstream, pin, runtime_versions, upsampling (and resampler_delay_ms when upsampling is interpolate_2x) to
    run_dir/meta.json, never overwriting a key already there; return the keys added (empty: nothing written).
    `upsampling` is "none" when the manifest metadata has no such key. The write is atomic (meta.json.tmp, then
    os.replace) with the driver's serialisation, and a failure leaves meta.json untouched.
    Raises ValueError when meta['manifest_sha256'] is not file_sha256(manifest) or the delay is not a finite number."""
    path = run_dir / "meta.json"
    meta = json.loads(path.read_text())
    if meta.get("manifest_sha256") != file_sha256(manifest):
        raise ValueError(f"{path}: manifest_sha256 is not the digest of {manifest}")
    recorded = pl.read_parquet_metadata(manifest)
    fields = {
        "upstream": row.upstream,
        "pin": row.pin,
        "runtime_versions": runtime_versions(row.adapter_dir),
        UPSAMPLING_KEY: recorded.get(UPSAMPLING_KEY, "none"),
    }
    if fields[UPSAMPLING_KEY] == INTERPOLATE_2X:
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
