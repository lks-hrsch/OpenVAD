# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The extra `meta.json` fields of a benchmark run: runtime versions, upstream and pin, upsampling."""

import re
import tomllib
from pathlib import Path


# path-sourced; its version is the repository commit, already in `commit`
DRIVER_PACKAGE = "openvad-bench-driver"


def _normalise(name: str) -> str:
    """PEP 503, without the `packaging` dependency."""
    return re.sub(r"[-_.]+", "-", name).lower()


def runtime_versions(adapter_dir: Path) -> dict[str, str]:
    """Normalised name -> version for every package that `[project] dependencies` of adapter_dir/pyproject.toml
    names directly (the driver excluded) plus numpy, with the version read from adapter_dir/uv.lock. A package with
    several lock entries (torch: `2.11.0` on macOS, `2.11.0+cpu` on Linux) lists them sorted, joined by ' | '.
    Raises ValueError naming the package when the lock has none."""
    specs = tomllib.loads((adapter_dir / "pyproject.toml").read_text())["project"]["dependencies"]
    wanted = {"numpy"}
    for spec in specs:
        match = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", spec)
        if match is None:
            raise ValueError(f"{adapter_dir / 'pyproject.toml'}: no package name in dependency {spec!r}")
        wanted.add(_normalise(match.group()))
    wanted.discard(DRIVER_PACKAGE)
    locked: dict[str, set[str]] = {}
    for package in tomllib.loads((adapter_dir / "uv.lock").read_text()).get("package", []):
        locked.setdefault(_normalise(package["name"]), set()).add(package["version"])
    for name in sorted(wanted - locked.keys()):
        raise ValueError(f"{adapter_dir / 'uv.lock'}: no entry for {name}")
    return {name: " | ".join(sorted(locked[name])) for name in sorted(wanted)}
