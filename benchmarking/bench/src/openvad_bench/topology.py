# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Physical cores and their L3 (CCD) groups, read from Linux sysfs."""

import re
from dataclasses import dataclass
from pathlib import Path


SYSFS_CPU = Path("/sys/devices/system/cpu")


@dataclass(frozen=True)
class Core:
    core_id: int
    cpu: int
    l3_id: int


def _number(path: Path) -> int:
    return int(path.read_text())


def physical_cores(sysfs: Path = SYSFS_CPU) -> list[Core]:
    """One entry per physical core, holding its lowest online logical cpu, sorted by that cpu."""
    cpus = sorted((int(m[1]), entry) for entry in sysfs.iterdir() if (m := re.fullmatch(r"cpu(\d+)", entry.name)))
    cores: dict[tuple[int, int], Core] = {}
    for cpu, directory in cpus:
        online = directory / "online"
        if online.exists() and _number(online) == 0:
            continue
        package = _number(directory / "topology" / "physical_package_id")
        core_id = _number(directory / "topology" / "core_id")
        l3 = next((index for index in directory.glob("cache/index*") if _number(index / "level") == 3), None)
        if l3 is None:
            raise RuntimeError(f"cpu{cpu}: no L3 cache in sysfs")
        cores.setdefault((package, core_id), Core(core_id=core_id, cpu=cpu, l3_id=_number(l3 / "id")))
    return list(cores.values())


def ccd_groups(cores: list[Core]) -> dict[int, list[Core]]:
    # shortcut: L3 ids are taken as unique across the machine, true on single-socket CPUs like the 7900X;
    # key by (package, l3 id) before timing a two-socket machine
    groups: dict[int, list[Core]] = {}
    for core in cores:
        groups.setdefault(core.l3_id, []).append(core)
    return {l3_id: sorted(group, key=lambda core: core.cpu) for l3_id, group in groups.items()}


def timing_cores(cores: list[Core]) -> dict[int, list[int]]:
    """Each group's cpus without its first core."""
    return {l3_id: [core.cpu for core in group[1:]] for l3_id, group in ccd_groups(cores).items()}
