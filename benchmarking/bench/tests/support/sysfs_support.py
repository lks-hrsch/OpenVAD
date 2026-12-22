# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""A fake /sys/devices/system/cpu tree, pinned to what `lscpu -e` and sysfs show on the 7900X workstation."""

from pathlib import Path


def write_cpu(root: Path, cpu: int, *, package: int, core_id: int, l3_id: int | None, l3_index: int = 3) -> None:
    """One `cpuN` directory. The L3 cache sits at `index<l3_index>` (None: this cpu reports no L3); the other
    indexes hold L1 data, L1 instruction and L2 with ids that differ from the L3 id, so reading the wrong
    index fails."""
    topology = root / f"cpu{cpu}" / "topology"
    topology.mkdir(parents=True)
    (topology / "core_id").write_text(f"{core_id}\n")
    (topology / "physical_package_id").write_text(f"{package}\n")
    others = [(1, "Data", cpu), (1, "Instruction", cpu), (2, "Unified", cpu)]
    caches: list[tuple[int, str, int]] = []
    for index in range(4 if l3_id is not None else 3):
        caches.append((3, "Unified", l3_id) if index == l3_index and l3_id is not None else others.pop(0))
    for index, (level, kind, cache_id) in enumerate(caches):
        directory = root / f"cpu{cpu}" / "cache" / f"index{index}"
        directory.mkdir(parents=True)
        (directory / "level").write_text(f"{level}\n")
        (directory / "type").write_text(f"{kind}\n")
        (directory / "id").write_text(f"{cache_id}\n")


def ryzen_7900x(root: Path) -> Path:
    """24 logical cpus as the workstation shows them: cpus 0 to 11 are one thread of each core and 12 to 23 their SMT
    siblings; sysfs `core_id` is 0 to 5 on cpus 0 to 5 and 8 to 13 on cpus 6 to 11 (two CCDs); L3 ids 0 and 1."""
    root.mkdir(parents=True, exist_ok=True)
    for cpu in range(24):
        slot = cpu % 12
        write_cpu(root, cpu, package=0, core_id=slot if slot < 6 else slot + 2, l3_id=0 if slot < 6 else 1)
    for decoy in ("cpufreq", "cpuidle", "amd_pstate"):
        (root / decoy).mkdir()
    (root / "online").write_text("0-23\n")
    (root / "possible").write_text("0-23\n")
    return root
