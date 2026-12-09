# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import shutil
import sys
from pathlib import Path

import pytest

from openvad_bench.topology import Core, ccd_groups, physical_cores, timing_cores
from sysfs_support import ryzen_7900x, write_cpu


LINUX_ONLY = pytest.mark.skipif(sys.platform != "linux", reason="Linux only")


def test_physical_cores_from_fake_sysfs(tmp_path):
    root = ryzen_7900x(tmp_path / "cpu")
    decoys = {"cpufreq", "cpuidle", "amd_pstate"}  # a `cpu*` glob would trip on these
    assert decoys <= {entry.name for entry in root.iterdir()}
    cores = physical_cores(root)
    assert len(cores) == 12
    assert [core.cpu for core in cores] == list(range(12))
    assert [core.core_id for core in cores] == [0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13]
    assert [core.l3_id for core in cores] == [0] * 6 + [1] * 6
    assert cores[6] == Core(core_id=8, cpu=6, l3_id=1)


def test_ccd_groups_split_by_l3_id(tmp_path):
    groups = ccd_groups(physical_cores(ryzen_7900x(tmp_path / "cpu")))
    assert list(groups) == [0, 1]
    assert [core.cpu for core in groups[0]] == [0, 1, 2, 3, 4, 5]
    assert [core.cpu for core in groups[1]] == [6, 7, 8, 9, 10, 11]


def test_timing_cores_leave_out_each_groups_first_core(tmp_path):
    cores = physical_cores(ryzen_7900x(tmp_path / "cpu"))
    assert timing_cores(cores) == {0: [1, 2, 3, 4, 5], 1: [7, 8, 9, 10, 11]}


def test_a_group_of_one_core_has_no_timing_cores():
    assert timing_cores([Core(core_id=0, cpu=0, l3_id=0)]) == {0: []}


def test_offline_cpus_are_skipped(tmp_path):
    root = ryzen_7900x(tmp_path / "cpu")
    for cpu in range(12, 24):  # SMT off: the kernel drops the topology directory and writes online = 0
        shutil.rmtree(root / f"cpu{cpu}" / "topology")
        shutil.rmtree(root / f"cpu{cpu}" / "cache")
        (root / f"cpu{cpu}" / "online").write_text("0\n")
    assert [core.cpu for core in physical_cores(root)] == list(range(12))


def test_core_ids_repeat_across_packages(tmp_path):
    root = tmp_path / "cpu"
    write_cpu(root, 0, package=0, core_id=0, l3_id=0)
    write_cpu(root, 1, package=1, core_id=0, l3_id=1)
    assert [core.cpu for core in physical_cores(root)] == [0, 1]


def test_missing_l3_is_an_error(tmp_path):
    root = tmp_path / "cpu"
    write_cpu(root, 0, package=0, core_id=0, l3_id=None)
    with pytest.raises(RuntimeError, match="cpu0: no L3 cache"):
        physical_cores(root)


def test_l3_is_found_by_cache_level_not_by_index_number(tmp_path):
    root = tmp_path / "cpu"
    write_cpu(root, 0, package=0, core_id=0, l3_id=7, l3_index=0)
    assert physical_cores(root) == [Core(core_id=0, cpu=0, l3_id=7)]


@LINUX_ONLY
def test_real_sysfs_gives_unique_cpus():
    if not Path("/sys/devices/system/cpu/cpu0/cache/index3").exists():
        pytest.skip("this machine reports no L3 cache in sysfs")
    cores = physical_cores()
    assert cores
    assert len({core.cpu for core in cores}) == len(cores)
