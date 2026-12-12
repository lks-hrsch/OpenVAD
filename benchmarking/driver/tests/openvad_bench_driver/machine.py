# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import json
import os
import sys
import threading

import pytest

from openvad_bench_driver import machine
from openvad_bench_driver.machine import (
    machine_record,
    peak_rss_mb,
    pin,
    require_single_thread_env,
    single_thread_env,
)


linux_only = pytest.mark.skipif(sys.platform != "linux", reason="Linux only")


def test_single_thread_env_sets_variables():
    env = single_thread_env()
    assert env == {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    env["OMP_NUM_THREADS"] = "8"
    assert single_thread_env()["OMP_NUM_THREADS"] == "1"  # a fresh dict every call


def test_require_single_thread_env_accepts_the_set_environment_and_names_what_is_missing():
    require_single_thread_env(single_thread_env())  # an empty CUDA_VISIBLE_DEVICES counts as set
    broken = single_thread_env() | {"OMP_NUM_THREADS": "8"}
    del broken["CUDA_VISIBLE_DEVICES"]
    with pytest.raises(RuntimeError, match="OMP_NUM_THREADS, CUDA_VISIBLE_DEVICES"):
        require_single_thread_env(broken)


@linux_only
def test_pin_sets_one_cpu_on_every_thread(restore_affinity):
    cpu = sorted(restore_affinity)[0]
    stop = threading.Event()
    started = threading.Barrier(4)

    def idle():
        started.wait()
        stop.wait()

    threads = [threading.Thread(target=idle) for _ in range(3)]
    for t in threads:
        t.start()
    started.wait()
    try:
        pin(cpu)
        assert os.sched_getaffinity(0) == {cpu}
        for t in threads:
            assert t.native_id is not None
            assert os.sched_getaffinity(t.native_id) == {cpu}
    finally:
        stop.set()
        for t in threads:
            t.join()


@linux_only
def test_a_thread_started_after_pin_inherits_it(restore_affinity):
    cpu = sorted(restore_affinity)[-1]
    pin(cpu)
    seen = []
    t = threading.Thread(target=lambda: seen.append(os.sched_getaffinity(0)))
    t.start()
    t.join()
    assert seen == [{cpu}]


@linux_only
def test_pin_fails_when_a_thread_keeps_other_cpus(restore_affinity, monkeypatch):
    cpu = sorted(restore_affinity)[0]
    monkeypatch.setattr(os, "sched_setaffinity", lambda tid, mask: None)  # the kernel "ignores" the request
    if len(restore_affinity) == 1:
        pytest.skip("one allowed CPU: nothing differs")
    with pytest.raises(AssertionError, match="not only on cpu"):
        pin(cpu)


def test_machine_record_has_every_contract_key_and_is_json():
    record = machine_record()
    assert set(record) == {
        "machine", "cpu_model", "kernel", "python", "flags", "governor", "boost",
        "commit", "threads", "pinning", "load_average",
    }  # fmt: skip
    json.dumps(record)
    assert record["threads"] >= 1
    assert len(record["load_average"]) == 3


@linux_only
def test_machine_record_reads_cpuinfo_and_sysfs(tmp_path, monkeypatch):
    proc, sysfs = tmp_path / "proc", tmp_path / "sys"
    (proc / "self" / "task" / "1").mkdir(parents=True)
    (proc / "cpuinfo").write_text(
        "processor\t: 0\nmodel name\t: AMD Ryzen 9 7900X 12-Core Processor\nflags\t\t: fpu avx2 fma avx512f\n\n"
        "processor\t: 1\nmodel name\t: other\nflags\t\t: nope\n"
    )
    for i, governor in enumerate(["performance\n", "powersave\n", "performance\n"]):
        policy = sysfs / "cpufreq" / f"policy{i}"
        policy.mkdir(parents=True)
        (policy / "scaling_governor").write_text(governor)
    (sysfs / "cpufreq" / "boost").write_text("1\n")
    monkeypatch.setattr(machine, "PROC", proc)
    monkeypatch.setattr(machine, "SYSFS_CPU", sysfs)
    record = machine_record()
    assert record["cpu_model"] == "AMD Ryzen 9 7900X 12-Core Processor"
    assert record["flags"] == ["fpu", "avx2", "fma", "avx512f"]
    assert record["governor"] == ["performance", "powersave"]
    assert record["boost"] is True
    assert record["threads"] == 1
    (sysfs / "cpufreq" / "boost").write_text("0\n")
    assert machine_record()["boost"] is False


@linux_only
def test_machine_record_without_cpufreq_reports_null(tmp_path, monkeypatch):
    proc = tmp_path / "proc"
    (proc / "self" / "task" / "1").mkdir(parents=True)
    (proc / "cpuinfo").write_text("model name\t: vm cpu\nflags\t\t: fpu\n")
    monkeypatch.setattr(machine, "PROC", proc)
    monkeypatch.setattr(machine, "SYSFS_CPU", tmp_path / "no-sysfs")
    record = machine_record()
    assert record["governor"] is None
    assert record["boost"] is None


def test_peak_rss_mb_is_a_positive_number_that_does_not_shrink():
    first = peak_rss_mb()
    assert peak_rss_mb() >= first > 0
