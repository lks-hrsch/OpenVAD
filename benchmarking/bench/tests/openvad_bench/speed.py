# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import json

import pytest

from adapters_support import write_adapter, write_manifest_stub
from campaign_support import FakeCampaign, make_units
from fakes_support import no_sleep
from openvad_bench import schedule
from openvad_bench.datasets import ACCURACY_DATASETS
from openvad_bench.paths import cache_dir, prepared_dir, timing_dir
from openvad_bench.speed import RAW, TIMING_DATASET, lanes, launch_unit, plan_units, predict_run_ids, run_campaign
from openvad_bench.systems import load_rows, weights_dir
from openvad_bench.topology import Core, physical_cores
from sysfs_support import ryzen_7900x


LOAD = (0.5, 0.4, 0.3)


def campaign(units, launcher, **overrides):
    """Two lanes (cores 1, 2 and 7, 8), 10 runs, no waiting, a frozen clock, a fixed load average."""
    kwargs = {
        "launch": launcher,
        "sleep": no_sleep,
        "clock": lambda: 0.0,
        "load_average": lambda: LOAD,
        "report": lambda line: None,
    } | overrides
    return run_campaign(units, [[1, 2], [7, 8]], 10, **kwargs)


def timing_of(unit):
    return json.loads(unit.timing.read_text())


def test_plan_units_are_the_causal_rows_times_the_chunk_sizes_in_adapter_order(tmp_path):
    root = tmp_path / "adapters"
    write_adapter(root, "pyannote", causal=False)
    write_adapter(root, "silero")
    write_adapter(root, "webrtc", rows=[("webrtc-m0", "{}"), ("webrtc-m3", "{ mode = 3 }")], needs_weights=False)
    write_manifest_stub(TIMING_DATASET)
    rows = load_rows(root)
    units = plan_units(rows, [512, 320])
    assert [unit.label for unit in units] == [
        "silero@512", "silero@320", "webrtc-m0@512", "webrtc-m0@320", "webrtc-m3@512", "webrtc-m3@320",
    ]  # fmt: skip
    first = units[0]
    assert first.run_id == schedule.current_run_id(rows[1], TIMING_DATASET, 512)
    assert first.out_dir == timing_dir() / "silero" / "512" / first.run_id
    assert first.timing == first.out_dir / "timing.json"
    assert first.manifest == prepared_dir(TIMING_DATASET) / "manifest.parquet"
    assert first.weights_dir == weights_dir(rows[1])
    assert not first.finished


def test_a_repeated_chunk_size_plans_one_unit(tmp_path):
    write_adapter(tmp_path / "adapters", "silero")
    write_manifest_stub(TIMING_DATASET)
    units = plan_units(load_rows(tmp_path / "adapters"), [512, 512, 320, 512])
    assert [unit.label for unit in units] == ["silero@512", "silero@320"]  # as plan_jobs: never two on one directory


def test_speed_skips_rows_that_run_at_8_khz(tmp_path):
    adapters = tmp_path / "adapters"  # a native 8 kHz row has no speed figure (grill question G33, recommendation)
    write_adapter(adapters, "silero", rows=[("silero", "{}"), ("silero-8k", "{ rate = 8000 }")])
    for dataset in (TIMING_DATASET, *ACCURACY_DATASETS):
        write_manifest_stub(dataset, dataset.encode())
    silero, silero_8k = load_rows(adapters)
    assert [unit.label for unit in plan_units([silero, silero_8k], [512, 320])] == ["silero@512", "silero@320"]
    assert len(predict_run_ids(silero, 512)) == len(ACCURACY_DATASETS)
    assert predict_run_ids(silero_8k, 256) == []  # no 8 kHz run is asked for, so the peak memory column stays n/a


def test_lanes_are_the_timing_cores_of_each_l3_group(tmp_path):
    assert lanes(physical_cores(ryzen_7900x(tmp_path / "cpu"))) == [[1, 2, 3, 4, 5], [7, 8, 9, 10, 11]]
    assert lanes([Core(0, 0, 0), Core(1, 1, 0), Core(2, 2, 0)]) == [[1, 2]]  # one L3 group is one lane
    assert lanes([Core(0, 0, 0), Core(1, 1, 0), Core(2, 2, 1)]) == [[1]]  # a group of one core has no core left
    with pytest.raises(SystemExit, match="no timing cores"):
        lanes([Core(0, 0, 0)])


def test_two_lanes_run_at_once_and_name_each_other(tmp_path):
    units = make_units(tmp_path, ["a", "b", "c", "d"])
    launcher = FakeCampaign()
    results = campaign(units, launcher)
    assert [result.returncode for result in results] == [0, 0, 0, 0]
    assert [(start.label, start.cores, start.runs) for start in launcher.started] == [
        ("a@512", [1, 2], 10), ("b@512", [7, 8], 10), ("c@512", [1, 2], 10), ("d@512", [7, 8], 10),
    ]  # fmt: skip
    assert all(len(start.alive) < 2 for start in launcher.started)  # never more children than lanes
    # both units of a round start together, so each names the other (not "none" for whichever was launched first)
    assert {unit.label: timing_of(unit)["co_running"] for unit in units} == {
        "a@512": "b@512", "b@512": "a@512", "c@512": "d@512", "d@512": "c@512",
    }  # fmt: skip
    assert {unit.label: timing_of(unit)["lane"] for unit in units} == {"a@512": 0, "b@512": 1, "c@512": 0, "d@512": 1}
    saved = timing_of(units[0])
    assert saved["load_average_at_start"] == [0.5, 0.4, 0.3]
    assert saved["rtf_mean"] == 0.0123  # the driver's own keys survive
    assert not (units[0].out_dir / RAW).exists()


def test_a_unit_that_starts_next_to_a_running_one_names_it(tmp_path):
    units = make_units(tmp_path, ["a", "b", "c"])
    campaign(units, FakeCampaign(polls={"a": 6, "b": 2, "c": 2}))
    assert {unit.label: timing_of(unit)["co_running"] for unit in units} == {
        "a@512": "b@512", "b@512": "a@512", "c@512": "a@512",
    }  # fmt: skip
    assert timing_of(units[2])["lane"] == 1  # c took the lane b freed


def test_campaign_resumes_at_the_first_unit_without_timing(tmp_path):
    units = make_units(tmp_path, ["a", "b", "c", "d"])
    for unit in (units[0], units[2]):
        unit.out_dir.mkdir(parents=True)
        unit.timing.write_text("{}")
    launcher = FakeCampaign()
    results = campaign(units, launcher)
    assert [start.label for start in launcher.started] == ["b@512", "d@512"]
    assert [result.unit.label for result in results] == ["b@512", "d@512"]


def test_a_failed_unit_does_not_stop_the_campaign_and_stays_unfinished(tmp_path):
    units = make_units(tmp_path, ["a", "b", "c"])
    results = campaign(units, FakeCampaign(codes={"b": 1}))
    assert {result.unit.label: result.returncode for result in results} == {"a@512": 0, "b@512": 1, "c@512": 0}
    assert [unit.finished for unit in units] == [True, False, True]
    retry = FakeCampaign()
    campaign(units, retry)  # the next evening
    assert [start.label for start in retry.started] == ["b@512"]


def test_a_child_that_exits_zero_without_a_timing_file_fails(tmp_path):
    units = make_units(tmp_path, ["a"])
    [result] = campaign(units, FakeCampaign(write_raw=False))
    assert result.returncode == 1
    assert not units[0].finished


def test_an_interrupt_terminates_both_children_and_finishes_nothing(tmp_path):
    units = make_units(tmp_path, ["a", "b", "c"])
    launcher = FakeCampaign(polls={"a": 9, "b": 9, "c": 9})
    sleeps = []

    def interrupt_on_second_sleep(_):
        sleeps.append(1)
        if len(sleeps) == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        campaign(units, launcher, sleep=interrupt_on_second_sleep)
    assert [proc.terminated for proc in launcher.procs] == [True, True]  # c never started
    assert [proc.killed for proc in launcher.procs] == [True, True]  # the whole group goes, not only the leader
    assert not any(unit.finished for unit in units)


def test_the_first_unit_prints_its_wall_time_and_an_estimate(tmp_path):
    units = make_units(tmp_path, ["a", "b", "c", "d"])
    now = [0.0]
    lines = []

    def half_an_hour(_):
        now[0] += 1800.0

    campaign(units, FakeCampaign(), sleep=half_an_hour, clock=lambda: now[0], report=lines.append)
    # a started at 0 and was reaped on the third round at 3600 s; 3 units are left, two lanes: 3 * 3600 / 2 s
    assert lines == ["first unit a@512: 3600 s wall; 3 units left, about 1.5 h at this pace"]


def test_launch_unit_starts_pinned_inside_the_lanes_group(monkeypatch, tmp_path):
    unit = make_units(tmp_path, ["a"])[0]
    unit.out_dir.mkdir(parents=True)
    (unit.out_dir / RAW).write_text("left over from a killed attempt")
    seen = []

    def fake_spawn(command, cpu, log, env):
        seen.append((command, cpu, log, env))
        return "proc"

    monkeypatch.setattr(schedule, "spawn", fake_spawn)
    assert launch_unit(unit, [7, 8, 9], 4) == "proc"
    [(command, cpu, log, env)] = seen
    assert cpu == 7  # the child starts on the first core of its lane; the driver then rotates over all three
    assert log == unit.out_dir / "time.log"
    assert command == [
        "uv", "run", "--project", "/adapters/a", "--locked", "python", "-m", "openvad_bench_driver", "time",
        "--adapter", "openvad_adapter_a", "--system", "a", "--manifest", str(unit.manifest),
        "--cache", str(cache_dir()), "--weights-dir", str(unit.weights_dir), "--chunk-samples", "512",
        "--cores", "7,8,9", "--runs", "4", "--out", str(unit.out_dir / RAW),
    ]  # fmt: skip
    assert env["OMP_NUM_THREADS"] == "1"  # the driver exits 2 without the single-thread variables (02)
    assert not (unit.out_dir / RAW).exists()


def test_a_failed_unit_is_reported_when_it_ends_so_a_stop_cannot_drop_it(tmp_path):
    units = make_units(tmp_path, ["a", "b", "c"])
    lines = []
    sleeps = []

    def interrupt_on_third_sleep(_):
        sleeps.append(1)
        if len(sleeps) == 3:
            raise KeyboardInterrupt

    launcher = FakeCampaign(polls={"a": 2, "b": 9, "c": 9}, codes={"a": 1})
    with pytest.raises(KeyboardInterrupt):
        campaign(units, launcher, sleep=interrupt_on_third_sleep, report=lines.append)
    assert lines == [f"failed: a@512 (exit 1); log: {units[0].out_dir / 'time.log'}"]


def test_the_estimate_comes_with_the_first_unit_that_succeeds(tmp_path):
    units = make_units(tmp_path, ["a", "b", "c", "d"])
    now = [0.0]
    lines = []

    def half_an_hour(_):
        now[0] += 1800.0

    # a fails at 3600 s; c takes its lane at once and ends at 7200 s while b runs on: 3600 s wall, d and b are left
    campaign(
        units, FakeCampaign(polls={"a": 2, "b": 6, "c": 2}, codes={"a": 1}),
        sleep=half_an_hour, clock=lambda: now[0], report=lines.append,
    )  # fmt: skip
    assert lines == [
        f"failed: a@512 (exit 1); log: {units[0].out_dir / 'time.log'}",
        "first unit c@512: 3600 s wall; 2 units left, about 1.0 h at this pace",
    ]


def test_no_estimate_is_printed_when_nothing_is_left(tmp_path):
    lines = []
    campaign(make_units(tmp_path, ["a"]), FakeCampaign(), report=lines.append)
    assert lines == []


def test_a_unit_that_exited_zero_when_the_stop_comes_is_finished_not_discarded(tmp_path):
    units = make_units(tmp_path, ["a", "b"])
    sleeps = []

    def interrupt_on_third_sleep(_):
        sleeps.append(1)
        if len(sleeps) == 3:
            raise KeyboardInterrupt

    launcher = FakeCampaign(polls={"a": 3, "b": 99})  # a ends on the poll the stop makes; b is still running
    with pytest.raises(KeyboardInterrupt):
        campaign(units, launcher, sleep=interrupt_on_third_sleep)
    assert [unit.finished for unit in units] == [True, False]
    assert timing_of(units[0])["co_running"] == "b@512"
    assert [proc.terminated for proc in launcher.procs] == [False, True]  # only the running child is stopped
    assert not (units[0].out_dir / RAW).exists()


def test_a_corrupt_raw_file_fails_its_unit_and_the_campaign_goes_on(tmp_path):
    units = make_units(tmp_path, ["a", "b", "c"])
    results = campaign(units, FakeCampaign(corrupt=["b"]))
    assert {result.unit.label: result.returncode for result in results} == {"a@512": 0, "b@512": 1, "c@512": 0}
    assert [unit.finished for unit in units] == [True, False, True]
