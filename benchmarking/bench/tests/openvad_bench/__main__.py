# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import soundfile as sf

from adapters_support import write_adapter, write_manifest_stub
from campaign_support import FakeCampaign, raw_timing, two_ccds
from cli_support import ADAPTERS, default_datasets, make_scene
from openvad_bench import __main__ as cli
from openvad_bench import paper_check, prepare, schedule, score, speed, systems
from openvad_bench.datasets import Dataset
from openvad_bench.paths import cache_dir, data_dir, prepared_dir, results_dir, runs_dir, timing_dir
from openvad_bench_driver import single_thread_env
from openvad_bench_driver.digest import file_sha256
from openvad_train.dataset.labels import frame_count
from prepared_support import librivad_files, perfect, write_g0_labels, write_run


TWO_RATES = {
    **ADAPTERS,
    "silero": {"rows": [("silero", "{}"), ("silero-8k", "{ rate = 8000 }")]},
}  # one adapter, two rates

# run


def test_run_scores_every_runnable_row_and_writes_the_results(monkeypatch, tmp_path, capsys):
    scene = make_scene(monkeypatch, tmp_path)
    assert cli.main(["run", "--chunk-ms", "32"]) == 0
    # silero x 2 datasets, webrtc-m0 and webrtc-m3 x 2, pyannote (not causal, once per dataset) x 2
    assert len(scene.launched) == 8
    assert {cpu for _, cpu in scene.launched} <= {1, 2, 3, 4}
    assert scene.synced == [[scene.adapters / "pyannote", scene.adapters / "silero", scene.adapters / "webrtc"]]
    librivad = pl.read_parquet(results_dir() / "librivad-medium.parquet")
    expected = {("pyannote", None), ("silero", 512), ("webrtc-m0", 512), ("webrtc-m3", 512)}
    assert set(librivad.select("system", "chunk_samples").rows()) == expected
    openvad = pl.read_parquet(results_dir() / "openvad-medium.parquet")
    assert set(openvad["stratum_kind"]) == {"all", "competing", "style"}
    lines = (results_dir() / "librivad-medium.md").read_text().splitlines()
    first_cells = [line.split(" | ")[0].removeprefix("| ") for line in lines if line.startswith("| ")]
    systems_in_order = [
        cell for cell in dict.fromkeys(first_cells) if cell.startswith(("pyannote", "silero", "webrtc"))
    ]
    assert systems_in_order == ["pyannote (non-causal)", "silero", "webrtc-m0", "webrtc-m3"]  # adapter order
    out = capsys.readouterr().out
    assert "librivad-medium: scored 4 runs" in out
    assert "openvad-medium: scored 4 runs" in out


def test_run_accepts_librivad_small_and_leaves_the_default_alone(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    assert cli.main(["run", "--system", "silero", "--chunk-ms", "32"]) == 0
    assert {dataset for _, dataset in scene.scored} == {"librivad-medium", "openvad-medium"}
    assert not (results_dir() / "librivad-small.parquet").exists()
    assert cli.main(["run", "--system", "silero", "--dataset", "librivad-small", "--chunk-ms", "32"]) == 0
    assert (results_dir() / "librivad-small.parquet").is_file()
    assert scene.scored[-1] == ("silero", "librivad-small")


def test_a_finished_run_gets_the_static_fields_before_scoring(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    rows = systems.load_rows(systems.ADAPTERS_ROOT)
    jobs = schedule.plan_jobs(rows, ["librivad-medium"], [schedule.CHUNK_SAMPLES[32]])
    before = next(job for job in jobs if job.row.name == "silero")  # finished before the command, so not in `ran`
    write_run(
        before.out_dir, scene.files[before.dataset], perfect, system=before.row.name,
        chunk_samples=before.chunk_samples, causal=before.row.causal, manifest=before.manifest,
    )  # fmt: skip
    path = before.out_dir / "meta.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"pin": "kept"}))  # a key already there stays
    earlier = json.loads(path.read_text())
    seen: dict[Path, set[str]] = {}
    scoring = score.score_run

    def reading(run_dir, *args, **kwargs):  # the meta.json as the scorer would find it
        seen[run_dir] = set(json.loads((run_dir / "meta.json").read_text()))
        return scoring(run_dir, *args, **kwargs)

    monkeypatch.setattr(score, "score_run", reading)
    assert cli.main(["run", "--dataset", "librivad-medium", "--chunk-ms", "32"]) == 0
    assert {job.out_dir for job in jobs} == set(seen)  # every run was scored, the earlier one too
    for job in jobs:
        meta = json.loads((job.out_dir / "meta.json").read_text())
        assert seen[job.out_dir] >= STATIC_KEYS
        if job is before:
            assert {key: meta[key] for key in earlier} == earlier  # nothing it had is changed, `pin` included
            assert meta["upstream"] == job.row.upstream
        else:
            assert (meta["upstream"], meta["pin"]) == (job.row.upstream, job.row.pin)
        assert meta["runtime_versions"] == {"numpy": "2.5.5"}
        assert meta["upsampling"] == "none"


def test_a_second_command_changes_nothing(monkeypatch, tmp_path):
    make_scene(monkeypatch, tmp_path)
    args = ["run", "--dataset", "librivad-medium", "--chunk-ms", "32"]
    assert cli.main(args) == 0
    before = {path: path.read_bytes() for path in runs_dir().rglob("meta.json")}
    assert len(before) == 4
    assert cli.main(args) == 0  # nothing pending: every meta.json is complete and is not written again
    assert {path: path.read_bytes() for path in runs_dir().rglob("meta.json")} == before


def test_the_next_command_completes_the_runs_a_stopped_one_left(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    rows = systems.load_rows(systems.ADAPTERS_ROOT)
    jobs = schedule.plan_jobs(rows, ["librivad-medium"], [schedule.CHUNK_SAMPLES[32]])
    left = [job for job in jobs if job.row.name in {"silero", "webrtc-m0"}]  # finished, then the command was stopped
    for job in left:
        write_run(
            job.out_dir, scene.files[job.dataset], perfect, system=job.row.name,
            chunk_samples=job.chunk_samples, causal=job.row.causal, manifest=job.manifest,
        )  # fmt: skip
    assert not any(STATIC_KEYS & json.loads((job.out_dir / "meta.json").read_text()).keys() for job in left)
    assert cli.main(["run", "--dataset", "librivad-medium", "--chunk-ms", "32"]) == 0
    assert {job.row.name for job, _ in scene.launched} == {"pyannote", "webrtc-m3"}  # the left runs are not rerun
    for job in jobs:
        assert json.loads((job.out_dir / "meta.json").read_text()).keys() >= STATIC_KEYS


def test_a_run_whose_manifest_digest_is_wrong_is_reported_and_the_others_are_scored(monkeypatch, tmp_path, capsys):
    scene = make_scene(monkeypatch, tmp_path)
    rows = systems.load_rows(systems.ADAPTERS_ROOT)
    jobs = schedule.plan_jobs(rows, ["librivad-medium"], [schedule.CHUNK_SAMPLES[32]])
    bad = next(job for job in jobs if job.row.name == "silero")
    write_run(
        bad.out_dir, scene.files[bad.dataset], perfect, system=bad.row.name,
        chunk_samples=bad.chunk_samples, causal=bad.row.causal, manifest=bad.manifest,
    )  # fmt: skip
    path = bad.out_dir / "meta.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"manifest_sha256": "0" * 64}))
    kept = path.read_bytes()
    assert cli.main(["run", "--dataset", "librivad-medium", "--chunk-ms", "32"]) == 0
    warnings = [line for line in capsys.readouterr().err.splitlines() if line.startswith("warning:")]
    assert len(warnings) == 1
    assert str(bad.out_dir) in warnings[0]
    assert path.read_bytes() == kept  # left as it was
    for job in jobs:
        if job is not bad:
            assert json.loads((job.out_dir / "meta.json").read_text()).keys() >= STATIC_KEYS
            assert (job.row.name, "librivad-medium") in scene.scored


def test_a_failed_job_gets_no_meta_json_and_no_static_fields(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    scene.codes["silero"] = 3
    assert cli.main(["run", "--dataset", "librivad-medium", "--chunk-ms", "32"]) == 1
    [failed] = [job for job, _ in scene.launched if job.row.name == "silero"]
    assert not (failed.out_dir / "meta.json").exists()
    assert not any(row == "silero" for row, _ in scene.scored)
    done = [job for job, _ in scene.launched if job.row.name != "silero"]
    assert len(done) == 3
    for job in done:
        assert json.loads((job.out_dir / "meta.json").read_text()).keys() >= STATIC_KEYS


def test_run_prints_the_results_table_of_each_selected_dataset(monkeypatch, tmp_path, capsys):
    make_scene(monkeypatch, tmp_path)
    assert cli.main(["run", "--chunk-ms", "32"]) == 0
    out = capsys.readouterr().out
    for dataset in ("librivad-medium", "openvad-medium"):
        assert (results_dir() / f"{dataset}.md").read_text() in out
    assert cli.main(["run", "--dataset", "librivad-medium", "--chunk-ms", "32"]) == 0  # nothing is due
    out = capsys.readouterr().out
    assert (results_dir() / "librivad-medium.md").read_text() in out
    assert "# openvad-medium" not in out
    assert out.rstrip().endswith("ran 0 jobs, 0 failed; scored 0 runs")


def test_finished_runs_need_no_cache_and_are_not_rescored(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    assert cli.main(["run", "--chunk-ms", "32"]) == 0
    launched, scored = len(scene.launched), len(scene.scored)
    scene.missing = ["wiped.wav"]  # a reboot emptied /tmp; nothing is pending, so nothing needs the audio
    assert cli.main(["run", "--chunk-ms", "32"]) == 0
    assert len(scene.launched) == launched
    assert len(scene.scored) == scored


def test_missing_cache_refuses_before_any_job(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    scene.missing = ["a.wav", "b.wav"]
    with pytest.raises(SystemExit, match="just bench-prepare librivad-medium"):
        cli.main(["run", "--dataset", "librivad-medium"])
    assert scene.launched == []
    assert scene.synced == []


def test_missing_weights_skip_and_the_other_rows_run(monkeypatch, tmp_path, capsys):
    scene = make_scene(monkeypatch, tmp_path, adapters={**ADAPTERS, "silero": {"weights": False}})
    assert cli.main(["run", "--chunk-ms", "32"]) == 0
    skipped = f"skipping silero: no weights in {data_dir() / 'models' / 'silero'}; run: just bench-fetch silero"
    assert skipped in capsys.readouterr().err
    assert {job.row.name for job, _ in scene.launched} == {"pyannote", "webrtc-m0", "webrtc-m3"}


def test_a_failed_job_is_not_scored_and_fails_the_command(monkeypatch, tmp_path, capsys):
    scene = make_scene(monkeypatch, tmp_path)
    scene.codes["silero"] = 3
    assert cli.main(["run", "--chunk-ms", "32"]) == 1
    err = capsys.readouterr().err
    assert "failed: silero:librivad-medium:512 (exit 3)" in err
    assert "failed: silero:openvad-medium:512 (exit 3)" in err
    frame = pl.read_parquet(results_dir() / "librivad-medium.parquet")
    assert "silero" not in set(frame["system"])
    assert {"pyannote", "webrtc-m0", "webrtc-m3"} <= set(frame["system"])


def test_force_discards_the_old_run_before_launching(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    args = ["run", "--system", "silero", "--dataset", "librivad-medium", "--chunk-ms", "32"]
    assert cli.main(args) == 0
    assert (len(scene.launched), len(scene.scored)) == (1, 1)
    assert cli.main(args) == 0  # finished and scored: nothing to do
    assert (len(scene.launched), len(scene.scored)) == (1, 1)
    assert cli.main([*args, "--force"]) == 0  # rerun and rescored, from an empty run directory
    assert (len(scene.launched), len(scene.scored)) == (2, 2)
    assert scene.finished_at_launch == [False, False]


def test_a_forced_run_stopped_before_scoring_is_rescored_by_the_next_plain_run(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    args = ["run", "--dataset", "librivad-medium", "--chunk-ms", "32"]
    assert cli.main(args) == 0
    counting = score.score_run

    def stopped(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(score, "score_run", stopped)  # the stop comes after the forced runs finished, before any row
    assert cli.main([*args, "--force"]) == 130
    monkeypatch.setattr(score, "score_run", counting)
    scene.scored.clear()
    assert cli.main(args) == 0
    names = ["pyannote", "silero", "webrtc-m0", "webrtc-m3"]
    assert sorted(row for row, _ in scene.scored) == names  # not the pre-force rows kept under the same run id
    assert set(pl.read_parquet(results_dir() / "librivad-medium.parquet")["system"]) == set(names)


def test_selection_flags_narrow_the_jobs(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    assert cli.main(["run", "--system", "silero", "--dataset", "openvad-medium", "--chunk-ms", "20"]) == 0
    assert [(job.row.name, job.dataset, job.chunk_samples) for job, _ in scene.launched] == [
        ("silero", "openvad-medium", 320)
    ]


def test_default_chunks_exclude_ten_ms(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    assert cli.main(["run", "--system", "silero"]) == 0
    assert {job.chunk_samples for job, _ in scene.launched} == {512, 320}


def test_chunk_ms_10_is_accepted_and_runs_160_samples(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    assert cli.main(["run", "--system", "silero", "--chunk-ms", "10", "--dataset", "librivad-medium"]) == 0
    assert {job.chunk_samples for job, _ in scene.launched} == {160}


def test_an_unknown_system_lists_the_known_ones(monkeypatch, tmp_path):
    make_scene(monkeypatch, tmp_path)
    with pytest.raises(SystemExit, match="unknown system 'nope'; known: pyannote, silero, webrtc-m0, webrtc-m3"):
        cli.main(["run", "--system", "nope"])


def test_jobs_limits_the_cpus_and_must_be_positive(monkeypatch, tmp_path, capsys):
    scene = make_scene(monkeypatch, tmp_path, cpus=(1, 2, 3, 4))
    assert cli.main(["run", "--jobs", "2", "--chunk-ms", "32"]) == 0
    assert {cpu for _, cpu in scene.launched} <= {1, 2}
    with pytest.raises(SystemExit) as refused:
        cli.main(["run", "--jobs", "0"])
    assert refused.value.code == 2
    assert "--jobs must be at least 1" in capsys.readouterr().err


def test_run_and_speed_need_linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(SystemExit, match="needs Linux"):
        cli.require_linux()


# speed entry


def test_run_speed_hands_off_to_the_speed_command(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "cmd_speed", lambda args: seen.append(args) or 7)
    flags = ["--speed", "--system", "silero", "--system", "webrtc-m0", "--chunk-ms", "32", "--runs", "3"]
    assert cli.main(["run", *flags]) == 7
    assert (seen[0].system, seen[0].chunk_ms, seen[0].runs) == (["silero", "webrtc-m0"], [32], 3)
    assert cli.main(["speed", "--chunk-ms", "20"]) == 7
    assert (seen[1].system, seen[1].chunk_ms, seen[1].runs) == (None, [20], None)


@pytest.mark.parametrize(
    ("flags", "named"),
    [(["--dataset", "librivad-medium"], "--dataset"), (["--force"], "--force"), (["--jobs", "2"], "--jobs")],
)
def test_run_speed_never_runs_with_other_flags(monkeypatch, capsys, flags, named):
    monkeypatch.setattr(cli, "cmd_speed", lambda args: pytest.fail("speed must not start"))
    with pytest.raises(SystemExit) as refused:
        cli.main(["run", "--speed", *flags])
    assert refused.value.code == 2
    assert f"--speed never runs together with {named}" in capsys.readouterr().err


def test_speed_never_runs_with_thresholds(monkeypatch, capsys):
    monkeypatch.setattr(cli, "cmd_speed", lambda args: pytest.fail("speed must not start"))
    with pytest.raises(SystemExit) as refused:
        cli.main(["run", "--speed", "--thresholds", "thresholds.toml"])
    assert refused.value.code == 2
    assert "--speed never runs together with --thresholds" in capsys.readouterr().err


@pytest.mark.parametrize("command", [["speed"], ["run", "--speed"]])
@pytest.mark.parametrize("runs", ["0", "-3"])
def test_runs_must_be_positive(monkeypatch, capsys, command, runs):
    monkeypatch.setattr(cli, "cmd_speed", lambda args: pytest.fail("speed must not start"))
    with pytest.raises(SystemExit) as stopped:
        cli.main([*command, "--runs", runs])
    assert stopped.value.code == 2
    assert "--runs must be at least 1" in capsys.readouterr().err


def test_runs_needs_speed(capsys):
    with pytest.raises(SystemExit) as refused:
        cli.main(["run", "--runs", "3"])
    assert refused.value.code == 2
    assert "--runs needs --speed" in capsys.readouterr().err


# prepare, fetch, verify


def test_prepare_holds_the_bench_lock(monkeypatch):
    seen, second = [], []

    def fake_prepare(dataset, workers):
        seen.append((dataset, workers))
        try:
            with schedule.bench_lock("second"):
                second.append("got the lock")
        except SystemExit as refused:
            second.append(str(refused))

    monkeypatch.setattr(prepare, "prepare", fake_prepare)
    assert cli.main(["prepare", "librivad-small", "--workers", "3"]) == 0
    assert cli.main(["prepare", "openvad-medium"]) == 0
    assert seen == [("librivad-small", 3), ("openvad-medium", cli.DEFAULT_WORKERS)]
    assert "prepare librivad-small (pid " in second[0]
    assert second[1].startswith("prepare openvad-medium (pid ")


def test_fetch_runs_the_driver_fetch_into_the_weights_dir(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    scene.run_code = 5
    assert cli.main(["fetch", "silero"]) == 5
    [(command, env)] = scene.commands
    assert command == [
        "uv", "run", "--project", str(scene.adapters / "silero"), "--locked", "python", "-m", "openvad_bench_driver",
        "fetch", "--adapter", "openvad_adapter_silero", "--weights-dir", str(data_dir() / "models" / "silero"),
    ]  # fmt: skip
    assert "VIRTUAL_ENV" not in env
    assert scene.synced == [[scene.adapters / "silero"]]


def test_fetch_of_a_row_without_weights_does_nothing(monkeypatch, tmp_path, capsys):
    scene = make_scene(monkeypatch, tmp_path)
    assert cli.main(["fetch", "webrtc-m0"]) == 0
    assert "webrtc-m0 needs no weights" in capsys.readouterr().out
    assert scene.commands == []


def test_verify_forwards_files_and_never_a_chunk_flag(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    assert cli.main(["verify", "silero", "--files", "3"]) == 0
    [(command, env)] = scene.commands
    manifest = prepared_dir("librivad-small") / "manifest.parquet"
    assert command[:8] == [
        "uv", "run", "--project", str(scene.adapters / "silero"), "--locked", "python", "-m", "openvad_bench_driver",
    ]  # fmt: skip
    assert command[8:] == [
        "verify", "--adapter", "openvad_adapter_silero", "--system", "silero", "--manifest", str(manifest),
        "--cache", str(cache_dir()), "--weights-dir", str(data_dir() / "models" / "silero"), "--files", "3",
    ]  # fmt: skip
    for name, value in single_thread_env().items():  # the driver exits 2 without them (02, question 8)
        assert env[name] == value


def test_verify_picks_the_dataset_of_the_rows_rate(monkeypatch, tmp_path):
    native = "librivad-small-8k-native"  # not registered yet: this test registers it
    monkeypatch.setattr(
        cli, "DATASETS", cli.DATASETS | {native: Dataset(native, "librivad-small", 8_000, "8k-native", True, False)}
    )
    scene = make_scene(
        monkeypatch,
        tmp_path,
        adapters=TWO_RATES,
        datasets=default_datasets() | {native: librivad_files(("Babble",), (0,))},
    )
    checked: list[str] = []
    monkeypatch.setattr(schedule, "missing_cache", lambda dataset: checked.append(dataset) or [])
    for row, flags, dataset in (
        ("silero", [], "librivad-small"),
        ("silero-8k", [], native),
        ("silero-8k", ["--dataset", "librivad-small"], "librivad-small"),  # an explicit dataset wins
        ("silero", ["--dataset", "openvad-medium"], "openvad-medium"),
    ):
        scene.commands.clear()
        checked.clear()
        assert cli.main(["verify", row, *flags]) == 0
        [(command, _)] = scene.commands
        assert command[command.index("--manifest") + 1] == str(prepared_dir(dataset) / "manifest.parquet")
        assert checked == [dataset]  # the audio cache checked is the one verify reads


def test_verify_takes_no_chunk_flag(capsys):
    with pytest.raises(SystemExit) as refused:
        cli.main(["verify", "silero", "--chunk-ms", "32"])
    assert refused.value.code == 2
    assert "unrecognized arguments: --chunk-ms 32" in capsys.readouterr().err


def test_verify_refuses_without_weights(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path, adapters={**ADAPTERS, "silero": {"weights": False}})
    with pytest.raises(SystemExit, match="run: just bench-fetch silero"):
        cli.main(["verify", "silero"])
    assert scene.commands == []


def test_verify_refuses_without_the_audio_cache(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    scene.missing = ["a.wav"]
    with pytest.raises(SystemExit, match="just bench-prepare librivad-small"):
        cli.main(["verify", "silero"])
    assert scene.commands == []


def test_verify_refuses_without_a_manifest(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path, datasets={})
    with pytest.raises(SystemExit, match="librivad-small: no manifest; run: just bench-prepare librivad-small"):
        cli.main(["verify", "silero"])
    assert scene.commands == []


# --force never deletes a run before the sync and the memory check have passed


@pytest.mark.parametrize("failure", ["sync", "memory"])
def test_force_keeps_the_old_run_when_nothing_can_start(monkeypatch, tmp_path, failure):
    scene = make_scene(monkeypatch, tmp_path)
    args = ["run", "--system", "silero", "--dataset", "librivad-medium", "--chunk-ms", "32"]
    assert cli.main(args) == 0
    old_run = scene.launched[0][0]
    if failure == "sync":

        def broken_sync(_dirs):
            raise SystemExit("uv sync failed")

        monkeypatch.setattr(schedule, "sync_environments", broken_sync)
    else:
        scene.mem_mb = 100
    with pytest.raises(SystemExit, match="uv sync failed" if failure == "sync" else "needs 400 MB"):
        cli.main([*args, "--force"])
    assert old_run.finished


def test_run_on_an_unprepared_dataset_names_bench_prepare(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path, datasets={})
    with pytest.raises(SystemExit, match="librivad-medium: no manifest; run: just bench-prepare librivad-medium"):
        cli.main(["run"])
    assert scene.launched == []


def test_changed_labels_are_rescored_without_a_new_run(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    args = ["run", "--system", "silero", "--dataset", "librivad-medium", "--chunk-ms", "32"]
    assert cli.main(args) == 0
    path = prepared_dir("librivad-medium") / "labels.parquet"
    pl.read_parquet(path).with_columns(competing=pl.lit(True)).write_parquet(path)  # the manifest is unchanged
    assert cli.main(args) == 0
    assert (len(scene.launched), len(scene.scored)) == (1, 2)
    assert cli.main(args) == 0
    assert len(scene.scored) == 2


G0_ARGS = ["run", "--system", "silero", "--dataset", "openvad-medium", "--chunk-ms", "32"]


def test_adding_g0_labels_rescores_without_a_new_run(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    assert cli.main(G0_ARGS) == 0
    path = results_dir() / "openvad-medium.parquet"
    before = pl.read_parquet(path)
    assert set(before["reference"]) == {"g200"}
    assert "Secondary reference" not in path.with_suffix(".md").read_text()
    g0 = write_g0_labels("openvad-medium")
    assert cli.main(G0_ARGS) == 0
    assert (len(scene.launched), len(scene.scored)) == (1, 3)  # the run is the same; the G = 200 rows are redone too
    after = pl.read_parquet(path)
    assert after.filter(pl.col("reference") == "g200").equals(before)
    second = after.filter(pl.col("reference") == "g0")
    assert second.select("stratum_kind", "threshold", "threshold_source").rows() == [("all", 0.5, "default")]
    assert second["labels_sha256"].to_list() == [file_sha256(g0)]
    assert second["p_fa"].item() > 0  # the perfect predictions of the G = 200 labels call the G = 0 pauses speech
    assert "## Secondary reference: G = 0 (the word union)" in path.with_suffix(".md").read_text()
    assert cli.main(G0_ARGS) == 0  # nothing differs now
    assert (len(scene.launched), len(scene.scored)) == (1, 3)


def test_g0_is_scored_at_the_primary_threshold_and_the_all_stratum_only(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    write_g0_labels("openvad-medium")
    file = write_thresholds(tmp_path, (0.42, None), (0.35, "openvad-medium"))
    assert cli.main([*G0_ARGS, "--thresholds", str(file)]) == 0
    assert (len(scene.launched), len(scene.scored)) == (1, 3)  # two settings at G = 200, the first one at G = 0
    frame = pl.read_parquet(results_dir() / "openvad-medium.parquet")
    g0 = frame.filter(pl.col("reference") == "g0")
    assert g0.select("stratum_kind", "threshold", "threshold_source").rows() == [("all", 0.42, "dev")]
    assert sorted(frame.filter((pl.col("reference") == "g200") & (pl.col("stratum_kind") == "all"))["threshold"]) == [
        0.35, 0.42
    ]  # fmt: skip
    assert cli.main([*G0_ARGS, "--thresholds", str(file)]) == 0
    assert len(scene.scored) == 3


def test_removing_the_g0_file_drops_the_g0_rows_and_rescores(monkeypatch, tmp_path, capsys):
    scene = make_scene(monkeypatch, tmp_path)
    path = results_dir() / "openvad-medium.parquet"
    assert cli.main(G0_ARGS) == 0
    only_g200 = pl.read_parquet(path)
    g0 = write_g0_labels("openvad-medium")
    assert cli.main(G0_ARGS) == 0
    assert set(pl.read_parquet(path)["reference"]) == {"g200", "g0"}
    g0.unlink()
    capsys.readouterr()
    assert cli.main(G0_ARGS) == 0
    assert (
        "openvad-medium: dropped 1 runs scored against other labels or under an older results schema"
        in capsys.readouterr().err
    )
    assert pl.read_parquet(path).equals(only_g200)  # the G = 200 rows stand: nothing to score
    assert (len(scene.launched), len(scene.scored)) == (1, 3)
    assert "Secondary reference" not in path.with_suffix(".md").read_text()
    write_g0_labels("openvad-medium", range(20, 24))  # a file again: its rows come back by scoring alone
    assert cli.main(G0_ARGS) == 0
    assert (len(scene.launched), len(scene.scored)) == (1, 5)
    assert set(pl.read_parquet(path)["reference"]) == {"g200", "g0"}


def test_changed_g0_labels_are_rescored_without_a_new_run(monkeypatch, tmp_path, capsys):
    scene = make_scene(monkeypatch, tmp_path)
    write_g0_labels("openvad-medium")
    assert cli.main(G0_ARGS) == 0
    assert (len(scene.launched), len(scene.scored)) == (1, 2)
    path = results_dir() / "openvad-medium.parquet"
    first = pl.read_parquet(path)
    g0 = write_g0_labels("openvad-medium", range(20, 24))
    capsys.readouterr()
    assert cli.main(G0_ARGS) == 0
    assert "openvad-medium: dropped 1 runs" in capsys.readouterr().err
    assert (len(scene.launched), len(scene.scored)) == (1, 4)
    second = pl.read_parquet(path)
    assert second.filter(pl.col("reference") == "g200").equals(first.filter(pl.col("reference") == "g200"))
    assert second.filter(pl.col("reference") == "g0")["labels_sha256"].to_list() == [file_sha256(g0)]


def write_thresholds(tmp_path, *entries: tuple[float, str | None]) -> Path:
    """A thresholds file with one silero entry per (value, dataset); None is an entry for every dataset."""
    blocks = []
    for value, dataset in entries:
        lines = ["[[threshold]]", 'system = "silero"', 'version = "1.0"', f"value = {value}"]
        blocks.append("\n".join(lines if dataset is None else [*lines, f'dataset = "{dataset}"']))
    path = tmp_path / "thresholds.toml"
    path.write_text("\n\n".join(blocks) + "\n")
    return path


def silero_all_rows(dataset: str) -> pl.DataFrame:
    frame = pl.read_parquet(results_dir() / f"{dataset}.parquet")
    return frame.filter((pl.col("system") == "silero") & (pl.col("stratum_kind") == "all"))


def test_new_thresholds_rescore_without_a_new_run(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    args = ["run", "--system", "silero", "--dataset", "librivad-medium", "--chunk-ms", "32"]
    assert cli.main(args) == 0
    assert silero_all_rows("librivad-medium").select("threshold", "threshold_source").rows() == [(0.5, "default")]
    with_file = [*args, "--thresholds", str(write_thresholds(tmp_path, (0.3, None)))]
    assert cli.main(with_file) == 0
    assert (len(scene.launched), len(scene.scored)) == (1, 2)  # the same run id: only the threshold differs
    frame = pl.read_parquet(results_dir() / "librivad-medium.parquet")
    assert frame["threshold"].unique().to_list() == [0.3]
    assert frame["threshold_source"].unique().to_list() == ["dev"]
    assert cli.main(with_file) == 0  # nothing differs now
    assert (len(scene.launched), len(scene.scored)) == (1, 2)
    changed = [*args, "--thresholds", str(write_thresholds(tmp_path, (0.31, None)))]
    assert cli.main(changed) == 0  # only the threshold differs again
    assert (len(scene.launched), len(scene.scored)) == (1, 3)
    assert silero_all_rows("librivad-medium")["threshold"].to_list() == [0.31]


def test_a_run_without_the_thresholds_file_goes_back_to_the_default_threshold(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    args = ["run", "--system", "silero", "--dataset", "librivad-medium", "--chunk-ms", "32"]
    assert cli.main([*args, "--thresholds", str(write_thresholds(tmp_path, (0.3, None)))]) == 0
    assert cli.main(args) == 0
    assert (len(scene.launched), len(scene.scored)) == (1, 2)
    assert silero_all_rows("librivad-medium").select("threshold", "threshold_source").rows() == [(0.5, "default")]


def test_a_second_threshold_for_a_dataset_adds_an_all_row_only(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    file = write_thresholds(tmp_path, (0.42, None), (0.35, "librivad-medium"))
    args = ["run", "--system", "silero", "--dataset", "librivad-medium", "--chunk-ms", "32", "--thresholds", str(file)]
    assert cli.main(args) == 0
    assert (len(scene.launched), len(scene.scored)) == (1, 2)  # two scorings of the one run
    frame = pl.read_parquet(results_dir() / "librivad-medium.parquet")
    assert sorted(silero_all_rows("librivad-medium")["threshold"]) == [0.35, 0.42]
    strata = frame.filter(pl.col("stratum_kind") != "all")
    assert strata.height > 0
    assert strata["threshold"].unique().to_list() == [0.42]
    assert cli.main(args) == 0  # both thresholds are there: nothing to do
    assert len(scene.scored) == 2


def test_swapping_the_transferred_and_own_values_rescores_the_strata(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    base = ["run", "--system", "silero", "--dataset", "librivad-medium", "--chunk-ms", "32", "--thresholds"]
    first = write_thresholds(tmp_path, (0.42, None), (0.35, "librivad-medium"))
    assert cli.main([*base, str(first)]) == 0
    assert (len(scene.launched), len(scene.scored)) == (1, 2)
    swapped = tmp_path / "swapped.toml"
    swapped.write_text(write_thresholds(tmp_path, (0.35, None), (0.42, "librivad-medium")).read_text())
    assert cli.main([*base, str(swapped)]) == 0  # the `all` rows hold the same two thresholds, the strata do not
    assert (len(scene.launched), len(scene.scored)) == (1, 4)
    assert sorted(silero_all_rows("librivad-medium")["threshold"]) == [0.35, 0.42]
    frame = pl.read_parquet(results_dir() / "librivad-medium.parquet")
    strata = frame.filter(pl.col("stratum_kind") != "all")
    assert strata.height > 0
    assert strata["threshold"].unique().to_list() == [0.35]
    assert cli.main([*base, str(swapped)]) == 0
    assert len(scene.scored) == 4


def test_an_own_threshold_alone_is_scored_once(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    file = write_thresholds(tmp_path, (0.35, "librivad-medium"))
    args = ["run", "--system", "silero", "--dataset", "librivad-medium", "--chunk-ms", "32", "--thresholds", str(file)]
    assert cli.main(args) == 0
    assert cli.main(args) == 0
    assert (len(scene.launched), len(scene.scored)) == (1, 1)
    frame = pl.read_parquet(results_dir() / "librivad-medium.parquet")
    assert frame["threshold"].unique().to_list() == [0.35]  # every stratum, the `all` one too
    assert frame["threshold_source"].unique().to_list() == ["dev"]


def test_a_threshold_equal_to_the_default_is_rescored_once_as_a_dev_threshold(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    args = ["run", "--system", "silero", "--dataset", "librivad-medium", "--chunk-ms", "32"]
    assert cli.main(args) == 0
    assert silero_all_rows("librivad-medium").select("threshold", "threshold_source").rows() == [(0.5, "default")]
    with_file = [*args, "--thresholds", str(write_thresholds(tmp_path, (0.5, None)))]
    assert cli.main(with_file) == 0
    assert (len(scene.launched), len(scene.scored)) == (1, 2)
    assert silero_all_rows("librivad-medium").select("threshold", "threshold_source").rows() == [(0.5, "dev")]
    assert cli.main(with_file) == 0
    assert len(scene.scored) == 2


def test_an_entry_for_a_row_that_is_not_selected_is_checked_and_not_applied(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    file = tmp_path / "thresholds.toml"
    file.write_text('[[threshold]]\nsystem = "pyannote"\nversion = "9.9"\nvalue = 0.3\n')
    args = ["run", "--system", "silero", "--dataset", "librivad-medium", "--chunk-ms", "32", "--thresholds", str(file)]
    with pytest.raises(SystemExit, match="tune again"):  # stale, though pyannote is not selected
        cli.main(args)
    assert scene.launched == []
    file.write_text('[[threshold]]\nsystem = "pyannote"\nversion = "1.0"\nvalue = 0.3\n')
    assert cli.main(args) == 0
    frame = pl.read_parquet(results_dir() / "librivad-medium.parquet")
    assert set(frame["system"]) == {"silero"}
    assert frame["threshold"].unique().to_list() == [0.5]
    assert frame["threshold_source"].unique().to_list() == ["default"]


def test_a_thresholds_file_for_a_dataset_leaves_the_other_one_at_the_default(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    file = write_thresholds(tmp_path, (0.35, "librivad-medium"))
    assert cli.main(["run", "--system", "silero", "--chunk-ms", "32", "--thresholds", str(file)]) == 0
    assert silero_all_rows("librivad-medium")["threshold"].to_list() == [0.35]
    assert silero_all_rows("openvad-medium").select("threshold", "threshold_source").rows() == [(0.5, "default")]
    assert len(scene.scored) == 2


def test_a_bad_thresholds_file_stops_before_any_job(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    absent = tmp_path / "absent.toml"
    with pytest.raises(SystemExit, match="No such file"):
        cli.main(["run", "--thresholds", str(absent)])
    other_version = tmp_path / "other-version.toml"
    other_version.write_text('[[threshold]]\nsystem = "silero"\nversion = "9.9"\nvalue = 0.3\n')
    with pytest.raises(SystemExit, match="tune again"):
        cli.main(["run", "--thresholds", str(other_version)])
    assert scene.launched == []


def test_a_results_file_of_the_old_schema_is_scored_again_without_a_new_run(monkeypatch, tmp_path, capsys):
    scene = make_scene(monkeypatch, tmp_path)
    args = ["run", "--system", "silero", "--dataset", "librivad-medium", "--chunk-ms", "32"]
    assert cli.main(args) == 0
    path = results_dir() / "librivad-medium.parquet"
    pl.read_parquet(path).drop("collar_s", "threshold_source", "resampler_delay_ms").write_parquet(path)
    capsys.readouterr()
    assert cli.main(args) == 0
    assert (len(scene.launched), len(scene.scored)) == (1, 2)
    assert (
        "librivad-medium: dropped 1 runs scored against other labels or under an older results schema"
        in capsys.readouterr().err
    )
    assert {"collar_s", "threshold_source", "resampler_delay_ms"} <= set(pl.read_parquet(path).columns)


def test_a_narrowed_rerun_after_a_labels_change_leaves_no_stale_row(monkeypatch, tmp_path, capsys):
    scene = make_scene(monkeypatch, tmp_path)
    full = ["run", "--dataset", "librivad-medium", "--chunk-ms", "32"]
    assert cli.main(full) == 0
    path = prepared_dir("librivad-medium") / "labels.parquet"
    pl.read_parquet(path).with_columns(competing=pl.lit(True)).write_parquet(path)
    capsys.readouterr()
    assert cli.main([*full, "--system", "silero"]) == 0
    frame = pl.read_parquet(results_dir() / "librivad-medium.parquet")
    assert set(frame["system"]) == {"silero"}
    assert set(frame["labels_sha256"]) == {file_sha256(path)}
    assert "librivad-medium: dropped 4 runs scored against other labels" in capsys.readouterr().err
    assert "pyannote" not in (results_dir() / "librivad-medium.md").read_text()
    launched = len(scene.launched)
    assert cli.main(full) == 0  # the others come back by scoring alone
    assert len(scene.launched) == launched
    frame = pl.read_parquet(results_dir() / "librivad-medium.parquet")
    assert set(frame["system"]) == {"pyannote", "silero", "webrtc-m0", "webrtc-m3"}
    assert set(frame["labels_sha256"]) == {file_sha256(path)}


def test_a_stop_while_scoring_keeps_the_runs_scored_so_far(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    counting = score.score_run
    calls = []

    def stopped_on_the_third(*args, **kwargs):
        calls.append(args[0])
        if len(calls) == 3:
            raise KeyboardInterrupt
        return counting(*args, **kwargs)

    monkeypatch.setattr(score, "score_run", stopped_on_the_third)
    args = ["run", "--dataset", "librivad-medium", "--chunk-ms", "32"]
    assert cli.main(args) == 130
    assert set(pl.read_parquet(results_dir() / "librivad-medium.parquet")["system"]) == {"pyannote", "silero"}
    monkeypatch.setattr(score, "score_run", counting)
    scene.scored.clear()
    assert cli.main(args) == 0
    assert [row for row, _ in scene.scored] == ["webrtc-m0", "webrtc-m3"]  # only what the stop left undone


def test_a_repeated_dataset_flag_scores_each_run_once(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    args = ["run", "--system", "silero", "--dataset", "librivad-medium", "--dataset", "librivad-medium"]
    assert cli.main(args) == 0
    assert len(scene.scored) == 2  # silero at 32 and at 20 ms, not four


def test_the_results_state_the_resamples_used(monkeypatch, tmp_path):
    make_scene(monkeypatch, tmp_path)
    assert cli.main(["run", "--system", "silero", "--dataset", "librivad-medium"]) == 0
    assert "(20 resamples" in (results_dir() / "librivad-medium.md").read_text()


CHECK_ADAPTERS = {  # `causal` is the adapter's: each has a default row and one with `default = false`
    "pyannote": {"causal": False, "rows": [("pyannote", "{}"), ("pyannote-check", "{ check = true }", False)]},
    "silero": {"rows": [("silero", "{}"), ("silero-check", "{ check = true }", False)]},
}
CHECK_CELL = "pyannote-check (non-causal) (check variant)"


def test_score_passes_the_non_default_rows_as_check_variants(monkeypatch, tmp_path):
    make_scene(monkeypatch, tmp_path, adapters=CHECK_ADAPTERS)
    checks = ["--system", "pyannote-check", "--system", "silero-check"]
    assert cli.main(["run", *checks, "--dataset", "librivad-medium", "--chunk-ms", "32"]) == 0
    # the default rows are scored by a second command: the table is rewritten with the check rows of the first
    assert cli.main(["run", "--dataset", "librivad-medium", "--chunk-ms", "32"]) == 0
    text = (results_dir() / "librivad-medium.md").read_text()
    first_cells = {line.split(" | ")[0].removeprefix("| ") for line in text.splitlines() if line.startswith("| ")}
    assert {c for c in first_cells if c.startswith(("pyannote", "silero"))} == {
        "pyannote (non-causal)",  # a non-causal default row: not marked
        CHECK_CELL,  # non-causal and `default = false`: marked
        "silero",
        "silero-check",  # `default = false` but causal: not marked
    }
    assert text.count(score.NOTE_CHECK_VARIANT) == 1
    assert text.count(score.NOTE_CHECK_VARIANT_THRESHOLD) == 1


def _stop_before_scoring(monkeypatch):
    def stopped(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(score, "score_run", stopped)  # the last table written is then the one of a drop


def test_a_drop_of_stale_rows_keeps_the_check_variant_mark(monkeypatch, tmp_path):
    make_scene(monkeypatch, tmp_path, adapters=CHECK_ADAPTERS)
    args = ["run", "--system", "pyannote-check", "--system", "silero", "--dataset", "librivad-medium"]
    assert cli.main([*args, "--chunk-ms", "32"]) == 0
    path = results_dir() / "librivad-medium.parquet"
    stale = pl.when(pl.col("system") == "silero").then(pl.lit("old")).otherwise(pl.col("labels_sha256"))
    pl.read_parquet(path).with_columns(labels_sha256=stale).write_parquet(path)  # only the silero rows are stale
    _stop_before_scoring(monkeypatch)
    assert cli.main([*args, "--chunk-ms", "32"]) == 130
    assert set(pl.read_parquet(path)["system"]) == {"pyannote-check"}  # the drop wrote the table
    text = (results_dir() / "librivad-medium.md").read_text()
    assert f"| {CHECK_CELL} | n/a | " in text
    assert score.NOTE_CHECK_VARIANT in text


def test_a_forced_drop_of_a_run_keeps_the_check_variant_mark(monkeypatch, tmp_path):
    make_scene(monkeypatch, tmp_path, adapters=CHECK_ADAPTERS)
    args = ["run", "--system", "pyannote-check", "--system", "silero", "--dataset", "librivad-medium"]
    assert cli.main([*args, "--chunk-ms", "32"]) == 0
    _stop_before_scoring(monkeypatch)
    assert cli.main(["run", "--system", "silero", "--dataset", "librivad-medium", "--chunk-ms", "32", "--force"]) == 130
    path = results_dir() / "librivad-medium.parquet"
    assert set(pl.read_parquet(path)["system"]) == {"pyannote-check"}  # the forced drop wrote the table
    text = (results_dir() / "librivad-medium.md").read_text()
    assert f"| {CHECK_CELL} | n/a | " in text
    assert score.NOTE_CHECK_VARIANT in text


# signals and processes (real children)

_FRONT = """
import os, pathlib, resource, signal, sys
from openvad_bench import __main__ as cli
from openvad_bench import schedule, systems, topology

root, pids, grandchild, command = sys.argv[1:5]
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))  # an unhandled SIGQUIT must not dump into the repo
signal.signal(signal.SIGINT, signal.default_int_handler)  # a background pytest hands these down as ignored
for signum in (signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
    signal.signal(signum, signal.SIG_DFL)
# `uv` and the driver below it, both deaf to SIGTERM, so only a kill of the whole group ends them
child = (
    "import os, pathlib, signal, subprocess, sys, time\\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\\n"
    f"below = subprocess.Popen([sys.executable, '-c', {grandchild!r}])\\n"
    "time.sleep(1)\\n"
    "if sys.argv[1] == 'time':\\n"  # a speed unit: its raw file is there, so only a wrong finish makes a timing.json
    "    pathlib.Path(sys.argv[sys.argv.index('--out') + 1]).write_text('{}')\\n"
    f"pathlib.Path({pids!r}).write_text(f'{{os.getpid()}} {{below.pid}}')\\n"
    "time.sleep(120)\\n"
)
systems.ADAPTERS_ROOT = pathlib.Path(root)
cpu = min(os.sched_getaffinity(0))
# `speed` keeps the cores of a group but its first: two entries on this cpu make one lane of it
topology.physical_cores = lambda: [topology.Core(i, cpu, 0) for i in range(2 if command == "speed" else 1)]
schedule.sync_environments = lambda dirs: None
schedule.driver_pids = lambda: []  # a real campaign on this machine must not refuse the test
schedule.missing_cache = lambda dataset: []
schedule.read_mem_available_mb = lambda: 14_000
schedule.driver_command = lambda row, verb, *args: [sys.executable, "-c", child, verb, *args]
schedule.KILL_AFTER_SECONDS = 0.5
argv = {
    "run": ["run", "--dataset", "librivad-medium", "--chunk-ms", "32"],
    "verify": ["verify", "webrtc"],
    "speed": ["speed", "--chunk-ms", "32"],
}
raise SystemExit(cli.main(argv[command]))
"""
_DEAF = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)"


def _alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def _wait_until(done, seconds: float = 30.0) -> bool:
    deadline = time.monotonic() + seconds
    while not done() and time.monotonic() < deadline:
        time.sleep(0.05)
    return done()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux only")
@pytest.mark.parametrize("command", ["run", "verify", "speed"])
@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGQUIT])
def test_a_stopped_command_takes_its_children_with_it(tmp_path, command, signum):
    write_adapter(tmp_path / "adapters", "webrtc", needs_weights=False)
    write_manifest_stub("librivad-medium")
    write_manifest_stub("librivad-small")
    pid_file = tmp_path / "pids"
    front = subprocess.Popen([sys.executable, "-c", _FRONT, str(tmp_path / "adapters"), str(pid_file), _DEAF, command])
    pids: list[int] = []
    try:
        assert _wait_until(lambda: pid_file.is_file() and len(pid_file.read_text().split()) == 2)
        pids = [int(pid) for pid in pid_file.read_text().split()]
        front.send_signal(signum)
        assert front.wait(timeout=30) == 128 + signum
        assert _wait_until(lambda: not any(map(_alive, pids)), 10)
        assert not list(runs_dir().rglob("meta.json"))
        assert not list(timing_dir().rglob("timing.json"))  # a half unit never counts as finished
        with schedule.bench_lock("after"):  # the front let go of the campaign lock
            pass
    finally:
        front.kill()
        front.wait()
        for pid in filter(_alive, pids):
            os.kill(pid, signal.SIGKILL)


def test_an_ignored_sighup_stays_ignored(monkeypatch):
    during = []
    monkeypatch.setattr(
        cli,
        "cmd_speed",
        lambda args: during.append((signal.getsignal(signal.SIGHUP), signal.getsignal(signal.SIGTERM))) or 0,
    )

    def theirs(signum, frame):
        return None

    before = {signum: signal.getsignal(signum) for signum in (signal.SIGHUP, signal.SIGTERM)}
    try:
        signal.signal(signal.SIGTERM, theirs)
        for hup in (signal.SIG_IGN, theirs):  # `nohup` ignores it; any other handler comes back
            signal.signal(signal.SIGHUP, hup)
            assert cli.main(["speed"]) == 0
            assert (signal.getsignal(signal.SIGHUP), signal.getsignal(signal.SIGTERM)) == (hup, theirs)
    finally:
        for signum, handler in before.items():
            signal.signal(signum, handler)
    assert [hup for hup, _ in during] == [signal.SIG_IGN, cli._stop]
    assert [term for _, term in during] == [cli._stop, cli._stop]


@pytest.mark.parametrize("command", ["fetch", "verify"])
def test_a_held_lock_stops_fetch_and_verify_before_any_work(monkeypatch, tmp_path, command):
    scene = make_scene(monkeypatch, tmp_path)
    checked: list[str] = []
    monkeypatch.setattr(schedule, "missing_cache", lambda dataset: checked.append(dataset) or [])
    with schedule.bench_lock("speed"), pytest.raises(SystemExit, match=r"speed \(pid "):
        cli.main([command, "silero"])
    assert (scene.synced, checked, scene.commands) == ([], [], [])


def leftover_driver(tmp_path) -> Path:
    proc = tmp_path / "other-proc"
    (proc / "4242").mkdir(parents=True)
    (proc / "4242" / "cmdline").write_bytes(b"python\0-m\0openvad_bench_driver\0time\0")
    return proc


def test_run_refuses_to_start_next_to_a_driver_that_outlived_its_front(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    monkeypatch.setattr(schedule, "PROC", leftover_driver(tmp_path))
    with pytest.raises(SystemExit, match=r"still running \(pids 4242\)"):
        cli.main(["run"])
    assert (scene.launched, scene.synced) == ([], [])
    with schedule.bench_lock("after"):  # the refusal let the lock go
        pass


def test_missing_labels_name_the_rebuild(monkeypatch, tmp_path):
    make_scene(monkeypatch, tmp_path)
    (prepared_dir("librivad-medium") / "labels.parquet").unlink()
    with pytest.raises(SystemExit, match=r"no labels\.parquet; .*delete .* just bench-prepare librivad-medium"):
        cli.main(["run", "--system", "silero", "--dataset", "librivad-medium"])


def test_missing_labels_of_librivad_small_are_repaired_by_prepare_not_rebuilt(monkeypatch, tmp_path):
    make_scene(monkeypatch, tmp_path)
    for dataset in ("librivad-small", "librivad-medium"):
        (prepared_dir(dataset) / "labels.parquet").unlink()
    with pytest.raises(SystemExit) as small:
        cli.main(["run", "--system", "silero", "--dataset", "librivad-small", "--chunk-ms", "32"])
    assert str(small.value) == "librivad-small: no labels.parquet; run: just bench-prepare librivad-small"
    with pytest.raises(SystemExit, match=r"no labels\.parquet; .*delete .* by hand"):
        cli.main(["run", "--system", "silero", "--dataset", "librivad-medium", "--chunk-ms", "32"])


@pytest.mark.skipif(sys.platform != "linux", reason="Linux only")
def test_python_m_prepare_runs_a_spawn_pool(tmp_path):
    n_samples = 16_000
    rows = []
    for i in range(4):
        wav = data_dir() / "datasets" / "raw" / "fleurs" / f"{i}.wav"
        wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(wav, np.full(n_samples, 0.1 * i, np.float32), 16_000, subtype="FLOAT")
        rows.append(
            {
                "sample_id": f"fleurs/{i}", "source": "fleurs", "speaker": None, "condition": "as_is", "snr_db": None,
                "in_medium": True, "audio_format": "file", "audio_filepath": str(wav.relative_to(data_dir())),
                "offset": 0.0, "duration": 1.0, "row_in_file": None, "byte_offset": None, "byte_length": None,
                "labels": [0] * frame_count(n_samples), "segments": [], "codec_delay_ms": None,
            }
        )  # fmt: skip
    processed = data_dir() / prepare.PROCESSED
    processed.mkdir(parents=True)
    pl.DataFrame(rows, infer_schema_length=None).write_parquet(processed / "fleurs-test.parquet")
    done = subprocess.run(
        [sys.executable, "-m", "openvad_bench", "prepare", "openvad-medium", "--workers", "4"],
        env={**os.environ, "PYTHONPROFILEIMPORTTIME": "1"},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    assert pl.read_parquet(prepared_dir("openvad-medium") / "manifest.parquet").height == 4
    # a spawned worker is a fresh interpreter that imports the module again; a serial run imports it once
    imports = [line for line in done.stderr.splitlines() if line.endswith(" openvad_bench.prepare")]
    assert len(imports) >= 2
    assert "openvad-medium: 4 of 4 work items done" in done.stderr


# speed


def speed_scene(monkeypatch, tmp_path, adapters=None, **fake):
    scene = make_scene(monkeypatch, tmp_path, adapters=adapters)
    campaign = FakeCampaign(**fake)
    monkeypatch.setattr(speed, "launch_unit", campaign)
    two_ccds(monkeypatch)
    return scene, campaign


def test_speed_runs_the_campaign_and_prints_the_table(monkeypatch, tmp_path, capsys):
    scene, campaign = speed_scene(monkeypatch, tmp_path)
    assert cli.main(["speed"]) == 0
    # silero and the two webrtc rows at both chunk sizes; pyannote is not causal and has no unit
    assert [start.label for start in campaign.started] == [
        "silero@512", "silero@320", "webrtc-m0@512", "webrtc-m0@320", "webrtc-m3@512", "webrtc-m3@320",
    ]  # fmt: skip
    assert {tuple(start.cores) for start in campaign.started} == {(1, 2, 3, 4, 5), (7, 8, 9, 10, 11)}
    assert all(start.runs == 10 for start in campaign.started)
    assert scene.synced == [[scene.adapters / "silero", scene.adapters / "webrtc"]]
    out = capsys.readouterr().out
    assert "| System | Chunk (ms) | RTF (mean ± std) |" in out
    assert "| silero | 32 | 0.0123 ± 0.0004 |" in out
    assert "| webrtc-m3 | 20 | 0.0123 ± 0.0004 |" in out
    assert "pyannote" not in out
    assert (results_dir() / "speed.md").read_text().strip() in out


def test_speed_says_why_a_row_that_runs_at_8_khz_is_not_timed_only_when_it_is_named_by_hand(
    monkeypatch, tmp_path, capsys
):
    _, campaign = speed_scene(monkeypatch, tmp_path, adapters=TWO_RATES)
    assert cli.main(["speed", "--system", "silero", "--system", "silero-8k", "--chunk-ms", "32"]) == 0
    err = capsys.readouterr().err
    assert "skipping silero-8k: runs at 8 kHz, no speed figure" in err
    assert "skipping silero:" not in err
    assert [start.label for start in campaign.started] == ["silero@512"]
    assert "silero-8k" not in (results_dir() / "speed.md").read_text()
    assert cli.main(["speed", "--chunk-ms", "32"]) == 0  # every row selected: nothing to explain
    assert "skipping" not in capsys.readouterr().err


def test_the_speed_table_lists_no_row_that_runs_at_8_khz(monkeypatch, tmp_path, capsys):
    speed_scene(monkeypatch, tmp_path, adapters=TWO_RATES)
    native = next(row for row in systems.load_rows(systems.ADAPTERS_ROOT) if row.name == "silero-8k")
    stray = timing_dir() / "silero-8k" / "512" / schedule.current_run_id(native, speed.TIMING_DATASET, 512)
    stray.mkdir(parents=True)  # a timing file where a unit of that row would have written one
    (stray / "timing.json").write_text(json.dumps(raw_timing("silero-8k", 10)))
    assert cli.main(["speed", "--chunk-ms", "32"]) == 0
    out = capsys.readouterr().out
    assert "| silero | 32 |" in out
    assert "silero-8k" not in out  # not even a file that is there: the table lists rows that were timed at 16 kHz


def test_run_speed_is_the_speed_command(monkeypatch, tmp_path):
    _, campaign = speed_scene(monkeypatch, tmp_path)
    assert cli.main(["run", "--speed", "--system", "silero", "--chunk-ms", "32", "--runs", "4"]) == 0
    assert [(start.label, start.runs) for start in campaign.started] == [("silero@512", 4)]


def test_a_second_speed_run_launches_nothing_and_prints_the_table(monkeypatch, tmp_path, capsys):
    _, campaign = speed_scene(monkeypatch, tmp_path)
    assert cli.main(["speed"]) == 0
    capsys.readouterr()
    assert cli.main(["speed"]) == 0
    assert len(campaign.started) == 6
    assert "| silero | 32 |" in capsys.readouterr().out


def test_speed_skips_rows_without_weights_and_rows_that_are_not_causal(monkeypatch, tmp_path, capsys):
    _, campaign = speed_scene(monkeypatch, tmp_path, adapters={**ADAPTERS, "silero": {"weights": False}})
    assert cli.main(["speed", "--system", "silero", "--system", "pyannote", "--system", "webrtc-m0"]) == 0
    err = capsys.readouterr().err
    assert "skipping silero: no weights in" in err
    assert "skipping pyannote: not causal, no speed figure" in err
    assert {start.label for start in campaign.started} == {"webrtc-m0@512", "webrtc-m0@320"}


@pytest.mark.parametrize(
    ("flags", "adapters"),
    [
        (["--system", "pyannote"], None),  # named by hand, but needs the whole file
        (["--system", "silero-8k"], TWO_RATES),  # named by hand, but runs at 8 kHz
        (["--system", "silero"], {**ADAPTERS, "silero": {"weights": False}}),  # nothing fetched
        ([], {"pyannote": {"causal": False}}),  # no causal row at all
    ],
)
def test_speed_with_no_row_to_time_is_an_error_not_an_empty_table(monkeypatch, tmp_path, capsys, flags, adapters):
    _, campaign = speed_scene(monkeypatch, tmp_path, adapters=adapters)
    with pytest.raises(SystemExit, match=r"no row to time.*rate other than 16 kHz"):
        cli.main(["speed", *flags])
    assert campaign.started == []
    assert not (results_dir() / "speed.md").exists()


def test_speed_refuses_without_the_audio_cache(monkeypatch, tmp_path):
    scene, campaign = speed_scene(monkeypatch, tmp_path)
    scene.missing = ["a.wav"]
    with pytest.raises(SystemExit, match="just bench-prepare librivad-small"):
        cli.main(["speed"])
    assert campaign.started == []
    assert scene.synced == []


def test_speed_exits_1_after_a_failed_unit_and_still_prints_the_table(monkeypatch, tmp_path, capsys):
    speed_scene(monkeypatch, tmp_path, codes={"silero": 1})
    assert cli.main(["speed", "--chunk-ms", "32"]) == 1
    captured = capsys.readouterr()
    assert captured.out.count("failed: silero@512 (exit 1)") == 1  # when the unit ends, and no second time
    assert "failed: silero" not in captured.err
    assert "1 of 3 units failed" in captured.err
    assert "| webrtc-m0 | 32 |" in captured.out
    assert "| silero | 32 |" not in captured.out


@pytest.mark.parametrize(
    ("governor", "warned"),
    [(["performance"], False), (["powersave"], True), (["performance", "powersave"], True), (None, False)],
)
def test_speed_warns_once_at_the_start_when_a_governor_is_not_performance(
    monkeypatch, tmp_path, capsys, governor, warned
):
    speed_scene(monkeypatch, tmp_path)
    monkeypatch.setattr(cli, "machine_record", lambda: {"governor": governor})
    assert cli.main(["speed", "--system", "silero", "--chunk-ms", "32"]) == 0  # a warning, not a refusal
    err = capsys.readouterr().err
    assert err.count("warning: scaling governor") == warned
    if warned:
        assert "powersave" in err
    assert cli.main(["speed", "--system", "silero", "--chunk-ms", "32"]) == 0  # nothing to time: nothing to warn of
    assert "warning" not in capsys.readouterr().err


def stop_on_the_third_sleep(monkeypatch):
    sleeps = []

    def stop(_):
        sleeps.append(1)
        if len(sleeps) == 3:  # the first two units have ended and the next two have just started
            raise KeyboardInterrupt

    monkeypatch.setattr(time, "sleep", stop)


def test_a_stopped_campaign_still_writes_the_speed_table(monkeypatch, tmp_path):
    speed_scene(monkeypatch, tmp_path)
    stop_on_the_third_sleep(monkeypatch)
    assert cli.main(["speed"]) == 130
    table = (results_dir() / "speed.md").read_text()
    assert "| silero | 32 |" in table
    assert "| silero | 20 |" in table
    assert "webrtc" not in table  # not finished when the stop came


def test_a_failing_table_does_not_hide_why_the_campaign_stopped(monkeypatch, tmp_path):
    speed_scene(monkeypatch, tmp_path)
    stop_on_the_third_sleep(monkeypatch)

    def broken(*args, **kwargs):
        raise ValueError("table broken")

    monkeypatch.setattr(score, "write_speed_results", broken)
    assert cli.main(["speed"]) == 130  # the stop, not the ValueError


def test_speed_never_runs_next_to_prediction_jobs(monkeypatch, tmp_path):
    scene, campaign = speed_scene(monkeypatch, tmp_path)
    checked: list[str] = []
    monkeypatch.setattr(schedule, "missing_cache", lambda dataset: checked.append(dataset) or [])
    with schedule.bench_lock("run"), pytest.raises(SystemExit, match=r"run \(pid \d+\) is running"):
        cli.main(["speed"])
    assert (campaign.started, scene.synced, checked) == ([], [], [])  # the lock comes before any other work


def test_speed_refuses_to_start_next_to_a_driver_that_outlived_its_front(monkeypatch, tmp_path):
    scene, campaign = speed_scene(monkeypatch, tmp_path)
    monkeypatch.setattr(schedule, "PROC", leftover_driver(tmp_path))
    with pytest.raises(SystemExit, match=r"still running \(pids 4242\)"):
        cli.main(["speed"])
    assert (campaign.started, scene.synced) == ([], [])


def test_the_speed_table_counts_only_the_current_prediction_runs_for_peak_memory(monkeypatch, tmp_path, capsys):
    speed_scene(monkeypatch, tmp_path)
    row = next(row for row in systems.load_rows(systems.ADAPTERS_ROOT) if row.name == "silero")
    current = schedule.current_run_id(row, "librivad-medium", 512)
    for run, peak in ((current, 410), ("stale-run-of-an-older-driver", 9999)):
        (runs_dir() / "silero" / run).mkdir(parents=True)
        (runs_dir() / "silero" / run / "meta.json").write_text(json.dumps({"chunk_samples": 512, "peak_rss_mb": peak}))
    assert cli.main(["speed", "--system", "silero", "--chunk-ms", "32"]) == 0
    line = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("| silero | 32 |"))
    assert line.split(" | ")[6] == "410"


def test_speed_needs_no_accuracy_dataset_and_shows_no_peak_memory_without_one(monkeypatch, tmp_path, capsys):
    only_small = {"librivad-small": librivad_files(("Babble",), (0,))}
    make_scene(monkeypatch, tmp_path, datasets=only_small)  # the share before any `run`: one prepared dataset
    monkeypatch.setattr(speed, "launch_unit", FakeCampaign())
    two_ccds(monkeypatch)
    assert cli.main(["speed", "--system", "silero", "--chunk-ms", "32"]) == 0
    line = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("| silero | 32 |"))
    assert line.split(" | ")[6] == "n/a"


# check-librivad


def test_check_librivad_exits_with_the_verdict(capsys):
    paper = paper_check.load_paper()

    def write(shift):
        cells = [
            {
                "dataset": "librivad-small", "system": "librivad-vit", "chunk_samples": None, "causal": False,
                "stratum_kind": score.CELL_KIND, "stratum": score.cell_value(noise, snr),
                "auc": auc + shift, "auc_lo": auc + shift - 0.002, "auc_hi": auc + shift + 0.002,
            }
            for noise, values in paper["cells"].items()
            for snr, auc in zip(paper["snr_db"], values, strict=True)
        ]  # fmt: skip
        results_dir().mkdir(parents=True, exist_ok=True)
        score.results_frame(cells).write_parquet(results_dir() / "librivad-small.parquet")

    assert cli.main(["check-librivad"]) == 2  # no results file
    capsys.readouterr()
    write(0.0)
    assert cli.main(["check-librivad"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "reproduced"
    write(0.01)
    assert cli.main(["check-librivad"]) == 1
    assert capsys.readouterr().out.splitlines()[-1] == "not reproduced"


# backfill-meta

STATIC_KEYS = {"upstream", "pin", "runtime_versions", "upsampling"}


def finished_jobs(scene, datasets) -> list[schedule.Job]:
    """The finished run of every row, dataset and chunk, as the driver leaves it (no static keys)."""
    rows = systems.load_rows(systems.ADAPTERS_ROOT)
    jobs = schedule.plan_jobs(rows, list(datasets), list(schedule.CHUNK_SAMPLES.values()))
    for job in jobs:
        write_run(
            job.out_dir, scene.files[job.dataset], perfect, system=job.row.name,
            chunk_samples=job.chunk_samples, causal=job.row.causal, manifest=job.manifest,
        )  # fmt: skip
    return jobs


def backfilled(jobs) -> set[Path]:
    return {job.out_dir for job in jobs if json.loads((job.out_dir / "meta.json").read_text()).keys() >= STATIC_KEYS}


def test_backfill_meta_prints_updated_and_skipped_runs(monkeypatch, tmp_path, capsys):
    scene = make_scene(monkeypatch, tmp_path)
    jobs = finished_jobs(scene, ["librivad-medium", "openvad-medium", "librivad-small"])
    stale = runs_dir() / "silero" / "an-older-run-id"
    stale.mkdir()
    assert cli.main(["backfill-meta"]) == 0
    captured = capsys.readouterr()
    assert set(captured.out.splitlines()) == {f"updated {job.out_dir}" for job in jobs} | {
        f"updated {len(jobs)} runs, 0 already complete, 1 skipped"
    }
    assert captured.err.splitlines() == [
        f"skipping {stale}: not the current run id of any selected dataset and chunk "
        "(another dataset, or its adapter, driver, manifest or lock changed)"
    ]
    assert backfilled(jobs) == {job.out_dir for job in jobs}
    assert cli.main(["backfill-meta"]) == 0
    assert capsys.readouterr().out == f"updated 0 runs, {len(jobs)} already complete, 1 skipped\n"


def test_backfill_meta_narrows_to_the_named_systems_and_datasets(monkeypatch, tmp_path, capsys):
    scene = make_scene(monkeypatch, tmp_path)
    jobs = finished_jobs(scene, ["librivad-medium", "openvad-medium"])
    chosen = [job for job in jobs if job.row.name == "silero" and job.dataset == "librivad-medium"]
    per_dataset = len(schedule.CHUNK_SAMPLES)  # finished_jobs runs every chunk length
    assert len(chosen) == per_dataset
    assert cli.main(["backfill-meta", "--system", "silero", "--system", "silero", "--dataset", "librivad-medium"]) == 0
    assert backfilled(jobs) == {job.out_dir for job in chosen}
    captured = capsys.readouterr()
    other = [job for job in jobs if job.row.name == "silero" and job.dataset == "openvad-medium"]
    assert captured.err.count("skipping ") == len(other) == per_dataset  # silero's runs of the dataset left out
    assert captured.out.splitlines()[-1] == f"updated {per_dataset} runs, 0 already complete, {per_dataset} skipped"


def test_backfill_meta_skips_an_unprepared_dataset_silently_unless_it_is_named(monkeypatch, tmp_path, capsys):
    only_small = {"librivad-small": librivad_files(("Babble",), (0,))}
    scene = make_scene(monkeypatch, tmp_path, datasets=only_small)
    jobs = finished_jobs(scene, ["librivad-small"])
    assert cli.main(["backfill-meta"]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.splitlines()[-1] == f"updated {len(jobs)} runs, 0 already complete, 0 skipped"
    assert cli.main(["backfill-meta", "--dataset", "librivad-medium", "--dataset", "librivad-small"]) == 0
    assert capsys.readouterr().err == "skipping librivad-medium: no manifest; run: just bench-prepare librivad-medium\n"


def test_a_non_default_row_is_backfilled_without_a_system_flag(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    jobs = finished_jobs(scene, ["librivad-medium"])
    # after L0.4 `select_rows` drops `default = false` rows; this can then use a real one instead of the patch
    monkeypatch.setattr(systems, "select_rows", lambda rows, names: [])
    assert cli.main(["backfill-meta", "--dataset", "librivad-medium"]) == 0
    assert backfilled(jobs) == {job.out_dir for job in jobs}
    assert {job.row.name for job in jobs} == {"pyannote", "silero", "webrtc-m0", "webrtc-m3"}


def test_backfill_meta_refuses_while_the_bench_lock_is_held(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    jobs = finished_jobs(scene, ["librivad-medium"])
    monkeypatch.setattr(schedule, "PROC", leftover_driver(tmp_path))  # the lock comes first, then the driver check
    with schedule.bench_lock("speed"), pytest.raises(SystemExit, match=r"speed \(pid "):
        cli.main(["backfill-meta"])
    assert backfilled(jobs) == set()


def test_backfill_meta_refuses_next_to_a_driver_that_outlived_its_front(monkeypatch, tmp_path):
    scene = make_scene(monkeypatch, tmp_path)
    jobs = finished_jobs(scene, ["librivad-medium"])
    monkeypatch.setattr(schedule, "PROC", leftover_driver(tmp_path))
    with pytest.raises(SystemExit, match=r"still running \(pids 4242\)"):
        cli.main(["backfill-meta"])
    assert backfilled(jobs) == set()
    with schedule.bench_lock("after"):  # the refusal let the lock go
        pass
