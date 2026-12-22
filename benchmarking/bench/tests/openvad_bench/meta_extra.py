# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import json
from pathlib import Path

import polars as pl
import pytest

from adapters_support import write_adapter
from openvad_bench import meta_extra
from openvad_bench.meta_extra import BackfillReport, add_static_fields, backfill_meta, complete_runs, runtime_versions
from openvad_bench.paths import prepared_dir, runs_dir
from openvad_bench.schedule import current_run_id, plan_jobs
from openvad_bench.systems import ADAPTERS_ROOT, load_rows
from openvad_bench_driver.digest import file_sha256
from prepared_support import librivad_files, perfect, write_prepared, write_run


def _adapter(tmp_path: Path, dependencies: list[str], locked: list[tuple[str, str]]) -> Path:
    deps = ", ".join(f'"{spec}"' for spec in dependencies)
    (tmp_path / "pyproject.toml").write_text(f'[project]\nname = "x"\nversion = "0"\ndependencies = [{deps}]\n')
    packages = "".join(f'[[package]]\nname = "{name}"\nversion = "{version}"\n\n' for name, version in locked)
    (tmp_path / "uv.lock").write_text("version = 1\n\n" + packages)
    return tmp_path


def test_runtime_versions_come_from_the_lock(tmp_path):
    adapter = _adapter(
        tmp_path,
        ["openvad-bench-driver", "onnxruntime==1.32.0"],
        [("onnxruntime", "1.32.0"), ("numpy", "2.5.5"), ("openvad-bench-driver", "0.1.0")],
    )
    assert runtime_versions(adapter) == {"numpy": "2.5.5", "onnxruntime": "1.32.0"}


def test_runtime_versions_normalise_extras_and_dots(tmp_path):
    adapter = _adapter(
        tmp_path,
        ["nemo_toolkit[asr]==2.3.0", "pyannote.audio==4.2.0", "pyarrow<26", "torch==2.11.0; sys_platform == 'linux'"],
        [
            ("nemo-toolkit", "2.3.0"),
            ("pyannote-audio", "4.2.0"),
            ("pyarrow", "25.0.1"),
            ("torch", "2.11.0"),
            ("numpy", "1.26.4"),
        ],
    )
    assert runtime_versions(adapter) == {
        "nemo-toolkit": "2.3.0",
        "numpy": "1.26.4",
        "pyannote-audio": "4.2.0",
        "pyarrow": "25.0.1",
        "torch": "2.11.0",
    }


def test_runtime_versions_take_the_name_of_a_direct_url(tmp_path):
    adapter = _adapter(
        tmp_path, ["thing @ https://example.invalid/thing-1.0.whl"], [("thing", "1.0"), ("numpy", "2.0")]
    )
    assert runtime_versions(adapter) == {"numpy": "2.0", "thing": "1.0"}


def test_runtime_versions_list_every_lock_entry_of_a_split_package(tmp_path):
    adapter = _adapter(tmp_path, ["torch==2.11.0"], [("torch", "2.11.0+cpu"), ("torch", "2.11.0"), ("numpy", "2.5.5")])
    assert runtime_versions(adapter)["torch"] == "2.11.0 | 2.11.0+cpu"


def test_runtime_versions_leave_the_driver_out(tmp_path):
    adapter = _adapter(tmp_path, ["openvad-bench-driver"], [("openvad-bench-driver", "0.1.0"), ("numpy", "2.5.5")])
    assert runtime_versions(adapter) == {"numpy": "2.5.5"}


def test_runtime_versions_refuse_a_dependency_missing_from_the_lock(tmp_path):
    adapter = _adapter(tmp_path, ["torch==2.11.0"], [("numpy", "2.5.5")])
    with pytest.raises(ValueError, match="torch"):
        runtime_versions(adapter)


def test_runtime_versions_name_every_dependency_missing_from_the_lock(tmp_path):
    adapter = _adapter(tmp_path, ["torch==2.11.0", "onnxruntime==1.32.0"], [("numpy", "2.5.5")])
    with pytest.raises(ValueError, match="onnxruntime, torch"):
        runtime_versions(adapter)


def test_runtime_versions_skip_a_lock_entry_without_a_version(tmp_path):
    # uv omits the version of a path package whose version is dynamic
    adapter = _adapter(tmp_path, ["thing"], [("numpy", "2.5.5")])
    (adapter / "uv.lock").write_text(
        'version = 1\n\n[[package]]\nname = "thing"\nsource = { editable = "." }\n\n'
        '[[package]]\nname = "numpy"\nversion = "2.5.5"\n'
    )
    with pytest.raises(ValueError, match="no entry with a version for thing"):
        runtime_versions(adapter)


def test_the_real_adapters_resolve():
    adapters = [path.parent for path in sorted(ADAPTERS_ROOT.glob("*/system.toml"))]
    assert adapters
    for adapter in adapters:
        versions = runtime_versions(adapter)
        assert "numpy" in versions, adapter.name
        # every adapter but `trivial` (the driver alone, so numpy only) names a model runtime too
        assert len(versions) >= (1 if adapter.name == "trivial" else 2), adapter.name


FILES = librivad_files(noises=("Babble",), snrs=(0,))
STATIC_KEYS = {"upstream", "pin", "runtime_versions", "upsampling"}


def _finished_run(tmp_path: Path, dataset: str = "librivad-medium", metadata: dict[str, str] | None = None):
    """The row of a fixture adapter and the job of its finished run, as the driver leaves it. `metadata` goes into
    the key-value metadata of the manifest; without it the manifest is one `write_prepared` wrote."""
    write_adapter(tmp_path / "adapters", "silero")
    row = load_rows(tmp_path / "adapters")[0]
    if metadata is None:
        write_prepared(dataset, FILES)
    else:
        prepared_dir(dataset).mkdir(parents=True)
        pl.DataFrame({"file_id": ["a"]}).write_parquet(prepared_dir(dataset) / "manifest.parquet", metadata=metadata)
    job = plan_jobs([row], [dataset], [512])[0]
    write_run(job.out_dir, FILES, perfect, system=row.name, chunk_samples=512, manifest=job.manifest)
    return row, job


def test_add_static_fields_adds_the_keys_and_keeps_the_run_id(tmp_path):
    row, job = _finished_run(tmp_path)
    before = json.loads((job.out_dir / "meta.json").read_text())
    added = add_static_fields(job.out_dir, row, job.manifest)
    assert sorted(added) == ["pin", "runtime_versions", "upsampling", "upstream"]
    meta = json.loads((job.out_dir / "meta.json").read_text())
    assert meta == before | {
        "upstream": "https://example.invalid/silero",
        "pin": "1.0",
        "runtime_versions": {"numpy": "2.5.5"},
        "upsampling": "none",
    }
    assert current_run_id(row, "librivad-medium", 512) == job.run_id
    assert job.finished
    assert not (job.out_dir / "meta.json.tmp").exists()


@pytest.mark.parametrize(
    ("dataset", "metadata", "upsampling", "delay"),
    [
        ("librivad-medium-8k", None, "none", None),
        ("librivad-medium", {"upsampling": "interpolate_2x", "resampler_delay_ms": "2.0625"}, "interpolate_2x", 2.0625),
        ("librivad-medium", {"upsampling": "none", "resampler_delay_ms": "2.0625"}, "none", None),
    ],
    ids=["8k-name-without-key", "plain-name-with-key", "none-ignores-a-delay"],
)
def test_upsampling_comes_from_the_manifest_not_the_dataset_name(tmp_path, dataset, metadata, upsampling, delay):
    row, job = _finished_run(tmp_path, dataset, metadata)
    add_static_fields(job.out_dir, row, job.manifest)
    meta = json.loads((job.out_dir / "meta.json").read_text())
    assert meta["upsampling"] == upsampling
    assert meta.get("resampler_delay_ms") == delay
    assert ("resampler_delay_ms" in meta) == (delay is not None)
    assert isinstance(meta.get("resampler_delay_ms", 0.0), float)


@pytest.mark.parametrize("delay", [None, "slow", "nan", "inf", "-1"], ids=["missing", "text", "nan", "inf", "negative"])
def test_interpolation_without_a_usable_delay_is_refused(tmp_path, delay):
    metadata = {"upsampling": "interpolate_2x"} | ({} if delay is None else {"resampler_delay_ms": delay})
    row, job = _finished_run(tmp_path, "librivad-medium", metadata)
    before = (job.out_dir / "meta.json").read_bytes()
    with pytest.raises(ValueError, match="resampler_delay_ms"):
        add_static_fields(job.out_dir, row, job.manifest)
    assert (job.out_dir / "meta.json").read_bytes() == before
    assert not (job.out_dir / "meta.json.tmp").exists()


def test_existing_keys_are_never_overwritten(tmp_path):
    row, job = _finished_run(tmp_path)
    path = job.out_dir / "meta.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"pin": "driver", "upstream": None}))
    added = add_static_fields(job.out_dir, row, job.manifest)
    assert sorted(added) == ["runtime_versions", "upsampling"]
    meta = json.loads(path.read_text())
    assert (meta["pin"], meta["upstream"]) == ("driver", None)


def test_adding_twice_changes_nothing(tmp_path):
    row, job = _finished_run(tmp_path)
    assert add_static_fields(job.out_dir, row, job.manifest)
    first = (job.out_dir / "meta.json").read_bytes()
    assert add_static_fields(job.out_dir, row, job.manifest) == []
    assert (job.out_dir / "meta.json").read_bytes() == first


def test_nothing_is_rewritten_when_nothing_is_added(tmp_path):
    row, job = _finished_run(tmp_path)
    add_static_fields(job.out_dir, row, job.manifest)
    path = job.out_dir / "meta.json"
    path.write_text(json.dumps(json.loads(path.read_text())) + "\n")  # not the driver's bytes; a rewrite would show
    compact = path.read_bytes()
    assert add_static_fields(job.out_dir, row, job.manifest) == []
    assert path.read_bytes() == compact


def test_a_manifest_that_is_not_the_runs_is_refused(tmp_path):
    row, job = _finished_run(tmp_path)
    other = tmp_path / "other.parquet"
    pl.DataFrame({"file_id": ["b"]}).write_parquet(other)
    before = (job.out_dir / "meta.json").read_bytes()
    with pytest.raises(ValueError, match="manifest"):
        add_static_fields(job.out_dir, row, other)
    assert (job.out_dir / "meta.json").read_bytes() == before


def test_a_run_that_names_no_manifest_is_refused(tmp_path):
    row, job = _finished_run(tmp_path)
    path = job.out_dir / "meta.json"
    path.write_text(json.dumps({"system": "silero"}))
    with pytest.raises(ValueError, match="manifest_sha256"):
        add_static_fields(job.out_dir, row, job.manifest)
    assert json.loads(path.read_text()) == {"system": "silero"}


@pytest.mark.parametrize("text", ["[]", "3", '"meta"', "null"], ids=["list", "number", "string", "null"])
def test_a_meta_json_that_is_not_an_object_is_refused(tmp_path, text):
    row, job = _finished_run(tmp_path)
    path = job.out_dir / "meta.json"
    path.write_text(text)
    with pytest.raises(ValueError, match=r"meta\.json is not a JSON object") as raised:
        add_static_fields(job.out_dir, row, job.manifest)
    assert str(path) in str(raised.value)
    assert path.read_text() == text


def test_a_failure_leaves_meta_json_untouched(tmp_path):
    row, job = _finished_run(tmp_path)
    (row.adapter_dir / "uv.lock").write_text("version = 1\n")  # numpy has no entry: runtime_versions raises
    before = (job.out_dir / "meta.json").read_bytes()
    with pytest.raises(ValueError, match="numpy"):
        add_static_fields(job.out_dir, row, job.manifest)
    assert (job.out_dir / "meta.json").read_bytes() == before
    assert not (job.out_dir / "meta.json.tmp").exists()


def test_the_driver_serialisation_is_kept(tmp_path):
    row, job = _finished_run(tmp_path)
    path = job.out_dir / "meta.json"
    meta = {"system": "silero", "manifest_sha256": file_sha256(job.manifest), "zeta": [1, 2], "peak_rss_mb": 123.5}
    path.write_text(json.dumps(meta, indent=2, sort_keys=True))  # the tail of run.py, no trailing newline
    add_static_fields(job.out_dir, row, job.manifest)
    grown = json.loads(path.read_text())
    assert grown.items() >= meta.items()
    assert path.read_text() == json.dumps(grown, indent=2, sort_keys=True)
    assert add_static_fields(job.out_dir, row, job.manifest) == []
    assert path.read_text() == json.dumps(grown, indent=2, sort_keys=True)


def test_a_run_without_meta_json_raises_file_not_found(tmp_path):
    row, job = _finished_run(tmp_path)
    (job.out_dir / "meta.json").unlink()
    with pytest.raises(FileNotFoundError):
        add_static_fields(job.out_dir, row, job.manifest)
    assert not (job.out_dir / "meta.json").exists()


def test_a_kept_upsampling_decides_whether_a_delay_is_added(tmp_path):
    row, job = _finished_run(
        tmp_path, "librivad-medium", {"upsampling": "interpolate_2x", "resampler_delay_ms": "2.0625"}
    )
    path = job.out_dir / "meta.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"upsampling": "none"}))
    assert sorted(add_static_fields(job.out_dir, row, job.manifest)) == ["pin", "runtime_versions", "upstream"]
    meta = json.loads(path.read_text())
    assert meta["upsampling"] == "none"
    assert "resampler_delay_ms" not in meta


# backfill_meta

CHUNKS = [512, 320]


def _campaign(tmp_path: Path, datasets: tuple[str, ...] = ("librivad-medium",)):
    """Rows (silero causal, pyannote not) and the finished run of every job on `datasets`, without the static keys."""
    adapters = tmp_path / "adapters"
    write_adapter(adapters, "silero")
    write_adapter(adapters, "pyannote", causal=False)
    rows = load_rows(adapters)
    for dataset in datasets:
        write_prepared(dataset, FILES)
    jobs = plan_jobs(rows, list(datasets), CHUNKS)
    for job in jobs:
        write_run(
            job.out_dir, FILES, perfect, system=job.row.name, chunk_samples=job.chunk_samples,
            causal=job.row.causal, manifest=job.manifest,
        )  # fmt: skip
    return rows, jobs


def test_backfill_adds_the_keys_to_every_current_run(tmp_path):
    rows, jobs = _campaign(tmp_path)
    assert len(jobs) == 3  # silero at two chunks, pyannote once
    report = backfill_meta(rows, ["librivad-medium"], CHUNKS)
    assert report == BackfillReport(updated=[job.out_dir for job in jobs], current=0, skipped=[])
    for job in jobs:
        assert json.loads((job.out_dir / "meta.json").read_text()).keys() >= {
            "upstream", "pin", "runtime_versions", "upsampling",
        }  # fmt: skip
    again = backfill_meta(rows, ["librivad-medium"], CHUNKS)
    assert again == BackfillReport(updated=[], current=3, skipped=[])


def test_complete_runs_completes_every_finished_job_and_leaves_an_unfinished_one(tmp_path):
    _, jobs = _campaign(tmp_path)
    partial = jobs[0]
    (partial.out_dir / "meta.json").unlink()
    complete_runs(jobs)
    assert not (partial.out_dir / "meta.json").exists()
    for job in jobs[1:]:
        assert json.loads((job.out_dir / "meta.json").read_text()).keys() >= STATIC_KEYS


def test_complete_runs_warns_about_a_bad_run_and_completes_the_others(tmp_path, capsys):
    _, jobs = _campaign(tmp_path)
    corrupt, wrong, healthy = jobs
    (corrupt.out_dir / "meta.json").write_text("{")
    path = wrong.out_dir / "meta.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"manifest_sha256": "0" * 64}))
    kept = {job.out_dir: (job.out_dir / "meta.json").read_bytes() for job in (corrupt, wrong)}
    complete_runs(jobs)  # no raise
    for job in (corrupt, wrong):
        assert (job.out_dir / "meta.json").read_bytes() == kept[job.out_dir]
    assert json.loads((healthy.out_dir / "meta.json").read_text()).keys() >= STATIC_KEYS
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 2
    for line, job in zip(lines, (corrupt, wrong), strict=True):
        assert line.startswith(f"warning: static fields not added to {job.out_dir}: ")
        assert f"just bench --system {job.row.name} --dataset {job.dataset} --force" in line


def test_complete_runs_prints_one_line_per_warning(monkeypatch, tmp_path, capsys):
    _, jobs = _campaign(tmp_path)

    def failing(*_args):
        raise ValueError("a\nb")

    monkeypatch.setattr(meta_extra, "add_static_fields", failing)
    complete_runs(jobs[:1])
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1
    assert "a b" in lines[0]


def test_complete_runs_warns_about_a_missing_manifest(tmp_path, capsys):
    _, jobs = _campaign(tmp_path)
    before = (jobs[0].out_dir / "meta.json").read_bytes()
    jobs[0].manifest.unlink()  # file_sha256 raises FileNotFoundError, an OSError
    complete_runs(jobs[:1])
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith(f"warning: static fields not added to {jobs[0].out_dir}: ")
    assert (jobs[0].out_dir / "meta.json").read_bytes() == before


def test_stale_run_directory_is_not_backfilled(tmp_path):
    rows, _ = _campaign(tmp_path)
    stale = runs_dir() / "silero" / "an-older-run-id"
    stale.mkdir()
    (stale / "meta.json").write_text('{"system": "silero"}')  # no manifest_sha256: touching it would raise
    report = backfill_meta(rows, ["librivad-medium"], CHUNKS)
    assert report.skipped == [stale]
    assert (stale / "meta.json").read_text() == '{"system": "silero"}'
    assert len(report.updated) == 3


def test_skipped_lists_only_directories_one_level_down(tmp_path):
    rows, _ = _campaign(tmp_path)
    nested = runs_dir() / "silero" / "an-older-run-id" / "predictions"
    nested.mkdir(parents=True)
    (runs_dir() / "silero" / "notes.txt").write_text("a file, not a run")
    (runs_dir() / "unrelated-row").mkdir()  # a directory of no row
    assert backfill_meta(rows, ["librivad-medium"], CHUNKS).skipped == [nested.parent]


def test_unfinished_run_is_left_alone(tmp_path):
    rows, jobs = _campaign(tmp_path)
    partial = next(job for job in jobs if job.chunk_samples == 320)
    (partial.out_dir / "meta.json").unlink()
    report = backfill_meta(rows, ["librivad-medium"], CHUNKS)
    assert not (partial.out_dir / "meta.json").exists()
    assert partial.out_dir not in report.updated + report.skipped
    assert (len(report.updated), report.current) == (2, 0)  # counted nowhere


def test_discard_directories_are_not_listed(tmp_path):
    rows, jobs = _campaign(tmp_path)
    (runs_dir() / "silero" / f"{jobs[0].run_id}.discard").mkdir()
    (runs_dir() / "silero" / ".hidden").mkdir()
    assert backfill_meta(rows, ["librivad-medium"], CHUNKS).skipped == []


def test_a_run_of_a_dataset_not_selected_is_skipped(tmp_path):
    rows, jobs = _campaign(tmp_path, ("librivad-medium", "openvad-medium"))
    report = backfill_meta(rows, ["librivad-medium"], CHUNKS)
    other = {job.out_dir for job in jobs if job.dataset == "openvad-medium"}
    assert set(report.skipped) == other
    assert not any("upsampling" in json.loads((path / "meta.json").read_text()) for path in other)


def test_unprepared_dataset_is_skipped_with_a_message(tmp_path, capsys):
    rows, jobs = _campaign(tmp_path)
    report = backfill_meta(rows, ["librivad-medium", "openvad-medium"], CHUNKS)
    assert capsys.readouterr().err == "skipping openvad-medium: no manifest; run: just bench-prepare openvad-medium\n"
    assert report.updated == [job.out_dir for job in jobs]


def test_a_corrupt_meta_json_stops_the_backfill(tmp_path):
    rows, jobs = _campaign(tmp_path)
    jobs[0].out_dir.joinpath("meta.json").write_text("{")
    with pytest.raises(json.JSONDecodeError):
        backfill_meta(rows, ["librivad-medium"], CHUNKS)
