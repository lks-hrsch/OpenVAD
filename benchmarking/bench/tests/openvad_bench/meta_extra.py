# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import json
from pathlib import Path

import polars as pl
import pytest

from adapters_support import write_adapter
from openvad_bench.meta_extra import add_static_fields, runtime_versions
from openvad_bench.paths import prepared_dir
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
    with pytest.raises(ValueError, match="no entry for thing"):
        runtime_versions(adapter)


def test_the_real_adapters_resolve():
    adapters = [path.parent for path in sorted(ADAPTERS_ROOT.glob("*/system.toml"))]
    assert adapters
    for adapter in adapters:
        versions = runtime_versions(adapter)
        assert "numpy" in versions, adapter.name
        assert len(versions) >= 2, adapter.name


FILES = librivad_files(noises=("Babble",), snrs=(0,))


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
        ("plain", {"upsampling": "interpolate_2x", "resampler_delay_ms": "2.0625"}, "interpolate_2x", 2.0625),
        ("plain", {"upsampling": "none", "resampler_delay_ms": "2.0625"}, "none", None),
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


@pytest.mark.parametrize("delay", [None, "slow", "nan", "inf"], ids=["missing", "text", "nan", "inf"])
def test_interpolation_without_a_usable_delay_is_refused(tmp_path, delay):
    metadata = {"upsampling": "interpolate_2x"} | ({} if delay is None else {"resampler_delay_ms": delay})
    row, job = _finished_run(tmp_path, "plain", metadata)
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
