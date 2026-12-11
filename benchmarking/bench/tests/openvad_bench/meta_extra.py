# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

from pathlib import Path

import pytest

from openvad_bench.meta_extra import runtime_versions
from openvad_bench.systems import ADAPTERS_ROOT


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


def test_the_real_adapters_resolve():
    adapters = [path.parent for path in sorted(ADAPTERS_ROOT.glob("*/system.toml"))]
    assert adapters
    for adapter in adapters:
        versions = runtime_versions(adapter)
        assert "numpy" in versions, adapter.name
        assert len(versions) >= 2, adapter.name
