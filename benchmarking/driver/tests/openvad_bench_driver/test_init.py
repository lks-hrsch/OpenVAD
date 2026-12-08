# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import importlib
from pathlib import Path

import pytest

import openvad_bench_driver


SRC = Path(__file__).resolve().parents[2] / "src"


def test_imports_from_the_source_tree():
    # an editable workspace install, so the driver source digest and the code under test are the same files
    assert Path(openvad_bench_driver.__file__).resolve().is_relative_to(SRC)


@pytest.mark.parametrize("name", ["numpy", "soundfile", "pyarrow"])
def test_dependency_imports(name):
    importlib.import_module(name)


def test_the_package_exports_the_contract_names():
    assert set(openvad_bench_driver.__all__) == {
        "Detector",
        "Event",
        "Pair",
        "PairError",
        "buffering_delay",
        "chunk_bounds",
        "chunk_digest",
        "hold",
        "machine_record",
        "pin",
        "predict",
        "samples_sha256",
        "single_thread_env",
        "source_digest",
        "stream_file",
    }
    for name in openvad_bench_driver.__all__:
        assert hasattr(openvad_bench_driver, name)
