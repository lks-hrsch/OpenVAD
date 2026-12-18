# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import importlib
import os
from pathlib import Path

import pytest

import openvad_bench


SRC = Path(__file__).resolve().parents[2] / "src"


def test_imports_from_the_source_tree():
    assert Path(openvad_bench.__file__).resolve().is_relative_to(SRC)


@pytest.mark.parametrize("name", ["openvad_bench_driver", "openvad_train", "numpy", "polars", "soundfile"])
def test_dependency_imports(name):
    importlib.import_module(name)


def test_dirs_are_sandboxed_by_the_conftest(tmp_path):
    assert Path(os.environ["OPENVAD_DATA_DIR"]).is_relative_to(tmp_path)
    assert Path(os.environ["OPENVAD_BENCH_CACHE"]).is_relative_to(tmp_path)
