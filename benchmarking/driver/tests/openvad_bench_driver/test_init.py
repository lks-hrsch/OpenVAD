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
