# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import importlib

import pytest

from openvad_bench.datasets import ACCURACY_DATASETS, DATASETS, PREPARERS, SCORED_DATASETS, Dataset, family


def test_dataset_names():
    assert tuple(DATASETS)[:3] == ("librivad-medium", "openvad-medium", "librivad-small")  # later rows are other lanes'
    assert ACCURACY_DATASETS == ("librivad-medium", "openvad-medium")
    assert set(ACCURACY_DATASETS) <= set(SCORED_DATASETS)


def test_librivad_small_is_scored_but_not_in_the_default_selection():
    assert "librivad-small" in SCORED_DATASETS
    assert "librivad-small" not in ACCURACY_DATASETS


def test_family_names_the_base_dataset(monkeypatch):
    monkeypatch.setitem(
        DATASETS, "librivad-medium-8k", Dataset("librivad-medium-8k", "librivad-medium", 8_000, "8k", True, False)
    )
    assert family("librivad-medium-8k") == "librivad-medium"
    assert family("openvad-medium") == "openvad-medium"


def test_family_of_an_unknown_name_is_an_error():
    with pytest.raises(ValueError, match="unknown dataset 'nope'"):
        family("nope")


def test_every_family_is_a_registered_base():
    assert {d.family for d in DATASETS.values()} <= {n for n, d in DATASETS.items() if d.family == n}


def test_every_preparer_module_has_prepare():
    for module in PREPARERS.values():
        assert callable(importlib.import_module(module).prepare)
