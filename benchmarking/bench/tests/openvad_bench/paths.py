# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

from pathlib import Path

from openvad_bench import paths


def test_cache_dir_defaults_to_tmp(monkeypatch):
    monkeypatch.delenv("OPENVAD_BENCH_CACHE", raising=False)
    assert paths.cache_dir() == Path("/tmp/openvad-bench")


def test_cache_dir_follows_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENVAD_BENCH_CACHE", str(tmp_path / "local"))
    assert paths.cache_dir() == tmp_path / "local"


def test_an_empty_cache_variable_counts_as_unset(monkeypatch):
    monkeypatch.setenv("OPENVAD_BENCH_CACHE", "")
    assert paths.cache_dir() == Path("/tmp/openvad-bench")


def test_data_dir_follows_openvad_data_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path / "share"))
    assert paths.data_dir() == tmp_path / "share"


def test_share_directories_live_under_benchmarks(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path))
    assert paths.prepared_dir("librivad-small") == tmp_path / "benchmarks/prepared/librivad-small"
    assert paths.runs_dir() == tmp_path / "benchmarks/runs"
    assert paths.results_dir() == tmp_path / "benchmarks/results"
    assert paths.timing_dir() == tmp_path / "benchmarks/timing"


def test_asking_for_a_path_creates_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path / "share"))
    monkeypatch.setenv("OPENVAD_BENCH_CACHE", str(tmp_path / "local"))
    paths.prepared_dir("openvad-medium")
    paths.runs_dir()
    paths.results_dir()
    paths.timing_dir()
    paths.cache_dir()
    assert list(tmp_path.iterdir()) == []
