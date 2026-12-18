# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Where the benchmark reads and writes. Nothing here creates a directory."""

import os
from pathlib import Path

from openvad_train.raw import data_dir


__all__ = ["cache_dir", "data_dir", "prepared_dir", "results_dir", "runs_dir", "timing_dir"]


def cache_dir() -> Path:
    return Path(os.environ.get("OPENVAD_BENCH_CACHE") or "/tmp/openvad-bench").absolute()


def prepared_dir(dataset: str) -> Path:
    return data_dir() / "benchmarks" / "prepared" / dataset


def runs_dir() -> Path:
    return data_dir() / "benchmarks" / "runs"


def results_dir() -> Path:
    return data_dir() / "benchmarks" / "results"


def timing_dir() -> Path:
    return data_dir() / "benchmarks" / "timing"
