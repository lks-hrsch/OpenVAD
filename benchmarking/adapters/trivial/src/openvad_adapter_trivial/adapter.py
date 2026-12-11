# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The trivial references: `all-speech` (a constant 1.0) and `rms-energy` (the level of the last 20 ms)."""

from pathlib import Path

from openvad_bench_driver import Detector


SYSTEMS: dict[str, dict] = {"all-speech": {"kind": "all-speech"}, "rms-energy": {"kind": "rms-energy"}}


def make_detector(weights_dir: Path, *, kind: str) -> Detector:
    raise NotImplementedError  # wired to AllSpeech and RmsEnergy by the commit that adds _detectors.py


def fetch(weights_dir: Path) -> None:
    """Nothing to download: there is no model."""
