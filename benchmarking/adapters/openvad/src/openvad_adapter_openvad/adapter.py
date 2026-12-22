# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""OpenVAD, our own model: the canonical PyTorch module of inferencing/openvad, imported and never copied."""

from pathlib import Path

import torch

from ._stream import OpenVadDetector
from ._weights import load_pinned


WEIGHTS = "model.safetensors"
# The SHA-256 of the checkpoint under evaluation, repeated in system.toml. Zeros: none is pinned yet.
WEIGHTS_SHA256 = "0" * 64
SYSTEMS: dict[str, dict] = {"openvad-pytorch": {}}


def one_thread() -> None:
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:  # a second call to set_num_interop_threads raises
        torch.set_num_interop_threads(1)


def make_detector(weights_dir: Path, **variant) -> OpenVadDetector:
    one_thread()
    return OpenVadDetector(load_pinned(weights_dir / WEIGHTS, WEIGHTS_SHA256), WEIGHTS_SHA256)


def fetch(weights_dir: Path) -> None:
    load_pinned(weights_dir / WEIGHTS, WEIGHTS_SHA256)
