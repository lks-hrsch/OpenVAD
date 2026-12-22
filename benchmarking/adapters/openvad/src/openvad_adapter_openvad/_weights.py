# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The local weights file of a training run, held to a pinned SHA-256. There is nothing to download."""

import hashlib
import tempfile
from pathlib import Path

import safetensors
from openvad.model import OpenVAD
from openvad.weights import load_weights


HOW_TO_MAKE = (
    "OpenVAD weights are not downloaded: `just train` writes them, copy "
    "$OPENVAD_DATA_DIR/runs/<name>/model.safetensors there"
)


def load_pinned(path: Path, sha256: str) -> OpenVAD:
    """The model of the file at `path`, which must have the pinned `sha256`."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. {HOW_TO_MAKE}")
    data = path.read_bytes()  # one read: the bytes that are hashed are the bytes that are loaded
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / path.name
        copy.write_bytes(data)  # load_weights takes a path
        try:
            model = load_weights(copy)  # safetensors, so reading an unverified file runs no code
        except (safetensors.SafetensorError, ValueError, RuntimeError) as error:
            raise ValueError(f"{path} is not an OpenVAD weights file ({error}). {HOW_TO_MAKE}") from error
    if (got := hashlib.sha256(data).hexdigest()) != sha256:
        raise ValueError(
            f"{path}: sha256 {got}, pinned {sha256}. To evaluate this file, write {got} into "
            "WEIGHTS_SHA256 (adapter.py) and weights_sha256 (system.toml)"
        )
    return model
