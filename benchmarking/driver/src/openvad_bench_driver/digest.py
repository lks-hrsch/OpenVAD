# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""SHA-256 helpers: audio samples, files and adapter source trees."""

import hashlib

import numpy as np


def samples_sha256(audio: np.ndarray) -> str:
    """Return the SHA-256 hex of the audio as contiguous little-endian float32 samples, never of file bytes."""
    return hashlib.sha256(np.ascontiguousarray(audio, "<f4").tobytes()).hexdigest()
