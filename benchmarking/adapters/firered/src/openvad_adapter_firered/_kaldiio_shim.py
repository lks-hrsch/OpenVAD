# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Stand-in for `kaldiio`, registered on import: fireredvad imports it, and its NTT licence permits evaluation only.

fireredvad calls one function, `load_mat`, on one file, `cmvn.ark`: a Kaldi binary double matrix of 2 x 81.
"""

import sys
import types
from pathlib import Path

import numpy as np


# "\0B" (binary), "DM " (double matrix), then rows and columns, each as a size byte 4 and a little-endian int32
HEADER = b"\0BDM \4" + (2).to_bytes(4, "little") + b"\4" + (81).to_bytes(4, "little")


def load_mat(path: str) -> np.ndarray:
    data = Path(path).read_bytes()
    if len(data) != len(HEADER) + 2 * 81 * 8 or not data.startswith(HEADER):
        raise ValueError(f"{path}: not the 2 x 81 double matrix of FireRedVAD's cmvn.ark")
    return np.frombuffer(data, "<f8", offset=len(HEADER)).reshape(2, 81)


sys.modules["kaldiio"] = types.ModuleType("kaldiio")
sys.modules["kaldiio"].load_mat = load_mat
