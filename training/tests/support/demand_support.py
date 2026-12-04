# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""A synthetic DEMAND tree, for the noise and plan tests."""

import json
import os
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import soundfile as sf

from openvad_train.dataset.noise import DEMAND_SCENE_SPLIT


def make_demand_tree(root: Path, scenes: Iterable[str] = tuple(DEMAND_SCENE_SPLIT)) -> Path:
    """`scenes` (default: every scene of the split table) of 16 channels of 1600 zero samples each."""
    for scene in scenes:
        (root / scene).mkdir(parents=True)
        sf.write(root / scene / "ch01.wav", np.zeros(1600, np.float32), 16000, subtype="PCM_16")
        for channel in range(2, 17):  # a link costs nothing, and the channels need not differ
            os.link(root / scene / "ch01.wav", root / scene / f"ch{channel:02d}.wav")
    (root / "manifest.json").write_text(json.dumps({"tree_sha256": "f" * 64}))
    return root
