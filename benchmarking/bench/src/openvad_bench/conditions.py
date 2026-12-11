# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Condition datasets: the `8k` and `tel` renders of a 16 kHz benchmark file.

The resampler is linear-phase, so `narrowband` returns audio that lags its input by `label_shift_samples()` = 66
samples (4.125 ms): 33 from the decimator, 33 from the interpolator. `render` advances the filtered audio by that lag,
so the labels line up exactly and the file keeps its length. The decimation half is the channel; the interpolator's
half is what the system sees as latency, reported once as `RESAMPLER_DELAY_MS`.
"""

import numpy as np

from openvad_rs import GROUP_DELAY_16K
from openvad_train.dataset import narrowband
from openvad_train.dataset.g711 import require_finite


CONDITIONS = ("8k", "tel")  # "16k" is the base itself; "8k-native" is not rendered here
STOPBAND_EDGE_HZ = 4500  # FS / 2 - EDGE (EDGE = 3500, design_resampler.py): above it the filter holds 70 dB
RESAMPLER_DELAY_MS = GROUP_DELAY_16K / 16  # 2.0625: the interpolator's delay, the system's latency


def _u_of(condition: str, file_id: str) -> float:
    """The uniform draw that picks the G.711 law of a file: below `narrowband._P_ALAW` is A-law, else mu-law."""
    return 0.0  # A-law for every file until the law rule lands


def render(audio: np.ndarray, condition: str, file_id: str) -> np.ndarray:
    """The `condition` render of `audio`, aligned to it: a new float32 array of the input's length.

    A file not longer than the lag renders as silence, since every output sample would lie past its end.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}, expected one of {CONDITIONS}")
    require_finite(audio)  # before the short-audio return, which skips the filter's own check
    lag = narrowband.label_shift_samples()
    if len(audio) <= lag:
        return np.zeros(len(audio), np.float32)
    x = np.ascontiguousarray(audio, np.float32)
    filtered = narrowband.resample_only(x) if condition == "8k" else narrowband._telephone(x, _u_of(condition, file_id))
    return np.concatenate([filtered[lag:], np.zeros(lag, np.float32)])
