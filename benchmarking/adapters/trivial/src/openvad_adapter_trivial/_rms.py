# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The RMS energy reference: the level of a trailing window in dBFS, mapped linearly onto [0, 1].

The mapping is monotone, so the threshold-free metrics ignore these constants; only the default threshold 0.5
(-40 dBFS) depends on them.
"""

import numpy as np


WINDOW = 320  # samples, the trailing 20 ms
HOP = 160  # samples, one pair per 10 ms
FLOOR_DB = -60.0  # level mapped to 0.0
SPAN_DB = 40.0  # dB mapped onto [0, 1]
EPS = 1e-9  # floor of the RMS before the logarithm


def probability(window: np.ndarray) -> float:
    """clip((L + 60) / 40, 0, 1) with L = 20 * log10(max(rms, 1e-9)) in dBFS; the mean square is taken in float64."""
    rms = np.sqrt(np.mean(np.square(window, dtype=np.float64)))
    # a NaN sample stays NaN through max(rms, EPS) (keep the argument order); the driver refuses it with a PairError
    level = 20.0 * np.log10(max(rms, EPS))
    return float(np.clip((level - FLOOR_DB) / SPAN_DB, 0.0, 1.0))
