# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

GROUP_DELAY_16K: int

def linear(
    input: Sequence[float],
    weight: Sequence[float],
    bias: Sequence[float],
    in_features: int,
) -> list[float]: ...
def half_band_taps() -> NDArray[np.float32]: ...
def decimate_2x(a: NDArray[np.float32]) -> NDArray[np.float32]: ...
def interpolate_2x(a: NDArray[np.float32]) -> NDArray[np.float32]: ...
