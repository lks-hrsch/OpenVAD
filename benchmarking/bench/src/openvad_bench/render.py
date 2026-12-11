# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The render rule of the condition datasets: the pure function from 16 kHz audio and a G.711 law to the rendered audio.

The resampler is linear-phase, so `narrowband` returns audio that lags its input by `label_shift_samples()` = 66
samples (4.125 ms): 33 from the decimator, 33 from the interpolator. `render` advances the filtered audio by that lag,
so the labels line up exactly and the file keeps its length. The decimation half is the channel; the interpolator's
half is what the system sees as latency, reported once as `conditions.RESAMPLER_DELAY_MS`.

This module knows nothing of datasets, paths or the digest: `conditions` hashes its bytes with `narrowband` and `g711`.
"""

import numpy as np

from openvad_train.dataset import g711, narrowband


LAWS = ("none", "A", "mu")  # "none": the 8 kHz render, no G.711 stage
_U_OF_LAW = {"A": 0.0, "mu": 1.0}  # the draw `narrowband._telephone` reads: below `narrowband._P_ALAW` is A-law


def mix_law(file_id: str) -> str:
    """The training mix's one G.711 law draw ("A" or "mu"), seeded by `file_id` so scoring repeats."""
    u = np.random.default_rng(narrowband.eval_seed(file_id)).random()
    return "A" if u < narrowband._P_ALAW else "mu"


def render(audio: np.ndarray, law: str) -> np.ndarray:
    """The render of `audio` through `law` ("none", "A" or "mu"), aligned to it: a new float32 array, same length.

    A file not longer than the lag renders as silence, since every output sample would lie past its end.
    """
    if law not in LAWS:
        raise ValueError(f"unknown law {law!r}, expected one of {LAWS}")
    g711.require_finite(audio)  # before the short-audio return, which skips the filter's own check
    lag = narrowband.label_shift_samples()
    if len(audio) <= lag:
        return np.zeros(len(audio), np.float32)
    x = np.ascontiguousarray(audio, np.float32)
    filtered = narrowband.resample_only(x) if law == "none" else narrowband._telephone(x, _U_OF_LAW[law])
    return np.concatenate([filtered[lag:], np.zeros(lag, np.float32)])
