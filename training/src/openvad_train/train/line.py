# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Train-time level, line noise and band edge of a simulated call, in front of the narrowband step, and the upsampling
filter behind it (ADR 0021).
"""

from functools import lru_cache

import numpy as np
from scipy import signal

from openvad_train.dataset.labels import SAMPLE_RATE


type Range = tuple[float, float]

_P_LOW_PASS = 0.5
_EDGE_STEP_HZ = 10  # designing a filter takes longer than running it, so the few edges of this grid are kept
_INT16_RMS = 65536 / 12**0.5  # of uniform noise over all int16 values
_UPPER_BAND_DB = 100  # 0 keeps what our interpolator leaves above 4 kHz, 100 is below the front end's log floor
_P_INT16 = 0.5


@lru_cache
def _low_pass(edge_hz: int) -> np.ndarray:
    """Pass band ripple 0.5 dB, 30 dB down from 1.05 times the edge on."""
    return np.asarray(signal.ellip(6, 0.5, 30, edge_hz, fs=SAMPLE_RATE, output="sos"))


def apply_line(
    audio: np.ndarray,
    narrow: bool,
    rng: np.random.Generator,
    *,
    gain_db: Range | None = None,
    line_noise: Range | None = None,
    low_pass: Range | None = None,
) -> np.ndarray:
    """A new float32 array within [-1, 1]: `audio` at 16 kHz with each setting that has a range, uniform within it.

    `gain_db` applies always. `line_noise` (white, RMS in dBFS) and `low_pass` (edge in Hz, on half of the samples)
    need `narrow`: they belong to the line in front of G.711. With an edge from 3.3 kHz on, the low-pass delays what
    lies below 3.1 kHz by less than 1 ms, which the labels ignore. A setting's values for an `rng` do not depend on
    which other settings are on.
    """
    gain, noise, chosen, edge = rng.random(4)
    out = audio
    if gain_db is not None:
        out = out * np.float32(10 ** (_within(gain_db, gain) / 20))
    if narrow and line_noise is not None:
        # Uniform int16 values are as white as Gaussian ones and five times as fast to draw.
        scale = np.float32(10 ** (_within(line_noise, noise) / 20) / _INT16_RMS)
        out = out + scale * rng.integers(-32768, 32768, len(out), np.int16)
    if narrow and low_pass is not None and chosen < _P_LOW_PASS:
        out = signal.sosfilt(_low_pass(_EDGE_STEP_HZ * round(_within(low_pass, edge) / _EDGE_STEP_HZ)), out)
    return np.clip(out, -1, 1).astype(np.float32)


def apply_upsampling(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A new float32 array: narrowband `audio` at 16 kHz as if another filter than ours had brought it there.

    What lies above 4 kHz falls by 0 to 100 dB, over an edge of 100 to 600 Hz that ends between 4 and 4.4 kHz. The edge
    can thus begin at 3.4 kHz, and then a little speech below 4 kHz falls too. Half of the samples are rounded to int16
    behind it. Our interpolator leaves the mirror image of the speech above 4 kHz (its filter is at -6 dB at 4 kHz and
    reaches its stopband of -73.3 dB only at 4.5 kHz, ADR 0009), and a model whose simulated narrowband calls all came
    through ours needs it: with libsamplerate's `sinc_best` it loses the speech.
    """
    depth, end, width, rounded = rng.random(4)
    stop = 4000 + 400 * end
    bins = np.fft.rfftfreq(len(audio), 1 / SAMPLE_RATE)
    drop_db = np.interp(bins, [stop - (100 + 500 * width), stop], [0, _UPPER_BAND_DB * depth])
    gain = (10 ** (-drop_db / 20)).astype(np.float32)
    out = np.fft.irfft(np.fft.rfft(audio) * gain, len(audio))
    if rounded < _P_INT16:
        out = np.round(out * 32768) / 32768
    return np.clip(out, -1, 1).astype(np.float32)


def _within(limits: Range, share: float) -> float:
    return limits[0] + share * (limits[1] - limits[0])
