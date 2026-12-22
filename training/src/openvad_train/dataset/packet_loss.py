# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Train-time packet loss (ADR 0021): which packets of a call are lost, and the channel step that applies it.

The labels do not change: a concealed frame keeps its label (ADR 0022).
"""

import numpy as np

from openvad_train.dataset.conceal import conceal
from openvad_train.dataset.g711 import alaw_roundtrip, mulaw_roundtrip, require_finite
from openvad_train.dataset.narrowband import _BANDS, _P_ALAW, _through


PACKET_MS = 20

# Placeholders until gateway logs or published figures are in.
_P_LOSSLESS = 0.5
_RATES = (0.01, 0.03, 0.05, 0.10, 0.20)
_MEAN_BURST = 2.0


def burst_loss(n_packets: int, rate: float, rng: np.random.Generator, mean_burst: float = _MEAN_BURST) -> np.ndarray:
    """Two-state Gilbert model, True is lost: the stationary loss probability is `rate`, bursts average `mean_burst`.

    Takes `n_packets` draws from `rng`. A `rate` outside [0, 1), a `mean_burst` below 1 and a pair that would need a
    good-to-bad probability above 1 raise `ValueError`.
    """
    if not 0.0 <= rate < 1.0:
        raise ValueError(f"rate must be in [0, 1), got {rate}")
    if not mean_burst >= 1.0:
        raise ValueError(f"mean_burst must be at least 1, got {mean_burst}")
    enter = rate / (1.0 - rate) / mean_burst
    if rate * (1.0 + mean_burst) > mean_burst:  # enter > 1, but an exact 1 does not round above it
        raise ValueError(f"rate {rate} with mean_burst {mean_burst} needs a good to bad probability of {enter} > 1")
    stay = 1.0 - 1.0 / mean_burst
    lost = np.empty(n_packets, bool)
    threshold = rate  # the first state comes from the stationary distribution
    for i, u in enumerate(rng.random(n_packets).tolist()):
        lost[i] = bad = u < threshold
        threshold = stay if bad else enter
    return lost


def draw_loss(n_packets: int, rng: np.random.Generator) -> np.ndarray:
    """The training draw: half the calls lose nothing, the others one of the rates, equally likely.

    Takes `n_packets + 2` draws from `rng` whatever the outcome, so a sample's later draws do not depend on it.
    """
    lossless, pick = rng.random(2)
    rate = 0.0 if lossless < _P_LOSSLESS else _RATES[int(pick * len(_RATES))]
    return burst_loss(n_packets, rate, rng)


def apply_channel(audio: np.ndarray, band: str, rng: np.random.Generator, p_narrow: float = 0.35) -> np.ndarray:
    """The data loader's train-time step on float32 16 kHz audio: `apply_narrowband` with packet loss and concealment.

    The loss is on the last leg: the 8 kHz signal after G.711 on the narrowband path, the 16 kHz signal of a `wide`
    sample that stays wideband. `narrow_native` (real calls) is never touched. Without a loss the result is bitwise
    that of `apply_narrowband`, audio left alone being the same object. The number of draws from `rng` depends only
    on the length of `audio`.
    """
    if band not in _BANDS:
        raise ValueError(f"unknown band {band!r}, expected one of {_BANDS}")
    if not 0.0 <= p_narrow <= 1.0:
        raise ValueError(f"p_narrow must be in [0, 1], got {p_narrow}")
    decision, law = rng.random(2)  # the two draws of `apply_narrowband`, in its order
    lost = draw_loss(-(-len(audio) // (16 * PACKET_MS)), rng)
    if band == "narrow_native":
        return audio
    if band == "wide" and decision >= p_narrow:
        if not lost.any():
            return audio
        require_finite(audio)
        return conceal(audio, lost, 16000)
    g711 = alaw_roundtrip if law < _P_ALAW else mulaw_roundtrip
    return _through(audio, lambda narrow: conceal(g711(narrow), lost, 8000))
