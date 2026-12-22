# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Train-time packet-loss pattern: which packets of a call are lost (ADR 0021; concealment is separate)."""

import numpy as np


PACKET_MS = 20

# Placeholders until gateway logs or published figures are in. ADR 0021 has the share and the rates, not the mean burst.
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
