# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Train-time packet loss (ADR 0021): which packets of a call are lost, and the channel step that applies it.

The rates and their shares, with their sources, are those of ADR 0021; the bursts of each rate are fitted to real traces
by `packet_loss_fit.py`, which writes `packet_loss_bursts.json`. Training ignores the frames that concealment fills
with silence (ADR 0022).
"""

import json
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from openvad_train.dataset.conceal import conceal, silent_frames
from openvad_train.dataset.g711 import alaw_roundtrip, mulaw_roundtrip, require_finite
from openvad_train.dataset.labels import frame_count
from openvad_train.dataset.narrowband import _BANDS, _P_ALAW, _through


PACKET_MS = 20

_P_LOSSLESS = 0.5
_RATES = (0.01, 0.03, 0.05, 0.10, 0.20)
_RATE_SHARES = (0.35, 0.25, 0.20, 0.12, 0.08)  # of the calls that lose packets
LONGEST_BURST = 50  # packets, 1 s
BURSTS_FILE = Path(__file__).with_name("packet_loss_bursts.json")


class _Bursts(NamedTuple):
    short_share: float  # of the calls, those with short bursts
    short: float  # mean burst in packets
    long: float


@cache
def _bursts() -> dict[float, _Bursts]:
    """The bursts of each of the `_RATES`, from `packet_loss_bursts.json`."""
    fits = json.loads(BURSTS_FILE.read_text(encoding="utf-8"))["rates"]
    return {float(rate): _Bursts(*(fit[name] for name in _Bursts._fields)) for rate, fit in fits.items()}


def burst_loss(
    n_packets: int, rate: float, rng: np.random.Generator, mean_burst: float, longest: int | None = None
) -> np.ndarray:
    """Two-state Gilbert model, True is lost: the stationary loss probability is `rate`, bursts average `mean_burst`.

    Takes `n_packets` draws from `rng`. A `rate` outside [0, 1), a `mean_burst` below 1 and a pair that would need a
    good-to-bad probability above 1 raise `ValueError`, as does a `longest` below 1. After `longest` lost packets in a
    row the next one is received.
    That lowers the rate and the mean burst; at a mean of 10 packets and `longest` of 50 by less than 1 %.
    """
    if not 0.0 <= rate < 1.0:
        raise ValueError(f"rate must be in [0, 1), got {rate}")
    if not mean_burst >= 1.0:
        raise ValueError(f"mean_burst must be at least 1, got {mean_burst}")
    if longest is not None and longest < 1:
        raise ValueError(f"longest must be at least 1 or None, got {longest}")
    enter = rate / (1.0 - rate) / mean_burst
    if rate * (1.0 + mean_burst) > mean_burst:  # enter > 1, but an exact 1 does not round above it
        raise ValueError(f"rate {rate} with mean_burst {mean_burst} needs a good to bad probability of {enter} > 1")
    stay = 1.0 - 1.0 / mean_burst
    lost = np.empty(n_packets, bool)
    run = 0
    threshold = rate  # the first state comes from the stationary distribution
    for i, u in enumerate(rng.random(n_packets).tolist()):
        lost[i] = bad = u < threshold and run != longest
        run = run + 1 if bad else 0
        threshold = stay if bad else enter
    return lost


def draw_mean_burst(rate: float, rng: np.random.Generator) -> float:
    """The mean burst length of one call at one of the `_RATES`: one draw picks the short or the long kind."""
    bursts = _bursts()[rate]
    return bursts.short if rng.random() < bursts.short_share else bursts.long


def draw_loss(n_packets: int, rng: np.random.Generator) -> np.ndarray:
    """The training draw: half the calls lose nothing, the others draw a rate and a mean burst by their shares.

    Takes `n_packets + 3` draws from `rng` whatever the outcome, so a sample's later draws do not depend on it.
    """
    lossless, pick = rng.random(2)
    rate = _RATES[np.searchsorted(np.cumsum(_RATE_SHARES[:-1]), pick, "right")]
    mean_burst = draw_mean_burst(rate, rng)
    return burst_loss(n_packets, 0.0 if lossless < _P_LOSSLESS else rate, rng, mean_burst, LONGEST_BURST)


def apply_channel(
    audio: np.ndarray, band: str, rng: np.random.Generator, p_narrow: float = 0.35
) -> tuple[np.ndarray, np.ndarray]:
    """The data loader's train-time step on float32 16 kHz audio: `apply_narrowband` with packet loss and concealment.

    Returns the audio and one bool per 10 ms label (`frame_count`): True where more than half of the frame is silence
    that concealment put there, which training ignores. Whole frames are the same on both paths: on the narrowband
    path the interpolator still leaves 111 of the 160 samples of the first such frame at zero. A longer filter would tip
    it, and a partial last frame can be reported with only half of it at zero.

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
        return audio, np.zeros(frame_count(len(audio)), bool)
    silent = silent_frames(lost)[: frame_count(len(audio))]
    if band == "wide" and decision >= p_narrow:
        if not lost.any():
            return audio, silent
        require_finite(audio)
        return conceal(audio, lost, 16000), silent
    g711 = alaw_roundtrip if law < _P_ALAW else mulaw_roundtrip
    return _through(audio, lambda narrow: conceal(g711(narrow), lost, 8000)), silent
