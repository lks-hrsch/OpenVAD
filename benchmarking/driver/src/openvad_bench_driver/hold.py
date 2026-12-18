# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Map emitted pairs onto the 10 ms frame grid: causal hold, or the placement of a non-causal system's pairs."""

import numpy as np

from .protocol import Event


def frame_samples(sample_rate: int) -> int:
    """Return the samples of one 10 ms frame; ValueError when `sample_rate` is not a positive multiple of 100."""
    if sample_rate <= 0 or sample_rate % 100:
        raise ValueError(f"the sample rate must be a positive multiple of 100, got {sample_rate}")
    return sample_rate // 100


def hold(events: list[Event], n_samples: int, n_frames: int, causal: bool, sample_rate: int = 16_000) -> np.ndarray:
    """Return float32 `speech_prob` per 10 ms frame of a stream at `sample_rate`.

    `sample_rate` is in Hz; `n_samples` and the events' `emit_sample` and `end_sample` count samples at that rate.

    Causal: the last pair whose emit_sample is <= the frame end, else 0.0. Non-causal: the first pair whose end_sample
    is >= the frame end, the last pair for frames past it, 0.0 without any pair.
    """
    ends = np.minimum((np.arange(n_frames) + 1) * frame_samples(sample_rate), n_samples)
    keys = np.fromiter((e.emit_sample if causal else e.end_sample for e in events), np.int64, len(events))
    if np.any(np.diff(keys) < 0):
        raise ValueError("the hold keys must not decrease in emission order")
    probs = np.fromiter((e.prob for e in events), np.float32, len(events))
    if causal:
        index = np.searchsorted(keys, ends, side="right") - 1
    else:
        index = np.minimum(np.searchsorted(keys, ends, side="left"), len(events) - 1)
    out = np.zeros(n_frames, np.float32)
    seen = index >= 0  # -1: nothing emitted yet, or no pair at all
    out[seen] = probs[index[seen]]
    return out


def buffering_delay(events: list[Event]) -> int:
    """Return the largest emit_sample - end_sample in samples, 0 for no events."""
    return max((e.emit_sample - e.end_sample for e in events), default=0)
