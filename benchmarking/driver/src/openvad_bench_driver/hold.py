# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Causal hold: map emitted pairs onto the 10 ms frame grid."""

import numpy as np

from .protocol import Event


FRAME_SAMPLES = 160


def hold(events: list[Event], n_samples: int, n_frames: int, causal: bool) -> np.ndarray:
    """Return float32 `speech_prob` per frame: the last pair whose key is <= the frame end, else 0.0."""
    ends = np.minimum((np.arange(n_frames) + 1) * FRAME_SAMPLES, n_samples)
    keys = np.fromiter((e.emit_sample if causal else e.end_sample for e in events), np.int64, len(events))
    if np.any(np.diff(keys) < 0):
        raise ValueError("the hold keys must not decrease in emission order")
    probs = np.fromiter((e.prob for e in events), np.float32, len(events))
    last = np.searchsorted(keys, ends, side="right") - 1
    out = np.zeros(n_frames, np.float32)
    seen = last >= 0
    out[seen] = probs[last[seen]]
    return out


def buffering_delay(events: list[Event]) -> int:
    """Return the largest emit_sample - end_sample in samples, 0 for no events."""
    return max((e.emit_sample - e.end_sample for e in events), default=0)
