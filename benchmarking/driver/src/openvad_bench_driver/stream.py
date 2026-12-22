# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The chunk loop: cut a file into chunks, push them, stamp and check every returned pair."""

import hashlib
import math

import numpy as np

from .protocol import Detector, Event, Pair, PairError


def chunk_bounds(n_samples: int, chunk_samples: int) -> list[tuple[int, int]]:
    """Return the (offset, length) of every consecutive chunk; the last one may be shorter."""
    if chunk_samples < 1:
        raise ValueError(f"chunk_samples must be at least 1, got {chunk_samples}")
    if n_samples < 0:
        raise ValueError(f"n_samples must not be negative, got {n_samples}")
    return [(offset, min(chunk_samples, n_samples - offset)) for offset in range(0, n_samples, chunk_samples)]


def chunk_digest(audio_sha256: str, bounds: list[tuple[int, int]]) -> str:
    """Return the SHA-256 hex of `audio_sha256`, a newline and one `offset,length` line per chunk."""
    h = hashlib.sha256()
    h.update(audio_sha256.encode("ascii"))
    h.update(b"\n")
    for offset, length in bounds:
        h.update(f"{offset},{length}\n".encode("ascii"))
    return h.hexdigest()


def _event(pair: Pair, emit_sample: int, previous_end: int, causal: bool) -> Event:
    """Check one pair against the driver's rules and return it as an Event, or raise PairError."""
    try:
        end, prob = pair
    except (TypeError, ValueError):
        raise PairError(f"{pair!r} is not an (end_sample, prob) pair") from None
    if isinstance(end, bool) or not isinstance(end, int | np.integer):
        raise PairError(f"end_sample {end!r} is not an integer")
    end = int(end)
    try:
        # float() accepts decisions and strings, and NumPy 1.26 also one-element arrays: refuse them here.
        if np.ndim(prob) or np.asarray(prob).dtype.kind in "bSU":  # bool, bytes or str, 0-d arrays included
            raise TypeError
        prob = float(prob)
    except (TypeError, ValueError, OverflowError, RuntimeError):  # RuntimeError: `__array__` refused
        raise PairError(f"prob {prob!r} at end_sample {end} is not a finite number in [0, 1]") from None
    if not math.isfinite(prob) or not 0.0 <= prob <= 1.0:
        raise PairError(f"prob {prob!r} at end_sample {end} is not a finite number in [0, 1]")
    if end < previous_end:
        raise PairError(f"end_sample {end} is before the previous end_sample {previous_end}")
    if causal and end > emit_sample:
        raise PairError(f"end_sample {end} is past emit_sample {emit_sample}: the pair needs audio not yet pushed")
    return Event(emit_sample, end, prob)


def stream_file(
    detector: Detector, audio: np.ndarray, sample_rate: int, chunk_samples: int | None, causal: bool
) -> list[Event]:
    """Reset the detector, push the file and return every checked pair stamped with its emit_sample."""
    n_samples = len(audio)
    if causal:
        if chunk_samples is None:
            raise ValueError("a causal run needs chunk_samples")
        bounds = chunk_bounds(n_samples, chunk_samples)
    else:
        bounds = chunk_bounds(n_samples, n_samples) if n_samples else []
    detector.reset(sample_rate)
    events: list[Event] = []
    previous_end = 0
    for offset, length in bounds:
        for pair in detector.push(audio[offset : offset + length]):
            events.append(_event(pair, offset + length, previous_end, causal))
            previous_end = events[-1].end_sample
    for pair in detector.flush():
        events.append(_event(pair, n_samples, previous_end, causal))
        previous_end = events[-1].end_sample
    return events
