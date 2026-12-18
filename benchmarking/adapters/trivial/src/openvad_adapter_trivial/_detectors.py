# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The two trivial detectors. Both emit one pair per 160-sample hop at end_sample = 160 * k, whatever the chunk size.

`AllSpeech` scores every hop 1.0; `RmsEnergy` scores the level of the last 320 samples (the partial window at the
start of a file). A tail shorter than 10 ms is dropped; the causal hold carries the last value over it.
"""

import numpy as np

from ._rms import HOP, WINDOW, probability


SAMPLE_RATE = 16_000
VERSION = "1"  # system.toml


def _check_rate(sample_rate: int) -> None:
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"the trivial adapter needs 16 kHz audio, got {sample_rate}")


def _ends(before: int, after: int) -> range:
    """The ends of the hops that the samples from `before` to `after` complete."""
    return range((before // HOP + 1) * HOP, after + 1, HOP)


def _meta(system: str, native_window_samples: int = HOP) -> dict:
    return {
        "system": system,
        "version": VERSION,
        "weights_sha256": "none",
        "runtime": f"numpy {np.__version__}",
        "causal": True,
        "lookahead_ms": 0.0,
        "default_threshold": 0.5,
        "native_window_samples": native_window_samples,
    }


class AllSpeech:
    """A constant 1.0 per hop: the ceiling of P_FA and the floor of P_miss."""

    def __init__(self, system: str) -> None:
        self._system = system
        self.reset(SAMPLE_RATE)

    def reset(self, sample_rate: int) -> None:
        _check_rate(sample_rate)
        self._seen = 0

    def push(self, chunk: np.ndarray) -> list[tuple[int, float]]:
        before, self._seen = self._seen, self._seen + len(chunk)
        return [(end, 1.0) for end in _ends(before, self._seen)]

    def flush(self) -> list[tuple[int, float]]:
        return []

    def meta(self) -> dict:
        return {**_meta(self._system), "constant_output": True}


class RmsEnergy:
    """The level of the trailing 20 ms, mapped by `_rms.probability`; keeps only the samples the next pair needs."""

    def __init__(self, system: str) -> None:
        self._system = system
        self.reset(SAMPLE_RATE)

    def reset(self, sample_rate: int) -> None:
        _check_rate(sample_rate)
        self._seen = 0  # samples pushed so far
        self._start = 0  # index of the first sample still held
        self._buffer = np.empty(0, np.float32)  # samples [_start, _seen)

    def push(self, chunk: np.ndarray) -> list[tuple[int, float]]:
        before, self._seen = self._seen, self._seen + len(chunk)
        self._buffer = np.concatenate([self._buffer, chunk])
        pairs = [
            (end, probability(self._buffer[max(end - WINDOW, 0) - self._start : end - self._start]))
            for end in _ends(before, self._seen)
        ]
        keep_from = max((self._seen // HOP + 1) * HOP - WINDOW, 0)  # the window start of the next pair
        self._buffer, self._start = self._buffer[keep_from - self._start :], keep_from
        return pairs

    def flush(self) -> list[tuple[int, float]]:
        return []

    def meta(self) -> dict:
        return {**_meta(self._system, WINDOW), "hop_samples": HOP}
