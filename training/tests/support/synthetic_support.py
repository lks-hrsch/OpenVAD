# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Small synthetic signals (tones and chirps), a level meter, word timings and the settings of the property tests that
several dataset test files share."""

import numpy as np
from hypothesis import settings
from scipy import signal


PROPERTY = settings(derandomize=True, database=None, deadline=None, max_examples=500)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def tone(freq: float, n: int = 16000, rate: int = 16000, amplitude: float = 0.5) -> np.ndarray:
    return (amplitude * np.sin(2 * np.pi * freq * np.arange(n) / rate)).astype(np.float32)


def chirp(n: int, f0: float = 100.0, f1: float = 7000.0, rate: int = 16000) -> np.ndarray:
    t = np.arange(n) / rate
    return (0.5 * signal.chirp(t, f0, n / rate, f1)).astype(np.float32)


def words(n: int, length: int = 500, gap: int = 300, first: int = 1000) -> list[tuple[int, int]]:
    """`n` word intervals in ms of `length` each, `gap` apart, the first starting at `first`."""
    return [(first + i * (length + gap), first + i * (length + gap) + length) for i in range(n)]
