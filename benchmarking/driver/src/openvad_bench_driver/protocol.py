# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The detector protocol every adapter implements, and the driver's event record."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np


Pair = tuple[int, float]


class Detector(Protocol):
    """What an adapter returns from `make_detector`: one stream at a time, one thread."""

    def reset(self, sample_rate: int) -> None:
        """Start a new file with fresh state."""
        ...

    def push(self, chunk: np.ndarray) -> list[Pair]:
        """Take one float32 mono chunk and return the (end_sample, prob) pairs that became ready.

        The chunk is read-only; an adapter must not modify it (copy first if a framework needs a writable array).
        """
        ...

    def flush(self) -> list[Pair]:
        """End of file: return what is still buffered, if anything."""
        ...

    def meta(self) -> dict:
        """The system's static facts (see REQUIRED_META in run.py)."""
        ...


@dataclass(frozen=True)
class Event:
    """A pair stamped with the number of samples pushed when it was returned."""

    emit_sample: int
    end_sample: int
    prob: float


class PairError(ValueError):
    """A detector returned a pair that breaks the driver's rules."""
