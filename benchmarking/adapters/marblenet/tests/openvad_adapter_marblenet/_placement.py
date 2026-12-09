# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""MarbleNet's placement on the 10 ms grid through the driver's own stream loop and hold: no model, no weights."""

import numpy as np
import pytest
from openvad_bench_driver import hold, stream_file

from openvad_adapter_marblenet._placement import pairs


SAMPLE_RATE = 16_000
SCALE = 4096  # (i + 1) / SCALE is exact in float32, so a placed frame's index comes back by rounding
LENGTHS = [*range(1, 3001), *np.random.default_rng(0).integers(3001, 200_000, 20).tolist()]


class Ramp:
    """The adapter's push and flush with the model replaced by probabilities that spell their own frame index."""

    def reset(self, sample_rate):
        self.n = 0

    def push(self, chunk):
        self.n += len(chunk)
        return []

    def flush(self):
        return pairs(self.n, (np.arange(self.n // 320 + 1) + 1) / SCALE)  # the model returns n // 320 + 1 frames


def placed(n: int, grid_frames: int) -> np.ndarray:
    """The model frame the driver's hold gives each grid frame, -1 for none."""
    events = stream_file(Ramp(), np.zeros(n, np.float32), SAMPLE_RATE, None, False)
    return np.rint(hold(events, n, grid_frames, causal=False) * SCALE).astype(int) - 1


def nearest(n: int, grid_frames: int) -> np.ndarray:
    """The model frame whose hop middle, 320 i + 160, is nearest each grid frame's centre (NeMo times frame i so)."""
    g = np.arange(grid_frames)
    centre = (160 * g + np.minimum(160 * (g + 1), n)) / 2
    middle = 320 * np.arange(n // 320 + 1) + 160
    return np.abs(middle[None, :] - centre[:, None]).argmin(axis=1)


def test_every_grid_frame_gets_the_frame_nearest_its_centre():
    bad = [
        (n, m)
        for n in LENGTHS
        for m in sorted({round(n / 160), -(-n // 160)} - {0})
        if not np.array_equal(placed(n, m), nearest(n, m))
    ]
    assert bad == []


@pytest.mark.parametrize(
    ("n", "ends"),
    [
        (1, [1]),
        (320, [320]),
        (321, [320, 321]),
        (640, [320, 640]),
        (1000, [320, 640, 960, 1000]),
        (5120, range(320, 5121, 320)),
    ],
)
def test_end_samples_are_the_hop_ends_clipped_to_the_file(n, ends):
    got = pairs(n, np.zeros(n // 320 + 1))
    assert [end for end, _ in got] == list(ends)


def test_too_few_model_frames_raise():
    with pytest.raises(RuntimeError, match="returned 3 frames for 1000 samples, expected at least 4"):
        pairs(1000, np.zeros(3))
