# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The ViT's placement on the 10 ms grid through the driver's own stream loop and hold: no model, no weights."""

import numpy as np
import pytest
from openvad_bench_driver import hold, stream_file

from openvad_adapter_librivad_vit._mfcc import frame_count
from openvad_adapter_librivad_vit._placement import pairs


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
        return pairs(self.n, (np.arange(frame_count(self.n)) + 1) / SCALE)


def placed(n: int, grid_frames: int) -> np.ndarray:
    """The MFCC frame the driver's hold gives each grid frame, -1 for none."""
    events = stream_file(Ramp(), np.zeros(n, np.float32), SAMPLE_RATE, None, False)
    return np.rint(hold(events, n, grid_frames, causal=False) * SCALE).astype(int) - 1


def nearest(n: int, grid_frames: int) -> np.ndarray:
    """The MFCC frame whose window [160 i, 160 i + 400) is centred nearest each grid frame's centre (-1: no frame)."""
    frames = frame_count(n)
    if not frames:
        return np.full(grid_frames, -1)
    g = np.arange(grid_frames)
    centre = (160 * g + np.minimum(160 * (g + 1), n)) / 2
    middle = 160 * np.arange(frames) + 200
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
        (399, []),
        (400, [400]),
        (559, [400]),
        (560, [400, 560]),
        (1000, [400, 560, 720, 880]),
        (52_345, range(400, 52_241, 160)),
    ],
)
def test_end_samples_are_the_window_ends(n, ends):
    got = pairs(n, np.zeros(frame_count(n)))
    assert [end for end, _ in got] == list(ends)
