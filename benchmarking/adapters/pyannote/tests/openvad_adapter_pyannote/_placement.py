# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""pyannote's placement on the 10 ms grid through the driver's own stream loop and hold: no model, no weights."""

import numpy as np
import pytest
from openvad_bench_driver import hold, stream_file

from openvad_adapter_pyannote._placement import pairs


SAMPLE_RATE = 16_000
SCALE = 4096  # (i + 1) / SCALE is exact in float32, so a placed frame's index comes back by rounding
LENGTHS = [*range(1, 3001), *np.random.default_rng(0).integers(3001, 200_000, 20).tolist()]


def model_frames(n: int) -> int:
    """More frames than any file needs: the model also returns frames that describe padding only."""
    return n // 270 + 4


class Ramp:
    """The adapter's push and flush with the model replaced by probabilities that spell their own frame index."""

    def reset(self, sample_rate):
        self.n = 0

    def push(self, chunk):
        self.n += len(chunk)
        return []

    def flush(self):
        return pairs(self.n, ((np.arange(model_frames(self.n)) + 1) / SCALE)[:, None])  # (frames, 1), as Inference's


def placed(n: int, grid_frames: int) -> np.ndarray:
    """The model frame the driver's hold gives each grid frame, -1 for none."""
    events = stream_file(Ramp(), np.zeros(n, np.float32), SAMPLE_RATE, None, False)
    return np.rint(hold(events, n, grid_frames, causal=False) * SCALE).astype(int) - 1


def nearest(n: int, grid_frames: int) -> np.ndarray:
    """The model frame whose receptive-field middle, 270 i + 495.5 (where pyannote stamps it), is nearest each one."""
    g = np.arange(grid_frames)
    centre = (160 * g + np.minimum(160 * (g + 1), n)) / 2
    middle = 270 * np.arange(model_frames(n)) + 495.5
    return np.abs(middle[None, :] - centre[:, None]).argmin(axis=1)


def test_every_full_grid_frame_gets_the_frame_nearest_its_centre():
    """Only the short last grid frame of a file can differ: its centre is not the middle of a whole 10 ms frame."""
    bad = []
    for n in LENGTHS:
        for m in sorted({round(n / 160), -(-n // 160)} - {0}):
            full = np.arange(m) < n // 160  # the grid frames of exactly 160 samples
            if not np.array_equal(placed(n, m)[full], nearest(n, m)[full]):
                bad.append((n, m))
    assert bad == []


def test_frames_that_serve_no_grid_end_inside_the_file_are_dropped():
    """Frame i serves the grid ends in (270 i + 440, 270 i + 710]; the first frame is always kept."""
    for n in LENGTHS:
        kept = max(1, sum(270 * i + 440 < n for i in range(model_frames(n))))
        assert len(pairs(n, np.zeros((model_frames(n), 1)))) == kept, n


@pytest.mark.parametrize(
    ("n", "ends"),
    [
        (1, [1]),
        (100, [100]),
        (710, [710]),
        (711, [710, 711]),
        (2000, [710, 980, 1250, 1520, 1790, 2000]),
        (160_000, [270 * i + 710 for i in range(591)]),
    ],
)
def test_end_samples_are_270_i_plus_710_clipped_to_the_file(n, ends):
    got = pairs(n, np.zeros((model_frames(n), 1)))
    assert [end for end, _ in got] == [min(n, end) for end in ends]


def test_too_few_model_frames_raise():
    with pytest.raises(RuntimeError, match="returned 5 frames for 2000 samples, expected at least 6"):
        pairs(2000, np.zeros((5, 1)))
