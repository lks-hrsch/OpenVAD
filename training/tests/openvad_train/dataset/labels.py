# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

from itertools import pairwise

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from openvad_train.dataset.labels import apply_gap_rule, rasterise, speech_ratio
from synthetic_support import PROPERTY


# Around a clip of up to 40 ms: out of range on both sides, unsorted, overlapping, touching, empty and reversed.
INTERVALS = st.lists(
    st.tuples(st.integers(-20, 50), st.integers(-3, 20)).map(lambda w: (w[0], w[0] + w[1])), max_size=4
)
# Often a clip that ends about half way into its last frame, where a single sample can decide the label.
N_SAMPLES = st.integers(0, 640) | st.builds(
    lambda frames, tail: 160 * frames + tail, st.integers(0, 3), st.integers(79, 97)
)


def covers(intervals: list[tuple[int, int]], ms: int) -> bool:
    return any(start <= ms < end for start, end in intervals)


def test_gap_of_exactly_g_is_non_speech():
    assert apply_gap_rule([(100, 300), (500, 600)], 200) == [(100, 300), (500, 600)]


@PROPERTY
@given(INTERVALS, st.integers(0, 20))
def test_the_gap_rule_is_the_union_with_every_gap_shorter_than_g_filled(words, gap_ms):
    filled = {ms for start, end in words for ms in range(start, end)}
    for left, right in pairwise(sorted(filled)):
        if right - left - 1 < gap_ms:
            filled.update(range(left, right))
    merged = apply_gap_rule(words, gap_ms)
    assert {ms for start, end in merged for ms in range(start, end)} == filled
    assert all(start < end for start, end in merged)
    assert all(right[0] - left[1] >= gap_ms for left, right in pairwise(merged))


def test_rasterise_grid():
    y = rasterise([(100, 300)], [], 8000)
    assert y.dtype == np.uint8
    assert len(y) == 50
    assert y[9] == 0
    assert y[10] == 1
    assert y[29] == 1
    assert y[30] == 0


def test_tie_is_non_speech():
    assert rasterise([(5, 10)], [], 320)[0] == 0
    assert rasterise([(4, 10)], [], 320)[0] == 1


@PROPERTY
@given(INTERVALS, INTERVALS, N_SAMPLES, st.integers(-20, 20))
@example([], [], 80, 0)  # half a frame rounds to even: no frame, and in the spec's examples 10 and 12 frames
@example([], [], 1_680, 0)
@example([], [], 1_840, 0)
def test_rasterise_is_its_definition_per_millisecond(speech, mask, n_samples, shift_ms):
    expected = []
    for frame in range(round(n_samples / 160)):
        # A millisecond is audio if a sample lies in it, and it is looked up where it was before the shift.
        audio = [ms - shift_ms for ms in range(10 * frame, 10 * frame + 10) if 16 * ms < n_samples]
        if any(covers(mask, ms) for ms in audio):
            expected.append(2)
        else:
            expected.append(int(sum(covers(speech, ms) for ms in audio) > 5))
    assert rasterise(speech, mask, n_samples, shift_ms).tolist() == expected


@pytest.mark.parametrize(
    ("function", "args"),
    [
        (rasterise, ([(0.0, 100)], [], 16000)),
        (rasterise, ([], [(0, 100.5)], 16000)),
        (rasterise, ([], [], 16000.0)),
        (rasterise, ([], [], 16000, 1.5)),
        (apply_gap_rule, ([(0, 100.0)], 200)),
        (apply_gap_rule, ([], 200.0)),
        (speech_ratio, ([(0.5, 100)], 1000)),
        (speech_ratio, ([], 1000.0)),
    ],
)
def test_floats_are_rejected(function, args):
    with pytest.raises(TypeError, match="expected an integer"):
        function(*args)


def test_speech_ratio_clips_and_handles_empty():
    assert speech_ratio([(-50, 50), (950, 2000)], 1000) == pytest.approx(0.1)
    assert speech_ratio([], 1000) == 0.0
    assert speech_ratio([], 0) == 0.0


@PROPERTY
@given(INTERVALS, st.integers(1, 40))
def test_speech_ratio_is_the_covered_share_of_the_clip(words, duration_ms):
    assert speech_ratio(words, duration_ms) == sum(covers(words, ms) for ms in range(duration_ms)) / duration_ms
