# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

from itertools import pairwise

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from openvad_train.dataset.labels import apply_gap_rule, rasterise, speech_ratio


PROPERTY = settings(derandomize=True, database=None, deadline=None, max_examples=500)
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


def test_gap_shorter_than_g_is_speech():
    assert apply_gap_rule([(100, 300), (450, 600)], 200) == [(100, 600)]


def test_gap_of_exactly_g_is_non_speech():
    assert apply_gap_rule([(100, 300), (500, 600)], 200) == [(100, 300), (500, 600)]


def test_gap_rule_sorts_and_merges_overlaps():
    assert apply_gap_rule([(500, 600), (100, 400), (300, 450)], 0) == [(100, 450), (500, 600)]


def test_gap_rule_drops_empty_intervals_and_accepts_empty_input():
    assert apply_gap_rule([(100, 100), (300, 200)], 200) == []
    assert apply_gap_rule([], 200) == []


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


def test_mask_wins_and_any_overlap_masks():
    y = rasterise([(0, 500)], [(25, 26)], 8000)
    assert y[2] == 2
    assert y[1] == 1


def test_tie_is_non_speech():
    assert rasterise([(5, 10)], [], 320)[0] == 0
    assert rasterise([(4, 10)], [], 320)[0] == 1


def test_shift_moves_labels():
    assert rasterise([(100, 200)], [], 8000, shift_ms=30)[12] == 0
    assert rasterise([(100, 200)], [], 8000, shift_ms=30)[13] == 1


def test_shift_moves_masks_too():
    y = rasterise([], [(100, 110)], 8000, shift_ms=30)
    assert y[12] == 0
    assert y[13] == 2
    assert y[14] == 0


def test_empty_input_is_all_non_speech():
    y = rasterise([], [], 8000)
    assert y.dtype == np.uint8
    assert len(y) == 50
    assert not y.any()


def test_unsorted_and_overlapping_intervals_are_a_union():
    # Overlap must not double count: (0, 6) then (3, 9) covers 9 ms of frame 0.
    assert rasterise([(3, 9), (0, 6)], [], 320)[0] == 1
    # Two 3 ms intervals overlapping fully still cover only 3 ms: a tie, non-speech.
    assert rasterise([(0, 3), (0, 3)], [], 320)[0] == 0


def test_intervals_are_clipped_not_rejected():
    y = rasterise([(-100, 20), (480, 900)], [(-50, -10), (700, 800)], 8000)
    assert len(y) == 50
    assert list(y[:3]) == [1, 1, 0]
    assert list(y[47:]) == [0, 1, 1]
    assert 2 not in y


def test_shift_pushes_interval_out_of_range():
    assert not rasterise([(0, 100)], [], 8000, shift_ms=-200).any()
    assert not rasterise([(0, 100)], [], 8000, shift_ms=900).any()


# 16081 samples are 1005.06 ms (whole ms: 100 frames) but 100.5 frames, which rounds to 101; ties round to even.
@pytest.mark.parametrize("n_samples", [0, 80, 240, 400, 7936, 8064, 16080, 16081, 16240, 176081, 226961])
def test_length_is_pythons_round_including_half_way_ties(n_samples):
    assert len(rasterise([], [], n_samples)) == round(n_samples / 160)


def test_sub_ms_tail_decides_the_last_partial_frame():
    # Both clips have 102 frames; the last covers ms 1010..1020 but audio ends at ceil(n / 16).
    # n=16240 ends at 1015 ms: 5 ms of speech is a tie, non-speech. n=16241 ends at 1016 ms: 6 ms.
    assert rasterise([(0, 5000)], [], 16240)[-1] == 0
    assert rasterise([(0, 5000)], [], 16241)[-1] == 1


def test_interval_past_duration_does_not_cover_the_rounded_up_tail():
    # 496 ms rounds up to 50 frames; ms 496..500 is not audio and must not count.
    assert rasterise([(496, 600)], [], 7936)[49] == 0
    assert rasterise([(490, 600)], [], 7936)[49] == 1


@PROPERTY
@given(INTERVALS, INTERVALS, N_SAMPLES, st.integers(-20, 20))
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


def test_speech_ratio_uses_the_union():
    assert speech_ratio([(0, 100), (50, 150), (400, 500)], 1000) == pytest.approx(0.25)


def test_speech_ratio_clips_and_handles_empty():
    assert speech_ratio([(-50, 50), (950, 2000)], 1000) == pytest.approx(0.1)
    assert speech_ratio([], 1000) == 0.0
    assert speech_ratio([], 0) == 0.0


@PROPERTY
@given(INTERVALS, st.integers(1, 40))
def test_speech_ratio_is_the_covered_share_of_the_clip(words, duration_ms):
    assert speech_ratio(words, duration_ms) == sum(covers(words, ms) for ms in range(duration_ms)) / duration_ms
