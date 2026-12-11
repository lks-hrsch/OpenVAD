# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import math

import numpy as np
import pytest

from openvad_bench.metrics import (
    LIBRIVAD_DCF,
    Confusion,
    auc,
    average_precision,
    bg_far,
    competing_miss,
    confusion,
    eer,
    f1,
    min_dcf,
    p_fa,
    p_miss,
    prior,
    roc_counts,
)


def f32(values: list[float]) -> np.ndarray:
    return np.array(values, dtype=np.float32)


def u8(values: list[int]) -> np.ndarray:
    return np.array(values, dtype=np.uint8)


# The textbook case: positives 0.35 and 0.8, negatives 0.1 and 0.4.
T1_SCORES = f32([0.1, 0.4, 0.35, 0.8])
T1_LABELS = u8([0, 0, 1, 1])


def test_roc_counts_hand_computed():
    # Descending: 0.8 (speech), 0.4 (non-speech), 0.35 (speech), 0.1 (non-speech).
    tp, fp = roc_counts(T1_SCORES, T1_LABELS)
    assert tp.tolist() == [1, 1, 2, 2]
    assert fp.tolist() == [0, 1, 1, 2]


def test_roc_counts_merge_tied_scores_into_one_point():
    tp, fp = roc_counts(f32([0.9, 0.5, 0.5, 0.1]), u8([1, 1, 0, 0]))
    assert tp.tolist() == [1, 2, 2]
    assert fp.tolist() == [0, 1, 2]


@pytest.mark.parametrize(
    ("scores", "labels", "expected"),
    [
        pytest.param(T1_SCORES, T1_LABELS, 0.75, id="textbook: 3 of 4 pairs ordered"),
        pytest.param(f32([0.1, 0.5, 0.5, 0.9]), u8([0, 0, 1, 1]), 0.875, id="a tied pair counts half: (1.5 + 2) / 4"),
        pytest.param(f32([0.5, 0.5, 0.5, 0.5]), u8([0, 1, 0, 1]), 0.5, id="constant scores"),
        pytest.param(f32([0.1, 0.2, 0.8, 0.9]), u8([0, 0, 1, 1]), 1.0, id="separable"),
        pytest.param(f32([0.9, 0.8, 0.2, 0.1]), u8([0, 0, 1, 1]), 0.0, id="inverted"),
        # WebRTC gives 0 or 1: speech scores 1, 0, 1 and non-speech scores 1, 0; (1 + 2/3 - 1/2) / 2 = 7/12.
        pytest.param(f32([1, 1, 0, 0, 1]), u8([1, 0, 0, 1, 1]), 7 / 12, id="binary scores"),
    ],
)
def test_auc_hand_computed(scores, labels, expected):
    assert auc(scores, labels) == pytest.approx(expected, abs=1e-12)


def test_auc_equals_pair_counting_on_tied_random_scores():
    rng = np.random.default_rng(1)
    scores = (rng.integers(0, 20, 300) / 20).astype(np.float32)
    labels = (rng.random(300) < 0.4).astype(np.uint8)
    speech, other = scores[labels == 1], scores[labels == 0]
    wins = np.sum(speech[:, None] > other[None, :]) + 0.5 * np.sum(speech[:, None] == other[None, :])
    assert auc(scores, labels) == pytest.approx(wins / (speech.size * other.size), abs=1e-12)


@pytest.mark.parametrize(
    ("scores", "labels", "expected"),
    [
        # Order 1 0 1 0 1: precision 1, 1/2, 2/3, 1/2, 3/5 at recall 1/3, 1/3, 2/3, 2/3, 1: (1 + 2/3 + 3/5) / 3.
        pytest.param(f32([0.9, 0.8, 0.7, 0.6, 0.5]), u8([1, 0, 1, 0, 1]), 34 / 45, id="interleaved"),
        # 0.9 is speech; 0.5 is one speech and one non-speech frame, one operating point: 1/2 * 1 + 1/2 * 2/3.
        pytest.param(f32([0.5, 0.5, 0.9, 0.1]), u8([1, 0, 1, 0]), 5 / 6, id="tied block is one point"),
        pytest.param(f32([0.1, 0.2, 0.8, 0.9]), u8([0, 0, 1, 1]), 1.0, id="separable"),
    ],
)
def test_average_precision_hand_computed(scores, labels, expected):
    assert average_precision(scores, labels) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    ("scores", "labels", "expected"),
    [
        pytest.param(f32([0.1, 0.2, 0.8, 0.9]), u8([0, 0, 1, 1]), 0.0, id="separable"),
        pytest.param(f32([0.9, 0.8, 0.1, 0.2]), u8([0, 0, 1, 1]), 1.0, id="inverted"),
        pytest.param(T1_SCORES, T1_LABELS, 0.5, id="textbook: the point (0.5, 0.5) is an operating point"),
        # Order 1 1 0 1: P_miss 2/3, 1/3, 1/3, 0 and P_FA 0, 0, 1, 1. The polyline runs (0, 1/3) to (1, 1/3) and meets
        # P_miss == P_FA between operating points, at 1/3.
        pytest.param(f32([0.9, 0.8, 0.7, 0.6]), u8([1, 1, 0, 1]), 1 / 3, id="crossing between operating points"),
        # The tied block 0.5 (one speech, one non-speech) joins (P_FA 0, P_miss 1/2) to (1/2, 0); the crossing is 1/4.
        pytest.param(f32([0.9, 0.5, 0.5, 0.1]), u8([1, 1, 0, 0]), 0.25, id="crossing inside a tied block"),
        pytest.param(f32([0.5, 0.5, 0.5, 0.5]), u8([0, 1, 0, 1]), 0.5, id="constant scores"),
    ],
)
def test_eer_hand_computed(scores, labels, expected):
    assert eer(scores, labels) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    ("p_target", "c_miss", "c_fa", "expected"),
    [
        # Cost 0.5 * (P_miss + P_FA) at (1, 0), (1/2, 0), (1/2, 1/2), (0, 1/2), (0, 1): minimum 0.25.
        pytest.param(0.5, 1.0, 1.0, 0.25, id="equal costs"),
        # 0.4 * P_miss + 0.8 * P_FA at the same points: 0.4, 0.2, 0.6, 0.4, 0.8.
        pytest.param(0.2, 2.0, 1.0, 0.2, id="p_target 0.2, c_miss 2"),
        # 0.1 * P_miss + 0.99 * P_FA: 0.1, 0.05, 0.545, 0.495, 0.99.
        pytest.param(*LIBRIVAD_DCF.values(), 0.05, id="LibriVAD parameters"),
    ],
)
def test_min_dcf_hand_computed(p_target, c_miss, c_fa, expected):
    assert min_dcf(T1_SCORES, T1_LABELS, p_target, c_miss, c_fa) == pytest.approx(expected, abs=1e-12)


def test_min_dcf_is_the_always_reject_cost_when_the_scores_are_inverted():
    # Every threshold costs more than rejecting everything, which costs c_miss * p_target = 0.1.
    assert min_dcf(f32([0.2, 0.8]), u8([1, 0]), **LIBRIVAD_DCF) == pytest.approx(0.1, abs=1e-12)


def test_librivad_dcf_parameters():
    # arXiv 2512.17281v1, section 3.3, equation 3: C_miss = 10, C_FA = 1, P_target = 0.01.
    assert LIBRIVAD_DCF == {"p_target": 0.01, "c_miss": 10.0, "c_fa": 1.0}


@pytest.mark.parametrize(
    "labels",
    [u8([0, 0, 0]), u8([1, 1, 1]), u8([2, 2, 2]), u8([])],
    ids=["no speech", "no non-speech", "all masked", "empty"],
)
def test_threshold_free_metrics_are_nan_without_both_classes(labels):
    scores = f32([0.2, 0.5, 0.8][: labels.size])
    assert math.isnan(auc(scores, labels))
    assert math.isnan(average_precision(scores, labels))
    assert math.isnan(eer(scores, labels))
    assert math.isnan(min_dcf(scores, labels, **LIBRIVAD_DCF))


def test_masked_frames_change_no_metric():
    scores = np.concatenate([T1_SCORES, f32([0.0, 1.0, 0.35, 0.5])])
    labels = np.concatenate([T1_LABELS, u8([2, 2, 2, 2])])
    assert auc(scores, labels) == auc(T1_SCORES, T1_LABELS)
    assert average_precision(scores, labels) == average_precision(T1_SCORES, T1_LABELS)
    assert eer(scores, labels) == eer(T1_SCORES, T1_LABELS)
    assert min_dcf(scores, labels, **LIBRIVAD_DCF) == min_dcf(T1_SCORES, T1_LABELS, **LIBRIVAD_DCF)
    assert confusion(scores, labels, 0.5) == confusion(T1_SCORES, T1_LABELS, 0.5)


def test_confusion_hand_computed():
    # 0.9 and 0.5 are speech called speech, 0.4 is speech missed, 0.5 is non-speech called speech, 0.1 is non-speech
    # rejected; the last frame is masked.
    scores = f32([0.9, 0.5, 0.4, 0.5, 0.1, 0.7])
    labels = u8([1, 1, 1, 0, 0, 2])
    c = confusion(scores, labels, 0.5)
    assert c == Confusion(tp=2, fp=1, tn=1, fn=1)
    assert p_miss(c) == pytest.approx(1 / 3)
    assert p_fa(c) == pytest.approx(1 / 2)
    assert f1(c) == pytest.approx(2 / 3)  # 2 * 2 / (2 * 2 + 1 + 1)
    assert prior(c) == pytest.approx(3 / 5)


def test_threshold_is_inclusive_in_the_scores_dtype():
    # float32(0.35) is below the float64 0.35, so only a comparison in the scores' dtype puts the first frame at the
    # threshold. 0.5 would not tell the two apart.
    labels = u8([1, 1, 0])
    expected = Confusion(tp=1, fp=1, tn=0, fn=1)
    assert confusion(f32([0.35, 0.34, 0.36]), labels, 0.35) == expected
    assert confusion(np.array([0.35, 0.34, 0.36]), labels, 0.35) == expected


def test_ratios_are_nan_for_an_empty_class():
    only_speech = confusion(f32([0.9, 0.1]), u8([1, 1]), 0.5)
    only_other = confusion(f32([0.9, 0.1]), u8([0, 0]), 0.5)
    nothing = confusion(f32([]), u8([]), 0.5)
    assert math.isnan(p_fa(only_speech))
    assert math.isnan(p_miss(only_other))
    assert math.isnan(f1(only_other))
    assert prior(only_other) == 0.0
    assert math.isnan(prior(nothing))


def test_f1_is_zero_when_no_speech_is_found():
    assert f1(confusion(f32([0.1, 0.2, 0.3]), u8([1, 1, 0]), 0.5)) == 0.0


def test_confusion_adds_and_builds_from_a_vector():
    assert Confusion(1, 2, 3, 4) + Confusion(10, 20, 30, 40) == Confusion(11, 22, 33, 44)
    assert Confusion.from_vector(np.array([1.0, 2.0, 3.0, 4.0])) == Confusion(1, 2, 3, 4)


# Frames 0 and 1 are background-talker silence (0.9 is a false alarm), 2 and 3 are overlap speech (0.3 is a miss),
# frame 4 is silence outside a competing segment and frame 5 is masked inside one.
BG_SCORES = f32([0.9, 0.2, 0.8, 0.3, 0.7, 0.6])
BG_LABELS = u8([0, 0, 1, 1, 0, 2])
BG_COMPETING = np.array([True, True, True, True, False, True])


def test_bg_far_counts_only_competing_silence():
    c = bg_far(BG_SCORES, BG_LABELS, BG_COMPETING, 0.5)
    assert c == Confusion(tp=0, fp=1, tn=1, fn=0)
    assert p_fa(c) == 0.5


def test_competing_miss_counts_only_overlap_speech():
    c = competing_miss(BG_SCORES, BG_LABELS, BG_COMPETING, 0.5)
    assert c == Confusion(tp=1, fp=0, tn=0, fn=1)
    assert p_miss(c) == 0.5


@pytest.mark.parametrize("restricted", [bg_far, competing_miss])
@pytest.mark.parametrize("dtype", [np.uint8, np.int64])
def test_a_competing_array_that_is_not_bool_is_an_error(restricted, dtype):
    with pytest.raises(TypeError, match="competing must be bool"):
        restricted(BG_SCORES, BG_LABELS, BG_COMPETING.astype(dtype), 0.5)


@pytest.mark.parametrize(
    ("threshold", "error"),
    [
        (math.nan, ValueError),
        (math.inf, ValueError),
        (-math.inf, ValueError),
        (None, TypeError),
        ("0.5", TypeError),
    ],
)
def test_confusion_needs_a_finite_threshold(threshold, error):
    with pytest.raises(error):
        confusion(BG_SCORES, BG_LABELS, threshold)


@pytest.mark.parametrize(("threshold", "error"), [(math.nan, ValueError), (None, TypeError)])
@pytest.mark.parametrize("restricted", [bg_far, competing_miss])
def test_restricted_counts_need_a_finite_threshold(restricted, threshold, error):
    with pytest.raises(error):
        restricted(BG_SCORES, BG_LABELS, BG_COMPETING, threshold)


@pytest.mark.parametrize("restricted", [bg_far, competing_miss])
def test_restricted_counts_check_the_excluded_frames_too(restricted):
    # Frame 4 is silence outside a competing segment, so neither restriction counts it.
    scores, labels = BG_SCORES.copy(), BG_LABELS.copy()
    scores[4] = math.nan
    with pytest.raises(ValueError, match="NaN"):
        restricted(scores, BG_LABELS, BG_COMPETING, 0.5)
    labels[4] = 3
    with pytest.raises(ValueError, match="labels must be 0, 1 or 2"):
        restricted(BG_SCORES, labels, BG_COMPETING, 0.5)


@pytest.mark.parametrize("bad", [math.inf, -math.inf])
def test_infinite_scores_are_an_error(bad):
    with pytest.raises(ValueError, match="NaN or infinity"):
        auc(f32([0.1, bad, 0.8]), u8([0, 1, 1]))


def test_labels_other_than_uint8_0_1_2_are_an_error():
    with pytest.raises(ValueError, match="labels must be 0, 1 or 2, got 3"):
        confusion(f32([0.9, 0.1]), u8([3, 0]), 0.5)
    with pytest.raises(TypeError, match="labels must be uint8, got int64"):
        confusion(f32([0.9, 0.1]), np.array([1, 0]), 0.5)


def test_nan_scores_are_an_error_and_not_ranked_last():
    with pytest.raises(ValueError, match="NaN"):
        auc(f32([0.1, math.nan, 0.8]), u8([0, 1, 1]))


def test_inputs_are_checked():
    with pytest.raises(ValueError, match="equal shape"):
        auc(f32([0.1, 0.2]), u8([0, 1, 1]))
    with pytest.raises(TypeError, match="floating point"):
        confusion(np.array([0, 1]), u8([0, 1]), 0.5)


@pytest.mark.parametrize("value", [0.0, 0.5, 1.0])
def test_constant_scores_are_chance_for_any_prior(value):
    # one operating point: AUC and EER are chance, AP is the prior (not 0.5), min DCF is the always-reject cost
    scores, labels = f32([value] * 10), u8([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])  # prior 0.3
    assert auc(scores, labels) == pytest.approx(0.5, abs=1e-12)
    assert average_precision(scores, labels) == pytest.approx(0.3, abs=1e-12)
    assert eer(scores, labels) == pytest.approx(0.5, abs=1e-12)
    assert min_dcf(scores, labels, **LIBRIVAD_DCF) == pytest.approx(0.1, abs=1e-12)  # min(10 * 0.01, 0.99)


def test_constant_scores_at_the_default_threshold():
    labels = u8([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    everything = confusion(f32([1.0] * 10), labels, 0.5)
    assert (p_miss(everything), p_fa(everything)) == (0.0, 1.0)
    assert f1(everything) == pytest.approx(6 / 13)
    nothing = confusion(f32([0.0] * 10), labels, 0.5)
    assert (p_miss(nothing), p_fa(nothing), f1(nothing)) == (1.0, 0.0, 0.0)
