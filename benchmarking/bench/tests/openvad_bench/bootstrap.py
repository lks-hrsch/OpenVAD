# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import math
import tracemalloc

import numpy as np
import pytest

from openvad_bench import metrics
from openvad_bench.bootstrap import (
    BINS,
    bin_index,
    bootstrap,
    hist_roc_counts,
    unit_confusions,
    unit_hists,
)
from openvad_bench.metrics import LIBRIVAD_DCF, Confusion, p_miss


def f32(values: list[float]) -> np.ndarray:
    return np.array(values, dtype=np.float32)


def u8(values: list[int]) -> np.ndarray:
    return np.array(values, dtype=np.uint8)


def hist_statistics(v: np.ndarray) -> dict[str, float]:
    tp, fp = hist_roc_counts(v)
    return {
        "auc": metrics.auc_from_counts(tp, fp),
        "ap": metrics.ap_from_counts(tp, fp),
        "eer": metrics.eer_from_counts(tp, fp),
        "min_dcf": metrics.min_dcf_from_counts(tp, fp, **LIBRIVAD_DCF),
    }


def exact_statistics(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    return {
        "auc": metrics.auc(scores, labels),
        "ap": metrics.average_precision(scores, labels),
        "eer": metrics.eer(scores, labels),
        "min_dcf": metrics.min_dcf(scores, labels, **LIBRIVAD_DCF),
    }


def saturating_frames(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Scores of an over-confident model: logits of sd 6 around -6 and +6, so about 1% of them are exactly 1.0."""
    rng = np.random.default_rng(seed)
    labels = (rng.random(n) < 0.4).astype(np.uint8)
    logit = np.where(labels == 1, rng.normal(6, 6, n), rng.normal(-6, 6, n))
    return (1 / (1 + np.exp(-np.clip(logit, -60, 60)))).astype(np.float32), labels


def test_bin_index_extremes():
    assert bin_index(f32([0.0, 1e-30, 0.5, 1.0])).tolist() == [0, 0, BINS // 2, BINS - 1]


def test_bin_index_is_monotone_and_separates_saturated_scores():
    below_one = np.float32(1) - np.float32(2.0) ** -np.arange(1, 25, dtype=np.float32)
    grid = np.unique(np.concatenate([np.linspace(0, 1, 100_001, dtype=np.float32), below_one]))
    assert np.all(np.diff(bin_index(grid)) >= 0)
    # 1 - 2^-24, 1 - 2^-23 and 1 - 2^-22 are neighbouring float32 values below 1.0; none shares a bin with another.
    assert len(set(bin_index(f32([1 - 2.0**-24, 1 - 2.0**-23, 1 - 2.0**-22, 1.0])).tolist())) == 4


def test_bin_index_rejects_scores_outside_the_unit_interval():
    for bad in (-0.1, 1.5, math.nan):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            bin_index(f32([0.5, bad]))


def test_unit_hists_split_classes_and_drop_masked_frames():
    # Unit 0: a non-speech frame at 0.1 and a speech frame at 0.9. Unit 1: a masked frame, a speech frame at 0.5.
    hists = unit_hists(np.array([0, 0, 1, 1]), f32([0.1, 0.9, 0.9, 0.5]), u8([0, 1, 2, 1]), n_units=2)
    assert hists.shape == (2, 2 * BINS)
    assert hists.sum(axis=1).tolist() == [2, 1]
    low, mid, high = (int(i) for i in bin_index(f32([0.1, 0.5, 0.9])))
    assert hists[0, BINS + low] == 1
    assert hists[0, high] == 1
    assert hists[1, mid] == 1


def test_unit_hists_reject_scores_outside_the_unit_interval():
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            unit_hists(np.array([0, 0]), f32([0.5, bad]), u8([0, 1]), n_units=1)


def test_unit_hists_reject_scores_that_are_not_floating_point_or_hold_nan():
    unit, labels = np.zeros(2, dtype=np.int64), u8([0, 1])
    for bad in (u8([0, 1]), np.array([False, True])):
        with pytest.raises(TypeError, match="floating point"):
            unit_hists(unit, bad, labels, n_units=1)
    with pytest.raises(ValueError, match="NaN"):
        unit_hists(unit, f32([0.5, math.nan]), labels, n_units=1)


def test_unit_hists_where_restricts_frames():
    where = np.array([True, False, True, True])
    hists = unit_hists(np.array([0, 0, 1, 1]), f32([0.1, 0.9, 0.9, 0.5]), u8([0, 1, 1, 1]), n_units=2, where=where)
    assert hists.sum(axis=1).tolist() == [1, 2]


def test_histogram_statistics_equal_the_exact_ones_when_scores_are_apart():
    scores, labels = f32([0.1, 0.4, 0.35, 0.8]), u8([0, 0, 1, 1])
    v = unit_hists(np.zeros(4, dtype=np.int64), scores, labels, n_units=1).sum(axis=0)
    assert hist_statistics(v) == pytest.approx(exact_statistics(scores, labels), abs=1e-12)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_binned_statistics_stay_close_to_the_exact_ones_on_saturating_scores(seed):
    scores, labels = saturating_frames(200_000, seed)
    assert np.mean(scores == 1.0) > 0.005  # the saturation is really there
    v = unit_hists(np.zeros(scores.size, dtype=np.int64), scores, labels, n_units=1).sum(axis=0)
    binned, exact = hist_statistics(v), exact_statistics(scores, labels)
    speech, other = v[:BINS], v[BINS:]
    # A pair in one bin is counted as a tie (1/2) instead of 0 or 1, so the AUC cannot be off by more than this.
    same_bin_pairs = float(np.sum(speech * other)) / (speech.sum() * other.sum())
    assert abs(binned["auc"] - exact["auc"]) <= 0.5 * same_bin_pairs
    assert abs(binned["auc"] - exact["auc"]) < 1e-4
    assert abs(binned["eer"] - exact["eer"]) < 1e-3
    assert abs(binned["ap"] - exact["ap"]) < 3e-3
    # The binned operating points are a subset of the exact ones, so the binned minimum cannot be lower.
    assert exact["min_dcf"] - 1e-12 <= binned["min_dcf"] < exact["min_dcf"] + 1e-3


def test_unit_confusions_match_confusion():
    rng = np.random.default_rng(3)
    unit = rng.integers(0, 4, 500)
    scores = rng.random(500).astype(np.float32)
    labels = rng.integers(0, 3, 500).astype(np.uint8)
    counts = unit_confusions(unit, scores, labels, 0.5, n_units=4)
    for u in range(4):
        expected = metrics.confusion(scores[unit == u], labels[unit == u], 0.5)
        assert Confusion.from_vector(counts[u]) == expected
    assert Confusion.from_vector(counts.sum(axis=0)) == metrics.confusion(scores, labels, 0.5)


def test_unit_confusions_use_the_inclusive_float32_threshold():
    counts = unit_confusions(np.zeros(3, dtype=np.int64), f32([0.35, 0.34, 0.36]), u8([1, 1, 0]), 0.35, n_units=1)
    assert Confusion.from_vector(counts[0]) == Confusion(tp=1, fp=1, tn=0, fn=1)


def test_unit_confusions_where_selects_background_frames():
    labels = u8([0, 0, 1, 1, 0, 2])
    competing = np.array([True, True, True, True, False, True])
    counts = unit_confusions(
        np.zeros(6, dtype=np.int64),
        f32([0.9, 0.2, 0.8, 0.3, 0.7, 0.6]),
        labels,
        0.5,
        n_units=1,
        where=metrics.bg_mask(labels, competing),
    )
    assert Confusion.from_vector(counts[0]) == Confusion(tp=0, fp=1, tn=1, fn=0)


def test_unit_counts_reject_a_where_that_is_not_bool():
    unit, scores, labels = np.zeros(2, dtype=np.int64), f32([0.9, 0.1]), u8([0, 1])
    with pytest.raises(TypeError, match="where must be bool, got uint8"):
        unit_hists(unit, scores, labels, n_units=1, where=u8([1, 0]))
    with pytest.raises(TypeError, match="where must be bool, got uint8"):
        unit_confusions(unit, scores, labels, 0.5, n_units=1, where=u8([1, 0]))


def test_unit_confusions_reject_nan_scores():
    with pytest.raises(ValueError, match="NaN"):
        unit_confusions(np.zeros(2, dtype=np.int64), f32([0.5, math.nan]), u8([0, 1]), 0.5, n_units=1)


def test_unit_confusions_reject_integer_scores():
    with pytest.raises(TypeError, match="floating point"):
        unit_confusions(np.zeros(2, dtype=np.int64), u8([0, 1]), u8([0, 1]), 0.5, n_units=1)


@pytest.mark.parametrize(("threshold", "error"), [(math.nan, ValueError), (None, TypeError)])
def test_unit_confusions_need_a_finite_threshold(threshold, error):
    with pytest.raises(error):
        unit_confusions(np.zeros(2, dtype=np.int64), f32([0.9, 0.1]), u8([0, 1]), threshold, n_units=1)


def test_unit_counts_reject_a_label_beyond_the_mask():
    unit, scores, labels = np.zeros(2, dtype=np.int64), f32([0.9, 0.1]), u8([3, 0])
    with pytest.raises(ValueError, match="labels must be 0, 1 or 2"):
        unit_hists(unit, scores, labels, n_units=1)
    with pytest.raises(ValueError, match="labels must be 0, 1 or 2"):
        unit_confusions(unit, scores, labels, 0.5, n_units=1)


def test_unit_counts_check_the_excluded_frames_too():
    unit, where = np.zeros(2, dtype=np.int64), np.array([True, False])
    nan_on_masked = f32([0.9, math.nan]), u8([0, 2]), None
    label_3_outside_where = f32([0.9, 0.1]), u8([0, 3]), where
    for (scores, labels, kept), message in (
        (nan_on_masked, "NaN"),
        (label_3_outside_where, "labels must be 0, 1 or 2"),
    ):
        with pytest.raises(ValueError, match=message):
            unit_hists(unit, scores, labels, n_units=1, where=kept)
        with pytest.raises(ValueError, match=message):
            unit_confusions(unit, scores, labels, 0.5, n_units=1, where=kept)


def test_unit_counts_reject_a_unit_index_beyond_n_units():
    unit, scores, labels = np.array([0, 2]), f32([0.9, 0.1]), u8([0, 1])
    with pytest.raises(ValueError, match=r"unit index 2 .* n_units=2"):
        unit_hists(unit, scores, labels, n_units=2)
    with pytest.raises(ValueError, match=r"unit index 2 .* n_units=2"):
        unit_confusions(unit, scores, labels, 0.5, n_units=2)


def share_of_first_column(v: np.ndarray) -> float:
    return float(v[0] / v.sum())


def test_bootstrap_matches_a_manual_percentile_bootstrap():
    rng = np.random.default_rng(5)
    counts = rng.integers(1, 50, size=(7, 4)).astype(np.float64)

    def statistic(v: np.ndarray) -> float:
        return p_miss(Confusion.from_vector(v))

    draws = np.random.default_rng(11)
    manual = [statistic(counts[draws.integers(0, 7, size=7)].sum(axis=0)) for _ in range(150)]
    expected = tuple(float(x) for x in np.percentile(manual, [2.5, 97.5]))
    point = statistic(counts.sum(axis=0))
    assert bootstrap(counts, statistic, point, resamples=150, seed=11) == expected


def test_bootstrap_is_seeded():
    counts = np.random.default_rng(6).integers(1, 50, size=(20, 4)).astype(np.float64)
    point = share_of_first_column(counts.sum(axis=0))
    first = bootstrap(counts, share_of_first_column, point, resamples=200, seed=1)
    assert bootstrap(counts, share_of_first_column, point, resamples=200, seed=1) == first
    assert bootstrap(counts, share_of_first_column, point, resamples=200, seed=2) != first


def test_bootstrap_resamples_units_and_not_the_rows_inside_them():
    # Two units of ten speech frames and ten silence frames. Whole units give a speech share of 0, 1/2 or 1 with
    # probability 1/4, 1/2, 1/4, so the interval is (0, 1). Resampling the twenty rows would stay near 1/2.
    counts = np.array([[10.0, 0.0, 0.0, 0.0], [0.0, 0.0, 10.0, 0.0]])
    assert bootstrap(counts, share_of_first_column, 0.5) == (0.0, 1.0)


def test_bootstrap_interval_is_recentred_on_the_exact_point():
    counts = np.random.default_rng(7).integers(1, 50, size=(30, 4)).astype(np.float64)
    point = share_of_first_column(counts.sum(axis=0))
    low, high = bootstrap(counts, share_of_first_column, point, resamples=300)
    low_shifted, high_shifted = bootstrap(counts, share_of_first_column, point + 0.25, resamples=300)
    assert low_shifted == pytest.approx(low + 0.25)
    assert high_shifted == pytest.approx(high + 0.25)


def test_bootstrap_intervals_cover_the_exact_statistics_of_binned_scores():
    rng = np.random.default_rng(8)
    n_units = 60
    sizes = rng.integers(200, 2000, n_units)
    unit = np.repeat(np.arange(n_units), sizes)
    scores, labels = saturating_frames(unit.size, seed=8)
    hists = unit_hists(unit, scores, labels, n_units)
    exact = exact_statistics(scores, labels)
    for name in exact:
        low, high = bootstrap(hists, lambda v, name=name: hist_statistics(v)[name], exact[name], resamples=200)
        assert low <= exact[name] <= high, name
        assert high - low < 0.1


def test_bootstrap_ignores_resamples_without_both_classes():
    # Unit 0 holds speech (one hit, one miss), unit 1 only silence: the resample (1, 1) has no speech and is left out.
    counts = np.array([[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0]])

    def statistic(v: np.ndarray) -> float:
        return p_miss(Confusion.from_vector(v))

    assert bootstrap(counts, statistic, 0.5) == (0.5, 0.5)


def test_bootstrap_with_one_unit_is_the_point_itself():
    counts = np.array([[3.0, 1.0, 5.0, 2.0]])

    def statistic(v: np.ndarray) -> float:
        return p_miss(Confusion.from_vector(v))

    assert bootstrap(counts, statistic, statistic(counts[0]), resamples=20) == (2 / 5, 2 / 5)


def test_bootstrap_of_nothing_is_nan():
    def statistic(v: np.ndarray) -> float:
        return p_miss(Confusion.from_vector(v))

    assert all(math.isnan(x) for x in bootstrap(np.zeros((0, 4)), statistic, float("nan")))
    only_silence = np.array([[0.0, 1.0, 1.0, 0.0]])
    assert all(math.isnan(x) for x in bootstrap(only_silence, statistic, float("nan")))


def test_memory_budget_for_13_500_units():
    # 13,500 units x (2 x 1,024 bins) x 8 bytes = 221,184,000 bytes (211 MiB) for the histogram matrix. Building it
    # may need one more int64 plane (105 MiB) and a bootstrap block 64 x 13,500 x 16 bytes (14 MiB).
    # The bound covers the unit matrix only: the bin_index peak while building scales with the number of frames.
    n_units, frames = 13_500, 40
    rng = np.random.default_rng(9)
    unit = np.repeat(np.arange(n_units), frames)
    labels = rng.integers(0, 2, unit.size).astype(np.uint8)
    scores = rng.random(unit.size).astype(np.float32)
    tracemalloc.start()
    try:
        hists = unit_hists(unit, scores, labels, n_units)
        build_peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.reset_peak()
        bootstrap(hists, lambda v: hist_statistics(v)["auc"], 0.5, resamples=64)
        bootstrap_peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert hists.nbytes == 221_184_000
    assert build_peak < 360 * 2**20
    assert bootstrap_peak < 260 * 2**20
