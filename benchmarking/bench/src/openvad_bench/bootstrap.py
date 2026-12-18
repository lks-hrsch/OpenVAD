# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Percentile bootstrap that resamples units, each unit being one row of a count matrix."""

from collections.abc import Callable

import numpy as np

from openvad_bench.metrics import MASKED, _called, _scored


BINS = 1024


LOGIT_LIMIT = 20.0


RESAMPLES = 1000


SEED = 0


BLOCK = 64


def bin_index(scores: np.ndarray) -> np.ndarray:
    """Bin of each score: `BINS` equal-width bins of logit(score) clipped to [-LOGIT_LIMIT, LOGIT_LIMIT]."""
    p = scores.astype(np.float64)
    if not np.all((p >= 0.0) & (p <= 1.0)):  # also false for NaN
        raise ValueError("scores must lie in [0, 1]")
    with np.errstate(divide="ignore"):
        logit = np.log(p) - np.log1p(-p)
    clipped = np.clip(logit, -LOGIT_LIMIT, LOGIT_LIMIT)
    index = ((clipped + LOGIT_LIMIT) * (BINS / (2.0 * LOGIT_LIMIT))).astype(np.int64)
    return np.minimum(index, BINS - 1)


def _kept(labels: np.ndarray, where: np.ndarray | None) -> np.ndarray:
    keep = labels != MASKED
    if where is None:
        return keep
    # an integer 0/1 array would make the mask integer, which indexes frames 0 and 1 instead of selecting frames
    if where.dtype != np.bool_:
        raise TypeError(f"where must be bool, got {where.dtype}")
    return keep & where


def _require_units(unit: np.ndarray, n_units: int) -> None:
    if unit.size and unit.max() >= n_units:
        raise ValueError(f"unit index {unit.max()} out of range for n_units={n_units}")


def unit_hists(
    unit_idx: np.ndarray, scores: np.ndarray, labels: np.ndarray, n_units: int, where: np.ndarray | None = None
) -> np.ndarray:
    """(n_units, 2 * BINS) counts: columns 0..BINS-1 speech frames per score bin, BINS..2*BINS-1 non-speech frames."""
    _scored(scores, labels)  # the excluded frames are checked too
    keep = _kept(labels, where)
    s, speech = _scored(scores[keep], labels[keep])
    _require_units(unit_idx[keep], n_units)
    key = unit_idx[keep].astype(np.int64) * BINS + bin_index(s)
    # shortcut: a dense matrix, 0.8 GB at 50,000 units; use a sparse form beyond that
    hists = np.zeros((n_units, 2 * BINS))
    hists[:, :BINS] = np.bincount(key[speech], minlength=n_units * BINS).reshape(n_units, BINS)
    hists[:, BINS:] = np.bincount(key[~speech], minlength=n_units * BINS).reshape(n_units, BINS)
    return hists


def hist_roc_counts(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`metrics.roc_counts` of a summed histogram vector: cumulative (tp, fp) at every non-empty bin, top bin first."""
    speech, non_speech = v[:BINS][::-1], v[BINS:][::-1]
    keep = (speech + non_speech) > 0
    return np.cumsum(speech)[keep], np.cumsum(non_speech)[keep]


def unit_confusions(
    unit_idx: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float,
    n_units: int,
    where: np.ndarray | None = None,
) -> np.ndarray:
    """(n_units, 4) counts in `Confusion` field order (tp, fp, tn, fn); speech is score >= threshold, as `confusion`."""
    _scored(scores, labels)  # the excluded frames are checked too
    keep = _kept(labels, where)
    s, speech = _scored(scores[keep], labels[keep])
    unit = unit_idx[keep]
    _require_units(unit, n_units)
    called = _called(s, threshold)
    counts = np.zeros((n_units, 4))
    for column, cell in enumerate((speech & called, ~speech & called, ~speech & ~called, speech & ~called)):
        counts[:, column] = np.bincount(unit[cell], minlength=n_units)
    return counts


def bootstrap(
    counts: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    point: float,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> tuple[float, float]:
    """95% percentile interval of `statistic` over resamples of the units (rows of `counts`).

    Resample r draws `rng.integers(0, n_units, size=n_units)` from `np.random.default_rng(seed)`, in order, and sums
    the drawn rows. The interval is shifted by `point - statistic(counts.sum(axis=0))`, which removes the binning bias
    of a histogram statistic when `point` is the exact value from raw scores; pass the exact value for a count
    statistic too (the shift is then 0). Resamples whose statistic is not finite are left out of the percentiles.
    """
    n = counts.shape[0]
    if n == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    stats = np.empty(resamples)
    for start in range(0, resamples, BLOCK):
        size = min(BLOCK, resamples - start)
        multiplicity = np.stack([np.bincount(rng.integers(0, n, size=n), minlength=n) for _ in range(size)])
        for offset, summed in enumerate(multiplicity.astype(np.float64) @ counts):
            stats[start + offset] = statistic(summed)
    finite = stats[np.isfinite(stats)]
    if finite.size == 0:
        return float("nan"), float("nan")
    shift = point - statistic(counts.sum(axis=0))
    low, high = np.percentile(finite, [2.5, 97.5])
    return float(low + shift), float(high + shift)
