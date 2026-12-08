# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Exact frame metrics from raw scores; labels are 0 (non-speech), 1 (speech) and 2 (masked, never counted)."""

import math
from dataclasses import dataclass

import numpy as np


LIBRIVAD_DCF: dict[str, float] = {"p_target": 0.01, "c_miss": 10.0, "c_fa": 1.0}


MASKED = 2


def _scored(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The scores of the unmasked frames and a boolean speech flag per kept frame."""
    if scores.shape != labels.shape or scores.ndim != 1:
        raise ValueError(f"scores {scores.shape} and labels {labels.shape} must be 1-D and of equal shape")
    if scores.dtype.kind != "f":
        raise TypeError(f"scores must be floating point, got {scores.dtype}")
    if not np.isfinite(scores).all():
        raise ValueError("scores contain NaN or infinity")
    if labels.dtype != np.uint8:
        raise TypeError(f"labels must be uint8, got {labels.dtype}")
    if np.any(labels > MASKED):
        raise ValueError(f"labels must be 0, 1 or 2, got {labels.max()}")
    keep = labels != MASKED
    return scores[keep], labels[keep] == 1


def _called(scores: np.ndarray, threshold: float) -> np.ndarray:
    """score >= threshold, inclusive, compared in the scores' dtype."""
    # NumPy would turn a None threshold into NaN, and NaN calls nothing speech without an error
    if not math.isfinite(threshold):
        raise ValueError(f"threshold must be finite, got {threshold}")
    return scores >= scores.dtype.type(threshold)


def roc_counts(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative (tp, fp) at every distinct score, highest score first, as float64.

    Entry i is the operating point "score >= the i-th distinct score", so tied scores share one point.
    The last entry holds the class sizes: tp[-1] is the speech count and fp[-1] the non-speech count.
    """
    s, speech = _scored(scores, labels)
    if s.size == 0:
        return np.zeros(0), np.zeros(0)
    order = np.argsort(s, kind="stable")[::-1]
    s, speech = s[order], speech[order]
    last = np.append(np.flatnonzero(s[1:] != s[:-1]), s.size - 1)
    return np.cumsum(speech)[last].astype(np.float64), np.cumsum(~speech)[last].astype(np.float64)


def _has_both_classes(tp: np.ndarray, fp: np.ndarray) -> bool:
    return tp.size > 0 and tp[-1] > 0 and fp[-1] > 0


def auc_from_counts(tp: np.ndarray, fp: np.ndarray) -> float:
    """Trapezoid area under the ROC polyline, which equals the Mann-Whitney AUC with ties counted half."""
    if not _has_both_classes(tp, fp):
        return float("nan")
    tpr = np.concatenate(([0.0], tp / tp[-1]))
    fpr = np.concatenate(([0.0], fp / fp[-1]))
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))


def ap_from_counts(tp: np.ndarray, fp: np.ndarray) -> float:
    """Average precision: the sum over operating points of (recall step) x (precision at the point)."""
    if not _has_both_classes(tp, fp):
        return float("nan")
    recall_step = np.diff(np.concatenate(([0.0], tp / tp[-1])))
    return float(np.sum(recall_step * (tp / (tp + fp))))


def eer_from_counts(tp: np.ndarray, fp: np.ndarray) -> float:
    """Where the ROC polyline crosses P_miss == P_FA, interpolating linearly between operating points."""
    if not _has_both_classes(tp, fp):
        return float("nan")
    p_miss_ = np.concatenate(([1.0], (tp[-1] - tp) / tp[-1]))
    p_fa_ = np.concatenate(([0.0], fp / fp[-1]))
    gap = p_miss_ - p_fa_
    j = int(np.argmax(gap <= 0.0))
    if gap[j] == 0.0:
        return float(p_fa_[j])
    weight = gap[j - 1] / (gap[j - 1] - gap[j])
    return float(p_fa_[j - 1] + weight * (p_fa_[j] - p_fa_[j - 1]))


def min_dcf_from_counts(tp: np.ndarray, fp: np.ndarray, p_target: float, c_miss: float, c_fa: float) -> float:
    """Smallest c_miss * p_target * P_miss + c_fa * (1 - p_target) * P_FA over the operating points, unnormalised."""
    if not _has_both_classes(tp, fp):
        return float("nan")
    p_miss_ = np.concatenate(([1.0], (tp[-1] - tp) / tp[-1]))
    p_fa_ = np.concatenate(([0.0], fp / fp[-1]))
    return float(np.min(c_miss * p_target * p_miss_ + c_fa * (1.0 - p_target) * p_fa_))


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    return auc_from_counts(*roc_counts(scores, labels))


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    return ap_from_counts(*roc_counts(scores, labels))


def eer(scores: np.ndarray, labels: np.ndarray) -> float:
    return eer_from_counts(*roc_counts(scores, labels))


def min_dcf(scores: np.ndarray, labels: np.ndarray, p_target: float, c_miss: float, c_fa: float) -> float:
    return min_dcf_from_counts(*roc_counts(scores, labels), p_target, c_miss, c_fa)


@dataclass(frozen=True)
class Confusion:
    tp: int
    fp: int
    tn: int
    fn: int

    def __add__(self, other: "Confusion") -> "Confusion":
        return Confusion(self.tp + other.tp, self.fp + other.fp, self.tn + other.tn, self.fn + other.fn)

    @classmethod
    def from_vector(cls, v: np.ndarray) -> "Confusion":
        return cls(*(round(x) for x in v))


def confusion(scores: np.ndarray, labels: np.ndarray, threshold: float) -> Confusion:
    """Counts of the unmasked frames; speech is score >= threshold, inclusive, compared in the scores' dtype."""
    s, speech = _scored(scores, labels)
    called = _called(s, threshold)
    return Confusion(
        tp=int(np.sum(called & speech)),
        fp=int(np.sum(called & ~speech)),
        tn=int(np.sum(~called & ~speech)),
        fn=int(np.sum(~called & speech)),
    )


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else float("nan")


def p_miss(c: Confusion) -> float:
    return _ratio(c.fn, c.tp + c.fn)


def p_fa(c: Confusion) -> float:
    return _ratio(c.fp, c.fp + c.tn)


def f1(c: Confusion) -> float:
    # NaN without reference speech, although false alarms would make the denominator non-zero.
    return _ratio(2 * c.tp, 2 * c.tp + c.fp + c.fn) if c.tp + c.fn else float("nan")


def prior(c: Confusion) -> float:
    return _ratio(c.tp + c.fn, c.tp + c.fp + c.tn + c.fn)


def _require_bool(competing: np.ndarray) -> np.ndarray:
    # An integer 0/1 array would make the mask integer, which indexes frames 0 and 1 instead of selecting frames.
    if competing.dtype != np.bool_:
        raise TypeError(f"competing must be bool, got {competing.dtype}")
    return competing


def bg_mask(labels: np.ndarray, competing: np.ndarray) -> np.ndarray:
    """Frames where a background talker speaks and the dominant speaker is silent."""
    return _require_bool(competing) & (labels == 0)


def overlap_mask(labels: np.ndarray, competing: np.ndarray) -> np.ndarray:
    """Frames where both the dominant speaker and a background talker speak."""
    return _require_bool(competing) & (labels == 1)


def bg_far(scores: np.ndarray, labels: np.ndarray, competing: np.ndarray, threshold: float) -> Confusion:
    _scored(scores, labels)  # the excluded frames are checked too
    mask = bg_mask(labels, competing)
    return confusion(scores[mask], labels[mask], threshold)


def competing_miss(scores: np.ndarray, labels: np.ndarray, competing: np.ndarray, threshold: float) -> Confusion:
    _scored(scores, labels)  # the excluded frames are checked too
    mask = overlap_mask(labels, competing)
    return confusion(scores[mask], labels[mask], threshold)
