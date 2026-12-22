# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""One small, fast score for every signal representation the notebooks compare.

A representation turns audio into feature frames. A logistic regression on them, fitted on the training clips,
gives a frame-level ROC AUC per SNR on the validation clips.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from openvad_train.dataset.labels import SAMPLE_RATE, SAMPLES_PER_FRAME


MASKED = 2
L2 = 1e-4  # on the mean loss: small beside the data term, and keeps the weights of separable data finite


class Labelled(Protocol):
    """What a clip must offer. Read-only members, so that a frozen dataclass fits."""

    @property
    def audio(self) -> np.ndarray: ...  # float32, 16 kHz
    @property
    def labels(self) -> np.ndarray: ...  # uint8 per 10 ms: 0 non-speech, 1 speech, 2 masked
    @property
    def snr_db(self) -> float | None: ...  # None for clean clips


@dataclass(frozen=True)
class Features:
    values: np.ndarray  # (frames, dims), finite
    ends: np.ndarray  # (frames,) int, increasing: samples of audio needed before the frame exists, look-ahead included

    def __post_init__(self) -> None:
        if not (
            self.values.ndim == 2
            and self.ends.shape == (len(self.values),)
            and np.all(np.diff(self.ends) > 0)
            and np.isfinite(self.values).all()
        ):
            raise ValueError("features need finite (frames, dims) values and one increasing end per frame")


Represent = Callable[[np.ndarray], Features]


def on_grid(features: Features, n_labels: int) -> np.ndarray:
    """Map features to the 10 ms grid by causal hold (docs/project/spec/benchmark-predictions.md).

    Label frame k takes the last feature frame with `ends <= (k + 1) * 160`, and zeros before the first one.
    """
    label_ends = np.arange(1, n_labels + 1) * SAMPLES_PER_FRAME
    zeros = np.zeros((1, features.values.shape[1]), features.values.dtype)
    return np.concatenate([zeros, features.values])[np.searchsorted(features.ends, label_ends, side="right")]


def _unmasked(represent: Represent, clip: Labelled) -> tuple[np.ndarray, np.ndarray]:
    """The features on the grid and the speech flags of the frames that count."""
    keep = clip.labels != MASKED
    return on_grid(represent(clip.audio), len(clip.labels))[keep], clip.labels[keep] == 1


def _joined(frames: Sequence[tuple[np.ndarray, np.ndarray]], name: str) -> tuple[np.ndarray, np.ndarray]:
    x, y = (np.concatenate(part) for part in zip(*frames, strict=True))
    if y.all() or not y.any():
        raise ValueError(f"one class only in {name}")
    return x, y


def _fit_weights(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """L2 logistic regression. The unpenalised bias is dropped: a shift of all scores leaves the AUC as it is."""

    def loss(theta: np.ndarray) -> tuple[float, np.ndarray]:
        weights, bias = theta[:-1], theta[-1]
        z = x @ weights + bias
        error = expit(z) - y
        value = np.mean(np.logaddexp(0, z) - y * z) + 0.5 * L2 * weights @ weights
        return value, np.append(x.T @ error / len(y) + L2 * weights, error.mean())

    return minimize(loss, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B").x[:-1]


def score(represent: Represent, train: Sequence[Labelled], validation: Sequence[Labelled]) -> pl.DataFrame:
    """Frame-level ROC AUC per validation SNR: columns `snr_db` (null for clean), `frames`, `auc`."""
    x, y = _joined([_unmasked(represent, clip) for clip in train], "the train clips")
    x = x.astype(np.float64)
    mean = x.mean(axis=0)
    # not `std == 0`: a constant column can have a rounding-error std, which blows up any other value
    std = np.where(np.ptp(x, axis=0) > 0, x.std(axis=0), 1.0)
    weights = _fit_weights((x - mean) / std, y)

    groups: dict[float | None, list[tuple[np.ndarray, np.ndarray]]] = {}
    for clip in validation:
        groups.setdefault(clip.snr_db, []).append(_unmasked(represent, clip))
    rows = []
    for snr_db in sorted(groups, key=lambda snr: (snr is not None, -(snr or 0.0))):
        x, y = _joined(groups[snr_db], "clean" if snr_db is None else f"SNR {snr_db:g} dB")
        scores = (x - mean) / std @ weights
        speech = y.sum()
        pairs_won = rankdata(scores)[y].sum() - speech * (speech + 1) / 2  # Mann-Whitney U, ties counted half
        rows.append((snr_db, len(y), float(pairs_won / (speech * (len(y) - speech)))))
    return pl.DataFrame(rows, schema={"snr_db": pl.Float64, "frames": pl.Int64, "auc": pl.Float64}, orient="row")


def require_causal(represent: Represent, audio: np.ndarray) -> None:
    """Check what `ends` claims: replace the audio from sample t on, and every frame with `ends <= t` must stay.

    Raises `ValueError` naming the first frame that saw the future.
    """
    features = represent(audio)
    inside = features.ends[features.ends < len(audio)]  # a later end claims the whole clip, which cannot be wrong
    if not len(inside):
        return
    picks = inside[np.linspace(0, len(inside) - 1, 8).astype(int)]
    other = np.random.default_rng(0).standard_normal(len(audio)).astype(audio.dtype)  # as loud as full scale
    for t in np.unique(np.concatenate([picks, picks + 1])):  # on the end of a frame, and just past it
        changed = represent(np.concatenate([audio[:t], other[t:]]))
        for frame in range(np.searchsorted(features.ends, t, side="right")):
            # bytes, for a bitwise comparison; a frame missing from `changed` differs too
            if changed.values[frame : frame + 1].tobytes() != features.values[frame : frame + 1].tobytes():
                raise ValueError(
                    f"frame {frame} saw the future: it claims to need {features.ends[frame]} samples "
                    f"but changes with the audio from sample {t} on"
                )


def cpu_ms_per_second(represent: Represent, audio: np.ndarray) -> float:
    """Median process time over 5 runs per second of 16 kHz audio, in ms.

    It compares Python implementations with each other and is not an RTF of the engine.
    """
    runs = []
    for _ in range(5):
        start = time.process_time()
        represent(audio)
        runs.append(time.process_time() - start)
    return float(np.median(runs)) * 1000 * SAMPLE_RATE / len(audio)
