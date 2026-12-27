# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""One small, fast score for every signal representation the notebooks compare.

A representation turns audio into feature frames. A logistic regression on them, fitted on the training clips,
gives a frame-level ROC AUC per SNR on the validation clips.
"""

import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import zip_longest
from typing import Protocol

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from openvad_train.dataset.labels import SAMPLE_RATE, SAMPLES_PER_FRAME


MASKED = 2
L2 = 1e-2  # on the mean loss: at 1e-4 a representation with 514 dimensions over-fits the train clips, -0.05 AUC
# the last for macOS
THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
CUTS = 16  # points in time at which `require_causal` replaces the future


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
    values: np.ndarray  # (frames, dims), real and finite
    ends: np.ndarray  # (frames,) signed int, positive, increasing: samples a frame needs, look-ahead included

    def __post_init__(self) -> None:
        if not (
            self.values.ndim == 2
            and not np.iscomplexobj(self.values)
            and self.ends.shape == (len(self.values),)
            and np.issubdtype(self.ends.dtype, np.signedinteger)
            and np.all(np.diff(self.ends, prepend=0) > 0)
            and np.isfinite(self.values).all()
        ):
            raise ValueError("features need real, finite (frames, dims) values with positive, increasing signed ends")


Represent = Callable[[np.ndarray], Features]


def _existing(features: Features, n_labels: int) -> np.ndarray:
    """How many feature frames exist when each label frame ends."""
    return np.searchsorted(features.ends, np.arange(1, n_labels + 1) * SAMPLES_PER_FRAME, side="right")


def on_grid(features: Features, n_labels: int) -> np.ndarray:
    """Map features to the 10 ms grid by causal hold (docs/project/spec/benchmark-predictions.md).

    Label frame k takes the last feature frame with `ends <= (k + 1) * 160`, and zeros before the first one.
    """
    zeros = np.zeros((1, features.values.shape[1]), features.values.dtype)
    return np.concatenate([zeros, features.values])[_existing(features, n_labels)]


def _unmasked(represent: Represent, clips: Sequence[Labelled]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Over the unmasked frames: features on the grid, speech flags, and whether any feature frame exists yet."""
    parts = []
    for clip in clips:
        features = represent(clip.audio.copy())
        keep = clip.labels != MASKED
        n = len(clip.labels)
        parts.append((on_grid(features, n)[keep], clip.labels[keep] == 1, _existing(features, n)[keep] > 0))
    x, y, real = (np.concatenate(part) for part in zip(*parts, strict=True))
    return x, y, real


def _require_both_classes(y: np.ndarray, name: str) -> None:
    if not len(y):
        raise ValueError(f"no usable frame in {name}")
    if y.all() or not y.any():
        raise ValueError(f"one class only in {name}")


def _fit_weights(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """L2 logistic regression. The unpenalised bias is dropped: a shift of all scores leaves the AUC as it is."""

    def loss(theta: np.ndarray) -> tuple[float, np.ndarray]:
        weights, bias = theta[:-1], theta[-1]
        z = x @ weights + bias
        error = expit(z) - y
        value = np.mean(np.logaddexp(0, z) - y * z) + 0.5 * L2 * weights @ weights
        return value, np.append(x.T @ error / len(y) + L2 * weights, error.mean())

    result = minimize(loss, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"the logistic regression did not converge: {result.message}")
    return result.x[:-1]


def score(represent: Represent, train: Sequence[Labelled], validation: Sequence[Labelled]) -> pl.DataFrame:
    """Frame-level ROC AUC per validation SNR: columns `snr_db` (null for clean), `frames`, `auc`.

    The label frames before the first feature frame say nothing: they take no part in the standardisation and the
    fit, are 0 (the training mean) after standardisation, and count in the AUC.
    """
    for name, clips in (("train", train), ("validation", validation)):
        if not clips:
            raise ValueError(f"{name} has no clips")
    x, y, real = _unmasked(represent, train)
    x, y = x[real].astype(np.float64), y[real]
    _require_both_classes(y, "the train clips")
    mean = x.mean(axis=0)
    # not `std == 0`: a constant column can have a rounding-error std, which blows up any other value
    std = np.where(np.ptp(x, axis=0) > 0, x.std(axis=0), 1.0)
    weights = _fit_weights((x - mean) / std, y)

    groups: dict[float | None, list[Labelled]] = {}
    for clip in validation:
        groups.setdefault(clip.snr_db, []).append(clip)
    rows = []
    for snr_db in sorted(groups, key=lambda snr: (snr is not None, -(snr or 0.0))):
        x, y, real = _unmasked(represent, groups[snr_db])
        _require_both_classes(y, "clean" if snr_db is None else f"SNR {snr_db:g} dB")
        scores = np.where(real[:, None], (x - mean) / std, 0.0) @ weights
        speech = y.sum()
        pairs_won = rankdata(scores)[y].sum() - speech * (speech + 1) / 2  # Mann-Whitney U, ties counted half
        rows.append((snr_db, len(y), float(pairs_won / (speech * (len(y) - speech)))))
    return pl.DataFrame(rows, schema={"snr_db": pl.Float64, "frames": pl.Int64, "auc": pl.Float64}, orient="row")


def _known(features: Features, t: int) -> list[tuple[int, bytes]]:
    """The frames that exist once `t` samples are in: the end of each and its values, bit for bit."""
    n = np.searchsorted(features.ends, t, side="right")
    return [(int(end), row.tobytes()) for end, row in zip(features.ends[:n], features.values[:n], strict=True)]


def require_causal(represent: Represent, audio: np.ndarray) -> None:
    """Check what `ends` claims: replace the audio from sample t on, by loud noise and by silence, and the frames
    with `ends <= t` must stay as they were.

    Raises `ValueError` naming the first frame that saw the future. Two things are not caught: use of the clip's
    length, which stays the same, such as a frame's relative position; and a look-ahead confined to a short stretch
    between the `CUTS` points in time that are tried, spread evenly over the clip.
    """
    features = represent(audio.copy())
    inside = features.ends[features.ends < len(audio)]  # a later end claims the whole clip, which cannot be wrong
    if not len(inside):
        raise ValueError("no frame ends inside the audio, so there is nothing to check")
    noise = np.random.default_rng(0).standard_normal(len(audio)).astype(audio.dtype)  # as loud as full scale
    for t in np.unique(inside[np.linspace(0, len(inside) - 1, CUTS).astype(int)]):
        for future in (noise, np.zeros_like(audio)):  # noise moves a maximum over the clip, silence a minimum
            changed = represent(np.concatenate([audio[:t], future[t:]]))
            for frame, (before, after) in enumerate(zip_longest(_known(features, t), _known(changed, t))):
                if before != after:
                    raise ValueError(f"frame {frame} saw the future: it changes with the audio from sample {t} on")


def cpu_ms_per_second(represent: Represent, audio: np.ndarray) -> float:
    """Median process time over 5 runs per second of 16 kHz audio, in ms.

    It compares Python implementations with each other and is not an RTF of the engine.
    Process time counts every thread, spinning BLAS workers included, so it needs `THREAD_VARS` set to 1 before
    Python starts, and torch, if it is imported, at one thread.
    """
    if any(os.environ.get(name) != "1" for name in THREAD_VARS):
        raise RuntimeError(f"set {', '.join(THREAD_VARS)} to 1 before Python starts, as `just notebooks` does")
    torch = sys.modules.get("torch")
    if torch is not None and torch.get_num_threads() != 1:
        raise RuntimeError("call torch.set_num_threads(1) first: the process time counts every thread of torch")
    runs = []
    for _ in range(5):
        data = audio.copy()
        start = time.process_time()
        represent(data)
        runs.append(time.process_time() - start)
    return float(np.median(runs)) * 1000 * SAMPLE_RATE / len(audio)
