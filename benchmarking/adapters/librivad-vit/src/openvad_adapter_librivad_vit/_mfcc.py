# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

# Ported from Eval-ViT-MFCC/mfcc.py and auc_bdnn.py (`enframe`) of https://github.com/zhenghuatan/LibriVAD (commit
# 29234bb66e04cd98281dfa7d4667edb3ed39bbc7, MIT, Copyright (c) 2026 Ioannis Stylianou, Achintya Sarkar and Zheng-Hua
# Tan); the licence text is in NOTICE. Changes: it takes samples instead of a file name, drops the label handling, and
# `np.matrix` became plain arrays. The output is bit-identical to upstream's `mfcc` followed by `cmvn` (checked on
# synthetic signals and real files, see README.md).
"""The 39-dimensional MFCC features of the LibriVAD ViT: 12 coefficients and log energy, deltas and delta-deltas."""

import numpy as np
from scipy.fftpack import dct


SAMPLE_RATE = 16_000
WINDOW = 400  # 25 ms
SHIFT = 160  # 10 ms
PRE_EMPHASIS = 0.97
N_FILTERS = 24
N_FFT = 512
N_COEFFICIENTS = 12
N_FEATURES = 3 * (N_COEFFICIENTS + 1)


def enframe(speech: np.ndarray, frame_length: int, shift: int) -> np.ndarray:
    n = len(speech)
    frames = int(np.ceil((n - frame_length) / shift)) + 1
    padded_length = (frames - 1) * shift + frame_length
    signal = np.concatenate((speech, np.zeros(padded_length - n))) if n < padded_length else speech.copy()
    index = (
        np.tile(np.arange(0, frame_length), (frames, 1))
        + np.tile(np.arange(0, frames * shift, shift), (frame_length, 1)).T
    )
    return signal[index.astype(np.int64)]


def triangle(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    y = np.zeros(len(x))
    y[(x <= a) | (c <= x)] = 0
    if a != b:
        rising = (a < x) & (x < b)
        y[rising] = (x[rising] - a) / (b - a)
    if b != c:
        falling = (b < x) & (x < c)
        y[falling] = (c - x[falling]) / (c - b)
    y[x == b] = 1
    return y


def deltas(features: np.ndarray, n: int) -> np.ndarray:
    denominator = 2 * sum(i**2 for i in range(1, n + 1))
    padded = np.concatenate((np.tile(features[0, :], (n, 1)), features, np.tile(features[-1, :], (n, 1))), axis=0)
    out = np.empty_like(features)
    for t in range(len(features)):
        out[t] = np.dot(np.arange(-n, n + 1), padded[t : t + 2 * n + 1])
    return out / denominator


def frame_count(n_samples: int) -> int:
    """Upstream's `nfr10`: the frames that fit completely, a few fewer than the 10 ms steps of the file."""
    return max(0, int(np.floor((n_samples - (WINDOW - SHIFT)) / SHIFT)))


def mfcc_features(samples: np.ndarray) -> np.ndarray:
    """(frames, 39) float32, per-file mean and variance normalised. `samples`: float audio, the 16-bit samples / 32768.

    The whole file is peak-normalised first and the normalisation statistics are per file, so no frame can be
    computed before the file has ended: the system is non-causal.
    """
    speech = np.asarray(samples, dtype=np.float64)
    n_frames = frame_count(len(speech))
    peak = np.amax(np.abs(speech))
    # shortcut: upstream divides by zero on digital silence and takes the standard deviation of one frame (NaN) on a
    # file of 400 to 559 samples; both give zero features here, which the model scores like any other input. Upgrade
    # if a benchmark file is that short or silent.
    if peak == 0 or n_frames < 2:
        return np.zeros((n_frames, N_FEATURES), np.float32)
    speech = speech / peak
    eps = np.finfo(float).eps
    energy = 20 * np.log10(np.std(enframe(speech, WINDOW, SHIFT), axis=1, ddof=1) + eps)  # before pre-emphasis
    speech = np.append(speech[0], speech[1:] - PRE_EMPHASIS * speech[:-1])
    frames = enframe(speech, WINDOW, SHIFT) * np.hamming(WINDOW)
    freqs = (SAMPLE_RATE / 2) * np.linspace(0, 1, N_FFT // 2 + 1)
    mel = 2595 * np.log10(1 + freqs / 700)
    edges = 700 * (np.power(10, np.linspace(np.min(mel), np.max(mel), N_FILTERS + 2) / 2595) - 1)
    power = np.abs(np.fft.fft(frames, N_FFT)) ** 2
    power = power[:, range(1, N_FFT // 2 + 1)]
    bank = np.zeros((len(freqs), N_FILTERS))
    for f in range(N_FILTERS):
        bank[:, f] = triangle(freqs, edges[f], edges[f + 1], edges[f + 2])
    bank = bank.T[:, range(1, N_FFT // 2 + 1)].T
    log_energies = np.log10(power @ bank + eps)
    cepstra = dct(log_energies, norm="ortho")[:, 1 : N_COEFFICIENTS + 1]  # c0 dropped
    base = np.hstack((cepstra, energy[:, None]))
    delta = deltas(base, 2)
    features = np.hstack((base, delta, deltas(delta, 2)))[:n_frames]
    mean = np.mean(features, axis=0, dtype="float32")
    std = np.std(features, axis=0, ddof=1, dtype="float32")
    return ((features - mean) / np.where(std == 0, 1, std)).astype(np.float32)
