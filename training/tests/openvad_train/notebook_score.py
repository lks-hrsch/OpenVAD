# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import time
from dataclasses import dataclass

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from openvad_train.notebook_score import Features, cpu_ms_per_second, on_grid, require_causal, score


@dataclass(frozen=True)
class _Clip:
    audio: np.ndarray
    labels: np.ndarray
    snr_db: float | None


def _clip(snr_db: float | None, seed: int) -> _Clip:
    """One second: noise everywhere, louder white noise on the speech frames."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.array([0, 1, 0, 1], np.uint8), 25)
    noise_rms = 1e-4 if snr_db is None else 0.01
    speech_rms = 0.1 if snr_db is None else noise_rms * 10 ** (snr_db / 20)
    audio = noise_rms * rng.standard_normal(16000) + np.repeat(labels, 160) * speech_rms * rng.standard_normal(16000)
    return _Clip(audio.astype(np.float32), labels, snr_db)


def _framed(values: np.ndarray) -> Features:
    """One row per 160 samples that claims to need nothing after its own frame."""
    return Features(values, np.arange(1, len(values) + 1) * 160)


def _energy(audio: np.ndarray) -> Features:
    frames = audio[: len(audio) // 160 * 160].reshape(-1, 160)
    return _framed(np.log(np.square(frames).mean(axis=1, keepdims=True) + 1e-10))


def test_on_grid_holds_the_last_feature_frame_that_exists():
    features = Features(np.arange(1.0, 6.0)[:, None], np.arange(1, 6) * 256)
    # label frames end at 160, 320, ..., 1280
    assert on_grid(features, 8).ravel().tolist() == [0, 1, 1, 2, 3, 3, 4, 5]


def test_on_grid_without_a_feature_frame_is_zero():
    features = Features(np.zeros((0, 2)), np.zeros(0, np.int64))
    assert on_grid(features, 3).tolist() == [[0, 0]] * 3


@pytest.mark.parametrize(
    ("values", "ends"),
    [
        ([[1.0], [np.nan]], [160, 320]),
        ([[1.0], [2.0]], [160]),
        ([[1.0], [2.0]], [320, 160]),
        ([1.0, 2.0], [160, 320]),
    ],
)
def test_features_refuse_what_would_be_scored_silently_wrong(values, ends):
    with pytest.raises(ValueError, match="features"):
        Features(np.array(values), np.array(ends))


def test_score_has_one_row_per_snr_clean_first_and_falls_with_noise():
    train = [_clip(snr, seed) for seed, snr in enumerate([None, 20.0, -10.0])]
    validation = [_clip(snr, 10 + seed) for seed, snr in enumerate([-10.0, None, 20.0, -10.0])]
    table = score(_energy, train, validation)
    assert table.schema == pl.Schema({"snr_db": pl.Float64, "frames": pl.Int64, "auc": pl.Float64})
    assert table["snr_db"].to_list() == [None, 20.0, -10.0]
    assert table["frames"].to_list() == [100, 100, 200]
    clean, high, low = table["auc"].to_list()
    assert clean > 0.99
    assert high > 0.99
    assert 0.55 < low < 0.9
    assert_frame_equal(score(_energy, train, validation), table, check_exact=True)


def test_score_ignores_masked_frames():
    def masked(seed: int) -> _Clip:
        clip = _clip(20.0, seed)
        # as many silent masked frames again: taken for speech, they would turn the weight round
        audio = np.concatenate([clip.audio, np.zeros(32000, np.float32)])
        return _Clip(audio, np.concatenate([clip.labels, np.full(200, 2, np.uint8)]), clip.snr_db)

    table = score(_energy, [masked(0)], [masked(1)])
    assert table["frames"].to_list() == [100]
    assert table["auc"].item() > 0.99


def test_score_ignores_a_dimension_that_is_constant_in_training():
    train, validation = [_clip(-10.0, 0)], [_clip(-10.0, 1)]

    # in float64 a column of 0.1 has a rounding-error standard deviation, not zero; in validation it comes alive
    columns = iter([np.full(100, 0.1), np.random.default_rng(0).random(100)])

    def represent(audio: np.ndarray) -> Features:
        return _framed(np.column_stack([_energy(audio).values, next(columns)]))

    with np.errstate(divide="raise", invalid="raise"):
        table = score(represent, train, validation)
    assert table["auc"].item() == pytest.approx(score(_energy, train, validation)["auc"].item(), abs=1e-3)


def test_score_counts_ties_as_half():
    table = score(lambda audio: _framed(np.zeros((len(audio) // 160, 1))), [_clip(0.0, 0)], [_clip(0.0, 1)])
    assert table["auc"].item() == 0.5


@pytest.mark.parametrize(("snr_db", "name"), [(None, "clean"), (5.0, "5")])
def test_score_refuses_a_group_with_one_class(snr_db, name):
    one_class = _Clip(np.zeros(1600, np.float32), np.ones(10, np.uint8), snr_db)
    with pytest.raises(ValueError, match=f"one class.*{name}"):
        score(_energy, [_clip(0.0, 0)], [one_class])


def test_score_refuses_training_clips_with_one_class():
    one_class = _Clip(np.zeros(1600, np.float32), np.ones(10, np.uint8), 0.0)
    with pytest.raises(ValueError, match=r"one class.*train"):
        score(_energy, [one_class], [_clip(0.0, 0)])


def _audio() -> np.ndarray:
    return (0.1 * np.random.default_rng(0).standard_normal(8000)).astype(np.float32)


def _window(length: int, shift: int, claimed: int | None = None):
    """Energy of `length` samples that end `shift` samples after the 160 sample frame; `claimed` overrides `ends`."""

    def represent(audio: np.ndarray) -> Features:
        stops = np.arange(160, len(audio) - shift + 1, 160)
        values = [[np.square(audio[max(0, stop + shift - length) : stop + shift]).sum()] for stop in stops]
        return Features(np.array(values), stops + (shift if claimed is None else claimed))

    return represent


@pytest.mark.parametrize("represent", [_energy, _window(400, 0), _window(400, 120)])
def test_require_causal_accepts_ends_that_hold(represent):
    require_causal(represent, _audio())


@pytest.mark.parametrize(
    "represent",
    [
        lambda audio: _energy(audio / np.abs(audio).max()),  # whole-signal normalisation
        _window(400, 120, claimed=0),  # a centred window that claims to be causal
        _window(400, 1, claimed=0),  # one sample too early
    ],
    ids=["whole-signal", "centred", "off-by-one"],
)
def test_require_causal_names_the_first_frame_that_saw_the_future(represent):
    with pytest.raises(ValueError, match="frame 0 "):
        require_causal(represent, _audio())


def test_require_causal_leaves_the_audio_alone():
    audio = _audio()
    require_causal(_energy, audio)
    np.testing.assert_array_equal(audio, _audio())


def test_cpu_ms_per_second_is_the_median_of_five_runs_per_second_of_audio():
    burns = iter([0.2, 0.001, 0.01, 0.01, 0.01])

    def burn(audio: np.ndarray) -> Features:
        stop = time.process_time() + next(burns)
        while time.process_time() < stop:
            pass
        return _framed(np.zeros((0, 1)))

    # median 10 ms over 2 s of audio; the mean would give 23, the minimum 0.5
    assert 5 <= cpu_ms_per_second(burn, np.zeros(32000, np.float32)) < 12
    assert next(burns, None) is None
