# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import time
from dataclasses import dataclass
from functools import partial

import numpy as np
import polars as pl
import pytest
import torch
from polars.testing import assert_frame_equal
from scipy.optimize import minimize

from openvad_train import notebook_score
from openvad_train.notebook_score import THREAD_VARS, Features, cpu_ms_per_second, on_grid, require_causal, score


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
        ([[1.0 + 1j]], [160]),
        ([[1.0], [2.0]], [160.0, 320.0]),
        ([[1.0], [2.0]], [-160, 160]),  # `require_causal` would cut the audio from its end
        ([[1.0], [2.0]], np.array([320, 160], np.uint32)),  # unsigned differences wrap and look increasing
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


def _encoded(features: np.ndarray, labels: np.ndarray) -> _Clip:
    """A clip that carries the features of each frame as its first samples, for `_decode` to read."""
    samples = np.zeros((len(labels), 160), np.float32)
    samples[:, : features.shape[1]] = features
    return _Clip(samples.ravel(), labels, 0.0)


def _decode(audio: np.ndarray) -> Features:
    return _framed(audio.reshape(-1, 160)[:, :2])


def test_score_weighs_correlated_dimensions_on_the_training_scale():
    def disturbed(seed: int, spread: float) -> _Clip:
        rng = np.random.default_rng(seed)
        labels = np.tile(np.array([0, 1], np.uint8), 200)
        shared = spread * rng.standard_normal(400)
        return _encoded(np.column_stack([shared + 2 * labels + 0.6 * rng.standard_normal(400), shared]), labels)

    # only the difference of the dimensions tells speech, so weights from the class means fail; the disturbance
    # grows in validation, so validation statistics would change the ratio of the dimensions and fail too
    assert score(_decode, [disturbed(0, 1.0)], [disturbed(1, 5.0)])["auc"].item() > 0.97


def test_score_fits_on_real_frames_and_counts_the_missing_ones_as_average():
    def late(audio: np.ndarray) -> Features:
        features = _decode(audio)  # nothing before the frame 100
        return Features(features.values[100:, :1], features.ends[100:])

    def clip(*labels: int) -> _Clip:
        frames = np.repeat(np.array(labels, np.uint8), 50)
        return _encoded(99.0 + 2 * frames[:, None], frames)

    # the missing frames are all speech in training: taken as zeros they would turn the weight round
    table = score(late, [clip(1, 1, 1, 0)], [clip(1, 0, 1, 0)])
    assert table["frames"].item() == 200
    # 50 missing and 50 real frames per class, the missing ones between the real classes: of the 100 x 100 pairs
    # three quarters are ranked right and the missing against missing quarter ties
    assert table["auc"].item() == 0.875


def test_score_raises_with_the_message_of_a_failed_optimiser(monkeypatch):
    # the real optimiser, stopped after one iteration
    monkeypatch.setattr(notebook_score, "minimize", partial(minimize, options={"maxiter": 1}))
    with pytest.raises(RuntimeError, match=r"(?i)iterations reached limit"):
        score(_energy, [_clip(0.0, 0)], [_clip(0.0, 1)])


_ALL_MASKED = _Clip(np.zeros(1600, np.float32), np.full(10, 2, np.uint8), 5.0)


def _no_frames(audio: np.ndarray) -> Features:
    return _framed(np.zeros((0, 1)))


@pytest.mark.parametrize(
    ("represent", "train", "validation", "message"),
    [
        (_energy, [], [_clip(0.0, 1)], "train has no clips"),
        (_energy, [_clip(0.0, 0)], [], "validation has no clips"),
        (_energy, [_ALL_MASKED], [_clip(0.0, 1)], "no usable frame in the train clips"),
        (_energy, [_clip(0.0, 0)], [_ALL_MASKED], "no usable frame in SNR 5 dB"),
        (_no_frames, [_clip(0.0, 0)], [_clip(0.0, 1)], "no usable frame in the train clips"),
    ],
)
def test_score_names_what_is_empty(represent, train, validation, message):
    with pytest.raises(ValueError, match=message):
        score(represent, train, validation)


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


def test_require_causal_catches_a_floor_taken_over_the_whole_clip():
    audio = _audio()
    audio[:400] *= 0.01  # the quietest frames come first: loud noise later leaves the minimum where it is

    def floored(audio: np.ndarray) -> Features:
        values = _energy(audio).values
        return _framed(values - values.min())

    with pytest.raises(ValueError, match="frame 0 "):
        require_causal(floored, audio)


def _loud(audio: np.ndarray) -> bool:
    return bool(np.abs(audio).max() > 1)


@pytest.mark.parametrize(
    ("represent", "frame"),
    [
        # ends move earlier: the count and the values stay
        (lambda audio: Features(_energy(audio).values, _energy(audio).ends - _loud(audio)), 0),
        (lambda audio: _framed(_energy(audio).values[: 1 if _loud(audio) else None]), 1),
    ],
    ids=["ends move", "frames vanish"],
)
def test_require_causal_compares_every_frame_that_should_exist(represent, frame):
    with pytest.raises(ValueError, match=f"frame {frame} "):
        require_causal(represent, _audio())


def test_require_causal_refuses_to_pass_with_nothing_to_check():
    with pytest.raises(ValueError, match="no frame ends inside"):
        require_causal(lambda audio: Features(np.zeros((1, 1)), np.array([len(audio)])), _audio())


@pytest.fixture
def one_thread(monkeypatch):
    for name in THREAD_VARS:
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)


@pytest.mark.usefixtures("one_thread")
def test_represent_cannot_change_the_audio_of_its_caller():
    def wiping(audio: np.ndarray) -> Features:
        features = _energy(audio)
        audio[:] = 0
        return features

    train, validation, audio = _clip(0.0, 0), _clip(0.0, 1), _audio()
    score(wiping, [train], [validation])
    require_causal(wiping, audio)
    cpu_ms_per_second(wiping, audio)
    np.testing.assert_array_equal(train.audio, _clip(0.0, 0).audio)
    np.testing.assert_array_equal(validation.audio, _clip(0.0, 1).audio)
    np.testing.assert_array_equal(audio, _audio())


@pytest.mark.usefixtures("one_thread")
def test_cpu_ms_per_second_is_the_median_of_five_runs_per_second_of_audio():
    burns = iter([0.2, 0.001, 0.01, 0.01, 0.01])

    def burn(audio: np.ndarray) -> Features:
        stop = time.process_time() + next(burns)
        while time.process_time() < stop:
            pass
        return _framed(np.zeros((0, 1)))

    # median 10 ms over 2 s of audio; the mean would give 23, the minimum 0.5
    assert 4.9 < cpu_ms_per_second(burn, np.zeros(32000, np.float32)) < 12
    assert next(burns, None) is None


@pytest.mark.usefixtures("one_thread")
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("OPENBLAS_NUM_THREADS", None),
        ("OMP_NUM_THREADS", "8"),
        ("MKL_NUM_THREADS", None),
        ("VECLIB_MAXIMUM_THREADS", None),
    ],
)
def test_cpu_ms_per_second_refuses_more_than_one_thread(monkeypatch, name, value):
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError, match="just notebooks"):
        cpu_ms_per_second(_energy, _audio())


@pytest.mark.usefixtures("one_thread")
def test_cpu_ms_per_second_refuses_torch_with_more_than_one_thread(monkeypatch):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    with pytest.raises(RuntimeError, match="set_num_threads"):
        cpu_ms_per_second(_energy, _audio())
