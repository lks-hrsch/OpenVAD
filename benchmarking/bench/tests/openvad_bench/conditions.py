# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest

from openvad_bench import conditions
from openvad_bench.conditions import STOPBAND_EDGE_HZ, render
from openvad_train.dataset import narrowband


def band_limited_noise(seconds: float = 2.0, top_hz: float = 3000.0, seed: int = 0) -> np.ndarray:
    n = int(16_000 * seconds)
    spectrum = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    spectrum[np.fft.rfftfreq(n, 1 / 16_000) > top_hz] = 0
    x = np.fft.irfft(spectrum, n)
    return (x / x.std() * 0.1).astype(np.float32)


def advance(filtered: np.ndarray) -> np.ndarray:
    """What `render` does to the resampler's output: drop the lag from the front, zero-pad the tail."""
    lag = narrowband.label_shift_samples()
    return np.concatenate([filtered[lag:], np.zeros(lag, np.float32)])


def lag_of(reference: np.ndarray, other: np.ndarray) -> int:
    """The integer lag by which `other` trails `reference`."""
    n = len(reference)
    corr = np.fft.irfft(np.fft.rfft(other) * np.conj(np.fft.rfft(reference)), n)
    lag = int(np.argmax(corr))
    return lag - n if lag >= n // 2 else lag


def band_energy(a: np.ndarray, low: float = STOPBAND_EDGE_HZ, high: float = 8000.0) -> float:
    """Energy of the Hann-windowed spectrum in [low, high] Hz; the window keeps passband leakage out of the stopband."""
    spectrum = np.abs(np.fft.rfft(a * np.hanning(len(a)))) ** 2
    freqs = np.fft.rfftfreq(len(a), 1 / 16_000)
    return float(spectrum[(freqs >= low) & (freqs <= high)].sum())


def test_resample_only_lags_by_the_label_shift():  # pins the premise of the advance
    x = band_limited_noise()
    assert lag_of(x, narrowband.resample_only(x)) == narrowband.label_shift_samples() == 66


@pytest.mark.parametrize("condition", ["8k", "tel"])
def test_rendered_audio_has_cross_correlation_lag_zero_with_its_input(condition):
    x = band_limited_noise()
    assert lag_of(x, render(x, condition, "f/1")) == 0


def test_8k_render_is_the_resampler_advanced_by_the_lag_with_a_zero_tail():
    x = band_limited_noise()
    assert np.array_equal(render(x, "8k", "f/1"), advance(narrowband.resample_only(x)))


def test_8k_render_is_silent_above_the_stopband_edge():
    x = np.random.default_rng(0).standard_normal(64_000).astype(np.float32) * 0.1
    y = render(x, "8k", "f/1")
    assert band_energy(y) / band_energy(x) < 1e-6  # two 70 dB stages; measured about 2e-8
    assert 0.95 < band_energy(y, 0, 3000) / band_energy(x, 0, 3000) < 1.05


def test_render_keeps_length_and_dtype_and_leaves_the_input_alone():
    x = band_limited_noise()[:16_001]  # odd length: the round trip gains a sample
    before = x.copy()
    y = render(x, "8k", "f/1")
    assert (y.shape, y.dtype) == (x.shape, np.float32)
    assert np.array_equal(x, before)


def test_audio_not_longer_than_the_lag_renders_silence():
    y = render(np.full(40, 0.3, np.float32), "8k", "f/1")
    assert y.shape == (40,)
    assert not y.any()


def test_an_unknown_or_unrendered_condition_is_an_error():
    for name in ("16k", "8k-native", "band"):
        with pytest.raises(ValueError, match="condition"):
            render(band_limited_noise(), name, "f/1")


@pytest.mark.parametrize("condition", ["8k", "tel"])
@pytest.mark.parametrize("length", [40, 16_000])  # not longer than the lag, and longer
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_audio_is_an_error_short_or_long(condition, length, bad):
    x = np.full(length, 0.1, np.float32)
    x[length // 2] = bad
    with pytest.raises(ValueError, match="non-finite"):
        render(x, condition, "f/1")


def test_over_range_input_is_clipped_by_the_telephone_law():
    # A sustained over-range square wave survives the decimator, so G.711 clips it at 1.0 before the interpolator.
    x = np.tile(np.repeat(np.array([1.5, -1.5], np.float32), 160), 6)
    y = render(x, "tel", "f/1")
    assert (y.shape, y.dtype) == (x.shape, np.float32)
    assert np.isfinite(y).all()
    unclipped = np.abs(render(x, "8k", "f/1")[200:-200]).max()
    assert unclipped > 1.5  # measured 1.74: the premise, the decimated wave is over range
    assert np.abs(y[200:-200]).max() < 1.3  # measured 1.20: the interpolator rings about 20 % over the clipped 1.0


def test_the_default_telephone_law_is_a_law():  # pins G13 directly
    assert conditions.TEL_LAW == "A"


def test_law_is_none_for_8k_and_a_for_tel():
    assert conditions.law_of("8k", "f/1") == "none"
    assert conditions.law_of("tel", "f/1") == "A"


def test_a_fixed_mu_law_setting_renders_the_mu_law_round_trip(monkeypatch):
    monkeypatch.setattr(conditions, "TEL_LAW", "mu")
    x = band_limited_noise()
    assert conditions.law_of("tel", "f/1") == "mu"
    assert np.array_equal(render(x, "tel", "f/1"), advance(narrowband._telephone(x, 1.0)))


def test_tel_render_is_the_a_law_round_trip_advanced_by_the_lag():
    x = band_limited_noise()
    y = render(x, "tel", "f/1")
    assert np.array_equal(y, advance(narrowband._telephone(x, 0.0)))
    assert not np.array_equal(y, advance(narrowband._telephone(x, 0.95)))  # a swapped law fails
    assert not np.array_equal(y, render(x, "8k", "f/1"))  # G.711 is really applied
    assert not y[-narrowband.label_shift_samples() :].any()


def test_the_mix_option_seeds_the_law_by_the_file_id(monkeypatch):
    monkeypatch.setattr(conditions, "TEL_LAW", None)
    for i in range(50):
        f = f"f/{i}"
        u = np.random.default_rng(narrowband.eval_seed(f)).random()
        assert conditions.law_of("tel", f) == conditions.law_of("tel", f) == ("A" if u < narrowband._P_ALAW else "mu")
    assert {conditions.law_of("tel", f"f/{i}") for i in range(200)} == {"A", "mu"}


def test_the_mix_option_renders_as_the_training_telephone_step_does(monkeypatch):
    monkeypatch.setattr(conditions, "TEL_LAW", None)
    x = band_limited_noise()
    ids = [f"f/{i}" for i in range(200)]
    for law in ("A", "mu"):
        f = next(f for f in ids if conditions.law_of("tel", f) == law)
        rng = np.random.default_rng(narrowband.eval_seed(f))
        assert np.array_equal(render(x, "tel", f), advance(narrowband.telephone(x, rng)))


def test_an_unknown_law_setting_is_an_error(monkeypatch):
    monkeypatch.setattr(conditions, "TEL_LAW", "x")
    with pytest.raises(ValueError, match="law"):
        conditions.law_of("tel", "f/1")
    with pytest.raises(ValueError, match="law"):
        render(np.full(40, 0.3, np.float32), "tel", "f/1")  # also for audio that renders as silence


def test_law_of_an_unknown_condition_is_an_error():
    with pytest.raises(ValueError, match="condition"):
        conditions.law_of("16k", "f/1")
