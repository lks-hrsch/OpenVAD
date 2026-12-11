# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest

from openvad_bench import render
from openvad_train.dataset import narrowband


STOPBAND_EDGE_HZ = 4500  # stopband edge of the half-band filter: the transition band is 3500 to 4500 Hz, above it 70 dB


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


def test_the_laws_are_none_a_and_mu():
    assert render.LAWS == ("none", "A", "mu")


def test_resample_only_lags_by_the_label_shift():  # pins the premise of the advance
    x = band_limited_noise()
    assert lag_of(x, narrowband.resample_only(x)) == narrowband.label_shift_samples() == 66


@pytest.mark.parametrize("law", ["none", "A"])
def test_rendered_audio_has_cross_correlation_lag_zero_with_its_input(law):
    x = band_limited_noise()
    assert lag_of(x, render.render(x, law)) == 0


def test_the_none_render_is_the_resampler_advanced_by_the_lag_with_a_zero_tail():
    x = band_limited_noise()
    assert np.array_equal(render.render(x, "none"), advance(narrowband.resample_only(x)))


def test_the_none_render_is_silent_above_the_stopband_edge():
    x = np.random.default_rng(0).standard_normal(64_000).astype(np.float32) * 0.1
    y = render.render(x, "none")
    assert band_energy(y) / band_energy(x) < 1e-6  # two 70 dB stages; measured about 2e-8
    assert 0.95 < band_energy(y, 0, 3000) / band_energy(x, 0, 3000) < 1.05


def test_render_keeps_length_and_dtype_and_leaves_the_input_alone():
    x = band_limited_noise()[:16_001]  # odd length: the round trip gains a sample
    before = x.copy()
    y = render.render(x, "none")
    assert (y.shape, y.dtype) == (x.shape, np.float32)
    assert np.array_equal(x, before)


@pytest.mark.parametrize("law", ["none", "A"])
# around the lag of 66 and the parity of the round trip
@pytest.mark.parametrize("length", [1, 66, 67, 68, 131, 133, 16_001])
def test_render_keeps_the_length_and_the_dtype_with_a_zero_tail_at_every_length(law, length):
    x = band_limited_noise()[:length]
    y = render.render(x, law)
    assert (y.shape, y.dtype) == (x.shape, np.float32)
    assert not y[-narrowband.label_shift_samples() :].any()  # for a file not longer than the lag, the whole of it


def test_audio_not_longer_than_the_lag_renders_silence():
    y = render.render(np.full(40, 0.3, np.float32), "none")
    assert y.shape == (40,)
    assert not y.any()


@pytest.mark.parametrize("law", ["none", "A"])
@pytest.mark.parametrize("length", [40, 16_000])  # not longer than the lag, and longer
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_audio_is_an_error_short_or_long(law, length, bad):
    x = np.full(length, 0.1, np.float32)
    x[length // 2] = bad
    with pytest.raises(ValueError, match="non-finite"):
        render.render(x, law)


@pytest.mark.parametrize("law", ["", "none-8k", "a", "alaw", "16k"])
@pytest.mark.parametrize("length", [40, 16_000])  # an error for audio that would render as silence too
def test_an_unknown_law_is_an_error(law, length):
    with pytest.raises(ValueError, match="law"):
        render.render(np.full(length, 0.3, np.float32), law)


def test_over_range_input_is_clipped_by_the_telephone_law():
    # A sustained over-range square wave survives the decimator, so G.711 clips it at 1.0 before the interpolator.
    x = np.tile(np.repeat(np.array([1.5, -1.5], np.float32), 160), 6)
    y = render.render(x, "A")
    assert (y.shape, y.dtype) == (x.shape, np.float32)
    assert np.isfinite(y).all()
    unclipped = np.abs(render.render(x, "none")[200:-200]).max()
    assert unclipped > 1.5  # measured 1.74: the premise, the decimated wave is over range
    assert np.abs(y[200:-200]).max() < 1.3  # measured 1.20: the interpolator rings about 20 % over the clipped 1.0


def test_the_a_law_render_is_the_a_law_round_trip_advanced_by_the_lag():
    x = band_limited_noise()
    y = render.render(x, "A")
    assert np.array_equal(y, advance(narrowband._telephone(x, 0.0)))
    assert not np.array_equal(y, advance(narrowband._telephone(x, 0.95)))  # a swapped law fails
    assert not np.array_equal(y, render.render(x, "none"))  # G.711 is really applied
    assert not y[-narrowband.label_shift_samples() :].any()


def test_the_mu_law_render_is_the_mu_law_round_trip_advanced_by_the_lag():
    x = band_limited_noise()
    y = render.render(x, "mu")
    assert np.array_equal(y, advance(narrowband._telephone(x, 1.0)))
    assert not np.array_equal(y, render.render(x, "A"))  # the two laws differ


def test_the_mix_law_is_seeded_by_the_file_id():
    ids = [f"f/{i}" for i in range(200)]
    for f in ids[:50]:
        u = np.random.default_rng(narrowband.eval_seed(f)).random()
        assert render.mix_law(f) == render.mix_law(f) == ("A" if u < narrowband._P_ALAW else "mu")
    laws = [render.mix_law(f) for f in ids]
    assert set(laws) == {"A", "mu"}
    # a binomial share of 200 draws at 0.9 has a standard deviation of 0.021: 0.1 is nearly five of them
    assert abs(laws.count("A") / len(ids) - narrowband._P_ALAW) < 0.1


def test_the_mix_law_follows_the_training_mix_share(monkeypatch):
    ids = [f"f/{i}" for i in range(200)]
    monkeypatch.setattr(narrowband, "_P_ALAW", 0.0)
    assert {render.mix_law(f) for f in ids} == {"mu"}  # read at call time, not at import
    monkeypatch.setattr(narrowband, "_P_ALAW", 1.0)
    assert {render.mix_law(f) for f in ids} == {"A"}


def test_the_mix_law_renders_as_the_training_telephone_step_does():
    x = band_limited_noise()
    ids = [f"f/{i}" for i in range(200)]
    for law in ("A", "mu"):
        f = next(f for f in ids if render.mix_law(f) == law)
        rng = np.random.default_rng(narrowband.eval_seed(f))
        assert np.array_equal(render.render(x, render.mix_law(f)), advance(narrowband.telephone(x, rng)))
