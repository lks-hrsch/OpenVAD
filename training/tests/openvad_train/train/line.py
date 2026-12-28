# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest
from scipy import signal

from openvad_train.dataset.narrowband import resample_only
from openvad_train.train.line import apply_line, apply_upsampling


N = 64_000
ALL = {"gain_db": (-8, 0), "line_noise": (-66, -54), "low_pass": (3300, 3500)}


def noisy(rms: float = 0.05) -> np.ndarray:
    return (rms * np.random.default_rng(0).standard_normal(N)).astype(np.float32)


def level(audio: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(audio.astype(np.float64) ** 2)))


def test_the_gain_is_uniform_in_db_and_the_same_for_the_whole_sample() -> None:
    audio, gains = noisy(), []
    for seed in range(200):
        out = apply_line(audio, seed % 2 == 0, np.random.default_rng(seed), gain_db=(-8, 0))
        gains.append(level(out) - level(audio))
        np.testing.assert_allclose(out, audio * 10 ** (gains[-1] / 20), rtol=1e-4)
    assert -8 <= min(gains) < -7.5
    assert -0.5 < max(gains) <= 0
    assert abs(np.mean(gains) + 4) < 0.5


def test_the_line_noise_is_white_and_within_its_range() -> None:
    levels = []
    for seed in range(100):
        out = apply_line(np.zeros(N, np.float32), True, np.random.default_rng(seed), line_noise=(-66, -54))
        levels.append(level(out))
        density = signal.welch(out, 16_000, nperseg=256)[1][1:-1]
        assert 10 * np.log10(density.max() / density.min()) < 3
    assert -66.1 < min(levels) < -65
    assert -55 < max(levels) < -53.9


def test_half_of_the_samples_get_the_low_pass_and_its_edge_lies_in_the_range() -> None:
    impulse = np.zeros(N, np.float32)
    impulse[0] = 0.5
    edges = []
    for seed in range(200):
        out = apply_line(impulse, True, np.random.default_rng(seed), low_pass=(3300, 3500))
        if np.array_equal(out, impulse):
            continue
        response = 20 * np.log10(np.abs(np.fft.rfft(out[:16_000])) / 0.5)  # one bin per Hz
        assert np.abs(response[:3300]).max() < 0.6
        assert response[3800:].max() < -29
        edges.append(int(np.flatnonzero(response > -0.6).max()))
    assert 80 <= len(edges) <= 120
    assert 3295 <= min(edges) < 3330
    assert 3470 < max(edges) <= 3510


def test_the_low_pass_delays_speech_by_less_than_a_millisecond() -> None:
    impulse = np.zeros(N, np.float32)
    impulse[0] = 0.5
    outs = [apply_line(impulse, True, np.random.default_rng(seed), low_pass=(3300, 3300)) for seed in range(20)]
    out = next(out for out in outs if not np.array_equal(out, impulse))
    phase = np.unwrap(np.angle(np.fft.rfft(out[:16_000])))
    delay_ms = -np.diff(phase) / (2 * np.pi) * 1000
    assert delay_ms[100:3100].max() < 0.8


def test_the_low_pass_also_filters_the_line_noise() -> None:
    silence, filtered = np.zeros(N, np.float32), 0
    for seed in range(20):
        noise = apply_line(silence, True, np.random.default_rng(seed), line_noise=(-66, -54))
        out = apply_line(silence, True, np.random.default_rng(seed), line_noise=(-66, -54), low_pass=(3300, 3500))
        if np.array_equal(out, noise):
            continue
        power = np.abs(np.fft.rfft(out[:16_000])) ** 2  # one bin per Hz
        assert 10 * np.log10(power[3800:].mean() / power[100:3300].mean()) < -28
        filtered += 1
    assert filtered > 5


def test_noise_and_low_pass_are_for_the_narrowband_path_only() -> None:
    audio = noisy()
    for seed in range(20):
        out = apply_line(audio, False, np.random.default_rng(seed), line_noise=(-66, -54), low_pass=(3300, 3500))
        assert out.tobytes() == audio.tobytes()


def test_a_setting_keeps_its_value_when_the_others_are_switched_on() -> None:
    audio = np.zeros(N, np.float32)
    for seed in range(20):
        alone = apply_line(audio, True, np.random.default_rng(seed), line_noise=(-66, -54))
        with_gain = apply_line(audio, True, np.random.default_rng(seed), line_noise=(-66, -54), gain_db=(-8, 0))
        assert with_gain.tobytes() == alone.tobytes()  # the gain is the talker's, the noise is the line's
        audio_alone = apply_line(noisy(), True, np.random.default_rng(seed), gain_db=(-8, 0))
        both = apply_line(noisy(), True, np.random.default_rng(seed), line_noise=(-66, -54), gain_db=(-8, 0))
        np.testing.assert_allclose(both - audio_alone, alone, atol=1e-7)


def test_upsampling_keeps_the_speech_band_and_empties_the_band_above_it_by_a_random_amount() -> None:
    audio = resample_only(noisy())
    bins = np.fft.rfftfreq(N, 1 / 16_000)
    speech, above = (bins > 100) & (bins < 3400), bins > 4625  # the edge begins at 3.4 kHz at the earliest
    behind_edge = (bins > 4400) & (bins < 4625)
    spectrum = np.fft.rfft(audio)
    power = np.abs(spectrum) ** 2
    drops, rounded, compared = [], 0, 0
    for seed in range(200):
        out = apply_upsampling(audio, np.random.default_rng(seed))
        assert out.dtype == np.float32
        assert len(out) == N
        # complex, not only the power: a delay would move the speech against its labels
        change = np.abs(np.fft.rfft(out) - spectrum)[speech] ** 2
        assert change.sum() < 1e-6 * power[speech].sum()
        after = np.abs(np.fft.rfft(out)) ** 2
        if np.array_equal(out * 32768, np.round(out * 32768)):  # its rounding noise fills the band again
            rounded += 1
        else:
            drops.append(10 * np.log10(power[above].sum() / after[above].sum()))
            if drops[-1] < 40:  # beyond that float32 limits what is measured above 4,625 Hz
                edge_drop = 10 * np.log10(power[behind_edge].sum() / after[behind_edge].sum())
                assert abs(edge_drop - drops[-1]) < 0.1  # the edge ends at 4.4 kHz at the latest
                compared += 1
    assert compared > 20
    assert 70 <= rounded <= 130
    assert -0.1 < min(drops) < 5
    assert max(drops) > 50  # our interpolator has emptied the band already, so float32 ends the drop near there


def test_the_deepest_upsampling_filter_takes_nearly_100_db() -> None:
    audio = noisy()  # full band, so that float32 leaves room for the whole range
    above = np.fft.rfftfreq(N, 1 / 16_000) > 4625
    power = (np.abs(np.fft.rfft(audio)) ** 2)[above].sum()
    outs = [apply_upsampling(audio, np.random.default_rng(seed)) for seed in range(200)]
    drops = [10 * np.log10(power / (np.abs(np.fft.rfft(out)) ** 2)[above].sum()) for out in outs]
    assert 90 < max(drops) < 101


def test_the_edge_of_the_upsampling_filter_is_100_to_600_hz_wide_and_ends_between_4_and_4_4_khz() -> None:
    audio = noisy()[:16_000]  # one bin per Hz
    bins = np.fft.rfftfreq(len(audio), 1 / 16_000)
    before, widths, ends = np.abs(np.fft.rfft(audio)), [], []
    loud = before > 0.1 * np.median(before)  # rounding noise moves the drop of a nearly empty bin
    for seed in range(1000):  # so many that both ends of the ranges are drawn with any seeds
        out = apply_upsampling(audio, np.random.default_rng(seed))
        if np.array_equal(out * 32768, np.round(out * 32768)):
            continue  # rounding noise blurs the ends of the edge
        drop = 20 * np.log10(before / np.abs(np.fft.rfft(out)))
        depth = np.median(drop[bins > 4625])
        if not 20 < depth < 60:
            continue  # so do float32 noise at a large depth and the 0.1 dB below at a small one
        edge = bins[loud & (drop > 0.1) & (drop < depth - 0.1)]
        widths.append(np.ptp(edge))
        ends.append(edge.max())
    assert len(widths) > 100
    assert 95 < min(widths) < 130
    assert 560 < max(widths) < 601
    assert 3990 < min(ends) < 4050
    assert 4350 < max(ends) <= 4400


@pytest.mark.parametrize("rms", [0.0, 0.05, 1.0])
def test_the_result_is_new_finite_float32_within_full_scale(rms: float) -> None:
    audio = np.clip(noisy(rms), -1, 1)
    before = audio.tobytes()
    for seed in range(20):
        line = apply_line(audio, True, np.random.default_rng(seed), **ALL)
        for out in (line, apply_upsampling(audio, np.random.default_rng(seed))):
            assert (out.dtype, out.shape) == (np.float32, (N,))
            assert np.isfinite(out).all()
            assert np.abs(out).max() <= 1
            assert not np.shares_memory(out, audio)
    assert audio.tobytes() == before
