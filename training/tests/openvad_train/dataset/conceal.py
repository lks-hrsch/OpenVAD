# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest

from openvad_train.dataset.conceal import conceal, fill_zeros, silent_frames


RATES = pytest.mark.parametrize("rate", [8000, 16000])


def noise(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-0.5, 0.5, n).astype(np.float32)


def harmonic(freq: float, rate: int, packets: int = 12) -> np.ndarray:
    """A tone with five harmonics falling as 1/k, away from zero where a packet of the 100 Hz tone starts."""
    t = np.arange(packets * rate // 50) / rate
    k = np.arange(1, 6)[:, None]
    return np.sum(0.27 / k * np.sin(2 * np.pi * freq * k * t + 1), axis=0).astype(np.float32)


def losing(n_packets: int, *lost: int) -> np.ndarray:
    pattern = np.zeros(n_packets, bool)
    pattern[list(lost)] = True
    return pattern


def level(rate: int, n: int) -> np.ndarray:
    """The stated level of a gap: full for 10 ms, then linear to zero at 60 ms."""
    ms = np.arange(n) / rate * 1000
    return np.interp(ms, [10, 60], [1, 0])


@RATES
def test_without_a_loss_the_result_is_a_bitwise_copy(rate):
    x = noise(rate // 10 + 7)
    out = conceal(x, losing(6), rate)
    assert out is not x
    assert out.dtype == np.float32
    assert out.tobytes() == x.tobytes()


@RATES
def test_the_input_is_not_modified(rate):
    x, lost = noise(rate // 5), losing(10, 3, 4, 7)
    x_before, lost_before = x.copy(), lost.copy()
    conceal(x, lost, rate)
    assert np.array_equal(x, x_before)
    assert np.array_equal(lost, lost_before)


@RATES
def test_only_the_gap_and_the_4_ms_after_it_change(rate):
    x = noise(rate // 5)
    packet, fade = rate // 50, rate // 250
    out = conceal(x, losing(10, 4), rate)
    changed = np.flatnonzero(out != x)
    assert changed.min() == 4 * packet
    assert changed.max() == 5 * packet + fade - 1


@RATES
def test_lost_samples_are_never_read(rate):
    x, lost = noise(rate // 5 + 9), losing(11, 0, 3, 5, 6, 10)
    out = conceal(x, lost, rate)
    in_lost = np.repeat(lost, rate // 50)[: len(x)]
    for replacement in (noise(len(x), seed=1), np.full(len(x), np.nan, np.float32)):
        other = conceal(np.where(in_lost, replacement, x), lost, rate)
        assert other.tobytes() == out.tobytes()
    assert np.isfinite(out).all()


@RATES
def test_output_depends_on_no_later_sample(rate):
    x, lost = noise(rate // 5), losing(10, 2, 5, 6)
    packet = rate // 50
    out = conceal(x, lost, rate)
    for t in (2 * packet, 3 * packet, 3 * packet + 5, 5 * packet - 1, 6 * packet + 11, 7 * packet, 7 * packet + 3):
        later = x.copy()
        later[t:] = noise(len(x) - t, seed=1)
        assert conceal(later, lost, rate)[:t].tobytes() == out[:t].tobytes()


@pytest.mark.parametrize(
    ("rate", "freq", "lost", "tolerance"),
    [
        *((rate, 100, lost, 1e-5) for rate in (8000, 16000) for lost in ((6,), (1,), (0, 2), (4, 6))),
        *((rate, 180, lost, 0.04) for rate in (8000, 16000) for lost in ((6,), (1,))),
        (8000, 180, (4, 6), 0.3),
        (16000, 180, (4, 6), 0.04),
    ],
)
def test_a_harmonic_tone_continues_for_10_ms(rate, freq, lost, tolerance):
    # The tolerance is relative to the peak. 100 Hz has a whole number of samples per period. A period of 180 Hz is
    # 44.4 or 88.9 samples: a whole lag misses it by up to half a sample, and by one after the second repetition,
    # which moves this tone by up to 0.3 at 8 kHz. Most cases find a lag of 89, two periods at 8 kHz, and miss less.
    x = harmonic(freq, rate)
    begin = lost[-1] * (rate // 50)
    filled = slice(begin, begin + rate // 100)
    out = conceal(x, losing(12, *lost), rate)
    assert np.max(np.abs(out[filled] - x[filled])) < tolerance * np.max(np.abs(x))


@RATES
@pytest.mark.parametrize("period_ms", [5, 10, 15])
def test_the_last_period_is_repeated_for_periods_of_5_to_15_ms(rate, period_ms):
    # Noise that repeats itself, growing, only just before the gap: no multiple of the period fits as well.
    x = noise(rate // 10)
    begin, period = 4 * (rate // 50), period_ms * (rate // 1000)
    n = rate // 50 + period
    x[begin - n : begin] = np.resize(noise(period, seed=1), n) * np.linspace(0.5, 1, n)
    out = conceal(x, losing(5, 4), rate)
    after_the_blend = np.arange(period // 4, min(period, rate // 100))
    assert np.array_equal(out[begin + after_the_blend], x[begin - period + after_the_blend])


@RATES
def test_the_level_counts_across_consecutive_packets_and_ends_in_zeros(rate):
    x = harmonic(100, rate)
    packet = rate // 50
    out = conceal(x, losing(12, 4, 5, 6, 7, 8), rate)
    gap = slice(4 * packet, 9 * packet)
    assert np.allclose(out[gap], x[gap] * level(rate, 5 * packet), rtol=0, atol=1e-5)
    assert not out[7 * packet : 9 * packet].any()


@RATES
def test_the_first_received_packet_is_faded_in_from_the_repetition(rate):
    x = harmonic(100, rate)
    packet, fade = rate // 50, rate // 250
    end = 5 * packet
    received = x.copy()
    received[end:] = 0
    out = conceal(received, losing(12, 4), rate)
    # What is left of the repetition falls in a straight line, on top of the level of the gap.
    repetition = x[end : end + fade] * level(rate, packet + fade)[packet:]
    share = 1 - np.arange(1, fade + 1) / (fade + 1)
    assert np.allclose(out[end : end + fade], repetition * share, rtol=0, atol=1e-5)
    assert not out[end + fade :].any()


@RATES
def test_the_joins_are_continuous(rate):
    # The tone grows by 5 % per ms, so an unblended repetition would jump back at the start of every period.
    x = harmonic(100, rate, packets=4)
    x *= np.exp(0.05 * (np.arange(len(x)) / rate * 1000 - 80)).astype(np.float32)
    packet = rate // 50
    out = conceal(x, losing(4, 2), rate)
    steps = np.abs(np.diff(out))
    joins = 2 * packet - 1 + np.arange(2) * (rate // 100)
    assert steps[joins].max() < 1.1 * np.abs(np.diff(x[: 2 * packet])).max()


@RATES
@pytest.mark.parametrize(
    ("sound", "onset_ms", "decay_ms"), [("noise", 80, np.inf), ("unvoiced burst", 20, np.inf), ("plosive", 10, 10)]
)
def test_a_gap_is_never_louder_than_the_period_it_repeats(rate, sound, onset_ms, decay_ms):
    # Near silence, then a sound that sets in `onset_ms` before the gap; its join is as rough as noise gets.
    ms, begin = rate // 1000, 4 * (rate // 50)
    since_ms = np.arange(rate // 10) / ms - (80 - onset_ms)
    envelope = np.where(since_ms < 0, 0.01, np.exp(-np.maximum(since_ms, 0) / decay_ms))
    for seed in range(20):
        x = noise(rate // 10 + 1, seed)
        x = ((x[1:] if sound == "noise" else np.diff(x)) * envelope).astype(np.float32)
        out = conceal(x, losing(5, 4), rate)
        # Past its blended quarter the gap is a copy of the period, which shows its length.
        period = next(
            p
            for p in range(5 * ms, 15 * ms + 1)
            if np.array_equal(out[begin + p // 4 : begin + 5 * ms], x[begin - p + p // 4 : begin - p + 5 * ms])
        )
        assert np.abs(out[begin:]).max() <= np.abs(x[begin - period : begin]).max()


@RATES
def test_the_first_packet_lost_gives_zeros_and_a_fade_in(rate):
    x = noise(rate // 10)
    packet, fade = rate // 50, rate // 250
    out = conceal(x, losing(5, 0, 1), rate)
    assert not out[: 2 * packet].any()
    begin = 2 * packet
    share = np.arange(1, fade + 1) / (fade + 1)
    assert np.allclose(out[begin : begin + fade], x[begin : begin + fade] * share, rtol=0, atol=1e-6)
    assert np.array_equal(out[begin + fade :], x[begin + fade :])


@RATES
def test_the_last_packet_lost_is_filled(rate):
    x = harmonic(100, rate)
    packet = rate // 50
    out = conceal(x, losing(12, 11), rate)
    assert len(out) == len(x)
    assert np.allclose(out[-packet:], x[-packet:] * level(rate, packet), rtol=0, atol=1e-5)


@RATES
@pytest.mark.parametrize("extra", [1, 50])
def test_a_partial_last_packet_counts_as_a_packet(rate, extra):
    packet = rate // 50
    x = harmonic(100, rate)[: 6 * packet + extra]
    lost_last = conceal(x, losing(7, 6), rate)
    assert np.allclose(lost_last, x, rtol=0, atol=1e-5)  # shorter than 10 ms, so at full level
    after_gap = conceal(x, losing(7, 5), rate)
    assert len(after_gap) == len(x)
    assert after_gap[6 * packet] != x[6 * packet]  # the cross-fade reaches into it, however short it is


@RATES
def test_all_packets_lost_gives_zeros(rate):
    assert not conceal(noise(rate // 10 + 1), np.ones(6, bool), rate).any()


@RATES
@pytest.mark.filterwarnings("error")
def test_silence_before_a_gap_gives_silence(rate):
    x = np.zeros(rate // 10, np.float32)
    assert not conceal(x, losing(5, 2, 3), rate).any()


def test_empty_audio_stays_empty():
    assert len(conceal(np.zeros(0, np.float32), np.zeros(0, bool), 16000)) == 0


@pytest.mark.parametrize("fill", [conceal, fill_zeros])
@pytest.mark.parametrize("rate", [0, 11025, 44100, 48000])
def test_other_rates_raise(fill, rate):
    with pytest.raises(ValueError, match="sample_rate"):
        fill(noise(1600), losing(5), rate)


@RATES
@pytest.mark.parametrize("fill", [conceal, fill_zeros])
@pytest.mark.parametrize("n_lost", [0, 5, 7])
def test_a_wrong_length_of_lost_raises(rate, fill, n_lost):
    with pytest.raises(ValueError, match="6 packets"):
        fill(noise(rate // 10 + 1), np.zeros(n_lost, bool), rate)


@RATES
@pytest.mark.parametrize(
    ("lost_packets", "silent"),
    [
        (range(5, 8), []),  # 60 ms: the fill reaches zero as the gap ends
        (range(5, 9), [16, 17]),
        (range(5, 11), [16, 17, 18, 19, 20, 21]),
        (range(2), [0, 1, 2, 3]),  # nothing received yet, so silence from the start
        (range(16, 20), [38, 39]),
        ([5, 6, 7, 9, 10, 11], []),  # one packet received between two gaps
        (range(20), list(range(40))),
        ([], []),
    ],
)
def test_the_frames_silenced_by_concealment(rate, lost_packets, silent):
    lost = losing(20, *lost_packets)
    assert np.flatnonzero(silent_frames(lost)).tolist() == silent
    frames = conceal(noise(rate * 2 // 5), lost, rate).reshape(40, -1)
    assert np.flatnonzero((frames == 0).all(axis=1)).tolist() == silent


@RATES
def test_fill_zeros_silences_the_lost_packets_and_nothing_else(rate):
    x, packet = noise(rate // 10 + 7), rate // 50  # the last packet is a partial one
    before = x.copy()
    out = fill_zeros(x, losing(6, 0, 3, 5), rate)
    assert out.dtype == np.float32
    assert np.array_equal(x, before)
    for i in range(6):
        part = slice(i * packet, (i + 1) * packet)
        assert np.array_equal(out[part], np.zeros_like(x[part]) if i in (0, 3, 5) else x[part])
