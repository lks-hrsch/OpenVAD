# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import json
from typing import cast

import numpy as np
import pytest

from openvad_rs import decimate_2x, interpolate_2x
from openvad_train.dataset import packet_loss
from openvad_train.dataset.conceal import conceal, silent_frames
from openvad_train.dataset.g711 import alaw_roundtrip, mulaw_roundtrip
from openvad_train.dataset.labels import frame_count
from openvad_train.dataset.narrowband import apply_narrowband, label_shift_samples
from openvad_train.dataset.packet_loss import BURSTS_FILE, apply_channel, burst_loss, draw_loss, draw_mean_burst


RATES = (0.01, 0.03, 0.05, 0.10, 0.20)
SHARES = (0.35, 0.25, 0.20, 0.12, 0.08)  # of the calls that lose packets
FITS = json.loads(BURSTS_FILE.read_text())["rates"]


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def burst_lengths(lost: np.ndarray) -> np.ndarray:
    edges = np.flatnonzero(np.diff(np.concatenate(([False], lost, [False])).astype(np.int8)))
    return edges[1::2] - edges[::2]


@pytest.mark.parametrize(
    ("rate", "mean_burst"), [(0.01, 1.4), (0.03, 1.4), (0.05, 1.4), (0.1, 1.4), (0.2, 1.4), (0.05, 4.5), (0.2, 4.5)]
)
def test_burst_loss_has_the_rate_and_the_mean_burst_length(rate, mean_burst):
    lost = burst_loss(500_000, rate, rng(), mean_burst)
    assert lost.mean() == pytest.approx(rate, rel=0.1)
    assert burst_lengths(lost).mean() == pytest.approx(mean_burst, rel=0.07)


def test_the_start_of_a_call_loses_as_much_as_the_rest():
    g = rng()
    lost = np.stack([burst_loss(10, 0.2, g, 2.0) for _ in range(20_000)])
    assert lost[:, 0].mean() == pytest.approx(0.2, abs=0.01)
    assert lost[:, -1].mean() == pytest.approx(0.2, abs=0.01)


def test_mean_burst_of_one_at_half_rate_alternates():
    lost = burst_loss(100, 0.5, rng(), mean_burst=1.0)
    assert np.array_equal(lost[1:], ~lost[:-1])


@pytest.mark.parametrize(("rate", "mean_burst"), [(0.8, 4.0), (0.9, 9.0)])
def test_a_good_to_bad_probability_of_exactly_one_is_valid(rate, mean_burst):
    lost = burst_loss(10_000, rate, rng(), mean_burst)
    assert (lost[1:] | lost[:-1]).all()  # a good packet is always followed by a lost one
    assert lost.mean() == pytest.approx(rate, rel=0.05)


def test_a_cap_ends_a_burst_and_changes_nothing_before_it():
    free, capped = burst_loss(200_000, 0.1, rng(), 10.0), burst_loss(200_000, 0.1, rng(), 10.0, longest=50)
    assert burst_lengths(free).max() > 50
    assert burst_lengths(capped).max() == 50
    differs = int(np.argmax(free != capped))
    assert free[differs - 50 : differs + 1].all()  # the first change is the packet after 50 lost ones
    assert not capped[differs]


def test_a_cap_of_50_at_a_mean_of_10_costs_less_than_one_percent_of_the_rate_and_the_mean_burst():
    # The same draws with and without the cap, so the difference is the cap's alone; about 100 bursts reach it.
    free, capped = burst_loss(2_000_000, 0.1, rng(), 10.0), burst_loss(2_000_000, 0.1, rng(), 10.0, longest=50)
    assert 0.99 < capped.mean() / free.mean() < 1
    assert 0.99 < burst_lengths(capped).mean() / burst_lengths(free).mean() < 1


@pytest.mark.parametrize("longest", [0, -1])
def test_a_cap_below_one_raises(longest):
    with pytest.raises(ValueError, match="longest"):
        burst_loss(10, 0.1, rng(), 2.0, longest)


def test_a_cap_takes_no_further_draws():
    used, fresh = rng(), rng()
    burst_loss(500, 0.2, used, 10.0, longest=3)
    fresh.random(500)
    assert used.random() == fresh.random()


def test_zero_rate_loses_nothing():
    assert not burst_loss(10_000, 0.0, rng(), 2.0).any()


class FixedDraws:
    """In place of a generator: gives these draws in their order."""

    def __init__(self, *draws: float) -> None:
        self._draws = iter(draws)

    def random(self, size: int | None = None) -> float | np.ndarray:
        return next(self._draws) if size is None else np.array([next(self._draws) for _ in range(size)])


def fixed(*draws: float) -> np.random.Generator:
    return cast(np.random.Generator, FixedDraws(*draws))


PICKS = (0.0, 0.3499, 0.35, 0.5999, 0.6, 0.7999, 0.8, 0.9199, 0.92, 0.9999)


@pytest.mark.parametrize(("pick", "rate"), list(zip(PICKS, np.repeat(RATES, 2), strict=True)))
def test_the_second_draw_picks_the_rate_by_the_shares(pick, rate):
    # The first packet is lost when its own draw is below the rate.
    assert draw_loss(1, fixed(0.5, pick, 0.0, rate - 1e-9)).tolist() == [True]
    assert draw_loss(1, fixed(0.5, pick, 0.0, rate)).tolist() == [False]
    assert draw_loss(1, fixed(0.4999, pick, 0.0, 0.0)).tolist() == [False]  # the first draw says lossless


@pytest.mark.parametrize(("pick", "rate"), list(zip(PICKS[::2], RATES, strict=True)))
@pytest.mark.parametrize(("past_the_share", "kind"), [(-0.5, "short"), (-1e-9, "short"), (0.0, "long"), (0.3, "long")])
def test_one_draw_picks_the_mean_burst_of_the_rate(pick, rate, past_the_share, kind):
    mean_burst, draw = FITS[str(rate)][kind], FITS[str(rate)]["short_share"] + past_the_share
    assert draw_mean_burst(rate, fixed(draw)) == mean_burst
    # `draw_loss` takes it third: after a lost packet the next one is lost when its draw is below 1 - 1 / mean_burst.
    stay = 1 - 1 / mean_burst
    assert draw_loss(2, fixed(0.5, pick, draw, 0.0, stay - 1e-9)).tolist() == [True, True]
    assert draw_loss(2, fixed(0.5, pick, draw, 0.0, stay + 1e-9)).tolist() == [True, False]


def test_a_rate_without_a_fit_raises():
    with pytest.raises(KeyError, match=r"0\.4"):
        draw_mean_burst(0.4, rng())


def test_a_burst_ends_after_one_second():
    lost = draw_loss(200, fixed(0.5, 0.0, 0.0, *[0.0] * 200))  # every draw says lost
    assert burst_lengths(lost).tolist() == [50, 50, 50, 47]


def test_the_mean_bursts_are_drawn_by_their_fitted_shares():
    g = rng()
    bursts = [draw_mean_burst(0.05, g) for _ in range(5000)]
    assert bursts.count(FITS["0.05"]["short"]) / len(bursts) == pytest.approx(FITS["0.05"]["short_share"], abs=0.02)
    assert set(bursts) == {FITS["0.05"]["short"], FITS["0.05"]["long"]}


def test_draw_loss_is_lossless_half_the_time_and_otherwise_draws_the_rates_and_bursts_by_their_shares():
    g = rng()
    calls = [draw_loss(10_000, g) for _ in range(1600)]
    lossy = [lost for lost in calls if lost.any()]
    assert 1 - len(lossy) / len(calls) == pytest.approx(0.5, abs=0.05)
    # 10 000 packets put a call's share and mean burst close enough to the drawn ones to tell them apart.
    shares = np.array([lost.mean() for lost in lossy])
    nearest = np.abs(shares[:, None] - np.array(RATES)).argmin(axis=1)
    assert np.bincount(nearest, minlength=len(RATES)) / len(lossy) == pytest.approx(SHARES, abs=0.05)
    assert [shares[nearest == i].mean() for i in range(len(RATES))] == pytest.approx(RATES, rel=0.1)
    between = np.array([(FITS[str(rate)]["short"] + FITS[str(rate)]["long"]) / 2 for rate in RATES])
    long = np.array([burst_lengths(lost).mean() for lost in lossy]) > between[nearest]
    long_share = sum(s * (1 - FITS[str(rate)]["short_share"]) for s, rate in zip(SHARES, RATES, strict=True))
    assert long.mean() == pytest.approx(long_share, abs=0.05)
    assert long[nearest <= 1].any()
    assert long[nearest > 1].any()


def test_draw_loss_takes_the_same_number_of_draws_whatever_the_outcome():
    outcomes = set()
    for seed in range(20):
        used, fresh = rng(seed), rng(seed)
        outcomes.add(bool(draw_loss(200, used).any()))
        fresh.random(203)
        assert used.random() == fresh.random()
    assert outcomes == {False, True}


@pytest.mark.parametrize("fn", [draw_loss, lambda n, g: burst_loss(n, 0.2, g, 2.0)])
def test_the_same_seed_gives_the_same_pattern(fn):
    patterns = [fn(500, rng(seed)) for seed in range(8)]
    assert all(np.array_equal(p, fn(500, rng(seed))) for seed, p in enumerate(patterns))
    assert len({p.tobytes() for p in patterns}) > 1


@pytest.mark.parametrize("n", [0, 1])
@pytest.mark.parametrize("fn", [draw_loss, lambda n, g: burst_loss(n, 0.2, g, 2.0)])
def test_zero_and_one_packet(fn, n):
    lost = fn(n, rng())
    assert lost.shape == (n,)
    assert lost.dtype == np.bool_


@pytest.mark.parametrize("rate", [-0.01, 1.0, 1.5, float("nan")])
def test_rate_outside_zero_to_one_raises(rate):
    with pytest.raises(ValueError, match="rate"):
        burst_loss(10, rate, rng(), 2.0)


@pytest.mark.parametrize("mean_burst", [0.99, 0.0, -2.0, float("nan")])
def test_mean_burst_below_one_raises(mean_burst):
    with pytest.raises(ValueError, match="mean_burst"):
        burst_loss(10, 0.1, rng(), mean_burst)


@pytest.mark.parametrize(("rate", "mean_burst"), [(0.51, 1.0), (0.9, 2.0)])
def test_rate_the_mean_burst_cannot_reach_raises(rate, mean_burst):
    with pytest.raises(ValueError, match="good to bad"):
        burst_loss(10, rate, rng(), mean_burst)


BANDS = ("wide", "narrow_leg", "narrow_native")


def noise(n: int) -> np.ndarray:
    return rng().uniform(-0.5, 0.5, n).astype(np.float32)


def draws(seed: int, n: int) -> tuple[float, np.ndarray]:
    """The law draw and the lost packets `apply_channel` takes from `rng(seed)` for `n` samples at 16 kHz."""
    g = rng(seed)
    law = g.random(2)[1]
    return law, draw_loss(-(-n // 320), g)


@pytest.mark.parametrize("band", BANDS)
@pytest.mark.parametrize("p_narrow", [(), (0.0,), (1.0,)])
def test_without_a_loss_apply_channel_is_apply_narrowband(band, p_narrow):
    x = noise(1601)
    lossless = [seed for seed in range(80) if not draws(seed, len(x))[1].any()]
    assert {bool(draws(seed, len(x))[0] < 0.9) for seed in lossless} == {False, True}  # both G.711 laws
    for seed in lossless:
        out, silent = apply_channel(x, band, rng(seed), *p_narrow)
        expected = apply_narrowband(x, band, rng(seed), *p_narrow)
        assert (out is x) == (expected is x)
        assert not silent.any()
        assert out.tobytes() == expected.tobytes()


@pytest.mark.parametrize(("band", "p_narrow"), [("wide", 1.0), ("narrow_leg", 0.0)])
def test_on_the_narrowband_path_the_loss_is_concealed_at_8_khz_after_g711(band, p_narrow):
    x = noise(16001)
    before = x.copy()
    seen = set()
    for seed in range(100):
        law, lost = draws(seed, len(x))
        g711 = alaw_roundtrip if law < 0.9 else mulaw_roundtrip
        expected = interpolate_2x(conceal(g711(decimate_2x(x)), lost, 8000))[: len(x)]
        assert apply_channel(x, band, rng(seed), p_narrow)[0].tobytes() == expected.tobytes()
        seen.add((g711, bool(lost.any())))
    assert len(seen) == 4  # both laws, with and without a loss
    assert np.array_equal(x, before)


def test_a_wide_sample_that_stays_wideband_is_concealed_at_16_khz():
    x = noise(16001)
    before = x.copy()
    seen = set()
    for seed in range(20):
        lost = draws(seed, len(x))[1]
        out, _ = apply_channel(x, "wide", rng(seed), 0.0)
        assert (out is x) == (not lost.any())
        assert out.tobytes() == conceal(x, lost, 16000).tobytes()
        seen.add(bool(lost.any()))
    assert seen == {False, True}
    assert np.array_equal(x, before)


def test_real_calls_are_never_touched():
    x = noise(16000)
    long_gaps = [seed for seed in range(300) if silent_frames(draws(seed, len(x))[1]).any()]
    assert long_gaps
    for seed in long_gaps:
        out, silent = apply_channel(x, "narrow_native", rng(seed), 1.0)
        assert out is x
        assert silent.shape == (100,)
        assert not silent.any()


def choose_loss(monkeypatch: pytest.MonkeyPatch, lost: np.ndarray) -> None:
    """Every later `apply_channel` loses these packets, whatever its generator."""
    monkeypatch.setattr(packet_loss, "draw_loss", lambda *_: lost)


@pytest.mark.parametrize("p_narrow", [0.0, 1.0])
def test_the_fill_of_a_lost_packet_lands_in_its_frames(monkeypatch, p_narrow):
    x = noise(3200)
    packet = 4
    choose_loss(monkeypatch, np.arange(10) == packet)
    out, _ = apply_channel(x, "wide", rng(), p_narrow)
    clean = apply_narrowband(x, "wide", rng(), p_narrow)
    delay = label_shift_samples() if p_narrow else 0
    begin, end = 320 * packet, 320 * (packet + 1)
    changed = np.flatnonzero(out != clean)
    assert changed.min() >= begin
    assert changed.max() < end + 64 + delay  # 64 samples: the 4 ms cross-fade into the next packet
    assert np.mean(out[begin + delay : end] != clean[begin + delay : end]) > 0.95


@pytest.mark.parametrize("band", BANDS)
@pytest.mark.parametrize("p_narrow", [0.0, 1.0])
@pytest.mark.parametrize("n", [0, 1, 321, 16000])
def test_apply_channel_takes_the_same_draws_whatever_the_band_and_outcome(band, p_narrow, n):
    for seed in range(8):
        used, fresh = rng(seed), rng(seed)
        assert [len(a) for a in apply_channel(noise(n), band, used, p_narrow)] == [n, frame_count(n)]
        fresh.random(2)
        draw_loss(-(-n // 320), fresh)
        assert used.random() == fresh.random()


@pytest.mark.parametrize(
    ("band", "p_narrow", "match"),
    [("Wide", 0.35, "unknown band"), ("wide", -0.1, "p_narrow"), ("wide", 1.1, "p_narrow")],
)
def test_apply_channel_rejects_what_apply_narrowband_rejects(band, p_narrow, match):
    with pytest.raises(ValueError, match=match):
        apply_channel(noise(320), band, rng(), p_narrow)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_concealing_the_wideband_signal_rejects_non_finite_audio(bad):
    x = noise(16000)
    x[100] = bad
    seed = next(s for s in range(100) if draws(s, len(x))[1].any())
    with pytest.raises(ValueError, match="1 non-finite"):
        apply_channel(x, "wide", rng(seed), 0.0)


@pytest.mark.parametrize("n", [16_000, 15_890])  # 15 890: the last packet and the last frame are partial
@pytest.mark.parametrize("p_narrow", [0.0, 1.0])
def test_the_frames_reported_silent_are_those_with_more_than_half_their_samples_silenced(monkeypatch, p_narrow, n):
    x = noise(n)

    def checked(seed: int) -> np.ndarray:
        out, silent = apply_channel(x, "wide", rng(seed), p_narrow)
        zeros = [np.mean(out[160 * i : 160 * (i + 1)] == 0) > 0.5 for i in range(frame_count(n))]
        assert silent.dtype == np.bool_
        assert silent.tolist() == zeros
        return silent

    assert sum(int(checked(seed).sum()) for seed in range(600)) > 0
    lost = np.zeros(-(-n // 320), bool)
    lost[:1] = lost[-5:] = True  # silence at both ends
    choose_loss(monkeypatch, lost)
    silent = checked(0)
    assert silent[0]
    assert silent[-1]
