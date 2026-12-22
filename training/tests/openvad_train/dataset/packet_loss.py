# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest

from openvad_train.dataset.packet_loss import burst_loss, draw_loss


RATES = (0.01, 0.03, 0.05, 0.10, 0.20)


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def burst_lengths(lost: np.ndarray) -> np.ndarray:
    edges = np.flatnonzero(np.diff(np.concatenate(([False], lost, [False])).astype(np.int8)))
    return edges[1::2] - edges[::2]


@pytest.mark.parametrize(
    ("rate", "mean_burst"), [(0.01, 2.0), (0.03, 2.0), (0.05, 2.0), (0.1, 2.0), (0.2, 2.0), (0.1, 4.0)]
)
def test_burst_loss_has_the_rate_and_the_mean_burst_length(rate, mean_burst):
    args = () if mean_burst == 2.0 else (mean_burst,)  # 2.0 is the default
    lost = burst_loss(500_000, rate, rng(), *args)
    assert lost.mean() == pytest.approx(rate, rel=0.1)
    assert burst_lengths(lost).mean() == pytest.approx(mean_burst, rel=0.07)


def test_the_start_of_a_call_loses_as_much_as_the_rest():
    g = rng()
    lost = np.stack([burst_loss(10, 0.2, g) for _ in range(20_000)])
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


def test_zero_rate_loses_nothing():
    assert not burst_loss(10_000, 0.0, rng()).any()


def test_draw_loss_is_lossless_half_the_time_and_otherwise_takes_each_rate_equally_often():
    g = rng()
    shares = np.array([draw_loss(20_000, g).mean() for _ in range(600)])
    lossy = shares[shares > 0]
    assert 1 - len(lossy) / len(shares) == pytest.approx(0.5, abs=0.06)
    # 20 000 packets put a call's share close enough to its rate to tell the five rates apart.
    nearest = np.abs(lossy[:, None] - np.array(RATES)).argmin(axis=1)
    assert np.bincount(nearest, minlength=len(RATES)) / len(lossy) == pytest.approx([0.2] * 5, abs=0.07)
    assert [lossy[nearest == i].mean() for i in range(len(RATES))] == pytest.approx(RATES, rel=0.1)


def test_draw_loss_takes_the_same_number_of_draws_whatever_the_outcome():
    outcomes = set()
    for seed in range(20):
        used, fresh = rng(seed), rng(seed)
        outcomes.add(bool(draw_loss(200, used).any()))
        fresh.random(202)
        assert used.random() == fresh.random()
    assert outcomes == {False, True}


@pytest.mark.parametrize("fn", [draw_loss, lambda n, g: burst_loss(n, 0.2, g)])
def test_the_same_seed_gives_the_same_pattern(fn):
    patterns = [fn(500, rng(seed)) for seed in range(8)]
    assert all(np.array_equal(p, fn(500, rng(seed))) for seed, p in enumerate(patterns))
    assert len({p.tobytes() for p in patterns}) > 1


@pytest.mark.parametrize("n", [0, 1])
@pytest.mark.parametrize("fn", [draw_loss, lambda n, g: burst_loss(n, 0.2, g)])
def test_zero_and_one_packet(fn, n):
    lost = fn(n, rng())
    assert lost.shape == (n,)
    assert lost.dtype == np.bool_


@pytest.mark.parametrize("rate", [-0.01, 1.0, 1.5, float("nan")])
def test_rate_outside_zero_to_one_raises(rate):
    with pytest.raises(ValueError, match="rate"):
        burst_loss(10, rate, rng())


@pytest.mark.parametrize("mean_burst", [0.99, 0.0, -2.0, float("nan")])
def test_mean_burst_below_one_raises(mean_burst):
    with pytest.raises(ValueError, match="mean_burst"):
        burst_loss(10, 0.1, rng(), mean_burst)


@pytest.mark.parametrize(("rate", "mean_burst"), [(0.51, 1.0), (0.9, 2.0)])
def test_rate_the_mean_burst_cannot_reach_raises(rate, mean_burst):
    with pytest.raises(ValueError, match="good to bad"):
        burst_loss(10, rate, rng(), mean_burst)
