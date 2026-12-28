# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import json

import numpy as np
import pytest

from openvad_bench import render, render_loss
from openvad_bench.render_loss import lost_packets
from openvad_rs import GROUP_DELAY_16K
from openvad_train.dataset import packet_loss


PACKET = 320  # 20 ms at 16 kHz
SECOND = 16_000


def voiced(n: int = 2 * SECOND) -> np.ndarray:
    """A 150 Hz tone with a weak noise floor: a concealed packet differs from the received one, and is not silent."""
    noise = np.random.default_rng(0).standard_normal(n) * 0.01
    return (0.3 * np.sin(2 * np.pi * 150 * np.arange(n) / SECOND) + noise).astype(np.float32)


def test_the_rate_is_five_percent():
    assert render_loss.LOSS_RATE == 0.05
    shares = [lost_packets(f"f/{i}", 60 * SECOND).mean() for i in range(200)]  # 600,000 packets
    assert np.mean(shares) == pytest.approx(0.05, rel=0.05)


def test_a_file_draws_its_mean_burst_from_the_training_mixture():
    fit = json.loads(packet_loss.BURSTS_FILE.read_text())["rates"]["0.05"]
    bursts = []
    for i in range(400):
        lost = lost_packets(f"f/{i}", 60 * SECOND)
        bursts.append(lost.sum() / np.count_nonzero(np.diff(lost, prepend=False) & lost))
    long = np.array(bursts) > (fit["short"] + fit["long"]) / 2
    assert long.mean() == pytest.approx(1 - fit["short_share"], abs=0.04)
    assert np.mean(np.array(bursts)[~long]) == pytest.approx(fit["short"], rel=0.05)
    assert np.mean(np.array(bursts)[long]) == pytest.approx(fit["long"], rel=0.15)


def test_a_burst_ends_after_one_second(monkeypatch):
    monkeypatch.setattr(packet_loss, "draw_mean_burst", lambda rate, rng: 500.0)
    # About 30 bursts, and without the limit 9 of 10 would be longer than it.
    files = [lost_packets(f"f/{i}", 1200 * SECOND).tobytes() for i in range(5)]
    assert max(len(burst) for lost in files for burst in lost.split(b"\0")) == 1000 // packet_loss.PACKET_MS


@pytest.mark.parametrize(("n_samples", "n_packets"), [(1, 1), (320, 1), (321, 2), (639, 2), (640, 2), (641, 3)])
def test_a_last_partial_packet_counts(n_samples, n_packets):
    assert len(lost_packets("f/1", n_samples)) == n_packets
    lost = np.zeros(n_packets, bool)
    assert len(render_loss.render(voiced(n_samples), "A", lost)) == n_samples  # `conceal` counts the same packets


def test_the_pattern_repeats_per_file_id_and_differs_between_files():
    assert np.array_equal(lost_packets("f/1", 60 * SECOND), lost_packets("f/1", 60 * SECOND))
    assert not np.array_equal(lost_packets("f/1", 60 * SECOND), lost_packets("f/2", 60 * SECOND))


def test_the_pattern_is_independent_of_the_law_draw():
    """With the law's own seed a file that loses its first packet (a draw below 0.05) would always be A-law."""
    losing = [f for f in (f"f/{i}" for i in range(4000)) if lost_packets(f, PACKET)[0]]
    share = np.mean([render.mix_law(f) == "mu" for f in losing])
    assert share == pytest.approx(0.1, abs=0.07)  # about 200 files


@pytest.mark.parametrize("law", ["A", "mu"])
@pytest.mark.parametrize("n", [1, 40, 66, 67, 3201, 2 * SECOND])
def test_no_loss_is_the_telephone_render_bit_for_bit(law, n):
    x = voiced(n)
    rendered = render_loss.render(x, law, np.zeros(-(-n // PACKET), bool))
    assert rendered.dtype == np.float32
    assert rendered.tobytes() == render.render(x, law).tobytes()


@pytest.mark.parametrize("law", ["A", "mu"])
def test_a_lost_packet_changes_the_audio_from_its_start_to_the_end_of_the_cross_fade(law):
    x = voiced()
    lost = np.zeros(len(x) // PACKET, bool)
    lost[40:42] = True
    changed = np.flatnonzero(render_loss.render(x, law, lost) != render.render(x, law))
    # the 8 kHz sample at 2 n of the decimated signal reaches 2 n - 66 to 2 n of the aligned render: the interpolator's
    # span of 33 samples to either side, 33 early because the advance takes the decimator's delay out too
    begin, end = 40 * PACKET, 42 * PACKET + 4 * 16  # the first 4 ms received after the gap are cross-faded
    span = 2 * GROUP_DELAY_16K
    assert begin - span <= changed[0] < begin
    assert end - span < changed[-1] < end
    assert len(changed) > 0.9 * (end - begin)


def test_a_file_that_loses_its_start_is_silent_until_the_first_packet_received():
    x = voiced()
    lost = np.zeros(len(x) // PACKET, bool)
    lost[:3] = True
    rendered = render_loss.render(x, "A", lost)
    assert not rendered[: 3 * PACKET - 2 * GROUP_DELAY_16K].any()
    assert np.array_equal(rendered[4 * PACKET :], render.render(x, "A")[4 * PACKET :])


@pytest.mark.parametrize("n", [40, SECOND])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_audio_is_an_error_short_or_long(n, bad):
    x = voiced(n)
    x[n // 2] = bad
    with pytest.raises(ValueError, match="non-finite"):
        render_loss.render(x, "A", np.zeros(-(-n // PACKET), bool))


@pytest.mark.parametrize("n", [40, SECOND])
@pytest.mark.parametrize("law", ["none", "a", ""])
def test_an_unknown_law_is_an_error_short_or_long(n, law):
    with pytest.raises(ValueError, match="unknown law"):
        render_loss.render(voiced(n), law, np.zeros(-(-n // PACKET), bool))


def test_the_input_is_not_modified():
    x = voiced()
    before = x.copy()
    lost = np.zeros(len(x) // PACKET, bool)
    lost[40:42] = True
    rendered = render_loss.render(x, "A", lost)
    assert np.array_equal(x, before)
    assert not np.array_equal(rendered, render.render(x, "A"))  # the loss reached the audio


@pytest.mark.parametrize(("n", "packets"), [(0, 1), (40, 0), (40, 2), (321, 1)])
def test_a_wrong_number_of_packets_is_an_error_short_or_long(n, packets):
    with pytest.raises(ValueError, match=f"but lost has {packets}"):
        render_loss.render(np.zeros(n, np.float32), "A", np.zeros(packets, bool))
