# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import io
import json
import tarfile

import numpy as np
import pytest

from openvad_train.dataset import packet_loss, packet_loss_fit
from openvad_train.dataset.packet_loss import burst_loss
from openvad_train.dataset.packet_loss_fit import (
    BINS,
    PACKETS,
    fit_bin,
    fit_gilbert_elliott,
    fit_one,
    fit_two,
    log_likelihood,
    main,
    read_traces,
)


def clips(n, rate, mean_burst, seed=0):
    g = np.random.default_rng(seed)
    drawn = np.array([burst_loss(PACKETS, rate, g, mean_burst) for _ in range(n)])
    return drawn[drawn.any(1)]


def archive(files: dict[str, bytes]) -> io.BytesIO:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    out.seek(0)
    return out


def flags(lost: np.ndarray) -> bytes:
    return b"".join(b"%d\r\n" % packet for packet in lost)


TRAIN = "test_train/train/lossy_signals/"


def test_read_traces_takes_the_train_flags_only_in_the_order_of_their_names():
    a, b = clips(2, 0.2, 2.0)
    files = {
        f"{TRAIN}9_is_lost.txt": flags(b),
        f"{TRAIN}10_is_lost.txt": flags(np.append(a, True)),  # a longer clip is cut
        f"{TRAIN}10.wav": b"RIFF",
        "test_train/test/lossy_signals/1_is_lost.txt": flags(~a),
    }
    assert np.array_equal(read_traces(archive(files)), [a, b])


@pytest.mark.parametrize("data", [b"0\r\n" * (PACKETS - 1), b"0\r\n" * PACKETS + b"2\r\n"])
def test_read_traces_refuses_short_clips_and_other_flags(data):
    with pytest.raises(ValueError, match="1_is_lost"):
        read_traces(archive({f"{TRAIN}1_is_lost.txt": data}))


def test_fit_one_finds_the_mean_burst():
    assert fit_one(clips(500, 0.1, 2.5)) == pytest.approx(2.5, rel=0.05)


def test_fit_two_finds_both_kinds_and_their_share():
    share, short, long = fit_two(np.concatenate([clips(1400, 0.1, 1.3), clips(600, 0.1, 5.0, seed=1)]))
    assert (share, short, long) == pytest.approx((0.7, 1.3, 5.0), rel=0.07)


def test_fit_gilbert_elliott_finds_the_bad_periods():
    g = np.random.default_rng(0)
    lost = np.array([burst_loss(PACKETS, 0.2, g, 8.0) & (g.random(PACKETS) < 0.5) for _ in range(600)])
    assert fit_gilbert_elliott(lost[lost.any(1)]) == pytest.approx((8.0, 0.5), rel=0.15)


def test_the_likelihood_of_one_clip_by_hand():
    half = np.array([[False, True, True, False]])  # at a mean of 2 packets every step has the probability 1/2
    assert log_likelihood(half, 2.0) == pytest.approx(4 * np.log(1 / 2))
    # Bad half of the time, whatever came before, and half of it lost: every packet is lost with 1/4.
    quarter = np.array([[False, True, False, False]])
    assert log_likelihood(quarter, 2.0, 0.5) == pytest.approx(np.log(1 / 4) + 3 * np.log(3 / 4))


def test_main_writes_the_numbers_and_no_trace(monkeypatch, tmp_path):
    lost = np.concatenate([clips(60, rate, burst, seed=i) for i, rate in enumerate(BINS) for burst in (1.2, 4.0)])
    path = tmp_path / "test_train.tar.gz"
    path.write_bytes(archive({f"{TRAIN}{i}_is_lost.txt": flags(clip) for i, clip in enumerate(lost)}).getvalue())
    monkeypatch.setattr(packet_loss_fit, "BURSTS_FILE", tmp_path / "bursts.json")
    main(path)
    written = json.loads((tmp_path / "bursts.json").read_text())
    assert written["clips"] == len(lost)
    assert [float(rate) for rate in written["rates"]] == list(BINS)
    assert all(1.0 < fit["short"] < fit["long"] for fit in written["rates"].values())
    assert all(0.0 < fit["short_share"] < 1.0 for fit in written["rates"].values())
    for fit in written["rates"].values():
        log_likelihoods, lead = fit["held_out_log_likelihood"], fit["two_chains_over_one"]
        difference = log_likelihoods["two_chains"] - log_likelihoods["one_chain"]
        assert lead["lead"] == pytest.approx(difference, abs=0.02)
        assert lead["interval_95"] > 0.0
        models = ["traces", "one_chain", "gilbert_elliott", "two_chains"]
        assert list(fit["bursts_over_120_ms"]) == list(fit["gaps_over_200_ms"]) == models
    assert (tmp_path / "bursts.json").stat().st_size < 5000


def test_the_drawn_comparison_has_the_cap_of_the_generator(monkeypatch):
    longest = []

    def recording(n_packets, rate, rng, mean_burst, cap=None):
        longest.append(cap)
        return burst_loss(n_packets, rate, rng, mean_burst, cap)

    monkeypatch.setattr(packet_loss_fit, "burst_loss", recording)
    fit_bin(clips(60, 0.1, 2.0), np.random.default_rng(0))
    assert longest
    assert set(longest) == {packet_loss.LONGEST_BURST}


def test_the_committed_fit_covers_every_rate_of_training():
    written = json.loads(packet_loss.BURSTS_FILE.read_text())
    assert [float(rate) for rate in written["rates"]] == list(packet_loss._RATES) == list(BINS)
    assert written["archive"]["bytes"] == 10_890_052_924  # the published size, so the whole archive was read
