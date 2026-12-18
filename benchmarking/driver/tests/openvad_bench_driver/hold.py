# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest

from driver_support import WindowDetector
from openvad_bench_driver.hold import buffering_delay, frame_samples, hold
from openvad_bench_driver.protocol import Event
from openvad_bench_driver.stream import stream_file


SR = 16_000
F32 = np.float32


def _brute_force(events, n_samples, n_frames, causal):
    out = []
    for f in range(n_frames):
        end = min((f + 1) * 160, n_samples)
        if causal:
            value = 0.0
            for e in events:  # emission order: the last qualifying pair wins
                if e.emit_sample <= end:
                    value = e.prob
        else:  # the first pair that reaches the frame end, else the last pair
            value = next((e.prob for e in events if e.end_sample >= end), events[-1].prob if events else 0.0)
        out.append(value)
    return np.array(out, F32)


def test_hold_uses_only_emitted_pairs():
    events = [Event(640, 512, 0.9), Event(1120, 1024, 0.1)]
    got = hold(events, 1600, 10, causal=True)
    # frame ends 160, 320, 480 | 640, 800, 960 | 1120, 1280, 1440, 1600
    np.testing.assert_array_equal(got, np.array([0, 0, 0, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1], F32))
    assert got.dtype == F32


def test_hold_with_15_ms_stride():
    detector = WindowDetector(window=240, probs=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    events = stream_file(detector, np.zeros(1600, F32), SR, 160, causal=True)
    assert [e.emit_sample for e in events] == [320, 480, 800, 960, 1280, 1440]
    got = hold(events, 1600, 10, causal=True)
    np.testing.assert_array_equal(got, np.array([0, 0.1, 0.2, 0.2, 0.3, 0.4, 0.4, 0.5, 0.6, 0.6], F32))
    np.testing.assert_array_equal(got, _brute_force(events, 1600, 10, causal=True))


def test_hold_with_declared_lookahead():
    """The pair that describes audio 480 samples back is held from its emission on, not from the frame it describes."""
    detector = WindowDetector(window=320, extra=480, stamp="end+extra", probs=[0.1, 0.2, 0.3])
    events = stream_file(detector, np.zeros(1600, F32), SR, 160, causal=True)
    assert [(e.emit_sample, e.end_sample) for e in events] == [(800, 800), (1120, 1120), (1440, 1440)]
    np.testing.assert_array_equal(
        hold(events, 1600, 10, causal=True), np.array([0, 0, 0, 0, 0.1, 0.1, 0.2, 0.2, 0.3, 0.3], F32)
    )
    assert buffering_delay(events) == 0


def test_buffering_delay_is_the_largest_emit_minus_end():
    assert buffering_delay([Event(640, 512, 0.9), Event(1120, 1024, 0.1), Event(1600, 1536, 0.2)]) == 128
    assert buffering_delay([]) == 0
    understated = stream_file(
        WindowDetector(window=320, extra=480, stamp="end", probs=[0.1, 0.2, 0.3]), np.zeros(1600, F32), SR, 160, True
    )
    assert buffering_delay(understated) == 480


def test_hold_frame_count_follows_manifest():
    """Review Focus: published labels are within one frame of round(n_samples / 160); frame ends clip at n_samples."""
    events = [Event(1595, 1595, 0.7)]
    ten = hold(events, 1595, 10, causal=True)
    np.testing.assert_array_equal(ten, np.array([0] * 9 + [0.7], F32))
    eleven = hold(events, 1595, 11, causal=True)  # frame 10 ends at min(1760, 1595) = 1595, like frame 9
    np.testing.assert_array_equal(eleven, np.array([0] * 9 + [0.7, 0.7], F32))
    nine = hold(events, 1595, 9, causal=True)
    np.testing.assert_array_equal(nine, np.zeros(9, F32))
    assert (len(ten), len(eleven), len(nine)) == (10, 11, 9)


def test_hold_of_a_short_file_and_of_no_events():
    np.testing.assert_array_equal(hold([Event(100, 100, 0.8)], 100, 1, causal=True), np.array([0.8], F32))
    np.testing.assert_array_equal(hold([], 100, 1, causal=True), np.zeros(1, F32))
    assert hold([], 0, 0, causal=True).shape == (0,)


def test_hold_non_causal_keys_on_end_sample():
    events = [Event(1600, 480, 0.2), Event(1600, 960, 0.7)]
    non_causal = hold(events, 1600, 10, causal=False)
    np.testing.assert_array_equal(non_causal, np.array([0.2, 0.2, 0.2, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7], F32))
    causal = hold(events, 1600, 10, causal=True)  # emitted at the end of the file: only the last frame sees them
    np.testing.assert_array_equal(causal, np.array([0] * 9 + [0.7], F32))


@pytest.mark.parametrize(
    ("ends", "n_samples", "expected"),
    [
        ((320, 640, 960), 960, [0.1, 0.1, 0.2, 0.2, 0.3, 0.3]),
        ((320, 640, 800), 800, [0.1, 0.1, 0.2, 0.2, 0.3]),  # the last hop is clipped to the file
    ],
)
def test_hold_non_causal_places_a_pair_on_the_frames_of_its_hop(ends, n_samples, expected):
    events = [Event(n_samples, end, prob) for end, prob in zip(ends, (0.1, 0.2, 0.3), strict=True)]
    np.testing.assert_array_equal(hold(events, n_samples, len(expected), causal=False), np.array(expected, F32))


def test_hold_non_causal_without_events_is_zero():
    np.testing.assert_array_equal(hold([], 320, 2, causal=False), np.zeros(2, F32))


def test_hold_of_equal_keys():
    events = [Event(640, 512, 0.2), Event(640, 640, 0.7)]
    np.testing.assert_array_equal(hold(events, 800, 5, causal=True), np.array([0, 0, 0, 0.7, 0.7], F32))
    same_end = [Event(800, 480, 0.2), Event(800, 480, 0.7)]
    # non-causal: the first of the equal pairs covers the frames up to the shared end, the last one those past it
    np.testing.assert_array_equal(hold(same_end, 800, 5, causal=False), np.array([0.2, 0.2, 0.2, 0.7, 0.7], F32))


def test_hold_at_8_khz_uses_80_sample_frames():
    events = [Event(160, 160, 0.9)]
    at_8k = hold(events, 240, 3, causal=True, sample_rate=8_000)  # frame ends 80, 160, 240
    np.testing.assert_array_equal(at_8k, np.array([0, 0.9, 0.9], F32))
    at_16k = hold(events, 480, 3, causal=True, sample_rate=16_000)  # frame ends 160, 320, 480
    np.testing.assert_array_equal(at_16k, np.array([0.9, 0.9, 0.9], F32))


def test_hold_defaults_to_16_khz():
    events = [Event(640, 512, 0.9), Event(1120, 1024, 0.1)]
    np.testing.assert_array_equal(
        hold(events, 1600, 10, causal=True), hold(events, 1600, 10, causal=True, sample_rate=16_000)
    )


def test_hold_refuses_a_rate_that_is_not_a_multiple_of_100():
    with pytest.raises(ValueError, match="11025"):
        hold([], 1600, 10, causal=True, sample_rate=11_025)


@pytest.mark.parametrize("rate", [0, -16_000])
def test_frame_samples_refuses_a_rate_that_is_not_positive(rate):
    with pytest.raises(ValueError, match=str(rate)):
        frame_samples(rate)


def test_hold_rejects_keys_that_decrease():
    with pytest.raises(ValueError, match="must not decrease"):
        hold([Event(640, 512, 0.9), Event(480, 480, 0.1)], 1600, 10, causal=True)


@pytest.mark.parametrize("causal", [True, False])
def test_hold_matches_a_brute_force_reference(causal):
    rng = np.random.default_rng(7)
    keys = np.sort(rng.integers(0, 5001, size=40))
    events = [Event(int(k), int(k), float(p)) for k, p in zip(keys, rng.random(40), strict=True)]
    np.testing.assert_array_equal(hold(events, 5000, 32, causal), _brute_force(events, 5000, 32, causal))
