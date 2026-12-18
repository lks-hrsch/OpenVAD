# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The two detectors through the driver's own stream loop and hold: the 160-sample grid, what the hold makes of it, and
the level of the trailing window."""

import numpy as np
import pytest
from openvad_bench_driver import hold, stream_file
from openvad_bench_driver.run import REQUIRED_META

from openvad_adapter_trivial._detectors import AllSpeech, RmsEnergy
from openvad_adapter_trivial._rms import WINDOW


SAMPLE_RATE = 16_000
CHUNKS = [512, 320, 97]
DETECTORS = {"all-speech": AllSpeech, "rms-energy": RmsEnergy}


def events(det, x: np.ndarray, chunk: int):
    return stream_file(det, x, SAMPLE_RATE, chunk, True)


def pairs(det, x: np.ndarray, chunk: int) -> list[tuple[int, float]]:
    return [(e.end_sample, e.prob) for e in events(det, x, chunk)]


@pytest.mark.parametrize("chunk", CHUNKS)
def test_all_speech_pairs_sit_on_the_hop_grid_at_every_chunk_size(chunk):
    got = events(AllSpeech("all-speech"), np.zeros(4000, np.float32), chunk)
    assert [e.end_sample for e in got] == list(range(160, 4001, 160))
    assert all(e.prob == 1.0 for e in got)


@pytest.mark.parametrize(("chunk", "leading_zeros"), [(512, 3), (320, 1), (97, 1)])
def test_all_speech_holds_zero_until_the_first_pair_is_emitted(chunk, leading_zeros):
    got = events(AllSpeech("all-speech"), np.zeros(4000, np.float32), chunk)
    held = hold(got, 4000, 25, True)
    assert int(np.argmax(held != 0.0)) == leading_zeros
    assert np.all(held[:leading_zeros] == 0.0)
    assert np.all(held[leading_zeros:] == 1.0)


def test_all_speech_declares_a_constant_output_and_rms_does_not():
    all_speech, rms = AllSpeech("all-speech").meta(), RmsEnergy("rms-energy").meta()
    assert all_speech["constant_output"] is True
    assert "constant_output" not in rms
    assert rms["native_window_samples"] == WINDOW
    assert rms["hop_samples"] == 160
    for meta in (all_speech, rms):
        assert [key for key in REQUIRED_META if key not in meta] == []
        assert meta["weights_sha256"] == "none"


def test_rms_pairs_follow_the_level_of_the_trailing_window():
    x = np.zeros(4000, np.float32)
    x[1600:] = 0.1
    got = dict(pairs(RmsEnergy("rms-energy"), x, 512))
    assert got[1600] == 0.0
    assert got[1760] == pytest.approx(0.92474, abs=1e-5)  # window 1440 to 1760: half silent, -23.01 dBFS
    assert got[1920] == 1.0


def test_the_first_rms_window_is_the_partial_one():
    got = dict(pairs(RmsEnergy("rms-energy"), np.full(4000, 0.01, np.float32), 512))
    assert got[160] == pytest.approx(0.5, abs=1e-6)


def test_rms_pairs_do_not_depend_on_the_chunking():
    x = (0.05 * np.random.default_rng(0).standard_normal(5000)).astype(np.float32)
    runs = [pairs(RmsEnergy("rms-energy"), x, chunk) for chunk in CHUNKS]
    assert len(runs[0]) == 31
    assert runs[1] == runs[0]
    assert runs[2] == runs[0]


@pytest.mark.parametrize("det", [AllSpeech("all-speech"), RmsEnergy("rms-energy")], ids=["all-speech", "rms-energy"])
def test_reset_restores_the_initial_state_and_a_wrong_rate_is_refused(det):
    x = (0.05 * np.random.default_rng(1).standard_normal(3000)).astype(np.float32)
    first = events(det, x, 512)
    assert events(det, x, 512) == first
    with pytest.raises(ValueError, match="16 kHz"):
        det.reset(8_000)


@pytest.mark.parametrize("chunk", CHUNKS)
@pytest.mark.parametrize("name", DETECTORS)
def test_a_tail_shorter_than_a_hop_is_dropped(name, chunk):
    x = np.zeros(4100, np.float32)
    det = DETECTORS[name](name)
    assert events(det, x, chunk)[-1].end_sample == 4000
    det.reset(SAMPLE_RATE)
    det.push(x)
    assert det.flush() == []


@pytest.mark.parametrize("chunk", CHUNKS)
def test_rms_energy_keeps_only_the_samples_the_next_pair_needs(chunk):
    x = (0.05 * np.random.default_rng(2).standard_normal(4100)).astype(np.float32)
    det = RmsEnergy("rms-energy")
    events(det, x, chunk)
    assert len(det._buffer) <= WINDOW  # the private buffer is what the bound is about
