# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Where the probabilities of both rows lie in the audio, which values they are, and what `alkove-8k` waits for, against
the real package.
"""

import os
import tomllib
from pathlib import Path

import alkove
import numpy as np
import pytest
from openvad_bench_driver import stream_file

from openvad_adapter_alkove import SYSTEMS, make_detector
from openvad_adapter_alkove._placement import end_sample, lookahead_ms, step_samples
from openvad_adapter_alkove.adapter import VERSION


ROOT = Path(__file__).resolve().parents[2]
RATES = {row: variant.get("rate", 16_000) for row, variant in SYSTEMS.items()}


def detector(row: str):
    weights = Path(os.environ.get("OPENVAD_DATA_DIR") or ROOT.parents[2] / "data") / "models" / ROOT.name
    if not weights.is_dir():
        message = f"no weights in {weights}: run `just bench-fetch {row}`"
        if os.environ.get("OPENVAD_ADAPTER_REQUIRE_WEIGHTS"):
            pytest.fail(message)
        pytest.skip(message)
    return make_detector(weights, **SYSTEMS[row])


def audio(rate: int) -> np.ndarray:
    """Two seconds of noise whose level changes every 100 ms, so that the probabilities move."""
    rng = np.random.default_rng(5)
    level = np.repeat(rng.uniform(0.001, 0.3, 20), rate // 10)
    return (level * rng.standard_normal(len(level))).astype(np.float32)


def test_the_installed_package_is_the_stated_version():
    assert alkove.__version__ == VERSION == tomllib.loads((ROOT / "system.toml").read_text())["version"]


@pytest.mark.parametrize("row", SYSTEMS)
def test_a_row_emits_the_packages_raw_speech_value_of_each_step(row):
    """`alkove.process` takes the whole file and scores more steps than the stream, which leaves the end unscored."""
    det, x = detector(row), audio(RATES[row])
    trace = alkove.process(det._models, x, rate=RATES[row], cue=True, trace=True).trace["cue"]
    got = [prob for _, prob in det.push(x)]
    assert len(got) > 60
    assert any(0.1 < prob < 0.9 for prob in got), "0 and 1 would hide a changed value"
    assert got == [step["speech"] for step in trace[: len(got)]]


def test_the_numbers_of_both_rates():
    assert [step_samples(rate) for rate in (16_000, 8_000)] == [480, 240]
    assert [end_sample(n, 16_000) for n in (0, 1, 10)] == [960, 1440, 5760]
    assert [end_sample(n, 8_000) for n in (0, 1, 10)] == [492, 732, 2892]
    assert [lookahead_ms(rate) for rate in (16_000, 8_000)] == [30.0, 31.5]


@pytest.mark.parametrize("rate", [16_000, 8_000])
def test_the_look_ahead_runs_from_the_end_of_the_frame_to_end_sample(rate):
    for n in (0, 7):
        frame_end = step_samples(rate) * (n + 1)
        assert (end_sample(n, rate) - frame_end) * 1000 / rate == lookahead_ms(rate)


@pytest.mark.parametrize(("row", "wait"), [("alkove", 0), ("alkove-8k", 1)])
def test_a_probability_comes_out_at_its_end_sample(row, wait):
    """Fed sample by sample. The resampler holds an output back until one sample more than it reads has arrived."""
    rate = RATES[row]
    events = stream_file(detector(row), audio(rate), rate, 1, True)
    assert len(events) == (2 * rate - (end_sample(0, rate) + wait)) // step_samples(rate) + 1
    assert [e.end_sample for e in events] == [end_sample(n, rate) for n in range(len(events))]
    assert {e.emit_sample - e.end_sample for e in events} == {wait}


def test_the_8_khz_row_is_the_16_khz_row_behind_the_packages_own_resampler():
    """Frame n of both rows is the same 30 ms: the resampler shifts nothing, it only waits."""
    x = audio(8_000)
    narrow = stream_file(detector("alkove-8k"), x, 8_000, 256, True)
    wide = stream_file(detector("alkove"), alkove.resample(x, 8_000, 16_000), 16_000, 512, True)
    assert len(narrow) > 60
    assert [e.prob for e in narrow] == [e.prob for e in wide[: len(narrow)]]


@pytest.mark.parametrize("n", [0, 7])
def test_the_resampler_reads_up_to_end_sample(n):
    """The last 16 kHz sample of the step that completes frame n changes with the last 8 kHz sample before
    `end_sample` and with none from there on. The probability alone cannot show it: the model's own features leave out
    the end of a step."""
    x, end = audio(8_000), end_sample(n, 8_000)
    last = 480 * (n + 2) - 1

    def model_input(index: int | None) -> np.ndarray:
        y = x.copy()
        if index is not None:
            y[index] += 1000.0  # the outermost tap is about 4e-5
        return alkove.resample(y, 8_000, 16_000)[: last + 1]

    base = model_input(None)
    assert model_input(end - 1)[last] != base[last]
    assert np.array_equal(model_input(end), base)


@pytest.mark.parametrize("rate", [48_000, 44_100, 0])
def test_a_rate_without_a_row_is_refused(tmp_path, rate):
    """The resampler's reach is known for 8 kHz only, and any other rate would run under the name `alkove-8k`."""
    with pytest.raises(ValueError, match=f"got {rate}"):  # before the weights, which tmp_path does not have
        make_detector(tmp_path, rate=rate)
    for position in (lookahead_ms, lambda rate: end_sample(0, rate)):
        with pytest.raises(ValueError, match=f"got {rate}"):
            position(rate)


@pytest.mark.parametrize(("row", "refused"), [("alkove", 8_000), ("alkove-8k", 16_000)])
def test_a_row_refuses_the_other_rate(row, refused):
    with pytest.raises(ValueError, match=f"got {refused}"):
        detector(row).reset(refused)
