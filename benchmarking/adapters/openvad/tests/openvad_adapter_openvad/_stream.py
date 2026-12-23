# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The streaming detector against the model's own offline forward pass, with seeded random weights."""

import numpy as np
import pytest
import torch
from openvad.model import OpenVAD
from openvad.weights import load_weights, save_weights
from openvad_bench_driver import stream_file
from openvad_bench_driver.run import REQUIRED_META

from openvad_adapter_openvad._stream import OpenVadDetector


RATE = 16_000
SAMPLES = 20_100  # 78 strides and a tail of 132 samples


@pytest.fixture(scope="module")
def model(tmp_path_factory) -> OpenVAD:
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("weights") / "model.safetensors"
    model = OpenVAD()
    with torch.no_grad():
        for _ in range(20):  # batch-normalisation statistics of such audio, or the output hardly moves
            model(torch.from_numpy(noise().copy())[None])
    save_weights(model, path)
    return load_weights(path)


def noise(seed: int = 0) -> np.ndarray:
    audio = 0.1 * np.random.default_rng(seed).standard_normal(SAMPLES).astype(np.float32)
    audio.flags.writeable = False  # as the driver hands it over
    return audio


def pairs(model: OpenVAD, audio: np.ndarray, chunk: int) -> list[tuple[int, float]]:
    events = stream_file(OpenVadDetector(model, "ab" * 32), audio, RATE, chunk, True)
    return [(event.end_sample, event.prob) for event in events]


@pytest.mark.parametrize("chunk", [160, 320, 512])
def test_every_chunk_size_gives_the_offline_probabilities(model, chunk):
    audio = noise()
    with torch.inference_mode():
        offline = torch.sigmoid(model(torch.from_numpy(audio.copy())[None]))[0].numpy()

    ends, probs = zip(*pairs(model, audio, chunk), strict=True)

    assert list(ends) == [256 * (k + 1) for k in range(SAMPLES // 256)]  # the tail shorter than a stride gives none
    np.testing.assert_allclose(probs, offline, rtol=0, atol=1e-6)
    assert offline.std() > 1e-3  # a constant output would pass the comparison whatever the state did


def test_a_weights_file_of_another_representation_and_backbone_streams_too(tmp_path):
    torch.manual_seed(0)
    save_weights(OpenVAD("log_mel", "lstm"), tmp_path / "model.safetensors")
    model, audio = load_weights(tmp_path / "model.safetensors"), noise()
    with torch.inference_mode():
        offline = torch.sigmoid(model(torch.from_numpy(audio.copy())[None]))[0].numpy()

    probs = [prob for _, prob in pairs(model, audio, 320)]

    np.testing.assert_allclose(probs, offline, rtol=0, atol=1e-6)


def test_no_pair_depends_on_audio_after_its_end_sample(model):
    audio = noise()
    changed = audio.copy()
    cut = 256 * 30
    changed[cut:] = noise(1)[cut:]

    before, after = pairs(model, audio, 320), pairs(model, changed, 320)

    assert after[:30] == before[:30]
    assert after[30:] != before[30:]


def test_reset_starts_the_next_file_fresh(model):
    detector = OpenVadDetector(model, "ab" * 32)
    first = stream_file(detector, noise(), RATE, 512, True)
    stream_file(detector, noise(1), RATE, 160, True)  # leaves a state and a tail behind

    assert stream_file(detector, noise(), RATE, 512, True) == first


def test_a_chunk_that_is_not_float32_is_refused(model):
    with pytest.raises(TypeError, match="float32, not float64"):
        OpenVadDetector(model, "ab" * 32).push(np.zeros(320))


def test_another_sample_rate_is_refused(model):
    with pytest.raises(ValueError, match="16000"):
        OpenVadDetector(model, "ab" * 32).reset(8_000)


def test_meta(model):
    meta = OpenVadDetector(model, "cd" * 32).meta()

    assert [key for key in REQUIRED_META if key not in meta] == []
    assert meta["weights_sha256"] == "cd" * 32
    assert meta["lookahead_ms"] == 0.0  # output k sees nothing after sample 256 (k + 1), the end of its stride
    assert (meta["native_window_samples"], meta["hop_samples"]) == (512, 256)
