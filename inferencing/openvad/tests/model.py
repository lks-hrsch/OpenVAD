# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import math

import numpy as np
import pytest
import torch
from torch import Tensor

from openvad.model import BACKBONES, BINS, REPRESENTATIONS, STRIDE, WINDOW, OpenVAD


def noise(batch: int, samples: int) -> Tensor:
    return 0.1 * torch.randn(batch, samples, generator=torch.Generator().manual_seed(samples))


def eval_model(representation: str = "stft", backbone: str = "gru") -> OpenVAD:
    """A model in `eval()` whose batch normalisation has seen audio, so its running statistics are not the defaults."""
    torch.manual_seed(0)
    model = OpenVAD(representation, backbone)
    with torch.no_grad():
        for _ in range(20):
            model(noise(4, 8000))
    return model.eval()


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("samples", [256, 512, 1000, 16_000, 40_123])
def test_streaming_equals_offline(batch: int, samples: int, exported, layers, assert_parity):
    model, audio = exported(eval_model()), noise(batch, samples)
    with torch.no_grad():
        assert model.step(audio[:, :STRIDE], model.initial_state(batch))[0].shape == (batch,)
    assert_parity(layers(model, audio, stream=True), layers(model, audio))


def change_from(audio: Tensor, t: int) -> Tensor:
    changed = audio.clone()
    changed[:, t:] = 1 - changed[:, t:]
    return changed


# Output k ends at sample (k + 1) * STRIDE, so output t // STRIDE is the first one that sees sample t.
@pytest.mark.parametrize("t", [3968, 4095, 4096, 4097, 15_000])
@torch.no_grad()
def test_output_ignores_audio_after_its_end(t: int):
    model, audio = eval_model(), noise(2, 16_000)
    before, after = model(audio), model(change_from(audio, t))
    assert torch.equal(before[:, : t // STRIDE], after[:, : t // STRIDE])


# Not at 4095: the window weighs the last sample of a stride with 4e-5, too little for a safe float32 difference.
@pytest.mark.parametrize("t", [1, 3968, 4096, 4097, 15_000])
@torch.no_grad()
def test_output_uses_the_audio_of_its_stride(t: int):
    model, audio = eval_model(), noise(2, 16_000)
    before, after = model(audio), model(change_from(audio, t))
    assert (before[:, t // STRIDE] != after[:, t // STRIDE]).all()


@torch.no_grad()
def test_a_stream_starts_from_zeros():
    assert all((t == 0).all() for t in eval_model().initial_state(2))


@pytest.mark.parametrize(("samples", "outputs"), [(0, 0), (255, 0), (256, 1), (257, 1), (16_000, 62)])
@torch.no_grad()
def test_one_output_per_full_stride(samples: int, outputs: int):
    assert eval_model()(noise(2, samples)).shape == (2, outputs)


def test_the_window_is_the_formula_in_float64_rounded_once():
    exact = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WINDOW) / WINDOW)
    assert np.array_equal(OpenVAD().window.numpy(), exact.astype(np.float32))


@torch.no_grad()
def test_front_end_is_a_sixteenth_of_the_magnitude_under_a_periodic_hann_window():
    model, audio = eval_model(), noise(1, WINDOW)
    _, state = model.step(audio[:, :STRIDE], model.initial_state(1))
    _, state = model.step(audio[:, STRIDE:], state)
    n = torch.arange(WINDOW, dtype=torch.float64)
    windowed = audio[0].double() * (0.5 - 0.5 * torch.cos(2 * math.pi * n / WINDOW))
    angles = 2 * math.pi * torch.outer(torch.arange(257, dtype=torch.float64), n) / WINDOW
    expected = torch.hypot(torch.cos(angles) @ windowed, torch.sin(angles) @ windowed)
    torch.testing.assert_close(state.conv1[0, :, -1].double(), expected / 16, atol=1e-6, rtol=0)


@torch.no_grad()
def test_step_leaves_its_input_state_unchanged():
    model, audio = eval_model(), noise(2, 3 * STRIDE)
    _, state = model.step(audio[:, :STRIDE], model.initial_state(2))
    saved = [t.clone() for t in state]
    first, new = model.step(audio[:, STRIDE : 2 * STRIDE], state)
    model.step(audio[:, 2 * STRIDE :], new)
    assert all(torch.equal(a, b) for a, b in zip(state, saved, strict=True))
    assert not any(torch.equal(a, b) for a, b in zip(state, new, strict=True))
    assert torch.equal(first, model.step(audio[:, STRIDE : 2 * STRIDE], state)[0])


@pytest.mark.parametrize("samples", [STRIDE - 1, 2 * STRIDE])
def test_step_rejects_a_chunk_that_is_not_one_stride(samples: int):
    model = eval_model()
    with pytest.raises(ValueError, match="256"):
        model.step(noise(1, samples), model.initial_state(1))


def test_gradient_reaches_every_parameter():
    torch.manual_seed(0)
    model = OpenVAD()
    model(noise(4, 8000)).square().mean().backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert parameter.grad.abs().max() > 1e-6, name


def test_silence_gives_finite_outputs_and_gradients():
    torch.manual_seed(0)
    model = OpenVAD()
    audio = torch.zeros(2, 8000, requires_grad=True)
    logits = model(audio)
    logits.square().mean().backward()
    assert logits.isfinite().all()
    assert model.eval()(audio).isfinite().all()
    for name, tensor in [("audio", audio), *model.named_parameters()]:
        assert tensor.grad is not None, name
        assert tensor.grad.isfinite().all(), name


def test_weights_and_one_stream_fit_the_byte_budget():
    model = OpenVAD()
    tensors = [*model.parameters(), *model.initial_state(1)]
    assert all(t.dtype == torch.float32 for t in tensors)
    assert sum(t.nbytes for t in tensors) <= 1_000_000


VARIANTS = pytest.mark.parametrize("backbone", BACKBONES)
INPUTS = pytest.mark.parametrize("representation", REPRESENTATIONS)


@INPUTS
@VARIANTS
def test_every_variant_streams_what_it_computes_offline(
    representation: str, backbone: str, exported, layers, assert_parity
):
    model, audio = exported(eval_model(representation, backbone)), noise(2, 16_000)
    streamed, offline = layers(model, audio, stream=True), layers(model, audio)
    if representation == "log_mel":
        # Its sums depend on the number of frames in the last bit, and the first convolution amplifies that past
        # `1e-6`: only the output is held to it (ADR 0002 gives log-mel its own limits).
        streamed, offline = {"head": streamed["head"]}, {"head": offline["head"]}
    assert_parity(streamed, offline)


@INPUTS
@VARIANTS
@torch.no_grad()
def test_every_variant_is_causal(representation: str, backbone: str):
    model, audio, t = eval_model(representation, backbone), noise(2, 16_000), 40 * STRIDE
    before, after = model(audio), model(change_from(audio, t))
    assert torch.equal(before[:, : t // STRIDE], after[:, : t // STRIDE])
    assert (before[:, t // STRIDE] != after[:, t // STRIDE]).all()


def one_sample() -> Tensor:
    audio = torch.zeros(2, 8000)
    audio[:, 4000] = 1
    return audio


@pytest.mark.parametrize(
    "audio", [torch.zeros(2, 8000), noise(2, 8000).sign(), one_sample()], ids=["silence", "full scale", "one sample"]
)
@INPUTS
@VARIANTS
def test_every_variant_is_finite(representation: str, backbone: str, audio: Tensor):
    torch.manual_seed(0)
    model = OpenVAD(representation, backbone)
    logits = model(audio)
    logits.square().mean().backward()
    assert logits.isfinite().all()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert parameter.grad.isfinite().all(), name
    with torch.no_grad():
        assert model.eval()(audio).isfinite().all()


@INPUTS
@VARIANTS
def test_gradient_reaches_every_parameter_of_every_variant(representation: str, backbone: str):
    torch.manual_seed(0)
    model = OpenVAD(representation, backbone)
    model(noise(4, 8000)).square().mean().backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert parameter.grad.abs().max() > 0, name


@INPUTS
@VARIANTS
def test_every_variant_fits_the_byte_budget(representation: str, backbone: str):
    model = OpenVAD(representation, backbone)
    tensors = [*model.parameters(), *model.initial_state(1)]
    assert all(t.dtype == torch.float32 for t in tensors)
    assert sum(t.nbytes for t in tensors) <= 1_000_000


# The first convolution's input is what a stream must continue from: silence gives ln(1e-10) in the logarithms, not 0.
@INPUTS
@torch.no_grad()
def test_a_stream_starts_after_silence(representation: str):
    model = eval_model(representation)
    audio = noise(1, 6 * STRIDE)
    audio[:, :STRIDE] = 0

    def first_layer_input(x: Tensor) -> Tensor:
        """The frames the first convolution sees: its context, then those of `x`."""
        seen = []
        with model.conv1.register_forward_pre_hook(lambda _module, inputs: seen.append(torch.cat(inputs[::-1], dim=2))):
            model(x)
        return seen[0]

    after_silence = first_layer_input(torch.cat([torch.zeros(1, 3 * STRIDE), audio], dim=1))[:, :, 3:]

    torch.testing.assert_close(first_layer_input(audio), after_silence, atol=1e-6, rtol=0)


def mel_of_notebook_03() -> np.ndarray:
    """40 HTK triangles of height 1 from 0 to 8 kHz, as training/notebooks/03_stft_logmel.ipynb builds them."""
    top = 2595 * np.log10(1 + 8000 / 700)
    corners = 700 * (10 ** (np.linspace(0, top, 42) / 2595) - 1)
    low, centre, high = (corners[i : i + 40, None] for i in range(3))
    freqs = np.fft.rfftfreq(512, 1 / 16_000)
    rise, fall = (freqs - low) / (centre - low), (high - freqs) / (high - centre)
    return np.clip(np.minimum(rise, fall), 0, None).astype(np.float32)


def test_the_mel_bank_is_that_of_notebook_03_and_no_weight():
    model = OpenVAD("log_mel")
    want = mel_of_notebook_03()
    assert 0 < want[39, 256] < 1e-14  # the last bit of a `pow`, defined as 0 here
    want[39, 256] = 0
    assert np.array_equal(model.mel.numpy(), want)
    assert "mel" not in model.state_dict()


@pytest.mark.parametrize("representation", ["log_stft", "log_mel"])
@torch.no_grad()
def test_front_end_of_the_logarithms(representation: str):
    model, audio = eval_model(representation), noise(1, WINDOW)
    _, state = model.step(audio[:, :STRIDE], model.initial_state(1))
    _, state = model.step(audio[:, STRIDE:], state)
    n = torch.arange(WINDOW, dtype=torch.float64)
    windowed = audio[0].double() * (0.5 - 0.5 * torch.cos(2 * math.pi * n / WINDOW))
    angles = 2 * math.pi * torch.outer(torch.arange(BINS, dtype=torch.float64), n) / WINDOW
    power = (torch.cos(angles) @ windowed) ** 2 + (torch.sin(angles) @ windowed) ** 2
    if representation == "log_mel":
        power = torch.from_numpy(mel_of_notebook_03()).double() @ power
    torch.testing.assert_close(state.conv1[0, :, -1].double(), torch.log(power + 1e-10), atol=1e-5, rtol=0)


@pytest.mark.parametrize(
    ("arguments", "message"), [({"representation": "mfcc"}, "representation"), ({"backbone": "mamba"}, "backbone")]
)
def test_an_unknown_variant_is_refused(arguments: dict, message: str):
    with pytest.raises(ValueError, match=message):
        OpenVAD(**arguments)


def test_the_forget_gate_of_the_lstm_starts_open():
    assert (OpenVAD(backbone="lstm").get_parameter("lstm.bias_hh_l0")[64:128] == 1).all()


def pcen_of_notebook_07(audio: Tensor) -> Tensor:
    """`(40, frames)`: PCEN at its start values over the mel energies, in float64 and as a loop over the frames."""
    n = torch.arange(WINDOW, dtype=torch.float64)
    hann = 0.5 - 0.5 * torch.cos(2 * math.pi * n / WINDOW)
    angles = 2 * math.pi * torch.outer(torch.arange(BINS, dtype=torch.float64), n) / WINDOW
    windowed = torch.cat([torch.zeros(WINDOW - STRIDE), audio]).double().unfold(0, WINDOW, STRIDE) * hann
    power = (windowed @ torch.cos(angles).T) ** 2 + (windowed @ torch.sin(angles).T) ** 2
    energy = torch.from_numpy(mel_of_notebook_03()).double() @ power.T / float(hann.sum()) ** 2
    s = 1 - (1 - 0.04) ** (STRIDE / 160)
    smooth, out = energy[:, 0], []
    for frame in energy.unbind(1):
        smooth = (1 - s) * smooth + s * frame
        out.append((frame / (1e-12 + smooth) ** 0.96 + 2) ** 0.5 - 2**0.5)
    return torch.stack(out, 1)


def test_front_end_of_pcen_is_that_of_notebook_07(layers):
    model, audio = OpenVAD("pcen"), noise(1, 40 * STRIDE)
    torch.testing.assert_close(
        layers(model, audio)["input"][0].double(), pcen_of_notebook_07(audio[0]), atol=1e-5, rtol=0
    )


def test_pcen_streams_what_it_computes_offline_over_a_long_stream(exported, layers):
    """Longer than one block of the smoother's closed form."""
    model, audio = exported(eval_model("pcen")), noise(1, 600 * STRIDE)
    streamed, offline = layers(model, audio, stream=True), layers(model, audio)
    torch.testing.assert_close(streamed["input"], offline["input"], atol=1e-5, rtol=0)
    torch.testing.assert_close(streamed["head"], offline["head"], atol=1e-6, rtol=0)


def test_a_constant_gain_hardly_changes_pcen_once_the_smoother_has_settled(layers):
    audio = noise(1, 200 * STRIDE)

    def change(representation: str) -> float:
        model = OpenVAD(representation)
        quiet, loud = (layers(model, gain * audio)["input"][..., 100:] for gain in (0.1, 1.0))
        return float((loud - quiet).abs().mean() / quiet.std())

    assert change("pcen") < 0.5 < 3 < change("log_mel")  # 20 dB, in standard deviations of the input


def limits_hold(model: OpenVAD) -> bool:
    pcen = model.pcen
    return bool((pcen.log_s <= 0).all() and (pcen.log_alpha <= 0).all() and (pcen.log_root >= 0).all())


@pytest.mark.parametrize("push", [-10.0, 10.0])  # in the logarithms: every value is 22,000 times off
def test_project_brings_pcen_back_inside_its_limits(push: float):
    model = OpenVAD("pcen")
    with torch.no_grad():
        for parameter in model.pcen.parameters():
            parameter += push
    model.project()
    assert limits_hold(model)
    logits = model(noise(2, 8000))
    logits.sum().backward()
    assert logits.isfinite().all()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


# No clamp in the forward pass: a band at its limit still learns, in either direction.
def test_a_parameter_of_pcen_at_its_limit_still_gets_a_gradient():
    model = OpenVAD("pcen")
    with torch.no_grad():
        model.pcen.log_alpha.zero_()
    model(noise(2, 8000)).sum().backward()
    assert model.pcen.log_alpha.grad is not None
    assert (model.pcen.log_alpha.grad != 0).all()


def test_project_leaves_the_other_representations_alone():
    model = OpenVAD()
    before = {name: t.clone() for name, t in model.state_dict().items()}
    model.project()
    assert all(torch.equal(t, before[name]) for name, t in model.state_dict().items())
