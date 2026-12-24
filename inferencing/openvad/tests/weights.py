# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor

from openvad import weights
from openvad.model import BACKBONES, REPRESENTATIONS, OpenVAD
from openvad.weights import load_weights, parameter_count, save_weights


# The contract with the Rust engine, as in docs/project/spec/model-weights.md.
SHAPES = {
    "conv1.conv.weight": (64, 257, 3),
    "conv1.conv.bias": (64,),
    "conv2.conv.weight": (64, 64, 3),
    "conv2.conv.bias": (64,),
    "gru.weight_ih_l0": (192, 64),
    "gru.weight_hh_l0": (192, 64),
    "gru.bias_ih_l0": (192,),
    "gru.bias_hh_l0": (192,),
    "head.weight": (1, 64),
    "head.bias": (1,),
}
METADATA = {
    "format_version": "1",
    "window": "512",
    "stride": "256",
    "sample_rate": "16000",
    "representation": "stft",
    "backbone": "gru",
}


def trained_model() -> OpenVAD:
    """A model in `train()` after a few updates, so no batch normalisation tensor has its initial value."""
    torch.manual_seed(0)
    model = OpenVAD()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(10):
        optimizer.zero_grad()
        (model(0.1 * torch.randn(4, 8000)) - 1).square().mean().backward()
        optimizer.step()
    return model


def test_file_holds_the_documented_tensors_and_metadata(tmp_path: Path):
    save_weights(trained_model(), tmp_path / "w.safetensors")
    tensors = load_file(tmp_path / "w.safetensors")
    assert {name: tuple(t.shape) for name, t in tensors.items()} == SHAPES
    assert {t.dtype for t in tensors.values()} == {torch.float32}
    with safe_open(tmp_path / "w.safetensors", framework="pt") as file:
        assert file.metadata() == METADATA


def test_loaded_model_matches_the_unfolded_model(exported, layers, assert_parity):
    model = trained_model()
    loaded = exported(model)
    assert not any(module.training for module in loaded.modules())
    audio = 0.1 * torch.randn(3, 16_000, generator=torch.Generator().manual_seed(1))
    reference = layers(loaded, audio)  # ADR 0002: the exported model
    assert_parity(layers(model.eval(), audio), reference)
    assert_parity(layers(loaded, audio, stream=True), reference)


def test_each_folded_value_is_rounded_once(tmp_path: Path):
    model = trained_model()
    save_weights(model, tmp_path / "w.safetensors")
    tensors = load_file(tmp_path / "w.safetensors")
    source = {name: t.double() for name, t in model.state_dict().items()}
    for block in ("conv1", "conv2"):
        scale = source[f"{block}.norm.weight"] / (source[f"{block}.norm.running_var"] + 1e-5).sqrt()
        weight = source[f"{block}.conv.weight"] * scale[:, None, None]
        bias = source[f"{block}.norm.bias"] - source[f"{block}.norm.running_mean"] * scale
        for name, expected in (("weight", weight), ("bias", bias)):
            folded = tensors[f"{block}.conv.{name}"].double()
            # 2**-24 is the relative error of one rounding to float32.
            torch.testing.assert_close(folded, expected, rtol=2**-24 * 1.001, atol=0)


def test_saving_does_not_modify_the_model(tmp_path: Path):
    model = trained_model()
    before = {name: t.clone() for name, t in model.state_dict().items()}
    save_weights(model, tmp_path / "w.safetensors")
    after = model.state_dict()
    assert after.keys() == before.keys()
    assert all(torch.equal(after[name], before[name]) for name in before)
    assert all(module.training for module in model.modules())


def test_saving_again_gives_identical_bytes(tmp_path: Path):
    model = trained_model()
    files = [tmp_path / f"{i}.safetensors" for i in range(10)]
    for file in files:
        save_weights(model, file)
    assert len({file.read_bytes() for file in files}) == 1


def test_a_folded_tensor_that_is_not_finite_is_not_saved(tmp_path: Path):
    model = OpenVAD()
    torch.nn.init.constant_(model.conv2.norm.bias, torch.inf)
    with pytest.raises(FloatingPointError, match=r"conv2\.conv\.bias"):
        save_weights(model, tmp_path / "w.safetensors")
    assert not (tmp_path / "w.safetensors").exists()


def test_a_header_that_outgrows_its_room_is_not_saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(weights.METADATA, "note", "\N{LATIN SMALL LETTER U WITH DIAERESIS}" * 8)  # JSON escapes it
    with pytest.raises(ValueError, match="header"):
        save_weights(OpenVAD(), tmp_path / "w.safetensors")
    assert not (tmp_path / "w.safetensors").exists()


def without_a_tensor(tensors: dict[str, Tensor], metadata: dict[str, str]):
    del tensors["conv2.conv.bias"]


def with_another_tensor(tensors: dict[str, Tensor], metadata: dict[str, str]):
    tensors["conv1.norm.weight"] = torch.ones(64)


def with_another_shape(tensors: dict[str, Tensor], metadata: dict[str, str]):
    tensors["head.weight"] = torch.ones(1, 32)


def with_another_dtype(tensors: dict[str, Tensor], metadata: dict[str, str]):
    tensors["head.bias"] = tensors["head.bias"].double()


def with_another_version(tensors: dict[str, Tensor], metadata: dict[str, str]):
    metadata["format_version"] = "2"


def with_another_stride(tensors: dict[str, Tensor], metadata: dict[str, str]):
    metadata["stride"] = "128"


def without_metadata(tensors: dict[str, Tensor], metadata: dict[str, str]):
    metadata.clear()


def with_an_unknown_backbone(tensors: dict[str, Tensor], metadata: dict[str, str]):
    metadata["backbone"] = "mamba"


def with_the_backbone_of_another_file(tensors: dict[str, Tensor], metadata: dict[str, str]):
    metadata["backbone"] = "lstm"


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        (without_a_tensor, RuntimeError, r"Missing key.*conv2\.conv\.bias"),
        (with_another_tensor, RuntimeError, r"Unexpected key.*conv1\.norm\.weight"),
        (with_another_shape, RuntimeError, r"size mismatch for head\.weight"),
        (with_another_dtype, ValueError, r"head\.bias"),
        (with_another_version, ValueError, r"metadata is .*'format_version': '2'"),
        (with_another_stride, ValueError, r"metadata is .*'stride': '128'"),
        (without_metadata, ValueError, r"metadata is (None|\{\}),"),
        (with_an_unknown_backbone, ValueError, r"backbone .*'mamba'"),
        (with_the_backbone_of_another_file, RuntimeError, r"Missing key.*lstm\."),
    ],
)
def test_load_rejects_a_file_outside_the_format(
    tmp_path: Path,
    change: Callable[[dict[str, Tensor], dict[str, str]], None],
    error: type[Exception],
    message: str,
):
    path = tmp_path / "w.safetensors"
    save_weights(OpenVAD(), path)
    tensors, metadata = load_file(path), dict(METADATA)
    change(tensors, metadata)
    save_file(tensors, path, metadata)
    with pytest.raises(error, match=message):
        load_weights(path)


@pytest.mark.parametrize("representation", REPRESENTATIONS)
@pytest.mark.parametrize("backbone", BACKBONES)
def test_every_variant_is_saved_and_loaded(tmp_path: Path, representation: str, backbone: str, layers, assert_parity):
    torch.manual_seed(0)
    model = OpenVAD(representation, backbone)
    audio = 0.1 * torch.randn(2, 16_000)
    with torch.no_grad():
        model(audio)  # running statistics that are not the defaults
    save_weights(model, tmp_path / "w.safetensors")
    loaded = load_weights(tmp_path / "w.safetensors")
    assert (loaded.representation, loaded.backbone) == (representation, backbone)
    with safe_open(tmp_path / "w.safetensors", framework="pt") as file:
        assert file.metadata() == {**METADATA, "representation": representation, "backbone": backbone}
    # The output only: the unfolded model is no reference of the engine, and per layer the logarithms exceed `1e-6`
    # at the first convolution (ADR 0002 gives log-mel its own limits, `log_stft` has none).
    assert_parity({"head": layers(loaded, audio)["head"]}, {"head": layers(model.eval(), audio)["head"]})


# Parameters and float32 state bytes of the three backbones on 257 bins, as counted by notebook 08.
@pytest.mark.parametrize(
    ("backbone", "parameters", "state_bytes"), [("conv", 86_529, 10_248), ("gru", 86_785, 3848), ("lstm", 95_105, 4104)]
)
def test_each_backbone_has_the_counts_of_notebook_08(tmp_path: Path, backbone: str, parameters: int, state_bytes: int):
    save_weights(OpenVAD(backbone=backbone), tmp_path / "w.safetensors")
    model = load_weights(tmp_path / "w.safetensors")
    assert sum(p.numel() for p in model.parameters()) == parameters
    assert parameter_count(OpenVAD(backbone=backbone)) == parameters
    assert sum(t.nbytes for t in model.initial_state(1)) == state_bytes


@pytest.mark.parametrize(
    ("backbone", "shapes"),
    [
        (
            "conv",
            {f"conv{i}.conv.weight": (64, 257 if i == 1 else 64, 3) for i in range(1, 5)}
            | {f"conv{i}.conv.bias": (64,) for i in range(1, 5)}
            | {"head.weight": (1, 64), "head.bias": (1,)},
        ),
        (
            "lstm",
            {name: shape for name, shape in SHAPES.items() if not name.startswith("gru.")}
            | {"lstm.weight_ih_l0": (256, 64), "lstm.weight_hh_l0": (256, 64)}
            | {"lstm.bias_ih_l0": (256,), "lstm.bias_hh_l0": (256,)},
        ),
    ],
)
def test_file_of_another_backbone_holds_the_documented_tensors(tmp_path: Path, backbone: str, shapes: dict):
    save_weights(OpenVAD(backbone=backbone), tmp_path / "w.safetensors")
    assert {name: tuple(t.shape) for name, t in load_file(tmp_path / "w.safetensors").items()} == shapes


def test_file_of_pcen_holds_its_four_parameters_per_band(tmp_path: Path):
    model = OpenVAD("pcen")
    with torch.no_grad():
        model.pcen.log_delta.copy_(torch.linspace(-1, 1, 40))
    save_weights(model, tmp_path / "w.safetensors")
    tensors = load_file(tmp_path / "w.safetensors")
    assert {name: tuple(t.shape) for name, t in tensors.items() if name.startswith("pcen.")} == {
        f"pcen.log_{name}": (40,) for name in ("s", "alpha", "delta", "root")
    }
    assert torch.equal(load_weights(tmp_path / "w.safetensors").pcen.log_delta, model.pcen.log_delta)
    assert parameter_count(model) == parameter_count(OpenVAD("log_mel")) + 4 * 40
