# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""What the parity tests of ADR 0002 share: the exported model, its layers and the limit."""

from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from torch import Tensor

from openvad.model import STRIDE, OpenVAD
from openvad.weights import load_weights, save_weights


@pytest.fixture
def exported(tmp_path: Path) -> Callable[[OpenVAD], OpenVAD]:
    """The model the engine mirrors: folded, as `load_weights` reads it from the file of `model`."""

    def through_the_file(model: OpenVAD) -> OpenVAD:
        save_weights(model, tmp_path / "exported.safetensors")
        return load_weights(tmp_path / "exported.safetensors")

    return through_the_file


def _layers(model: OpenVAD, audio: Tensor, stream: bool = False) -> dict[str, Tensor]:
    """The input of the first convolution and the output of every layer, offline or one stride at a time."""
    seen: dict[str, list[Tensor]] = {"input": []}
    hooks = [model.conv1.register_forward_pre_hook(lambda _module, inputs: seen["input"].append(inputs[0]))]
    for name, module in model.named_children():

        def keep(_module, _inputs, output, name=name):
            seen.setdefault(name, []).append(output[0] if isinstance(output, tuple) else output)

        hooks.append(module.register_forward_hook(keep))
    with torch.no_grad():
        if stream:
            state = model.initial_state(len(audio))
            for chunk in audio[:, : audio.shape[1] // STRIDE * STRIDE].split(STRIDE, dim=1):
                _, state = model.step(chunk, state)
        else:
            model(audio)
    for hook in hooks:
        hook.remove()
    # Time is the last axis of the input, of PCEN and of the convolutions, the middle one after them.
    last = ("input", "pcen")
    return {name: torch.cat(parts, 2 if name in last or "conv" in name else 1) for name, parts in seen.items()}


@pytest.fixture
def layers() -> Callable[..., dict[str, Tensor]]:
    return _layers


@pytest.fixture
def assert_parity() -> Callable[[dict[str, Tensor], dict[str, Tensor]], None]:
    """Every value of every layer within `1e-6 * max(1, |value|)` of the expected one (ADR 0002)."""

    def check(actual: dict[str, Tensor], expected: dict[str, Tensor]) -> None:
        assert actual.keys() == expected.keys()
        for name, want in expected.items():
            assert actual[name].shape == want.shape, name
            relative = (actual[name].double() - want.double()).abs() / want.double().abs().clamp(min=1)
            assert relative.max() <= 1e-6, f"{name}: {float(relative.max()):.2e}"

    return check
