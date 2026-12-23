# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The model's weights as safetensors, in the format of docs/project/spec/model-weights.md.

The file holds weights only. The constants of the front end are the engine's to reproduce, among them the factor 1/16
of the `stft` magnitude before the first layer.
"""

import copy
import json
import os
from pathlib import Path

import safetensors.torch
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from openvad.model import SAMPLE_RATE, STRIDE, WINDOW, OpenVAD


METADATA = {
    "format_version": "1",
    "window": str(WINDOW),
    "stride": str(STRIDE),
    "sample_rate": str(SAMPLE_RATE),
}


def save_weights(model: OpenVAD, path: str | os.PathLike[str]) -> None:
    """Write the weights of `model` with each batch normalisation folded into its convolution.

    A folded tensor that is not finite raises FloatingPointError and nothing is written.
    """
    tensors = _fold(model).state_dict()
    metadata = {**METADATA, "representation": model.representation, "backbone": model.backbone}
    if bad := [name for name, t in tensors.items() if not t.isfinite().all()]:
        raise FloatingPointError(f"not saving {path}: not finite: {bad}")
    data = safetensors.torch.save(tensors, metadata)
    # safetensors writes the metadata keys in random order: sort the header so that equal weights give equal bytes.
    end = 8 + int.from_bytes(data[:8], "little")
    header = json.dumps(json.loads(data[8:end]), sort_keys=True, separators=(",", ":")).encode()
    if len(header) > end - 8:
        raise ValueError(f"not saving {path}: the sorted header has {len(header)} bytes, more than its {end - 8}")
    Path(path).write_bytes(data[:8] + header.ljust(end - 8) + data[end:])


def load_weights(path: str | os.PathLike[str]) -> OpenVAD:
    """Read a file of `save_weights` into a model in `eval()` that has no batch normalisation."""
    with safetensors.safe_open(path, framework="pt") as file:
        metadata = file.metadata()
    fixed = dict(metadata or {})
    representation, backbone = fixed.pop("representation", None), fixed.pop("backbone", None)
    if fixed != METADATA or representation is None or backbone is None:
        raise ValueError(f"{path}: metadata is {metadata}, expected {METADATA} plus representation and backbone")
    tensors = safetensors.torch.load_file(path)
    if other := [name for name, t in tensors.items() if t.dtype != torch.float32]:
        raise ValueError(f"{path}: not float32: {other}")
    model = _fold(OpenVAD(representation, backbone))
    model.load_state_dict(tensors)
    return model


def parameter_count(model: OpenVAD) -> int:
    """The parameters of the exported model, each batch normalisation folded into its convolution."""
    return sum(p.numel() for p in _fold(model).parameters())


def _fold(model: OpenVAD) -> OpenVAD:
    """A float32 CPU copy of `model` in `eval()` with each batch normalisation folded into its convolution."""
    # In float64, so that each folded weight is rounded once: folding in float32 alone can move an output by over 1e-6.
    model = copy.deepcopy(model).cpu().double().eval()
    for block in model.convolutions():
        block.conv = fuse_conv_bn_eval(block.conv, block.norm)
        block.register_module("norm", nn.Identity().eval())
    return model.float()
