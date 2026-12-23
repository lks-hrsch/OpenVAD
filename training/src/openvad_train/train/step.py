# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The loss, one training update and the checkpoint a run resumes from."""

import math
import os
import random
from pathlib import Path

import torch
from torch import Tensor
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from openvad.model import OpenVAD


MAX_GRAD_NORM = 1.0


def masked_bce(logits: Tensor, targets: Tensor) -> Tensor:
    """Binary cross-entropy on `logits` (batch, frames), averaged over the frames whose uint8 target is 0 or 1.

    A frame with any other target (2 is the masked class, ADR 0022) adds nothing, so a batch with every frame masked
    gives 0 with a zero gradient. `targets` of another shape raise ValueError.
    """
    keep = targets < 2
    speech = (targets == 1).to(logits.dtype)
    total = binary_cross_entropy_with_logits(logits, speech, weight=keep.to(logits.dtype), reduction="sum")
    return total / keep.sum().clamp(min=1)


def train_step(
    model: torch.nn.Module, optimizer: Optimizer, scheduler: LRScheduler, audio: Tensor, targets: Tensor
) -> tuple[float, float]:
    """One update in `train()` mode; returns the loss and the gradient norm before clipping to `MAX_GRAD_NORM`.

    A loss or norm that is not finite raises FloatingPointError with the parameters unmoved. BatchNorm's running
    statistics have seen the batch by then, so drop the model and resume from a checkpoint.
    """
    model.train()
    optimizer.zero_grad()
    loss = masked_bce(model(audio), targets)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
    result = loss.item(), norm.item()
    if not all(map(math.isfinite, result)):
        raise FloatingPointError(f"not finite: loss {result[0]}, gradient norm {result[1]}")
    optimizer.step()
    if isinstance(model, OpenVAD):
        model.project()  # a trained front end has limits
    scheduler.step()
    return result


def seed_all(seed: int) -> None:
    """Seed Python and torch (the CPU and every CUDA device).

    NumPy's global state is left alone: the repo draws only from `np.random.default_rng` generators.
    """
    random.seed(seed)
    torch.manual_seed(seed)


def save_checkpoint(
    path: Path, model: torch.nn.Module, optimizer: Optimizer, scheduler: LRScheduler, step: int, seed: int
) -> None:
    """Write what resuming needs, atomically. Weights leave PyTorch as safetensors, not as this file (ADR 0002).

    A model with a floating tensor that is not finite raises FloatingPointError and `path` is left as it was: after a
    failed `train_step` the BatchNorm statistics can be NaN while the training loss of a resumed run stays finite.
    """
    weights = model.state_dict()
    for name, tensor in weights.items():
        if tensor.is_floating_point() and not tensor.isfinite().all():
            raise FloatingPointError(f"not saving {path}: {name} is not finite")
    # shortcut: no RNG state; the model draws nothing in training and the data draws come from (seed, epoch, index).
    # Save torch's RNG state here once a layer such as dropout draws numbers.
    state = {
        "model": weights,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": int(step),  # a NumPy scalar would save, but `weights_only` refuses to load it
        "seed": int(seed),
    }
    tmp = path.with_name(f".{path.name}.tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(
    path: Path, model: torch.nn.Module, optimizer: Optimizer, scheduler: LRScheduler
) -> tuple[int, int]:
    """Restore a `save_checkpoint` file into the three objects and return its (step, seed)."""
    state = torch.load(path, map_location="cpu", weights_only=True)  # refuses anything that would run code
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    return state["step"], state["seed"]
