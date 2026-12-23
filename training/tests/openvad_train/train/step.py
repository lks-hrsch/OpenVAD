# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import math
import os
import pickle
import random
import threading

import numpy as np
import pytest
import torch

from openvad.model import OpenVAD
from openvad_train.train.step import load_checkpoint, masked_bce, save_checkpoint, seed_all, train_step


class Tiny(torch.nn.Module):
    """A causal stand-in for the model: each stride of 256 samples gives one logit from those samples alone."""

    def __init__(self):
        super().__init__()
        self.hidden = torch.nn.Linear(256, 8)
        self.norm = torch.nn.BatchNorm1d(8)
        self.out = torch.nn.Linear(8, 1)

    def forward(self, audio):
        frames = audio.reshape(len(audio), -1, 256)
        hidden = self.norm(self.hidden(frames).transpose(1, 2)).relu().transpose(1, 2)
        return self.out(hidden).squeeze(-1)


def batch(seed=0):
    generator = torch.Generator().manual_seed(seed)
    audio = torch.randn(2, 8 * 256, generator=generator)
    targets = torch.randint(0, 3, (2, 8), generator=generator).to(torch.uint8)
    return audio, targets


def setup(seed=0, lr=1e-2):
    torch.manual_seed(seed)
    model = Tiny()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    # The rate depends on the scheduler's own step count, so a resume that loses its state shows.
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.9**step)
    return model, optimizer, scheduler


def parameters(model):
    return [p.detach().clone() for p in model.parameters()]


def test_loss_is_the_mean_over_the_frames_that_are_not_masked():
    logits = torch.tensor([[0.0, 2.0, -1.0]])
    targets = torch.tensor([[1, 0, 2]], dtype=torch.uint8)
    expected = (math.log(2) + math.log(1 + math.exp(2))) / 2

    assert masked_bce(logits, targets).item() == pytest.approx(expected, abs=1e-6)


def test_masked_frames_add_nothing_to_the_loss_or_the_gradient():
    targets = torch.tensor([[1, 2, 0, 2]], dtype=torch.uint8)
    logits = torch.tensor([[0.5, 3.0, -0.5, -7.0]], requires_grad=True)
    loss = masked_bce(logits, targets)
    loss.backward()

    assert logits.grad is not None
    assert logits.grad[0, [1, 3]].tolist() == [0.0, 0.0]
    assert (logits.grad[0, [0, 2]] != 0).all()
    other = torch.tensor([[0.5, -100.0, -0.5, 100.0]])
    assert masked_bce(other, targets).item() == loss.item()


def test_a_batch_with_every_frame_masked_gives_zero_and_a_zero_gradient():
    logits = torch.tensor([[1.0, -2.0]], requires_grad=True)
    loss = masked_bce(logits, torch.full((1, 2), 2, dtype=torch.uint8))
    loss.backward()

    assert loss.item() == 0.0
    assert logits.grad is not None
    assert logits.grad.tolist() == [[0.0, 0.0]]


@pytest.mark.parametrize("shape", [(1, 4), (3,), (3, 1)])
def test_targets_of_another_shape_raise(shape):
    with pytest.raises(ValueError, match="size"):
        masked_bce(torch.zeros(1, 3), torch.zeros(shape, dtype=torch.uint8))


def test_train_step_updates_in_train_mode_and_steps_the_scheduler():
    model, optimizer, scheduler = setup()
    model.eval()
    before = parameters(model)
    loss, norm = train_step(model, optimizer, scheduler, *batch())

    assert model.training
    assert scheduler.last_epoch == 1
    assert math.isfinite(loss)
    assert norm > 0
    assert all(not torch.equal(a, b) for a, b in zip(before, parameters(model), strict=True))


def test_a_step_brings_the_trained_front_end_back_inside_its_limits():
    torch.manual_seed(0)
    model = OpenVAD("pcen")
    optimizer = torch.optim.SGD(model.parameters(), lr=1e6)  # any gradient throws a parameter far past a limit
    train_step(model, optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0), *batch())
    pcen = model.pcen
    assert (pcen.log_s <= 0).all()
    assert (pcen.log_alpha <= 0).all()
    assert (pcen.log_root >= 0).all()
    assert any((t == 0).any() for t in (pcen.log_s, pcen.log_alpha, pcen.log_root))  # a limit was reached


def test_train_step_clips_the_gradient_to_norm_one_and_returns_the_norm_before():
    model, _, _ = setup()
    with torch.no_grad():
        model.out.weight.fill_(100.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)  # the update is then the clipped gradient itself
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    before = parameters(model)
    _, norm = train_step(model, optimizer, scheduler, *batch())
    moved = torch.cat([(a - b).flatten() for a, b in zip(before, parameters(model), strict=True)])

    assert norm > 1
    assert moved.norm().item() == pytest.approx(1.0, abs=1e-3)


def test_a_nan_input_raises_before_the_parameters_move():
    model, optimizer, scheduler = setup()
    audio, targets = batch()
    audio[0, 0] = float("nan")
    before = parameters(model)
    with pytest.raises(FloatingPointError):
        train_step(model, optimizer, scheduler, audio, targets)

    assert all(torch.equal(a, b) for a, b in zip(before, parameters(model), strict=True))
    assert scheduler.last_epoch == 0


def test_an_infinite_gradient_raises_although_the_loss_is_finite():
    model, optimizer, scheduler = setup()
    model.out.bias.register_hook(lambda gradient: gradient * float("inf"))
    before = parameters(model)
    with pytest.raises(FloatingPointError):
        train_step(model, optimizer, scheduler, *batch())

    assert all(torch.equal(a, b) for a, b in zip(before, parameters(model), strict=True))
    assert scheduler.last_epoch == 0


def test_train_step_overfits_one_fixed_batch():
    model, optimizer, _ = setup()
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    audio, targets = batch()
    loss = math.inf
    for _ in range(200):
        loss, _ = train_step(model, optimizer, scheduler, audio, targets)

    assert loss < 0.05


def test_a_resumed_run_has_bitwise_the_weights_of_an_uninterrupted_one(tmp_path):
    batches = [batch(seed) for seed in range(6)]
    whole, optimizer, scheduler = setup()
    for audio, targets in batches:
        train_step(whole, optimizer, scheduler, audio, targets)

    first, optimizer, scheduler = setup()
    for audio, targets in batches[:3]:
        train_step(first, optimizer, scheduler, audio, targets)
    save_checkpoint(tmp_path / "last.pt", first, optimizer, scheduler, step=3, seed=7)
    resumed, optimizer, scheduler = setup(seed=1)  # other weights, so only the checkpoint can make them equal

    assert load_checkpoint(tmp_path / "last.pt", resumed, optimizer, scheduler) == (3, 7)
    for audio, targets in batches[3:]:
        train_step(resumed, optimizer, scheduler, audio, targets)
    for name, tensor in whole.state_dict().items():
        assert torch.equal(tensor, resumed.state_dict()[name]), name
    assert os.listdir(tmp_path) == ["last.pt"]


def test_a_save_that_fails_keeps_the_previous_checkpoint(tmp_path):
    model, optimizer, scheduler = setup()
    save_checkpoint(tmp_path / "last.pt", model, optimizer, scheduler, step=1, seed=0)
    optimizer.param_groups[0]["unpicklable"] = threading.Lock()
    with pytest.raises(TypeError):
        save_checkpoint(tmp_path / "last.pt", model, optimizer, scheduler, step=2, seed=0)

    assert load_checkpoint(tmp_path / "last.pt", *setup()) == (1, 0)


def test_a_model_that_has_seen_a_nan_batch_is_not_saved_over_the_checkpoint(tmp_path):
    model, optimizer, scheduler = setup()
    save_checkpoint(tmp_path / "last.pt", model, optimizer, scheduler, step=1, seed=0)
    audio, targets = batch()
    audio[0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        train_step(model, optimizer, scheduler, audio, targets)
    with pytest.raises(FloatingPointError, match=r"norm\.running_mean"):
        save_checkpoint(tmp_path / "last.pt", model, optimizer, scheduler, step=2, seed=0)

    assert load_checkpoint(tmp_path / "last.pt", *setup()) == (1, 0)
    assert os.listdir(tmp_path) == ["last.pt"]


def test_a_numpy_step_and_seed_load_again(tmp_path):
    step, seed = np.int64(3), np.int32(7)
    save_checkpoint(tmp_path / "last.pt", *setup(), step=step, seed=seed)  # pyright: ignore[reportArgumentType]

    assert load_checkpoint(tmp_path / "last.pt", *setup()) == (3, 7)


def test_loading_a_checkpoint_never_runs_code(tmp_path):
    class Payload:
        def __reduce__(self):
            return os.mkdir, (str(tmp_path / "ran"),)

    torch.save({"model": Payload()}, tmp_path / "bad.pt")
    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(tmp_path / "bad.pt", *setup())

    assert not (tmp_path / "ran").exists()


def test_seed_all_repeats_the_python_and_torch_draws():
    def draws():
        seed_all(3)
        return random.random(), torch.rand(4).tolist()

    assert draws() == draws()
