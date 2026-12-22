# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The canonical OpenVAD model: training imports it and the Rust engine reimplements it."""

from typing import NamedTuple

import torch
from torch import Tensor, nn


SAMPLE_RATE = 16_000
WINDOW = 512
STRIDE = 256
BINS = WINDOW // 2 + 1
CHANNELS = 64
KERNEL = 3


class State(NamedTuple):
    """What a stream carries from one stride to the next."""

    audio: Tensor  # (batch, WINDOW - STRIDE), the last samples
    conv1: Tensor  # (batch, BINS, KERNEL - 1), the last input frames
    conv2: Tensor  # (batch, CHANNELS, KERNEL - 1), the last input frames
    gru: Tensor  # (1, batch, CHANNELS)


class CausalConv(nn.Module):
    def __init__(self, inputs: int, outputs: int):
        super().__init__()
        # No bias: BatchNorm1d subtracts it again, so it would never get a gradient.
        self.conv = nn.Conv1d(inputs, outputs, KERNEL, bias=False)
        self.norm = nn.BatchNorm1d(outputs)

    def forward(self, x: Tensor, context: Tensor) -> tuple[Tensor, Tensor]:
        """Map `(batch, inputs, frames)` to `(batch, outputs, frames)`; also return the context of the next call."""
        x = torch.cat([context, x], dim=2)
        return torch.relu(self.norm(self.conv(x))), x[:, :, 1 - KERNEL :]


class OpenVAD(nn.Module):
    """Mono 16 kHz audio to one speech logit per stride of 256 samples, causal in `eval()`."""

    window: Tensor

    def __init__(self):
        super().__init__()
        # A constant, not a weight: kept out of the state dict. In float64 first, so the engine can reproduce its bits.
        window = torch.hann_window(WINDOW, periodic=True, dtype=torch.float64).float()
        self.register_buffer("window", window, persistent=False)
        self.conv1 = CausalConv(BINS, CHANNELS)
        self.conv2 = CausalConv(CHANNELS, CHANNELS)
        self.gru = nn.GRU(CHANNELS, CHANNELS, batch_first=True)
        self.head = nn.Linear(CHANNELS, 1)

    def forward(self, audio: Tensor) -> Tensor:
        """Map `(batch, samples)` to logits `(batch, samples // STRIDE)`.

        Output k sees the audio before sample `(k + 1) * STRIDE`; a tail shorter than a stride gives no output.
        """
        batch, samples = audio.shape
        if samples < STRIDE:
            return audio.new_zeros(batch, 0)
        return self._advance(audio, self.initial_state(batch))[0]

    def initial_state(self, batch: int) -> State:
        """The state at the start of a stream: silence before the audio and zeros in every layer."""
        zeros = self.head.weight.new_zeros
        return State(
            audio=zeros(batch, WINDOW - STRIDE),
            conv1=zeros(batch, BINS, KERNEL - 1),
            conv2=zeros(batch, CHANNELS, KERNEL - 1),
            gru=zeros(1, batch, CHANNELS),
        )

    def step(self, chunk: Tensor, state: State) -> tuple[Tensor, State]:
        """Map the next stride `(batch, STRIDE)` to logits `(batch,)` and the state after it."""
        if chunk.shape[1] != STRIDE:
            raise ValueError(f"a chunk has {STRIDE} samples, not {chunk.shape[1]}")
        logits, state = self._advance(chunk, state)
        return logits[:, 0], state

    def _advance(self, audio: Tensor, state: State) -> tuple[Tensor, State]:
        audio = torch.cat([state.audio, audio], dim=1)
        spectrum = torch.stft(audio, WINDOW, STRIDE, window=self.window, center=False, return_complex=True)
        x, conv1 = self.conv1(spectrum.abs(), state.conv1)
        x, conv2 = self.conv2(x, state.conv2)
        x, gru = self.gru(x.transpose(1, 2), state.gru)
        # Audio with a tail gives a misaligned `State.audio`: only `forward` passes one, and it drops the state.
        return self.head(x).squeeze(2), State(audio[:, STRIDE - WINDOW :], conv1, conv2, gru)
