# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The canonical OpenVAD model: training imports it and the Rust engine reimplements it."""

import math

import torch
from torch import Tensor, nn
from torch.nn.functional import conv1d, pad


SAMPLE_RATE = 16_000
WINDOW = 512
STRIDE = 256
BINS = WINDOW // 2 + 1
MEL_BANDS = 40
STFT_SCALE = 1 / 16  # of the "stft" magnitude, before the first layer (owner, ADR 0002)
LOG_FLOOR = 1e-10  # added in float32, so the nearest float32 to it; silence in the logarithms is its ln
PCEN_SCALE = (WINDOW / 2) ** -2  # PCEN reads the mel power over the squared sum of the Hann window (notebook 07)
PCEN_FLOOR = 1e-12  # added to the smoother's M
SMOOTH_BLOCK = 256  # frames per convolution of the smoother's closed form
CHANNELS = 64
KERNEL = 3

REPRESENTATIONS = ("stft", "log_stft", "log_mel", "pcen")
# The dilation of each convolution over time. A recurrence follows those of "gru" and "lstm".
DILATIONS = {"conv": (1, 2, 4, 8), "gru": (1, 1), "lstm": (1, 1)}
BACKBONES = tuple(DILATIONS)


class State(tuple):
    """What a stream carries from one stride to the next, as a flat tuple of tensors.

    The last `WINDOW - STRIDE` samples, the last input frames of each convolution in their order, the vectors of the
    recurrence (`h` of a GRU, `h` and `c` of an LSTM, each `(1, batch, CHANNELS)`) and, for PCEN, the smoother's M
    `(batch, MEL_BANDS)`, negative before the first frame.
    """

    @property
    def conv1(self) -> Tensor:
        """`(batch, inputs, KERNEL - 1)`, the last input frames of the first convolution."""
        return self[1]


class CausalConv(nn.Module):
    def __init__(self, inputs: int, outputs: int, dilation: int):
        super().__init__()
        # No bias: BatchNorm1d subtracts it again, so it would never get a gradient.
        # shortcut: PyTorch's dilated CPU path is slow per frame; pick the frames in `step` if speed starts to count.
        self.conv = nn.Conv1d(inputs, outputs, KERNEL, dilation=dilation, bias=False)
        self.norm = nn.BatchNorm1d(outputs)

    def forward(self, x: Tensor, context: Tensor) -> tuple[Tensor, Tensor]:
        """Map `(batch, inputs, frames)` to `(batch, outputs, frames)`; also return the context of the next call."""
        x = torch.cat([context, x], dim=2)
        return torch.relu(self.norm(self.conv(x))), x[:, :, -context.shape[2] :]


def _smooth(energy: Tensor, previous: Tensor, s: Tensor) -> Tensor:
    """`M(m) = (1 - s) M(m - 1) + s F(m)` of `(batch, bands, frames)` with `s` `(bands, 1)`, from `M(-1) = previous`.

    One convolution with the impulse response per block of frames, so that training has no loop over the frames; for a
    block of one frame it is the recursion itself.
    """
    blocks = []
    for block in energy.split(SMOOTH_BLOCK, dim=2):
        t = torch.arange(block.shape[2], device=block.device)
        decay = (1 - s) ** t  # (bands, frames)
        kernel = (s * decay).flip(1)[:, None]
        smooth = conv1d(pad(block, (len(t) - 1, 0)), kernel, groups=block.shape[1])
        blocks.append(smooth + decay * (1 - s) * previous[:, :, None])
        previous = blocks[-1][:, :, -1]
    return torch.cat(blocks, dim=2)


class Pcen(nn.Module):
    """Per-channel energy normalisation of the mel energies, with the parameters notebook 07 trains.

    Each is learned per band as its logarithm, from the values of the paper.
    """

    def __init__(self):
        super().__init__()

        def start(value: float) -> nn.Parameter:
            return nn.Parameter(torch.full((MEL_BANDS,), math.log(value)))

        self.log_s = start(1 - (1 - 0.04) ** (STRIDE / 160))  # 0.04 per 10 ms, as a smoothing factor per frame
        self.log_alpha = start(0.96)
        self.log_delta = start(2.0)
        self.log_root = start(2.0)

    def forward(self, energy: Tensor, previous: Tensor) -> tuple[Tensor, Tensor]:
        """Map energies `(batch, MEL_BANDS, frames)` to the same shape; also return the smoother's last M.

        `previous` `(batch, MEL_BANDS)` is that M of the call before. It is negative at the start of a stream, where the
        smoother takes the first frame's energy, `M(-1) = F(0)`.
        """
        logs = (self.log_s, self.log_alpha, self.log_delta, self.log_root)
        s, alpha, delta, root = (log.exp()[:, None] for log in logs)
        smooth = _smooth(energy, torch.where(previous < 0, energy[:, :, 0], previous), s)
        exponent = 1 / root
        compressed = (energy / (PCEN_FLOOR + smooth) ** alpha + delta) ** exponent - delta**exponent
        return compressed, smooth[:, :, -1]


class OpenVAD(nn.Module):
    """Mono 16 kHz audio to one speech logit per stride of 256 samples, causal in `eval()`.

    `representation` is the input of the first convolution: the STFT magnitude ("stft"), the logarithm of its square
    ("log_stft") or of 40 mel energies ("log_mel"), or those energies after PCEN with trained parameters ("pcen").
    `backbone` is what follows the first convolutions over time: nothing but more dilated convolutions ("conv"), a GRU
    ("gru") or an LSTM ("lstm").
    """

    window: Tensor
    mel: Tensor
    conv1: CausalConv
    conv2: CausalConv

    def __init__(self, representation: str = "stft", backbone: str = "gru"):
        super().__init__()
        if representation not in REPRESENTATIONS:
            raise ValueError(f"representation is one of {REPRESENTATIONS}, not {representation!r}")
        if backbone not in BACKBONES:
            raise ValueError(f"backbone is one of {BACKBONES}, not {backbone!r}")
        self.representation, self.backbone = representation, backbone
        # Constants, not weights: kept out of the state dict. In float64 first, so the engine can reproduce their bits.
        window = torch.hann_window(WINDOW, periodic=True, dtype=torch.float64).float()
        self.register_buffer("window", window, persistent=False)
        inputs = BINS
        if representation in ("log_mel", "pcen"):
            self.register_buffer("mel", _mel_bank(), persistent=False)
            inputs = MEL_BANDS
        if representation == "pcen":
            self.pcen = Pcen()
        for i, dilation in enumerate(DILATIONS[backbone], start=1):
            self.add_module(f"conv{i}", CausalConv(inputs if i == 1 else CHANNELS, CHANNELS, dilation))
        if backbone == "gru":
            self.gru = nn.GRU(CHANNELS, CHANNELS, batch_first=True)
        elif backbone == "lstm":
            self.lstm = nn.LSTM(CHANNELS, CHANNELS, batch_first=True)
            with torch.no_grad():  # an open forget gate at the start: PyTorch leaves it half open (notebook 08)
                self.lstm.get_parameter("bias_hh_l0")[CHANNELS : 2 * CHANNELS] = 1
        self.head = nn.Linear(CHANNELS, 1)

    @torch.no_grad()
    def project(self) -> None:
        """Bring the trained front end back inside its limits; call after every step of the optimiser.

        A clamp in the forward pass would have no gradient outside the limits, and a band that reached one would stay
        there.
        """
        if self.representation == "pcen":
            self.pcen.log_s.clamp_(max=0)  # s <= 1
            self.pcen.log_alpha.clamp_(max=0)  # alpha <= 1
            self.pcen.log_root.clamp_(min=0)  # r >= 1

    def convolutions(self) -> list[CausalConv]:
        return [module for module in self.children() if isinstance(module, CausalConv)]

    def forward(self, audio: Tensor) -> Tensor:
        """Map `(batch, samples)` to logits `(batch, samples // STRIDE)`.

        Output k sees the audio before sample `(k + 1) * STRIDE`; a tail shorter than a stride gives no output.
        """
        batch, samples = audio.shape
        if samples < STRIDE:
            return audio.new_zeros(batch, 0)
        return self._advance(audio, self.initial_state(batch))[0]

    def initial_state(self, batch: int) -> State:
        """The state at the start of a stream: silence before the audio and zeros in every later layer."""
        zeros = self.head.weight.new_zeros
        silence = zeros(batch, BINS, KERNEL - 1)
        contexts = [self._represent(torch.complex(silence, silence))]  # for PCEN: energies of 0, which it maps to 0
        contexts += [zeros(batch, CHANNELS, (KERNEL - 1) * d) for d in DILATIONS[self.backbone][1:]]
        vectors = {"conv": 0, "gru": 1, "lstm": 2}[self.backbone]
        state = [zeros(batch, WINDOW - STRIDE), *contexts, *(zeros(1, batch, CHANNELS) for _ in range(vectors))]
        if self.representation == "pcen":
            state.append(self.head.weight.new_full((batch, MEL_BANDS), -1))  # no frame yet
        return State(state)

    def step(self, chunk: Tensor, state: State) -> tuple[Tensor, State]:
        """Map the next stride `(batch, STRIDE)` to logits `(batch,)` and the state after it."""
        if chunk.shape[1] != STRIDE:
            raise ValueError(f"a chunk has {STRIDE} samples, not {chunk.shape[1]}")
        logits, state = self._advance(chunk, state)
        return logits[:, 0], state

    def _represent(self, spectrum: Tensor) -> Tensor:
        """Map an STFT `(batch, BINS, frames)` to the input of the first convolution, or to what PCEN reads."""
        if self.representation == "stft":
            return spectrum.abs() * STFT_SCALE
        power = spectrum.real.square() + spectrum.imag.square()
        if self.representation == "log_stft":
            return torch.log(power + LOG_FLOOR)
        energy = self.mel @ power
        return energy * PCEN_SCALE if self.representation == "pcen" else torch.log(energy + LOG_FLOOR)

    def _advance(self, audio: Tensor, state: State) -> tuple[Tensor, State]:
        audio = torch.cat([state[0], audio], dim=1)
        spectrum = torch.stft(audio, WINDOW, STRIDE, window=self.window, center=False, return_complex=True)
        x = self._represent(spectrum)
        recurrence_end, smoothed = len(state), []
        if self.representation == "pcen":
            x, smooth = self.pcen(x, state[-1])
            recurrence_end, smoothed = recurrence_end - 1, [smooth]
        # Audio with a tail gives a misaligned first entry: only `forward` passes one, and it drops the state.
        after = [audio[:, STRIDE - WINDOW :]]
        convolutions = self.convolutions()
        for block, context in zip(convolutions, state[1:], strict=False):  # the rest belongs to the recurrence
            x, context = block(x, context)
            after.append(context)
        x = x.transpose(1, 2)
        memory = state[1 + len(convolutions) : recurrence_end]
        if self.backbone == "gru":
            x, hidden = self.gru(x, memory[0])
            after.append(hidden)
        elif self.backbone == "lstm":
            x, vectors = self.lstm(x, memory)
            after += vectors
        return self.head(x).squeeze(2), State(after + smoothed)


def _mel_bank() -> Tensor:
    """`(MEL_BANDS, BINS)`: triangles of height 1 that are equally wide on the HTK mel scale from 0 to 8 kHz."""
    top = 2595 * math.log10(1 + SAMPLE_RATE / 2 / 700)
    mels = torch.arange(MEL_BANDS + 2, dtype=torch.float64) * (top / (MEL_BANDS + 1))
    mels[-1] = top  # as numpy.linspace, which the notebooks use
    corners = 700 * (10 ** (mels / 2595) - 1)
    frequencies = torch.arange(BINS, dtype=torch.float64) * (SAMPLE_RATE / WINDOW)
    low, centre, high = (corners[i : i + MEL_BANDS, None] for i in range(3))
    rise, fall = (frequencies - low) / (centre - low), (high - frequencies) / (high - centre)
    bank = torch.minimum(rise, fall).clamp(min=0)
    bank[-1, -1] = 0  # 8 kHz is where the last triangle ends: the last bit of a `pow` leaves 3.5e-15 there
    return bank.float()
