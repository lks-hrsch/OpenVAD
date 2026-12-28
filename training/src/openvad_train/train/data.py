# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Training batches from the local cache: `<split>.pcm` (int16, 16 kHz) and `<split>.parquet`, one row per sample.

A train key is `epoch * len(dataset) + index`, so a sample is a pure function of the seed and the key: the same in
every worker process and after a resume. The labels ignore the 66-sample lag of the narrowband step and that of the
low-pass (up to 0.75 ms below 3.1 kHz). A concealed packet keeps its label, except where concealment is silent: those
frames are masked (ADR 0022).
"""

import asyncio
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, Sampler

from openvad.model import STRIDE
from openvad_train.dataset.config import FULL
from openvad_train.dataset.labels import SAMPLES_PER_FRAME
from openvad_train.dataset.narrowband import apply_narrowband, eval_seed
from openvad_train.dataset.packet_loss import apply_channel
from openvad_train.dataset.parquet_io import read_parquet
from openvad_train.train.line import Range, apply_line, apply_upsampling


SEGMENT = 64_000  # samples, 4 s: of a train sample
_P_NARROW = FULL.p_narrow  # ADR 0021


def frame_targets(labels: np.ndarray, n_frames: int) -> np.ndarray:
    """One uint8 target per model frame: the 10 ms label that holds its centre sample, 2 (masked) past the labels."""
    index = (np.arange(n_frames) * STRIDE + STRIDE // 2) // SAMPLES_PER_FRAME
    targets = np.full(n_frames, 2, np.uint8)
    inside = index < len(labels)
    targets[inside] = labels[index[inside]]
    return targets


def pad_clips(clips: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Clips of different lengths as one batch: silence behind the audio and masked targets (2) behind the targets."""
    audio, targets = map(list, zip(*clips, strict=True))
    return pad_sequence(audio, batch_first=True), pad_sequence(targets, batch_first=True, padding_value=2)


class CachedSegments(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """The samples of one split of the cache: `(audio float32 (256 * frames,), targets uint8 (frames,))`.

    `train` takes the keys of `EpochBatches` and gives a random crop of 4 s, 250 frames. `validation` takes the row
    index, gives the whole clip, for `batches` and `pad_clips`, and ignores `seed`. Only the validation rows are always
    Small's: the train rows are of the tier the cache was built for.

    `packet_loss` adds lost and concealed packets to `train` and masks the targets where concealment is silent.
    `gain_db`, `line_noise` and `low_pass` are the ranges of `apply_line`, for every band but `narrow_native`, whose
    real calls have their own level and line. All are off by default; crop, narrowband decision, G.711 law and loss
    pattern of a key do not depend on them. `validation` never has any (ADR 0021), so asking for one raises
    `ValueError`.

    `upsampling` sends every narrowband sample of `train`, real calls too, through `apply_upsampling`, behind the
    channel. It needs the phone line as well.

    `loudness` is the range of one more gain in dB, for `train` only and off by default too: the last step, on every
    band, clipped to [-1, 1]. No other draw of a key depends on it.

    With `phone_line=False`, `train` skips the narrowband step for every sample and gives the raw crop; packet loss
    and the ranges of `apply_line` need the line, so they raise `ValueError` with it. A codec leg that is stored in the
    audio (AMR-NB, AMR-WB, Opus or G.722) stays, and `narrow_leg` samples keep the narrow band of theirs. `validation`
    keeps its channel.
    """

    def __init__(
        self,
        cache: Path,
        split: str,
        seed: int,
        *,
        phone_line: bool = True,
        packet_loss: bool = False,
        gain_db: Range | None = None,
        line_noise: Range | None = None,
        low_pass: Range | None = None,
        upsampling: bool = False,
        loudness: Range | None = None,
    ) -> None:
        if split not in ("train", "validation"):
            raise ValueError(f"split must be train or validation, got {split!r}")
        line = {"gain_db": gain_db, "line_noise": line_noise, "low_pass": low_pass}
        self._line = {name: limits for name, limits in line.items() if limits is not None}
        if (packet_loss or self._line or upsampling or loudness is not None) and split != "train":
            raise ValueError(
                "packet loss, gain, line noise, low-pass, upsampling and loudness are for the train split only"
            )
        if not phone_line and split != "train":
            raise ValueError("validation keeps its phone line, so that all runs are judged on the same audio")
        if not phone_line and (packet_loss or self._line or upsampling):
            raise ValueError("packet loss, gain, line noise, low-pass and upsampling need the phone line")
        self._phone_line = phone_line
        rows = asyncio.run(read_parquet(cache / f"{split}.parquet"))
        self._train = split == "train"
        self._seed = seed
        self._packet_loss = packet_loss
        self._upsampling = upsampling
        self._loudness = loudness
        # NumPy and lists from here on: a forked DataLoader worker must not call into Polars' thread pool.
        self._ids = rows["sample_id"].to_list()
        self._bands = rows["band"].to_list()
        self._starts = rows["start"].to_numpy()
        self._samples = rows["samples"].to_numpy()
        self._labels = [labels.to_numpy() for labels in rows["labels"]]
        self._path = cache / f"{split}.pcm"
        self._pcm: np.memmap | None = None
        if self._path.stat().st_size != 2 * self._samples.sum():  # a short file would train on silence as speech
            raise ValueError(f"{self._path} does not hold the {self._samples.sum()} samples of its rows")

    def __len__(self) -> int:
        return len(self._ids)

    def batches(self, samples: int) -> list[list[int]]:
        """Every row index once, the longest clips first, in batches of at most `samples` samples with their padding; a
        longer clip is a batch of its own.
        """
        sizes = -(-self._samples // STRIDE) * STRIDE
        order, batches = np.argsort(-sizes, kind="stable"), []
        while len(order):
            count = max(samples // int(sizes[order[0]]), 1)
            batches.append(order[:count].tolist())
            order = order[count:]
        return batches

    def __getstate__(self) -> dict:
        return {**self.__dict__, "_pcm": None}  # pickling a memmap copies the whole file

    def __getitem__(self, key: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._train:
            epoch, index = divmod(key, len(self))
            rng = np.random.default_rng([self._seed, epoch, index])
        else:
            epoch, index = 0, key
            rng = np.random.default_rng(eval_seed(self._ids[index]))
        samples = int(self._samples[index])
        size = SEGMENT if self._train else -(-samples // STRIDE) * STRIDE
        start = 0
        if self._train:  # on the 10 ms grid, so the labels move with the audio
            start = int(rng.integers(max(samples - SEGMENT, 0) // SAMPLES_PER_FRAME + 1)) * SAMPLES_PER_FRAME
        if self._pcm is None:
            self._pcm = np.memmap(self._path, dtype="<i2", mode="r")
        length = min(samples, size)
        first = int(self._starts[index]) + start
        audio = np.zeros(size, np.float32)
        audio[:length] = self._pcm[first : first + length] / 32768
        labels = self._labels[index][start // SAMPLES_PER_FRAME :][: -(-size // SAMPLES_PER_FRAME)]
        band = self._bands[index]
        # The channel's first draw is its narrowband decision: look at it and put it back.
        state = rng.bit_generator.state
        narrow = band != "wide" or rng.random() < _P_NARROW
        rng.bit_generator.state = state
        if self._line and band != "narrow_native":
            # The 1 keeps this stream apart from `rng`, the 2 and 3 below those of the loudness and the upsampling. One
            # more stream needs another number, but not 0: NumPy pads short seeds with zeros, so that would be `rng`.
            audio = apply_line(audio, narrow, np.random.default_rng([self._seed, epoch, index, 1]), **self._line)
        if self._packet_loss:
            audio, silent = apply_channel(audio, band, rng, _P_NARROW)
            labels = np.where(silent[: len(labels)], 2, labels)
        elif self._phone_line:
            audio = apply_narrowband(audio, band, rng, _P_NARROW)
        if self._upsampling and narrow:
            audio = apply_upsampling(audio, np.random.default_rng([self._seed, epoch, index, 3]))
        if self._loudness is not None:  # the level at which a device hands over the audio, so behind the whole call
            audio = apply_line(
                audio, False, np.random.default_rng([self._seed, epoch, index, 2]), gain_db=self._loudness
            )
        targets = frame_targets(labels, size // STRIDE)
        targets[(length + STRIDE // 2 - 1) // STRIDE :] = 2  # frames whose centre is in the padding
        return torch.from_numpy(audio), torch.from_numpy(targets)


class EpochBatches(Sampler[list[int]]):
    """The keys of one batch per step, for the steps `first_step` to `steps - 1` of a run.

    Each epoch is a fresh permutation of the rows and drops its incomplete last batch.
    """

    def __init__(self, rows: int, batch_size: int, seed: int, steps: int, first_step: int = 0) -> None:
        if not 0 < batch_size <= rows:
            raise ValueError(f"batch_size must be in [1, {rows}], got {batch_size}")
        if first_step < 0:
            raise ValueError(f"first_step must not be negative, got {first_step}")
        self._rows = rows
        self._batch_size = batch_size
        self._seed = seed
        self._steps = steps
        self._first_step = first_step

    def __len__(self) -> int:
        return max(self._steps - self._first_step, 0)

    def __iter__(self) -> Iterator[list[int]]:
        per_epoch = self._rows // self._batch_size
        current, order = -1, np.empty(0, np.int64)
        for step in range(self._first_step, self._steps):
            epoch, batch = divmod(step, per_epoch)
            if epoch != current:
                # `rows` is no sample's index: NumPy ignores trailing zeros, so [seed, epoch] is sample 0's stream.
                current, order = epoch, np.random.default_rng([self._seed, epoch, self._rows]).permutation(self._rows)
            keys = epoch * self._rows + order[batch * self._batch_size :][: self._batch_size]
            yield keys.tolist()
