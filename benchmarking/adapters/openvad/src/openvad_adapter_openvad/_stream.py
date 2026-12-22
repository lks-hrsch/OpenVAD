# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The canonical model streamed one stride at a time: output k is emitted once sample 256 (k + 1) has arrived."""

from importlib import metadata

import numpy as np
import torch
from openvad.model import SAMPLE_RATE, STRIDE, WINDOW, OpenVAD


VERSION = "0.1.0"  # of the model package; the run id covers its source, whatever this says


class OpenVadDetector:
    def __init__(self, model: OpenVAD, weights_sha256: str, system: str = "openvad-pytorch"):
        self._system = system
        self._model = model
        self._weights_sha256 = weights_sha256
        self.reset(SAMPLE_RATE)

    def reset(self, sample_rate: int) -> None:
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"OpenVAD runs at {SAMPLE_RATE} Hz, got {sample_rate}")
        self._state = self._model.initial_state(1)
        self._buffer = np.empty(0, np.float32)
        self._consumed = 0

    def push(self, chunk: np.ndarray) -> list[tuple[int, float]]:
        if chunk.dtype != np.float32:
            raise TypeError(f"a chunk is float32, not {chunk.dtype}")
        self._buffer = np.concatenate([self._buffer, chunk])  # a copy: the chunk is read-only
        pairs = []
        while len(self._buffer) >= STRIDE:
            stride, self._buffer = self._buffer[:STRIDE], self._buffer[STRIDE:]
            with torch.inference_mode():
                logit, self._state = self._model.step(torch.from_numpy(stride[None]), self._state)
            self._consumed += STRIDE
            pairs.append((self._consumed, float(torch.sigmoid(logit)[0])))
        return pairs

    def flush(self) -> list[tuple[int, float]]:
        return []  # the model gives no output for a tail shorter than a stride

    def meta(self) -> dict:
        return {
            "system": self._system,
            "version": VERSION,
            "weights_sha256": self._weights_sha256,
            "runtime": f"openvad {metadata.version('openvad')}, torch {torch.__version__}",
            "causal": True,
            "lookahead_ms": 0.0,
            "default_threshold": 0.5,
            "native_window_samples": WINDOW,
            "hop_samples": STRIDE,
        }
