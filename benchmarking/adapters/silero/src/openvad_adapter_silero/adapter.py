# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Silero VAD 6.3 on ONNX Runtime. The PyPI wheel hard-depends on PyTorch, so only its ONNX file is used and the
three lines of its `OnnxWrapper` that matter (context, state, call) are re-implemented here in numpy."""

from pathlib import Path

import numpy as np
import onnxruntime

from ._download import fetch_file, require_file


SAMPLE_RATE = 16_000
WINDOW = 512  # samples per call at 16 kHz (32 ms)
CONTEXT = 64  # the last 64 samples of the previous input are prepended to every call
VERSION = "6.3"
WEIGHTS = "silero_vad.onnx"
WEIGHTS_SHA256 = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
# commit of the v6.3 tag, so the URL cannot move
WEIGHTS_URL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01/"
    "src/silero_vad/data/silero_vad.onnx"
)
SYSTEMS: dict[str, dict] = {"silero": {}}


class SileroDetector:
    """One probability per 512-sample window; `end_sample` is the window end, no later audio is used."""

    def __init__(self, weights: Path):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            str(weights), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._sample_rate = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset(SAMPLE_RATE)

    def reset(self, sample_rate: int) -> None:
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"this adapter runs Silero at 16 kHz, got {sample_rate}")
        self._state = np.zeros((2, 1, 128), np.float32)
        self._context = np.zeros((1, CONTEXT), np.float32)
        self._buffer = np.empty(0, np.float32)
        self._consumed = 0

    def _call(self, window: np.ndarray) -> float:
        inputs = np.concatenate([self._context, window[None]], axis=1)
        prob, self._state = self._session.run(None, {"input": inputs, "state": self._state, "sr": self._sample_rate})
        self._context = inputs[:, -CONTEXT:]
        return float(prob[0, 0])

    def push(self, chunk: np.ndarray) -> list[tuple[int, float]]:
        self._buffer = np.concatenate([self._buffer, chunk.astype(np.float32, copy=False)])
        pairs = []
        while len(self._buffer) >= WINDOW:
            window, self._buffer = self._buffer[:WINDOW], self._buffer[WINDOW:]
            self._consumed += WINDOW
            pairs.append((self._consumed, self._call(window)))
        return pairs

    def flush(self) -> list[tuple[int, float]]:
        """Score the tail zero-padded to a full window, as upstream's `get_speech_timestamps` does."""
        if not len(self._buffer):
            return []
        window = np.pad(self._buffer, (0, WINDOW - len(self._buffer)))
        self._consumed += len(self._buffer)
        self._buffer = np.empty(0, np.float32)
        return [(self._consumed, self._call(window))]

    def meta(self) -> dict:
        return {
            "system": "silero",
            "version": VERSION,
            "weights_sha256": WEIGHTS_SHA256,
            "runtime": f"onnxruntime {onnxruntime.__version__}",
            "causal": True,
            "lookahead_ms": 0.0,
            "default_threshold": 0.5,
            "native_window_samples": WINDOW,
        }


def make_detector(weights_dir: Path, **variant) -> SileroDetector:
    path = weights_dir / WEIGHTS
    require_file(path, WEIGHTS_SHA256, "silero")
    return SileroDetector(path)


def fetch(weights_dir: Path) -> None:
    fetch_file(WEIGHTS_URL, weights_dir / WEIGHTS, WEIGHTS_SHA256)
