# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""TEN VAD 1.0.6.10 through its ctypes wrapper: one probability per 256-sample hop (16 ms) at 16 kHz.

Isolated on purpose (ADR 0003): the licence is Apache-2.0 plus Agora's conditions, see README.md.
"""

from importlib import metadata
from pathlib import Path

import numpy as np
from ten_vad import TenVad


SAMPLE_RATE = 16_000
HOP = 256  # the wrapper default; upstream documents 160 and 256 as the optimised hop sizes at 16 kHz
THRESHOLD = 0.5  # upstream's default: sets the library's binary flag (ignored here), reported as default_threshold
VERSION = "1.0.6.10"
SYSTEMS: dict[str, dict] = {"ten": {}}


def _check_status(status: int, _func, _args) -> int:
    """ctypes errcheck: the upstream wrapper drops the return code, so a failed call would pass unnoticed."""
    if status != 0:
        raise RuntimeError(f"ten_vad_process returned {status}")
    return status


class TenDetector:
    """Buffers the stream to 256-sample hops and emits (hop end, probability).

    The library's `process` takes exactly one hop of int16 samples. An output at hop k depends only on samples up to
    the end of hop k (checked by the driver's end-sample test), so `end_sample` is the hop end. Upstream documents
    no look-ahead, so `lookahead_ms` is 0. A tail shorter than a hop is dropped.
    """

    def __init__(self):
        self.reset(SAMPLE_RATE)

    def reset(self, sample_rate: int) -> None:
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"TEN VAD needs 16 kHz audio here, got {sample_rate}")
        self._vad = TenVad(HOP, THRESHOLD)  # about 0.08 ms; the only way to clear the model state
        self._vad.vad_library.ten_vad_process.errcheck = _check_status
        self._buffer = np.empty(0, np.int16)
        self._consumed = 0

    def push(self, chunk: np.ndarray) -> list[tuple[int, float]]:
        pcm = np.clip(np.rint(chunk * 32768.0), -32768, 32767).astype(np.int16)
        self._buffer = np.concatenate([self._buffer, pcm])
        pairs = []
        while len(self._buffer) >= HOP:
            hop, self._buffer = self._buffer[:HOP], self._buffer[HOP:]
            self._consumed += HOP
            prob, _flag = self._vad.process(hop)  # the dtype must be np.int16 and the length exactly HOP
            pairs.append((self._consumed, float(prob)))
        return pairs

    def flush(self) -> list[tuple[int, float]]:
        return []

    def meta(self) -> dict:
        return {
            "system": "ten",
            "version": VERSION,
            "weights_sha256": "none",
            "runtime": f"ten-vad {metadata.version('ten-vad')} (libten_vad, C++)",
            "causal": True,
            "lookahead_ms": 0.0,
            "default_threshold": THRESHOLD,
            "native_window_samples": HOP,
        }


def make_detector(weights_dir: Path, **variant) -> TenDetector:
    return TenDetector()


def fetch(weights_dir: Path) -> None:
    """Nothing to download: the model is embedded in the wheel's `libten_vad` binary."""
