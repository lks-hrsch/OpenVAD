# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""WebRTC VAD (py-webrtcvad 2.0.10): one 0 or 1 per 30 ms frame, one row per aggressiveness mode (0 to 3)."""

import warnings
from importlib import metadata
from pathlib import Path

import numpy as np


with warnings.catch_warnings():
    # webrtcvad imports pkg_resources, which warns on every import; setuptools is pinned for it (pyproject.toml)
    warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API", category=UserWarning)
    import webrtcvad


SAMPLE_RATE = 16_000
FRAME = 480  # 30 ms, the longest frame the C code accepts at 16 kHz (10, 20 and 30 ms are valid)
VERSION = "2.0.10"
SYSTEMS: dict[str, dict] = {f"webrtc-m{mode}": {"mode": mode} for mode in range(4)}


def to_int16(chunk: np.ndarray) -> np.ndarray:
    """float32 in [-1, 1) to 16-bit samples; exact for audio that came from 16-bit files (scaling by 2**15)."""
    return np.clip(np.rint(chunk * 32768.0), -32768, 32767).astype("<i2")


class WebRtcDetector:
    """Buffers the stream to 480-sample frames and emits (frame end, 1.0 or 0.0).

    The decision uses the current frame and state built from earlier audio, including a hang-over after speech; no
    later audio, so `end_sample` is the frame end and the look-ahead is 0. A tail shorter than 30 ms is dropped, as
    every upstream example does; the hold carries the last decision over it.
    """

    def __init__(self, system: str, mode: int):
        self._system, self._mode = system, mode
        self.reset(SAMPLE_RATE)

    def reset(self, sample_rate: int) -> None:
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"webrtc needs 16 kHz audio, got {sample_rate}")
        self._vad = webrtcvad.Vad(self._mode)  # a new object is the only way to clear that state
        self._buffer = np.empty(0, "<i2")
        self._consumed = 0

    def push(self, chunk: np.ndarray) -> list[tuple[int, float]]:
        self._buffer = np.concatenate([self._buffer, to_int16(chunk)])
        pairs = []
        while len(self._buffer) >= FRAME:
            frame, self._buffer = self._buffer[:FRAME], self._buffer[FRAME:]
            self._consumed += FRAME
            pairs.append((self._consumed, 1.0 if self._vad.is_speech(frame.tobytes(), SAMPLE_RATE) else 0.0))
        return pairs

    def flush(self) -> list[tuple[int, float]]:
        return []

    def meta(self) -> dict:
        return {
            "system": self._system,
            "version": VERSION,
            "weights_sha256": "none",
            "runtime": f"py-webrtcvad {metadata.version('webrtcvad')} (C)",
            "causal": True,
            "lookahead_ms": 0.0,
            "default_threshold": 0.5,
            "native_window_samples": FRAME,
            "binary": True,
            "mode": self._mode,
        }


def make_detector(weights_dir: Path, *, mode: int) -> WebRtcDetector:
    return WebRtcDetector(f"webrtc-m{mode}", mode)


def fetch(weights_dir: Path) -> None:
    """Nothing to download: the decision logic is compiled into the wheel."""
