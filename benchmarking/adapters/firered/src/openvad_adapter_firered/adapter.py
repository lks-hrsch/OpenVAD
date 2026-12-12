# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""FireRedVAD Stream-VAD (`fireredvad` 0.0.2): a causal DFSMN, one probability per 10 ms feature frame.

The public `StreamVadFrameResult.raw_prob` is rounded to three decimals, so the post-processor is bypassed: the
Kaldi fbank front end and the model are called directly and the float sigmoid output is kept. One model call per
feature frame (T = 1) makes the output bitwise independent of how the stream is chunked.
"""

from importlib import metadata
from pathlib import Path

import numpy as np
import torch

from . import _kaldiio_shim  # noqa: F401


# the shim registers sys.modules["kaldiio"], so it must be imported before fireredvad
# isort: split
from fireredvad import FireRedStreamVad, FireRedStreamVadConfig

from ._download import fetch_file, require_file


SAMPLE_RATE = 16_000
WINDOW = 400  # 25 ms fbank window
HOP = 160  # 10 ms frame shift
VERSION = "0.0.2"
REVISION = "7990aaccc6b7aec1e527743bd30201f2c4a03b8c"  # FireRedTeam/FireRedVAD on Hugging Face
FILES = {  # relative to the weights directory, which keeps the upstream layout
    "Stream-VAD/model.pth.tar": "ec88a8ae8ac5f004cdbd20c1eac4a9e9d12067c3d51ac5b141afa1f921fb59c9",
    "Stream-VAD/cmvn.ark": "c87f6f13edf0f0ec7535ddfc9cc3387d9268cb234b70182d566c5e2edf3ca473",
}
# system.toml and meta() carry the checkpoint's hash; cmvn.ark is pinned in FILES
WEIGHTS_SHA256 = FILES["Stream-VAD/model.pth.tar"]
SYSTEMS: dict[str, dict] = {"firered": {}}


def one_thread() -> None:
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:  # a second call to set_num_interop_threads raises
        torch.set_num_interop_threads(1)


class FireRedDetector:
    """Frame t covers samples [160 t, 160 t + 400) and is emitted as soon as its last sample has arrived."""

    def __init__(self, vad: FireRedStreamVad):
        self._vad = vad
        self.reset(SAMPLE_RATE)

    def reset(self, sample_rate: int) -> None:
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"FireRedVAD needs 16 kHz audio, got {sample_rate}")
        self._vad.audio_feat.reset()
        self._caches = None  # the model's per-layer look-back caches
        self._buffer = np.empty(0, np.int16)
        self._frame = 0

    def push(self, chunk: np.ndarray) -> list[tuple[int, float]]:
        pcm = np.clip(np.rint(chunk * 32768.0), -32768, 32767).astype(np.int16)  # the fbank wants int16-scale samples
        self._buffer = np.concatenate([self._buffer, pcm])
        pairs = []
        while len(self._buffer) >= WINDOW:
            feat, _ = self._vad.audio_feat.extract(self._buffer[:WINDOW])  # (1, 80): one frame, CMVN applied
            with torch.inference_mode():
                prob, self._caches = self._vad.vad_model.forward(feat.unsqueeze(0), caches=self._caches)
            pairs.append((HOP * self._frame + WINDOW, float(prob.reshape(-1)[0])))
            self._frame += 1
            self._buffer = self._buffer[HOP:]
        return pairs

    def flush(self) -> list[tuple[int, float]]:
        return []  # fbank with snip_edges drops the partial last window, as upstream does

    def meta(self) -> dict:
        return {
            "system": "firered",
            "version": VERSION,
            "weights_sha256": WEIGHTS_SHA256,
            "runtime": f"fireredvad {metadata.version('fireredvad')}, torch {torch.__version__}",
            "causal": True,
            "lookahead_ms": 0.0,
            "default_threshold": 0.5,
            "native_window_samples": WINDOW,
            "hop_samples": HOP,
        }


def make_detector(weights_dir: Path, **variant) -> FireRedDetector:
    for name, sha256 in FILES.items():  # the checkpoint is a pickle: the hash is checked before anything is loaded
        require_file(weights_dir / name, sha256, "firered")
    one_thread()
    return FireRedDetector(
        FireRedStreamVad.from_pretrained(str(weights_dir / "Stream-VAD"), FireRedStreamVadConfig(use_gpu=False))
    )


def fetch(weights_dir: Path) -> None:
    for name, sha256 in FILES.items():
        fetch_file(
            f"https://huggingface.co/FireRedTeam/FireRedVAD/resolve/{REVISION}/{name}", weights_dir / name, sha256
        )
