# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""LibriVAD ViT-MFCC (the KWT-style transformer of the LibriVAD paper), run on the whole file.

The features are peak-normalised and mean-variance normalised per file, so the system is non-causal: `push` only
collects and `flush` computes the features, cuts them into 100-frame windows (the last one zero-padded, its logits
cut back) and returns one probability per 10 ms frame.
"""

from pathlib import Path

import numpy as np
import torch

from ._download import fetch_file, require_file
from ._kwt import build_model
from ._mfcc import SHIFT, WINDOW, mfcc_features


SAMPLE_RATE = 16_000
SEQUENCE = 100  # frames per transformer window
VERSION = "29234bb66e04cd98281dfa7d4667edb3ed39bbc7"  # zhenghuatan/LibriVAD, the code the features and model come from
REVISION = "bc641946f7df3a9515eb87d4ea194374f03a2dd3"  # LibriVAD/LibriVAD on Hugging Face (dataset repository)
CHECKPOINTS = {  # name -> (path below Eval-ViT-MFCC/ in the repository, SHA-256)
    "medium-LibriSpeech": (
        "medium-models/LibriSpeech_vit_MFCC/model_epoch_50.model",
        "a2f086ae049af95d34ddd1124811cebb7ecfde5c06566628c81c907074365555",
    ),
}
DEFAULT = "medium-LibriSpeech"
SYSTEMS: dict[str, dict] = {"librivad-vit": {"checkpoint": DEFAULT}}


def one_thread() -> None:
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:  # a second call to set_num_interop_threads raises
        torch.set_num_interop_threads(1)


def local_name(checkpoint: str) -> str:
    return f"{checkpoint}.model"


class ViTDetector:
    """MFCC frame i covers samples [160 i, 160 i + 400), the window its upstream label is the majority of; its pair is
    stamped with that window's end `160 i + 400`, so the driver's hold puts it on grid frame i + 1, where the window is
    centred (README, "What a pair means"). Every window end lies inside the file."""

    def __init__(self, system: str, checkpoint: str, model: torch.nn.Module):
        self._system, self._checkpoint, self._model = system, checkpoint, model
        self.reset(SAMPLE_RATE)

    def reset(self, sample_rate: int) -> None:
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"the LibriVAD ViT needs 16 kHz audio, got {sample_rate}")
        self._parts: list[np.ndarray] = []

    def push(self, chunk: np.ndarray) -> list[tuple[int, float]]:
        self._parts.append(np.asarray(chunk, np.float32))
        return []

    def flush(self) -> list[tuple[int, float]]:
        if not self._parts:
            return []
        audio = np.concatenate(self._parts)  # a writable copy: the driver's chunks are read-only
        self._parts = []
        n = len(audio)
        if n < WINDOW:  # not one frame
            return []
        features = mfcc_features(audio)
        frames = len(features)
        padded = np.zeros((-(-frames // SEQUENCE) * SEQUENCE, features.shape[1]), np.float32)
        padded[:frames] = features  # the remainder window is zero-padded after the normalisation, as upstream does
        probs = []
        with torch.inference_mode():
            for start in range(0, len(padded), SEQUENCE):
                logits = self._model(torch.from_numpy(padded[start : start + SEQUENCE]).unsqueeze(0))
                probs.append(torch.softmax(logits, dim=-1)[:, 1].numpy())  # class 1 is speech
        speech = np.concatenate(probs)[:frames]
        # min() is a guard and never binds: 160 i + 400 <= n for every frame frame_count allows
        return [(min(n, SHIFT * i + WINDOW), float(p)) for i, p in enumerate(speech)]

    def meta(self) -> dict:
        return {
            "system": self._system,
            "version": VERSION,
            "weights_sha256": CHECKPOINTS[self._checkpoint][1],
            "runtime": f"torch {torch.__version__}",
            "causal": False,
            "lookahead_ms": 0.0,
            "default_threshold": 0.5,
            "native_window_samples": WINDOW,
            "checkpoint": self._checkpoint,
        }


def make_detector(weights_dir: Path, *, checkpoint: str) -> ViTDetector:
    path = weights_dir / local_name(checkpoint)
    require_file(path, CHECKPOINTS[checkpoint][1], "librivad-vit")
    one_thread()
    model = build_model()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    system = next(name for name, variant in SYSTEMS.items() if variant["checkpoint"] == checkpoint)
    return ViTDetector(system, checkpoint, model.eval())


def fetch(weights_dir: Path) -> None:
    for variant in SYSTEMS.values():
        name = variant["checkpoint"]
        path, sha256 = CHECKPOINTS[name]
        url = f"https://huggingface.co/datasets/LibriVAD/LibriVAD/resolve/{REVISION}/Eval-ViT-MFCC/{path}"
        fetch_file(url, weights_dir / local_name(name), sha256)
