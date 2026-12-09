# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""NVIDIA Frame-VAD MarbleNet v2.0 (NeMo 2.3.0), run on the whole file.

NeMo 2.3.0 has no streaming mode for this model: `ConvASREncoder` carries no cache, and upstream's
`frame_vad_infer.py` is whole-file. One output frame depends on about 1.45 s of later audio, so the system is
labelled non-causal and gets the whole file in one push: `push` only collects, `flush` runs the model.
"""

import logging
from pathlib import Path

import nemo
import numpy as np
import torch
from nemo.collections.asr.models import EncDecFrameClassificationModel
from nemo.utils import logging as nemo_logging

from ._download import fetch_file, require_file


SAMPLE_RATE = 16_000
FRAME = 320  # 20 ms output frames: a stride-2 first convolution on 10 ms features
MIN_SAMPLES = 512  # shorter inputs crash the STFT reflect padding, so they are zero-padded to this length
VERSION = "2.3.0"
REVISION = "9d25eb877d9edab5101ccc843edd04787a6c72c4"  # nvidia/Frame_VAD_Multilingual_MarbleNet_v2.0 on Hugging Face
WEIGHTS = "frame_vad_multilingual_marblenet_v2.0.nemo"
WEIGHTS_SHA256 = "84bda37e925ac6fd740c2ced55642cb79f94f81348e1fa0db992ca50d4b09706"
WEIGHTS_URL = f"https://huggingface.co/nvidia/Frame_VAD_Multilingual_MarbleNet_v2.0/resolve/{REVISION}/{WEIGHTS}"
SYSTEMS: dict[str, dict] = {"marblenet": {}}


def one_thread() -> None:
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:  # a second call to set_num_interop_threads raises
        torch.set_num_interop_threads(1)


class MarbleNetDetector:
    """Output frame i describes samples [320 i, 320 (i + 1)); `end_sample` is that hop end, clipped to the file."""

    def __init__(self, model: EncDecFrameClassificationModel):
        self._model = model
        self.reset(SAMPLE_RATE)

    def reset(self, sample_rate: int) -> None:
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"MarbleNet needs 16 kHz audio, got {sample_rate}")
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
        signal = torch.from_numpy(np.pad(audio, (0, max(0, MIN_SAMPLES - n)))).unsqueeze(0)
        with torch.inference_mode():
            logits = self._model(input_signal=signal, input_signal_length=torch.tensor([signal.shape[1]]))
            probs = torch.softmax(logits, dim=-1)[0, :, 1].numpy()  # class 1 is speech, as in upstream's vad_utils
        frames = -(-n // FRAME)  # the hops that start inside the file; the model returns n // FRAME + 1
        if len(probs) < frames:
            raise RuntimeError(f"MarbleNet returned {len(probs)} frames for {n} samples, expected at least {frames}")
        return [(min(n, FRAME * (i + 1)), float(probs[i])) for i in range(frames)]

    def meta(self) -> dict:
        return {
            "system": "marblenet",
            "version": VERSION,
            "weights_sha256": WEIGHTS_SHA256,
            "runtime": f"nemo {nemo.__version__}, torch {torch.__version__}",
            "causal": False,
            "lookahead_ms": 0.0,
            "default_threshold": 0.3,
            "native_window_samples": FRAME,
        }


def make_detector(weights_dir: Path, **variant) -> MarbleNetDetector:
    path = weights_dir / WEIGHTS
    require_file(path, WEIGHTS_SHA256, "marblenet")  # a .nemo file is a tar with a pickled checkpoint
    one_thread()
    nemo_logging.setLevel(logging.ERROR)  # the model prints its whole training config otherwise
    model = EncDecFrameClassificationModel.restore_from(str(path), map_location="cpu")
    return MarbleNetDetector(model.eval())


def fetch(weights_dir: Path) -> None:
    fetch_file(WEIGHTS_URL, weights_dir / WEIGHTS, WEIGHTS_SHA256)
