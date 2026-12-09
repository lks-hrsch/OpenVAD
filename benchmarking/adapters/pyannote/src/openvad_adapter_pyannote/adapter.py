# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""pyannote/segmentation-3.0 through pyannote.audio 4.2.0, run on the whole file: the labelled non-causal upper bound.

The model outputs log-probabilities over seven powerset classes (class 0 is the empty set, so non-speech); speech is
`1 - P(class 0)`. `Inference` slides its 10 s window over the file with a 1 s step and overlap-adds the windows with a
Hamming weight, so every output frame depends on audio on both sides: `push` only collects, `flush` runs the model.
"""

import os
import tempfile
from pathlib import Path

import numpy as np
import torch


# pyannote.audio 4 can export usage spans; a benchmark sends nothing out. It reads this when it is imported.
os.environ["PYANNOTE_METRICS_ENABLED"] = "0"

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError
from pyannote.audio import Inference, Model

from ._download import require_file, sha256_file


SAMPLE_RATE = 16_000
WIDTH = 991  # samples one output frame sees (the model's receptive field)
STEP = 270  # samples between output frames (the receptive field step, 16.875 ms)
GRID_HALF = 80  # half of a 10 ms grid frame
# Each 10 ms grid frame should get the model frame pyannote itself assigns to its time. pyannote stamps frame i at the
# middle of its receptive field, 270 i + 495.5 (Binarize, closest_frame), so the frame nearest a grid frame's centre c
# is the one with the nearest middle, and frames i and i + 1 swap at c = 270 i + 630.5. The driver's non-causal hold
# keys a grid frame by its end, c + 80, so frame i is stamped 270 i + 630 + 80 = 270 i + 710 (grid centres are whole
# samples: there is no tie).
END_OFFSET = (WIDTH + STEP) // 2 + GRID_HALF
VERSION = "4.2.0"
REPO = "pyannote/segmentation-3.0"  # on Hugging Face, gated
REVISION = "e66f3d3b9eb0873085418a7b813d3b369bf160bb"
WEIGHTS = "pytorch_model.bin"
WEIGHTS_SHA256 = "da85c29829d4002daedd676e012936488234d9255e65e86dfab9bec6b1729298"
SYSTEMS: dict[str, dict] = {"pyannote": {}}


def one_thread() -> None:
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:  # a second call to set_num_interop_threads raises
        torch.set_num_interop_threads(1)


def speech_probability(log_probs: np.ndarray) -> np.ndarray:
    """(chunks, frames, 7) log-softmax over the powerset -> (chunks, frames, 1) probability of speech."""
    return 1.0 - np.exp(log_probs[..., :1])


class PyannoteDetector:
    """Output frame i is stamped with `270 i + 710`, clipped to the file length (see END_OFFSET).

    Frame i serves the grid ends in (270 i + 440, 270 i + 710]. Frames that serve none inside the file describe padding
    only and are dropped, so no pair lies beyond the file and only the last pair is clipped.
    """

    def __init__(self, model: Model):
        self._inference = Inference(
            model,
            device=torch.device("cpu"),
            batch_size=8,  # peak RSS 557.0 MB on librivad-small files of up to 40 s at this size (README, Measured)
            skip_conversion=True,  # keep the powerset: the hook below reads class 0
            pre_aggregation_hook=speech_probability,
        )
        self.reset(SAMPLE_RATE)

    def reset(self, sample_rate: int) -> None:
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"pyannote segmentation needs 16 kHz audio, got {sample_rate}")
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
        # a dict avoids pyannote's audio decoding (torchcodec); files shorter than 10 s are zero-padded by Inference
        probs = self._inference({"waveform": torch.from_numpy(audio).unsqueeze(0), "sample_rate": SAMPLE_RATE}).data
        frames = max(1, -(-(n - (END_OFFSET - STEP)) // STEP))  # the frames that serve a grid end inside the file
        if len(probs) < frames:
            raise RuntimeError(f"pyannote returned {len(probs)} frames for {n} samples, expected at least {frames}")
        return [(min(n, STEP * i + END_OFFSET), float(probs[i, 0])) for i in range(frames)]

    def meta(self) -> dict:
        return {
            "system": "pyannote",
            "version": VERSION,
            "weights_sha256": WEIGHTS_SHA256,
            "runtime": f"pyannote.audio {VERSION}, torch {torch.__version__}",
            "causal": False,
            "lookahead_ms": 0.0,
            "default_threshold": 0.5,
            "native_window_samples": 160_000,
            "step_samples": STEP,
        }


def make_detector(weights_dir: Path, **variant) -> PyannoteDetector:
    path = weights_dir / WEIGHTS
    # the checkpoint is a pickle: the hash is checked before anything is loaded from it
    require_file(path, WEIGHTS_SHA256, "pyannote")
    one_thread()
    return PyannoteDetector(Model.from_pretrained(str(path), map_location=torch.device("cpu")))


def fetch(weights_dir: Path) -> None:
    """Download the pinned checkpoint with the login huggingface_hub finds: HF_TOKEN, else `hf auth login`'s."""
    dest = weights_dir / WEIGHTS
    if dest.is_file() and sha256_file(dest) == WEIGHTS_SHA256:
        return
    weights_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=weights_dir) as tmp:  # nothing unverified is ever left in weights_dir
        try:
            got = Path(hf_hub_download(REPO, WEIGHTS, revision=REVISION, local_dir=tmp))
        except HfHubHTTPError as error:
            if error.response.status_code not in (401, 403):
                raise
            raise RuntimeError(
                f"{REPO} is gated: accept its conditions at https://huggingface.co/{REPO} and give this process a "
                "login (HF_TOKEN=<read token> in .env or the environment, or `hf auth login`)"
            ) from error
        digest = sha256_file(got)
        if digest != WEIGHTS_SHA256:
            raise RuntimeError(f"{REPO}@{REVISION}/{WEIGHTS}: sha256 {digest}, pinned {WEIGHTS_SHA256}")
        got.replace(dest)
