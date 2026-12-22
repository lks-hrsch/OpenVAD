# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Alkove Cue 1 (`alkove` 0.6.4), the voice activity head of the `alkove-cue-1` model, run on the raw input without
Alkove's isolation model Focus.

Cue works in steps of 480 samples (30 ms at 16 kHz). The package's `Processor` with `cue=True` and `trace=True` returns
the head's raw probability for every frame: the n-th probability (from 0) describes samples [480 n, 480 n + 480) and
comes out of step n + 1, so the model reads one step (30 ms) of audio after the frame it labels.
"""

from pathlib import Path

import alkove
import numpy as np

from ._download import fetch_file, require_file


SAMPLE_RATE = 16_000
STEP = 480  # samples per model call (30 ms)
LAG_STEPS = 1  # `lag_steps` of the `vad` plan in alkove-cue-1.json: a probability comes out one step after its frame
VERSION = "0.6.4"  # the `alkove` package, pinned in pyproject.toml
WEIGHTS = "alkove-cue-1.alk"
WEIGHTS_SHA256 = "b5b7b3e239203eac95bb4510ae7a9c057e79959926dfb64665f46eccc1e4d3de"
# the revision that `alkove` 0.6.4 itself pins in crates/core/models.json, so the URL cannot move
REVISION = "0b404bbf29f3480ad7539de8bcbf36ea4b89a5b5"
WEIGHTS_URL = f"https://huggingface.co/alkove-ai/alkove-cue-1/resolve/{REVISION}/{WEIGHTS}"
SYSTEMS: dict[str, dict] = {"alkove": {}}


class AlkoveDetector:
    """One probability per 480-sample step; `end_sample` ends the step that completes it, 30 ms past its frame."""

    def __init__(self, models: alkove.Models):
        self._models = models
        self.reset(SAMPLE_RATE)

    def reset(self, sample_rate: int) -> None:
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"Alkove Cue needs 16 kHz audio, got {sample_rate}")
        # a Processor has no reset: a new one runs one second of zeros through the network first (since 0.6.3, so that
        # a voice already talking is heard at once) and starts with the file; the loaded models are shared
        self._processor = alkove.Processor(self._models, cue=True, trace=True)
        self._frames = 0

    def push(self, chunk: np.ndarray) -> list[tuple[int, float]]:
        trace = self._processor.push(chunk).trace  # None while no step has completed
        pairs = []
        for row in trace["cue"] if trace else ():
            self._frames += 1
            pairs.append((STEP * (self._frames + LAG_STEPS), row["speech"]))
        return pairs

    def flush(self) -> list[tuple[int, float]]:
        # the partial last step and the frame still in the lag get no probability: `Processor.end` would score zeros
        return []

    def meta(self) -> dict:
        return {
            "system": "alkove",
            "version": VERSION,
            "weights_sha256": WEIGHTS_SHA256,
            "runtime": f"alkove {alkove.__version__}",
            "causal": True,
            "lookahead_ms": 1000 * LAG_STEPS * STEP / SAMPLE_RATE,
            "default_threshold": 0.7,
            "native_window_samples": STEP,
        }


def make_detector(weights_dir: Path, **variant) -> AlkoveDetector:
    require_file(weights_dir / WEIGHTS, WEIGHTS_SHA256, "alkove")
    # `dir=` reads the file and checks it against the hash the package pins; it never goes to the network
    return AlkoveDetector(alkove.Models.load(["cue"], dir=weights_dir))


def fetch(weights_dir: Path) -> None:
    fetch_file(WEIGHTS_URL, weights_dir / WEIGHTS, WEIGHTS_SHA256)
