# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Alkove Cue 1 (`alkove` 0.6.4), the voice activity head of the `alkove-cue-1` model, run on the raw input without
Alkove's isolation model Focus.

Cue works at 16 kHz in steps of 480 samples (30 ms). The package's `Processor` with `cue=True` and `trace=True` returns
the head's raw probability for every frame: the n-th probability (from 0) describes samples [480 n, 480 n + 480) and
comes out of step n + 1, so the model reads one step (30 ms) of audio after the frame it labels.

The row `alkove-8k` is fed 8 kHz audio, which goes to the `Processor` as it is: the package resamples it to 16 kHz
itself, as it does for a phone line. `_placement.py` has the positions at both rates.
"""

from pathlib import Path

import alkove
import numpy as np

from ._download import fetch_file, require_file
from ._placement import MODEL_RATE, PHONE_RATE, check_rate, end_sample, lookahead_ms, step_samples


VERSION = "0.6.4"  # the `alkove` package, pinned in pyproject.toml
WEIGHTS = "alkove-cue-1.alk"
WEIGHTS_SHA256 = "b5b7b3e239203eac95bb4510ae7a9c057e79959926dfb64665f46eccc1e4d3de"
# the revision that `alkove` 0.6.4 itself pins in crates/core/models.json, so the URL cannot move
REVISION = "0b404bbf29f3480ad7539de8bcbf36ea4b89a5b5"
WEIGHTS_URL = f"https://huggingface.co/alkove-ai/alkove-cue-1/resolve/{REVISION}/{WEIGHTS}"
SYSTEMS: dict[str, dict] = {"alkove": {}, "alkove-8k": {"rate": PHONE_RATE}}


class AlkoveDetector:
    """One probability per step of 30 ms, for audio at `rate`."""

    def __init__(self, models: alkove.Models, system: str, rate: int):
        self._models = models
        self._system = system
        self._rate = rate
        self.reset(rate)

    def reset(self, sample_rate: int) -> None:
        if sample_rate != self._rate:
            raise ValueError(f"{self._system} is fed {self._rate} Hz audio, got {sample_rate}")
        # a Processor has no reset: a new one runs one second of zeros through the network first, so that a voice
        # already talking is heard at once, and starts with the file; the loaded models are shared
        self._processor = alkove.Processor(self._models, cue=True, trace=True, rate=sample_rate)
        self._frames = 0

    def push(self, chunk: np.ndarray) -> list[tuple[int, float]]:
        trace = self._processor.push(chunk).trace  # None while no step has completed
        pairs = []
        for row in trace["cue"] if trace else ():
            pairs.append((end_sample(self._frames, self._rate), row["speech"]))
            self._frames += 1
        return pairs

    def flush(self) -> list[tuple[int, float]]:
        # the partial last step and the frame still in the lag get no probability: `Processor.end` would score zeros
        return []

    def meta(self) -> dict:
        return {
            "system": self._system,
            "version": VERSION,
            "weights_sha256": WEIGHTS_SHA256,
            "runtime": f"alkove {alkove.__version__}",
            "causal": True,
            "lookahead_ms": lookahead_ms(self._rate),
            "default_threshold": 0.7,
            "native_window_samples": step_samples(self._rate),
        }


def make_detector(weights_dir: Path, rate: int = MODEL_RATE) -> AlkoveDetector:
    check_rate(rate)
    require_file(weights_dir / WEIGHTS, WEIGHTS_SHA256, "alkove")
    # `dir=` reads the file and checks it against the hash the package pins; it never goes to the network
    system = "alkove" if rate == MODEL_RATE else "alkove-8k"
    return AlkoveDetector(alkove.Models.load(["cue"], dir=weights_dir), system, rate)


def fetch(weights_dir: Path) -> None:
    fetch_file(WEIGHTS_URL, weights_dir / WEIGHTS, WEIGHTS_SHA256)
