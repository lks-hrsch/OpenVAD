# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The Picovoice benchmark mix as a benchmark dataset: one recording at 16 kHz with the upstream's labels.

The fetch (`sources/picovoice/fetch.py`) writes `benchmark_speech.wav` and `benchmark_labels.txt`. The label file has
one line per 512-sample frame: `0` silence, `1` unknown (not scored), `2` voice. Upstream `mixer.py` (at `38351b25`)
defines `DEFAULT_FRAME_LEN = 512` (line 21) and `SILENCE = 0`, `UNKNOWN = 1`, `VOICE = 2` (lines 27-30). `CODES` maps
them onto the harness labels: silence 0, voice 1, unknown masked (2).

Measured on the real files: the wav is 16 kHz mono PCM_16 with 1,147,642,368 samples (19.9 h, 4.59 GB as float32, so
the audio cache needs RF64). Every driver process loads the whole file as float32 (`load_audio_checked` in
`driver/.../run.py`, for causal rows too) and hashing it copies it once more (`driver/.../digest.py:16`,
`tobytes()`), so one job holds 4.59 GB,
and about 9.2 GB while the samples are hashed. The scheduler admits jobs by the row's declared `peak_rss_mb` only, so
run this dataset with `--jobs 1` and expect it to need a larger budget than any row declares. The label file has
2,241,489 lines, each an integer 0, 1 or 2 (1,717,383 / 226,403 / 297,703), and its line count times 512 equals the
wav's sample count exactly. On the 10 ms grid that is 7,172,765 frames: 5,495,599 silence, 952,724 voice and 724,442
masked (10.1 %); the first voice frame is frame 53.

The rule: the label of the 10 ms frame `i` is the code of the label frame `round(i * 160 / 512)`. Upstream
`benchmark.py:50` is `label_idx = round((i * frame_length) / DEFAULT_FRAME_LEN)`, where `frame_length` is each engine's
own frame length (`detector.frame_length()`, `benchmark.py:40`); 160 samples is this harness's 10 ms grid. Python
`round` sends halves to the even index and `np.rint` does the same; the products are multiples of 5/16, so the float
arithmetic is exact. A frame whose index is past the last label frame is masked. Deviation: Picovoice scores each
engine's ROC over its own frames; this harness scores the 10 ms grid, so the numbers are comparable in kind, not frame
for frame.

The recording is one file in one unit (`picovoice:all`), so its rows carry a point and no interval (score.py).
"""

import hashlib

import numpy as np
import soundfile as sf

from openvad_bench.derived import Built, build
from openvad_train.dataset.labels import SAMPLES_PER_FRAME, frame_count
from openvad_train.raw import raw_digest, raw_dir


DATASET = "picovoice"
SPEECH, LABELS = "benchmark_speech.wav", "benchmark_labels.txt"
RATE = 16_000
LABEL_FRAME = 512  # samples per label frame
CODES = {0: 0, 1: 2, 2: 1}  # upstream code -> harness label: silence 0, unknown masked 2, voice 1
MASKED = 2


def read_codes(text: str) -> np.ndarray:
    """The label codes of `benchmark_labels.txt`, one integer per non-blank line; any other line is a `ValueError`."""
    try:
        return np.array([int(line) for line in text.splitlines() if line.strip()], np.int64)
    except ValueError:
        raise ValueError(f"{LABELS}: a line is not an integer label code") from None


def frame_labels(codes: np.ndarray, n_samples: int) -> np.ndarray:
    """One label (uint8, 0, 1 or 2) per 10 ms frame of `n_samples` samples, by the upstream nearest-start rule.

    `ValueError` for a code that is not a key of `CODES` and for a count of label frames whose samples are more than
    one label frame away from `n_samples`.
    """
    if bad := sorted({int(c) for c in codes} - CODES.keys()):
        raise ValueError(f"label code {bad[0]} is not one of {sorted(CODES)} (all unknown: {bad})")
    if abs(len(codes) * LABEL_FRAME - n_samples) > LABEL_FRAME:
        raise ValueError(f"{len(codes)} label frames of {LABEL_FRAME} samples do not fit {n_samples} samples")
    n_frames = frame_count(n_samples)
    index = np.rint(np.arange(n_frames) * SAMPLES_PER_FRAME / LABEL_FRAME).astype(np.int64)
    table = np.array([CODES[code] for code in sorted(CODES)], np.uint8)
    out = np.full(n_frames, MASKED, np.uint8)
    inside = index < len(codes)
    out[inside] = table[np.asarray(codes)[index[inside]]]
    return out


def source_digest() -> str:
    """SHA-256 hex over the fetched tree, the labelling rule and the code map."""
    text = f"{raw_digest(raw_dir(DATASET))}\nnearest-start round(i*{SAMPLES_PER_FRAME}/{LABEL_FRAME})\ncodes {CODES}"
    return hashlib.sha256(text.encode()).hexdigest()


def _make(job: tuple[str, np.ndarray]) -> Built:
    """Read the recording and attach its labels; module level for the pool."""
    path, labels = job
    audio = sf.read(path, dtype="float32")[0]
    file_id = f"{DATASET}/benchmark"
    return Built(
        audio=audio,
        record={
            "file_id": file_id,
            "n_frames": len(labels),
            "unit": f"{DATASET}:all",
            "source": DATASET,
            "condition": "as_is",
            "noise": None,
            "snr_db": None,
            "concat": None,
        },
        labels={"file_id": file_id, "labels": labels.tolist(), "segments": None, "codec_delay_ms": 0},
    )


def prepare(dataset: str, workers: int) -> None:
    """Build `picovoice` from the fetched files: one file, one unit.

    The wav and the labels are checked here, before `build` writes anything, except that a wav of zero samples passes
    these checks and `build` refuses it only after it has written the cache marker.
    """
    if dataset != DATASET:
        raise ValueError(f"{dataset!r} is not {DATASET!r}")
    raw = raw_dir(DATASET)
    for name in (SPEECH, LABELS):
        if not (raw / name).is_file():
            raise FileNotFoundError(f"{raw / name} is missing: run `just fetch picovoice`")
    info = sf.info(str(raw / SPEECH))
    if (info.samplerate, info.channels) != (RATE, 1):
        raise ValueError(f"{raw / SPEECH}: {info.samplerate} Hz and {info.channels} channels, expected 16 kHz mono")
    labels = frame_labels(read_codes((raw / LABELS).read_text()), info.frames)
    build(DATASET, source_digest(), [(str(raw / SPEECH), labels)], _make, workers)
