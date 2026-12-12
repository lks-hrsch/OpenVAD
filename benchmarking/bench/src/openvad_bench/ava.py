# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""AVA-Speech as a benchmark dataset: the fetched 900 s spans at 16 kHz mono, with a class for every speech frame.

The label file `ava_speech_labels_v1.csv` has no header and the columns `COLUMNS`, the times in seconds of the video
and exactly the four labels `LABELS` (`docs/project/spec/datasets.md` says the same). It has 39,874 rows for 160 videos,
of which 151 are on the mirror and 9 are in `missing.txt`. The rows of a video run from 900.0 s without overlap or gap
and end at 1800.0 s, except in 37 videos that end at 1799.68, 1799.93 or 1799.98 s. One row has zero length
(`uPJPNPbWMFk,1140,1140`, a video that is not on the mirror). The fetch cut the span 900 s to 1800 s of each video, so a
label time maps to an audio time by `t_audio = t_label - OFFSET_S`.

A frame is speech when the three speech classes cover more than half of it and its `stratum` is the class with the
largest share (a tie goes to the first in `SPEECH_CLASSES`). A non-speech frame with a millisecond that has no label is
masked (label 2): 249 of the 13,590,072 frames of the 151 videos, in 44 videos and within their last 32 frames, because
the labels end before the audio does: they stop before 1800 s, or the flac is longer than 900 s (the 12 of the second
open item, 6 frames each). The videos per class are CLEAN_SPEECH 144, SPEECH_WITH_MUSIC 146, SPEECH_WITH_NOISE 151 and
NO_SPEECH 151.

ffmpeg resamples to 16 kHz (ADR 0009 sends other rates to ffmpeg), so the manifest records its version and no
`upsampling`. Channels are kept by ffmpeg and averaged here in numpy: whether its `-ac 1` downmix is normalised for
float output was not verified, and the mean is the plain definition.

Open:

- Whether the labels are on the timeline since the container's first timestamp (then `t_audio = t_label - OFFSET_S` is
  exact) or on raw timestamps (then late by `start_time`, 3 to 4 frames, in the 90 videos that have one). The lag
  difference of videos with and without `start_time` is +18 ms (95% interval +2 to +34 ms; 42 flacs, 48 kHz); the first
  reading predicts 0, the second -39 ms. 44.1 kHz was not testable (two videos).
- 12 flacs (all 44.1 kHz, none with `start_time`) are 56.8 to 59.8 ms longer than 900 s. Whether the surplus is at the
  head (a shift of 5 to 6 frames) or at the tail is undecided: the lag measurement could not separate the two.
"""

import csv
import hashlib
import subprocess
from pathlib import Path

import numpy as np

from openvad_bench.derived import Built, build
from openvad_train.dataset.labels import FRAME_MS, SAMPLES_PER_MS, frame_count
from openvad_train.raw import raw_digest, raw_dir


DATASET = "ava"
RAW = "ava-speech"
COLUMNS = ("video_id", "start_s", "end_s", "label")  # the real file has exactly these columns and no header
SPEECH_CLASSES = ("CLEAN_SPEECH", "SPEECH_WITH_MUSIC", "SPEECH_WITH_NOISE")  # the tie order
LABELS = ("NO_SPEECH", *SPEECH_CLASSES)
OFFSET_S = 900  # t_audio = t_label - 900
DECODE_ARGS = ("-ar", "16000", "-f", "f32le")  # channels are kept; the mean is taken in numpy
FFMPEG_KEY = "ffmpeg_version"  # keys of the manifest's key-value metadata
OFFSET_KEY = "offset_s"


def read_segments(csv_text: str) -> dict[str, list[tuple[int, int, str]]]:
    """The labels of each video as `(start_ms, end_ms, label)` in audio time, in file order.

    A segment that ends at or before the start of the audio is dropped, and a video left without any is absent; one
    that starts before it is cut at 0. A row that does not fit `COLUMNS` and `LABELS` is a `ValueError` with its line.
    """
    segments: dict[str, list[tuple[int, int, str]]] = {}
    reader = csv.reader(csv_text.splitlines())
    for row in reader:
        if not row:
            continue
        where = f"line {reader.line_num}"
        if len(row) != len(COLUMNS):
            raise ValueError(f"{where}: {len(row)} fields, expected {len(COLUMNS)} ({', '.join(COLUMNS)}): {row}")
        fields = dict(zip(COLUMNS, row, strict=True))
        try:
            start, end = (round(float(fields[c]) * 1000) - OFFSET_S * 1000 for c in ("start_s", "end_s"))
        except ValueError:
            raise ValueError(f"{where}: the times are not a number: {row}") from None
        if fields["label"] not in LABELS:
            raise ValueError(f"{where}: unknown label {fields['label']!r}, expected one of {LABELS}")
        if end < start:
            raise ValueError(f"{where}: the segment ends before it starts: {row}")
        if end > 0:
            segments.setdefault(fields["video_id"], []).append((max(start, 0), end, fields["label"]))
    return segments


def frame_labels(segments: list[tuple[int, int, str]], n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """`(labels, classes)` of the 10 ms frames of `n_samples` samples: uint8 0, 1 or 2 and the class of each frame.

    The class is a string, empty for a frame that is not speech. It works per millisecond: the frame is speech when
    the speech classes cover more than 5 of its 10 (labels that overlap count once). Segments are clipped to the audio,
    and the part of the last frame past the audio needs no label.
    """
    n_frames = frame_count(n_samples)
    n_ms = n_frames * FRAME_MS
    real_ms = min(-(-n_samples // SAMPLES_PER_MS), n_ms)  # the milliseconds that hold audio
    covered = np.zeros((len(LABELS), n_ms), dtype=bool)  # per label, from NO_SPEECH
    for start, end, label in segments:
        lo, hi = (min(max(t, 0), real_ms) for t in (start, end))
        covered[LABELS.index(label), lo:hi] = True
    speech_ms = covered[1:].any(axis=0).reshape(n_frames, FRAME_MS).sum(axis=1)
    class_ms = covered[1:].reshape(len(SPEECH_CLASSES), n_frames, FRAME_MS).sum(axis=2)
    unlabelled = ~covered.any(axis=0)
    unlabelled[real_ms:] = False
    speech = speech_ms * 2 > FRAME_MS  # a tie is non-speech, as `labels.rasterise`
    masked = unlabelled.reshape(n_frames, FRAME_MS).any(axis=1)
    labels = np.where(speech, 1, np.where(masked, 2, 0)).astype(np.uint8)
    classes = np.where(speech, np.array(SPEECH_CLASSES)[class_ms.argmax(axis=0)], "")  # argmax: the first wins a tie
    return labels, classes


def channels_of(path: Path) -> int:
    """The channels of the first audio stream of `path`, from ffprobe."""
    probe = ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels", "-of", "csv=p=0"]
    out = subprocess.run([*probe, str(path)], check=True, capture_output=True, text=True).stdout.strip()
    if not out:
        raise ValueError(f"{path}: no audio stream")
    return int(out)


def decode_16k_mono(path: Path) -> np.ndarray:
    """`path` as float32 mono at 16 kHz: ffmpeg resamples every channel, the mean over the channels is taken here."""
    channels = channels_of(path)
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path), *DECODE_ARGS, "pipe:1"]
    samples = np.frombuffer(subprocess.run(cmd, check=True, capture_output=True).stdout, dtype="<f4")
    if samples.size % channels:
        raise ValueError(f"{path}: {samples.size} samples are not a whole number of frames of {channels} channels")
    return samples.reshape(-1, channels).mean(axis=1, dtype=np.float32)


def ffmpeg_version() -> str:
    """The first line of `ffmpeg -version`."""
    return subprocess.run(["ffmpeg", "-version"], check=True, capture_output=True, text=True).stdout.splitlines()[0]


def source_digest() -> str:
    """SHA-256 hex over the fetched tree, the ffmpeg version, the decode arguments and the averaging rule.

    The digest covers the audio only. To apply a changed label rule, delete the prepared directory and prepare again
    (`derived.build` returns before writing labels when a manifest exists); the run ids hold, because the labels are not
    part of the manifest bytes.
    """
    text = f"{raw_digest(raw_dir(RAW))}\n{ffmpeg_version()}\n{' '.join(DECODE_ARGS)}\nmean-of-channels"
    return hashlib.sha256(text.encode()).hexdigest()


def _make(job: tuple[str, str, list[tuple[int, int, str]]]) -> Built:
    """Decode one video and label its frames; module level for the pool."""
    video, path, segments = job
    audio = decode_16k_mono(Path(path))
    labels, classes = frame_labels(segments, len(audio))
    file_id = f"{DATASET}/{video}"
    return Built(
        audio=audio,
        record={
            "file_id": file_id,
            "n_frames": len(labels),
            "unit": f"{DATASET}:{video}",
            "source": DATASET,
            "condition": "as_is",
            "noise": None,
            "snr_db": None,
            "concat": None,
        },
        labels={
            "file_id": file_id,
            "labels": labels.tolist(),
            "segments": None,
            "codec_delay_ms": 0,
            "stratum": classes.tolist(),
        },
    )


def prepare(dataset: str, workers: int) -> None:
    """Build `ava` from the fetched tree: every labelled video that is not in `missing.txt`, one unit each."""
    if dataset != DATASET:
        raise ValueError(f"{dataset!r} is not {DATASET!r}")
    raw = raw_dir(RAW)
    texts = []
    for name in ("ava_speech_labels_v1.csv", "missing.txt"):
        if not (raw / name).is_file():
            raise FileNotFoundError(f"{raw / name} is missing: run `just fetch ava`")
        texts.append((raw / name).read_text())
    segments = read_segments(texts[0])
    missing = set(texts[1].split())
    items = []
    for video in sorted(set(segments) - missing):
        path = raw / "audio" / f"{video}.flac"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing and {video} is not in missing.txt: run `just fetch ava`")
        items.append((video, str(path), segments[video]))
    build(
        DATASET,
        source_digest(),
        items,
        _make,
        workers,
        metadata={FFMPEG_KEY: ffmpeg_version(), OFFSET_KEY: str(OFFSET_S)},
    )
