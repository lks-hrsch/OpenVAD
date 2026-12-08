# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Dataset preparation: the manifest and labels on the share, and the local audio cache."""

import hashlib

import numpy as np

from openvad_train.dataset.labels import SAMPLES_PER_FRAME


DATASETS = ("librivad-medium", "openvad-medium", "librivad-small")
ACCURACY_DATASETS = DATASETS[:2]
LIBRIVAD_SOURCES = ("librivad", "librivad-small")
ITEM_ROWS = 256


def cache_relpath(dataset: str, file_id: str) -> str:
    return f"{dataset}/{hashlib.sha256(file_id.encode()).hexdigest()[:16]}.wav"


def librivad_strata(sample_id: str) -> dict:
    error = f"not a LibriVAD sample id: {sample_id!r}"
    parts = sample_id.split("/")
    if parts[0] == "librivad":
        parts = parts[1:]
    if len(parts) != 5 or parts[0] not in ("LibriSpeech", "LibriSpeechConcat") or not parts[2].endswith("_noise"):
        raise ValueError(error)
    try:
        snr_db = int(parts[3])
    except ValueError:
        raise ValueError(error) from None
    return {"noise": parts[2].removesuffix("_noise"), "snr_db": snr_db, "concat": parts[0] == "LibriSpeechConcat"}


def unit_of(row: dict) -> str:
    """The bootstrap unit of a row, as `<source>:<id>`."""
    file_id, source, speaker = row["file_id"], row["source"], row["speaker"]
    if source in LIBRIVAD_SOURCES:
        unit = file_id.rsplit("/", 1)[-1]
    elif source == "callhome":
        unit = file_id.rsplit("@", 1)[0]
    elif speaker:
        unit = speaker
    elif source == "fleurs":
        unit = file_id
    else:
        raise ValueError(f"{file_id}: no bootstrap unit for source {source!r} without a speaker")
    return f"{source}:{unit}"


def competing_frames(segments: list[dict] | None, n_frames: int) -> np.ndarray:
    edges = np.arange(n_frames + 1, dtype=np.int64) * SAMPLES_PER_FRAME
    covered = np.zeros(n_frames, dtype=np.int64)
    previous_end = 0
    for segment in sorted(segments or [], key=lambda s: s["start_n"]):
        start, end = segment["start_n"], segment["end_n"]
        if not 0 <= start < end or start < previous_end:
            raise ValueError(f"segment {start} to {end} is empty, negative or overlaps another")
        previous_end = end
        covered += np.clip(np.minimum(edges[1:], end) - np.maximum(edges[:-1], start), 0, None)
    return covered * 2 > SAMPLES_PER_FRAME


def work_items(rows: list[dict], max_rows: int = ITEM_ROWS) -> list[list[dict]]:
    def key(row: dict) -> tuple:
        return (
            row["audio_filepath"],
            row["row_in_file"] or 0,
            row["byte_offset"] or 0,
            row["offset"] or 0.0,
            row["file_id"],
        )

    items: list[list[dict]] = []
    for row in sorted(rows, key=key):
        if not items or items[-1][-1]["audio_filepath"] != row["audio_filepath"] or len(items[-1]) == max_rows:
            items.append([])
        items[-1].append(row)
    return items
