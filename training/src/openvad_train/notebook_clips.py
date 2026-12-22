# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""`load_clips`, the few fixed clips of the published dataset that every concept notebook uses."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from openvad_train.dataset.audio import load_audio
from openvad_train.dataset.config import FULL, dataset_root
from openvad_train.dataset.parquet_io import read_parquets
from openvad_train.raw import data_dir


_FIELDS = ("sample_id", "source", "language", "condition", "snr_db", "codec")
# What `load_audio` reads of a row.
_POINTER = ("audio_format", "audio_filepath", "byte_offset", "byte_length", "offset", "duration", "row_in_file")


@dataclass(frozen=True)
class Clip:
    """ "clean" means no added noise; the stored channel (room, handset, AGC, codec) can still apply."""

    sample_id: str
    source: str
    language: str
    condition: str
    snr_db: float | None  # None for clean clips
    codec: str  # as stored: "none" where no codec leg ran
    audio: np.ndarray  # float32, mono, 16 kHz
    labels: np.ndarray  # uint8 per 10 ms: 0 non-speech, 1 speech, 2 masked


def load_clips(split: str, per_group: int, data_root: Path | None = None) -> list[Clip]:
    """`per_group` wideband clips of Small, 4 to 15 s long with speech and non-speech, of each of seven groups: clean,
    then one per SNR from high to low. A group holds its lowest ranks, so the choice is fixed and a larger `per_group`
    only extends it. `data_root` is where the dataset lies, `$OPENVAD_DATA_DIR` by default.
    """
    if split not in ("train", "validation"):
        raise ValueError(f"split must be 'train' or 'validation', not {split!r}")
    if per_group < 1:
        raise ValueError(f"per_group must be at least 1, not {per_group}")
    root = data_dir() if data_root is None else data_root
    published = root / dataset_root(FULL).relative_to(data_dir())
    paths = sorted(published.glob(f"*-{split}.parquet"))
    if not paths:
        raise FileNotFoundError(f"no *-{split}.parquet under {published}")
    kept = (
        pl.col("in_small")
        & (pl.col("band") == "wide")
        & pl.col("duration").is_between(4, 15)
        & pl.col("speech_ratio").is_between(0, 1, closed="none")
    )
    columns = ["rank", "labels", *_FIELDS, *_POINTER]
    # Jupyter runs a cell inside an event loop, where `asyncio.run` raises; a new thread has none.
    with ThreadPoolExecutor(1) as thread:
        rows = pl.concat(thread.submit(asyncio.run, read_parquets(paths, columns, kept)).result())
    groups = {"clean": pl.col("condition") == "clean"}
    groups |= {f"snr_db {snr}": pl.col("snr_db") == snr for snr in sorted(FULL.snr_grid_db, reverse=True)}
    chosen = []
    for name, in_group in groups.items():
        group = rows.filter(in_group).sort("rank").head(per_group)
        if group.height < per_group:
            raise ValueError(f"group {name}: {group.height} rows, {per_group} wanted")
        chosen += group.to_dicts()
    return [
        Clip(
            **{name: row[name] for name in _FIELDS},
            audio=load_audio(row, root),
            labels=np.array(row["labels"], dtype=np.uint8),
        )
        for row in chosen
    ]
