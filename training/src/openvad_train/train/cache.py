# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Copy a tier to local disk for training: `python -m openvad_train.train.cache [--tier small|medium] [split ...]`.

The tier picks the train rows. Validation is always Small's, so that every run is judged on the same clips.

Each split is one pair of files in `train_cache_dir()`: `<split>.pcm`, the int16 samples at 16 kHz of all rows one
after another, and `<split>.parquet`, one row per sample with its place in them. The Parquet file is written last, so
where it exists the pair is complete. `<split>.pointers.sha256` beside them tells which published audio they hold.
"""

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import shutil
import threading
import time
from collections import deque
from collections.abc import Generator, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing, contextmanager
from itertools import batched, chain, groupby
from operator import itemgetter
from pathlib import Path

import numpy as np
import polars as pl

from openvad_train.dataset.audio import load_audio
from openvad_train.dataset.config import FULL
from openvad_train.dataset.labels import SAMPLE_RATE, frame_count
from openvad_train.dataset.parquet_io import read_parquet, read_parquets, write_parquet
from openvad_train.raw import data_dir, stop_on_signals, write_text_atomic


SPLITS = ("train", "validation")
MAX_WORKERS = 8  # the share is limited by its IOPS
ROWS_PER_JOB = 4
JOBS_HELD = 12  # with the rows of a job, the bound on the samples in memory
PROGRESS = 1000  # samples between two progress lines
PROGRESS_S = 60  # and the seconds after which there is one anyway
COPIED = ["sample_id", "source", "language", "condition", "snr_db", "band", "labels"]
POINTER = ["audio_format", "audio_filepath", "row_in_file", "byte_offset", "byte_length", "offset", "duration"]


def train_cache_dir() -> Path:
    return Path(os.environ.get("OPENVAD_TRAIN_CACHE") or "/tmp/openvad-train").absolute()


@contextmanager
def lock_cache(cache: Path, operation: int) -> Generator[None]:
    """Hold `cache` for runs that read it (`fcntl.LOCK_SH`, any number of them) or for one build (`fcntl.LOCK_EX`).

    A build deletes the old pair first, and the loader opens the samples again in every worker of every epoch.
    The system releases the lock of a process that dies.
    """
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".lock").open("a") as file:
        try:
            fcntl.flock(file, operation | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(
                f"{cache} is in use by a training run or a build: wait for it, or set OPENVAD_TRAIN_CACHE to another "
                "local folder"
            ) from None
        yield


def cached_tier(parquet: Path) -> str:
    """The tier whose rows `parquet` holds. Only one of Medium names it: a new column would change the hash of a Small
    one, and no run that recorded the old hash would resume.
    """
    rows = asyncio.run(read_parquet(parquet))
    return rows["tier"][0] if "tier" in rows.columns else "small"


def _published_rows(split: str, data_root: Path, tier: str) -> pl.DataFrame:
    """The rows of `tier` in `split` in rank order."""
    processed = data_root / "datasets/processed" / FULL.name
    paths = sorted(processed.glob(f"*-{split}.parquet"))
    if not paths:
        raise FileNotFoundError(f"no *-{split}.parquet under {processed}")
    frames = asyncio.run(read_parquets(paths, ["rank", *COPIED, *POINTER], pl.col(f"in_{tier}")))
    rows = pl.concat(frames).sort("rank", "sample_id")
    if rows.is_empty():
        raise ValueError(f"no {tier} row in the *-{split}.parquet under {processed}")
    if lost := rows.filter(pl.col("audio_format").is_null())["sample_id"].to_list():
        raise ValueError(f"{len(lost)} {split} rows have no audio_format, so nothing would read them: {lost[:3]}")
    return rows


def _pointer_digest(rows: pl.DataFrame) -> str:
    """The hash of where the audio of each sample is: audio built again with another gain or codec has other sizes."""
    return hashlib.sha256(json.dumps(rows.select("sample_id", *POINTER).rows()).encode()).hexdigest()


def _is_current(parquet: Path, pcm: Path, pointers: Path, rows: pl.DataFrame) -> bool:
    """Whether the pair holds `rows`; the checks of file and size are for a cleaner of `/tmp` that took a part."""
    if not (parquet.is_file() and pcm.is_file() and pointers.is_file()):
        return False
    cached = asyncio.run(read_parquet(parquet))
    return (
        cached.select(COPIED).equals(rows.select(COPIED))
        and pcm.stat().st_size == 2 * cached["samples"].sum()
        and pointers.read_text() == _pointer_digest(rows)
    )


def _to_int16(row: dict, audio: np.ndarray) -> np.ndarray:
    """The samples as int16. The file of a kept-as-is row may end a few samples early (`load_audio` holds the limit),
    but `publish` counts the labels from the duration: silence fills the gap where the audio would give one label fewer.
    """
    if row["audio_format"] != "flac_tar" and frame_count(len(audio)) != row["n_labels"]:
        audio = np.pad(audio, (0, max(round(row["duration"] * SAMPLE_RATE) - len(audio), 0)))
    if frame_count(len(audio)) != row["n_labels"]:
        raise ValueError(f"{row['sample_id']}: {row['n_labels']} labels for {len(audio)} samples")
    return np.clip(np.rint(audio * 32768), -32768, 32767).astype("<i2")


def _read_callhome(rows: list[dict], data_root: Path, local: Path) -> Iterator[tuple[dict, np.ndarray]]:
    """Each of `rows`, sorted by shard and recording, with what `_to_int16` makes of what `load_audio` returns for it.

    Polars reads a whole shard (about 450 MB, and over 1 GB of memory) for one recording in it, so a shard is copied
    to `local` first, its recordings are read one at a time, and the rows of a recording share one read of their span.
    """
    for shard, of_shard in groupby(rows, key=itemgetter("audio_filepath")):
        (local / shard).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(data_root / shard, local / shard)
        for _, of_recording in groupby(of_shard, key=itemgetter("row_in_file")):
            group = list(of_recording)
            starts = [round(row["offset"] * SAMPLE_RATE) for row in group]
            ends = [start + round(row["duration"] * SAMPLE_RATE) for start, row in zip(starts, group, strict=True)]
            first = min(starts)
            span = {"offset": first / SAMPLE_RATE, "duration": (max(ends) - first) / SAMPLE_RATE}
            audio = load_audio(group[0] | span, local)
            for row, start, end in zip(group, starts, ends, strict=True):
                yield row, _to_int16(row, audio[start - first : end - first])
        (local / shard).unlink()


def _read_files(rows: list[dict], data_root: Path, workers: int) -> Generator[tuple[dict, np.ndarray], None, None]:
    """Each of `rows`, sorted by file, with its samples, read by `workers` threads."""

    def read(job: tuple[dict, ...]) -> list[tuple[dict, np.ndarray]]:
        return [(row, _to_int16(row, load_audio(row, data_root))) for row in job]

    # A job stays within one file: `load_audio` checks a long file whole before its first read, and the threads that
    # want another row of it wait for that check.
    by_file = groupby(rows, key=itemgetter("audio_filepath"))
    pending: deque[Future[list[tuple[dict, np.ndarray]]]] = deque()
    pool = ThreadPoolExecutor(workers)
    try:
        for job in (job for _, of_file in by_file for job in batched(of_file, ROWS_PER_JOB)):
            if len(pending) == JOBS_HELD:
                yield from pending.popleft().result()
            pending.append(pool.submit(read, job))
        while pending:
            yield from pending.popleft().result()
    finally:
        # A build that stops drops the jobs that wait. The running ones finish, and Python waits for them at exit, so
        # Ctrl+C can take as long as the check of one long file.
        pool.shutdown(wait=False, cancel_futures=True)


def _spill(rows: pl.DataFrame, data_root: Path, tmp: Path, workers: int, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Write the samples of `rows` to `tmp / "spill"` in the order the share reads fastest, by file and place in it;
    returns the first sample and the length of each row there, in the order of `rows`.
    """
    pointers = rows.select("sample_id", *POINTER, n_labels=pl.col("labels").list.len()).with_row_index("index")
    pointers = pointers.sort("audio_filepath", "row_in_file", "byte_offset", "offset")
    callhome = pl.col("audio_format") == "callhome_parquet"
    starts, lengths = np.zeros((2, rows.height), np.int64)
    done = written = 0
    began, finished = time.monotonic(), threading.Event()

    def report() -> None:
        print(f"{name}: {done} of {rows.height} samples read in {time.monotonic() - began:.0f} s", flush=True)

    def report_by_time() -> None:
        while not finished.wait(PROGRESS_S):
            report()

    threading.Thread(target=report_by_time, daemon=True).start()
    try:
        files = _read_files(pointers.filter(~callhome).to_dicts(), data_root, workers)
        with closing(files), (tmp / "spill").open("wb") as out:
            for row, audio in chain(_read_callhome(pointers.filter(callhome).to_dicts(), data_root, tmp), files):
                audio.tofile(out)
                starts[row["index"]], lengths[row["index"]] = written, len(audio)
                written += len(audio)
                done += 1
                if done % PROGRESS == 0:
                    report()
    finally:
        finished.set()
    return starts, lengths


def build_cache(
    split: str, data_root: Path | None = None, cache: Path | None = None, workers: int = 8, tier: str = "small"
) -> Path:
    """The `<split>.parquet` of a complete pair in `cache` (default `train_cache_dir()`) for the published rows of
    `tier` (for validation always Small) under `data_root` (default `$OPENVAD_DATA_DIR`): the one that is there if it
    holds the same rows, else a new one.

    The samples go to a second local file in reading order first and are then copied into rank order, so a build
    needs twice the room of its result. An old pair is deleted before a new one is built, but not one of another tier:
    that raises `RuntimeError`.

    The caller holds `lock_cache`, as `main` does: two builds would write into each other's files.
    """
    if split not in SPLITS:
        raise ValueError(f"no training cache for split {split!r}, only for {' and '.join(SPLITS)}")
    if not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"workers must be 1 to {MAX_WORKERS}, got {workers}")
    began = time.monotonic()
    data_root = data_dir() if data_root is None else data_root
    cache = train_cache_dir() if cache is None else cache
    if split == "validation":
        tier = "small"
    pcm, parquet = cache / f"{split}.pcm", cache / f"{split}.parquet"
    if parquet.is_file() and (there := cached_tier(parquet)) != tier:
        raise RuntimeError(
            f"{cache} holds the {there} {split} split: set OPENVAD_TRAIN_CACHE to another local folder for the {tier} "
            f"one, or delete {parquet} first"
        )
    rows = _published_rows(split, data_root, tier)
    pointers = cache / f"{split}.pointers.sha256"
    if _is_current(parquet, pcm, pointers, rows):
        print(f"{split}: reusing {parquet} ({rows.height} samples)", flush=True)
        return parquet
    print(f"{split}: building {parquet} ({rows.height} samples)", flush=True)
    tmp = cache / f"{split}.tmp"
    parquet.unlink(missing_ok=True)  # before its samples, without which it must not be seen
    pcm.unlink(missing_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)  # of a killed build
    cache.mkdir(parents=True, exist_ok=True)
    need = 2 * 2 * int((rows["duration"] * SAMPLE_RATE).sum())
    if (free := shutil.disk_usage(cache).free) < need:
        raise RuntimeError(
            f"{cache} has {free / 1e9:.1f} GB free and the {split} cache needs {need / 1e9:.1f} GB while it is built: "
            "free some or set OPENVAD_TRAIN_CACHE to another local folder"
        )
    tmp.mkdir()
    try:
        spilled, lengths = _spill(rows, data_root, tmp, workers, split)
        samples = np.memmap(tmp / "spill", "<i2", "r")
        with (tmp / "pcm").open("wb") as out:
            for start, length in zip(spilled, lengths, strict=True):
                samples[start : start + length].tofile(out)
        os.replace(tmp / "pcm", pcm)
        if (size := pcm.stat().st_size) != 2 * lengths.sum():
            raise RuntimeError(f"{pcm} has {size} bytes, not {2 * lengths.sum()}: does another build of {split} run?")
        write_text_atomic(pointers, _pointer_digest(rows))
        place = pl.Series("start", np.cumsum(lengths) - lengths), pl.Series("samples", lengths)
        name = [] if tier == "small" else [pl.lit(tier).alias("tier")]
        asyncio.run(write_parquet({parquet: rows.lazy().select(*COPIED[:-1], *place, COPIED[-1], *name)}))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    seconds = time.monotonic() - began
    print(f"{split}: wrote {rows.height} samples, {size / 1e9:.2f} GB, in {seconds:.0f} s", flush=True)
    return parquet


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", nargs="*", default=SPLITS, help="train or validation (default: both)")
    parser.add_argument("--tier", choices=("small", "medium"), default="small", help="of the train rows")
    args = parser.parse_args(argv)
    with lock_cache(train_cache_dir(), fcntl.LOCK_EX):
        for split in args.split:
            build_cache(split, tier=args.tier)


if __name__ == "__main__":
    stop_on_signals()
    main()
