# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The shared writer of the datasets the front builds from other data: the condition datasets, `ava`, `simsamu`,
`simsamu-8k-native` and `picovoice`.

It keeps the rules of `prepare.prepare`: a marker file beside the cache and the digest in the manifest's key-value
metadata must agree, the labels are written before the manifest and the manifest last (`load_prepared` treats a
manifest as finished), and a rerun makes only what the cache lacks and checks it against the manifest.
"""

import logging
import multiprocessing
import os
import shutil
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from openvad_bench.datasets import SAMPLE_RATE_KEY
from openvad_bench.paths import cache_dir, prepared_dir
from openvad_bench.prepare import (
    DIGEST_KEY,
    MANIFEST_SCHEMA,
    MARKER,
    OPTIONAL_LABELS,
    _read_cached,
    _write_cached,
    _write_labels,
    _write_parquet_atomic,
    cache_relpath,
)
from openvad_bench_driver import samples_sha256
from openvad_bench_driver.hold import frame_samples
from openvad_train.dataset.labels import SAMPLE_RATE
from openvad_train.raw import write_text_atomic


log = logging.getLogger(__name__)


FILLED = frozenset(("path", "n_samples", "sha256"))  # the manifest columns `build` fills in itself
LABEL_ROW = {  # the required keys of a labels row; `OPTIONAL_LABELS` of `prepare` are the optional per-frame ones
    "file_id": pl.String,
    "labels": pl.List(pl.UInt8),
    "segments": pl.List(pl.Struct({"start_n": pl.Int64, "end_n": pl.Int64})),
    "codec_delay_ms": pl.Int64,
}


@dataclass(frozen=True)
class Built:
    audio: np.ndarray  # float32 mono at the `rate` of the build, what the cache will hold
    record: dict[str, Any]  # the manifest columns except path, n_samples and sha256 (build fills them)
    # one row for prepare._write_labels with the keys file_id, labels (n_frames values of 0, 1 or 2), segments and
    # codec_delay_ms and, optionally, the per-frame lists stratum (strings) and collar (booleans) of n_frames values;
    # any other key is refused. None when the labels are copied (labels_from)
    labels: dict[str, Any] | None = None


def _fill_item(
    make: Callable[[Any], Built],
    root: Path,
    dataset: str,
    columns: frozenset[str],
    copy_labels: bool,
    rate: int,
    job: tuple[Any, str | None, str | None],
) -> tuple[dict[str, Any], dict[str, Any] | None] | None:
    """Make one item, unless the manifest is known and the cache already holds its file; None when it did not."""
    item, expected_id, want = job
    if want is not None and expected_id is not None:
        cached = _read_cached(root / cache_relpath(dataset, expected_id), rate)
        if cached is not None and samples_sha256(cached) == want:
            return None
    built = make(item)
    record, audio, labels = built.record, built.audio, built.labels
    if set(record) != columns:
        raise ValueError(
            f"the record of {record.get('file_id')!r} lacks {sorted(columns - set(record))} "
            f"and has the unknown {sorted(set(record) - columns)}"
        )
    file_id = record["file_id"]
    if expected_id is not None and file_id != expected_id:
        raise ValueError(f"{file_id}: made from the item of {expected_id}; the items must follow the manifest's order")
    if audio.dtype != np.float32 or audio.ndim != 1 or not audio.size:
        raise ValueError(f"{file_id}: the audio is {audio.dtype} {audio.shape}, not non-empty mono float32")
    n_frames = record["n_frames"]
    if abs(len(audio) - frame_samples(rate) * n_frames) > frame_samples(rate):
        raise ValueError(f"{file_id}: {n_frames} frames for {len(audio)} samples")
    if (labels is None) != copy_labels:
        raise ValueError(f"{file_id}: a labels row is wanted exactly when there is no labels_from")
    if labels is not None:
        if missing := sorted(LABEL_ROW.keys() - labels.keys()):
            raise ValueError(f"{file_id}: its labels row lacks {missing}")
        if unknown := sorted(labels.keys() - LABEL_ROW.keys() - OPTIONAL_LABELS.keys()):
            raise ValueError(f"{file_id}: its labels row has the unknown {unknown}")
        if labels["file_id"] != file_id:
            raise ValueError(f"{file_id}: its labels row is of {labels['file_id']!r}")
        values = np.asarray(labels["labels"], dtype=np.int64)
        if values.shape != (n_frames,):
            raise ValueError(f"{file_id}: {values.size} label values for {n_frames} frames")
        if values.min() < 0 or values.max() > 2:
            raise ValueError(f"{file_id}: labels must be values of 0, 1 or 2")
    sha = samples_sha256(audio)
    if want is not None and sha != want:
        raise ValueError(
            f"{file_id}: the rebuilt samples differ from the manifest; to rebuild, delete "
            f"{prepared_dir(dataset)} and {root / dataset}"
        )
    relpath = cache_relpath(dataset, file_id)
    _write_cached(root / relpath, audio, rate)
    return {**record, "path": relpath, "n_samples": len(audio), "sha256": sha}, labels


def build(
    dataset: str,
    digest: str,
    items: Sequence[Any],
    make: Callable[[Any], Built],
    workers: int,
    *,
    metadata: dict[str, str] | None = None,
    extra_schema: dict[str, Any] | None = None,
    labels_from: Path | None = None,
    rate: int = SAMPLE_RATE,
) -> None:
    """Build `dataset` from `items`: make each one, cache its audio, then write the labels and, last, the manifest.

    `items` follow the manifest, so they come in ascending `file_id` order; on a rerun item `i` is row `i`, and an
    item is made again only when the cache lacks its file or holds other samples than the manifest's `sha256`. `make`
    is a module-level function of one picklable item (the pool is `spawn`), returning the `Built` of that item.
    `digest` stands for the sources: a stored digest other than it is refused. `labels_from` is a `labels.parquet`
    copied unchanged; without it every `Built` carries its labels row. `extra_schema` names the columns of the
    records beyond `MANIFEST_SCHEMA`, `metadata` the manifest's key-value metadata beyond the digest. `rate` is the
    sample rate of the audio `make` returns; one other than 16 kHz is written into that metadata, for the driver.

    What the positional contract and the file layout cost:
    - A first-run order other than ascending `file_id` is refused only after every item is made.
    - A first run never reuses the cache, so one that dies late is redone in full (no resume journal, by design); only
      a rerun, which has a manifest, skips the files that are intact.
    - On a rerun with an intact cache the items are not compared with the manifest at all, so the `digest` must
      cover the item set (a changed item list with the same digest and the same length goes unnoticed).
    - `labels.parquet` holds what `prepare._write_labels` writes: file_id, frame, label and competing, plus the
      per-frame `stratum` and `collar` columns when the `Built.labels` rows carry those lists. Only `_write_labels`
      checks their lengths, in the parent after every item is made. A per-file stratum belongs in the manifest,
      through `extra_schema`.
    """
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    if not items:
        raise ValueError(f"{dataset}: no items")
    out = prepared_dir(dataset)
    manifest_path = out / "manifest.parquet"
    cache = cache_dir() / dataset
    marker = cache / MARKER
    known = pl.read_parquet(manifest_path) if manifest_path.exists() else None
    recorded = pl.read_parquet_metadata(manifest_path).get(DIGEST_KEY) if known is not None else None
    # a garbled marker is some other digest, never a crash
    cached = marker.read_text(errors="replace").strip() if marker.is_file() else None
    filled = any(cache.glob("*.wav"))
    if {recorded, cached} - {None, digest}:  # a stored digest, from the manifest or the marker, other than this one
        raise ValueError(
            f"{dataset}: it was built from other source files than the ones given now; to rebuild, delete "
            f"{out} and {cache}"
        )
    if cached is None and filled and known is None:
        # no marker and no manifest: nothing tells which sources these files were made from
        raise ValueError(
            f"{dataset}: {cache} holds audio and no source digest file, and there is no manifest to check it "
            f"against; to rebuild, delete {cache}"
        )
    if known is not None and known.height != len(items):
        raise ValueError(
            f"{dataset}: {len(items)} items, but {manifest_path} has {known.height} rows; to rebuild, delete "
            f"{out} and {cache}"
        )
    if known is None and labels_from is not None and not labels_from.is_file():
        raise FileNotFoundError(f"{labels_from}: no labels to copy")
    if cached is None and not filled:
        # before the first file, so that a run that dies mid-fill still leaves the sources its files come from
        cache.mkdir(parents=True, exist_ok=True)
        write_text_atomic(marker, f"{digest}\n")
    schema = {**MANIFEST_SCHEMA, **(extra_schema or {})}
    fill = partial(_fill_item, make, cache_dir(), dataset, frozenset(schema) - FILLED, labels_from is not None, rate)
    if known is None:
        jobs = [(item, None, None) for item in items]
    else:
        jobs = list(zip(items, known["file_id"], known["sha256"], strict=True))
    # spawn, not fork: the parent has polars threads running
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) if workers > 1 else None
    made = []
    step = max(1, len(jobs) // 10)
    try:
        results = map(fill, jobs) if pool is None else pool.map(fill, jobs)
        for done, result in enumerate(results, 1):
            if result is not None:
                made.append(result)
            if done % step == 0 or done == len(jobs):
                log.info("%s: %d of %d work items done", dataset, done, len(jobs))
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
    if known is not None:
        return  # the manifest stays as it is; the refilled files were checked against it
    ids = [record["file_id"] for record, _ in made]
    if any(a >= b for a, b in pairwise(ids)):
        raise ValueError(f"{dataset}: the items must come in ascending file_id order, without duplicates")
    out.mkdir(parents=True, exist_ok=True)
    if labels_from is None:
        rows = pl.DataFrame([labels for _, labels in made], schema_overrides=LABEL_ROW, infer_schema_length=None)
        _write_labels(out / "labels.parquet", rows)
    else:
        tmp = out / "labels.parquet.tmp"
        shutil.copyfile(labels_from, tmp)
        os.replace(tmp, out / "labels.parquet")
    manifest = pl.DataFrame([record for record, _ in made], schema=schema)
    stored_rate = {} if rate == SAMPLE_RATE else {SAMPLE_RATE_KEY: str(rate)}  # a 16 kHz manifest keeps its bytes
    _write_parquet_atomic(manifest, manifest_path, {**(metadata or {}), **stored_rate, DIGEST_KEY: digest})
