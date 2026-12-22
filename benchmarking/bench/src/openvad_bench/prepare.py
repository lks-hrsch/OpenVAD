# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Dataset preparation: the manifest and labels on the share, and the local audio cache."""

import hashlib
import importlib
import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import soundfile as sf

from openvad_bench.datasets import ACCURACY_DATASETS, DATASETS, PREPARERS
from openvad_bench.paths import cache_dir, data_dir, prepared_dir
from openvad_bench_driver import samples_sha256
from openvad_train.dataset.audio import SHORTFALL_LIMIT, load_audio
from openvad_train.dataset.labels import SAMPLE_RATE, SAMPLES_PER_FRAME, SAMPLES_PER_MS, frame_count
from openvad_train.dataset.schema import Clip
from openvad_train.raw import file_hash, raw_digest, raw_dir, write_text_atomic
from openvad_train.sources.librivad import adapter as librivad
from openvad_train.sources.librivad import adapter_small


log = logging.getLogger(__name__)


LIBRIVAD_SOURCES = ("librivad", "librivad-small")
ITEM_ROWS = 256
WAV_LIMIT_BYTES = (1 << 32) - (1 << 20)  # a plain WAV holds 4 GiB with its header and PEAK chunk: above this, RF64
PROCESSED = "datasets/processed/openvad-v1"
DIGEST_KEY = "openvad_source_digest"  # in the manifest's key-value metadata
MARKER = ".source-digest"  # in the cache directory of a dataset
G0_DIGEST_KEY = "g0_source_digest"  # in the key-value metadata of labels-g0.parquet
SIDECAR_KEY = "test_sha256"  # in a G = 0 sidecar: the SHA-256 of the test parquet it was made from
POINTER = ("audio_format", "audio_filepath", "offset", "duration", "row_in_file", "byte_offset", "byte_length")
PUBLISHED = ("sample_id", "source", "speaker", "condition", "snr_db", *POINTER, "labels", "segments", "codec_delay_ms")
ROWS_SCHEMA = {
    "file_id": pl.String,
    "source": pl.String,
    "speaker": pl.String,
    "condition": pl.String,
    "snr_db": pl.Float64,
    "audio_format": pl.String,
    "audio_filepath": pl.String,
    "offset": pl.Float64,
    "duration": pl.Float64,
    "row_in_file": pl.Int64,
    "byte_offset": pl.Int64,
    "byte_length": pl.Int64,
    "labels": pl.List(pl.UInt8),
    "segments": pl.List(pl.Struct({"start_n": pl.Int64, "end_n": pl.Int64})),
    "codec_delay_ms": pl.Int64,
}
OPTIONAL_LABELS = {"stratum": pl.String, "collar": pl.Boolean}  # per-frame lists in the rows, columns of labels.parquet
MANIFEST_SCHEMA = {
    "file_id": pl.String,
    "path": pl.String,
    "n_samples": pl.Int64,
    "n_frames": pl.Int32,
    "sha256": pl.String,
    "unit": pl.String,
    "source": pl.String,
    "condition": pl.String,
    "noise": pl.String,
    "snr_db": pl.Int32,
    "concat": pl.Boolean,
}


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


def competing_frames(segments: list[dict] | None, n_frames: int, delay_ms: int = 0) -> np.ndarray:
    """The frames that lie mostly inside a segment. `segments` are positions in the mix before the codec leg, whose
    `delay_ms` the stored audio lags by (as its labels do); a shifted segment past the last frame covers none.
    """
    edges = np.arange(n_frames + 1, dtype=np.int64) * SAMPLES_PER_FRAME
    covered = np.zeros(n_frames, dtype=np.int64)
    shift = delay_ms * SAMPLES_PER_MS
    previous_end = 0
    for segment in sorted(segments or [], key=lambda s: s["start_n"]):
        start, end = segment["start_n"], segment["end_n"]
        if not 0 <= start < end or start < previous_end:
            raise ValueError(f"segment {start} to {end} is empty, negative or overlaps another")
        previous_end = end
        covered += np.clip(np.minimum(edges[1:], end + shift) - np.maximum(edges[:-1], start + shift), 0, None)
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


def small_clips(raw: Path) -> list[Clip]:
    return [c for c in adapter_small.clips(raw) if c.split == "test"]


def _small_record(file_id: str, source: str, speaker: str | None, audio_filepath: str, duration: float) -> dict:
    # the columns left out (SNR, shard pointers, labels, segments) are null
    return {
        "file_id": file_id,
        "source": source,
        "speaker": speaker,
        "condition": "as_is",
        "audio_format": "file",
        "audio_filepath": audio_filepath,
        "offset": 0.0,
        "duration": duration,
    }


def source_files(dataset: str) -> list[Path]:
    """The parquet files on the share that `published_rows` reads for the two accuracy datasets."""
    processed = data_dir() / PROCESSED
    if dataset == "librivad-medium":
        return [processed / "librivad-test.parquet"]
    paths = sorted(processed.glob("*-test.parquet"))
    if not paths:
        raise FileNotFoundError(f"no *-test.parquet under {processed}")
    return paths


def _files_digest(paths: list[Path]) -> str:
    listing = "".join(f"{p.relative_to(data_dir()).as_posix()} {file_hash(p, 'sha256')}\n" for p in paths)
    return hashlib.sha256(listing.encode()).hexdigest()


def source_digest(dataset: str) -> str:
    """One SHA-256 over the names (relative to the share) and SHA-256 of the `source_files` of `dataset`. For
    `librivad-small`, whose sources are 25,380 generated wavs, it is the tree digest of paths and sizes that its fetch
    recorded in its manifest (the same tree fetched on another day has the same digest). The contents of the wavs are
    not hashed, as that would list and read the share again on every refill, so a wav replaced by one of the same size
    under the same name goes unnoticed.
    """
    if dataset == "librivad-small":
        return raw_digest(raw_dir(dataset))
    return _files_digest(source_files(dataset))


def g0_files(dataset: str) -> list[Path]:
    """The G = 0 sidecars of `dataset`, `processed/g0/<source>-test.parquet`: columns `sample_id` and `labels_g0`, and
    the key-value metadata `test_sha256` of the sibling test parquet. They are outside the glob of `source_files`, so
    they change neither the source digest nor any run id. Only `openvad-medium` has them."""
    if dataset != "openvad-medium":
        return []
    return sorted((data_dir() / PROCESSED / "g0").glob("*-test.parquet"))


def g0_digest(dataset: str) -> str | None:
    """The digest of the G = 0 sidecars of `dataset` as `source_digest` makes it; None without sidecars."""
    paths = g0_files(dataset)
    return _files_digest(paths) if paths else None


def published_rows(dataset: str, known: pl.DataFrame | None = None) -> pl.DataFrame:
    """The rows of `dataset`, sorted by `file_id`. `known` is its manifest, from which `librivad-small` rebuilds its
    rows without listing the share again.
    """
    if dataset == "librivad-small":
        if known is None:
            records = [
                _small_record(c.clip_id, c.source, c.speaker, c.path, c.duration_s)
                for c in small_clips(raw_dir(dataset))
            ]
        else:
            # the speaker is not in the manifest; only a first run, which has the clips, needs it
            records = [
                _small_record(
                    r["file_id"],
                    r["source"],
                    None,
                    f"datasets/raw/librivad-small/generated/{r['file_id']}.wav",
                    r["n_samples"] / SAMPLE_RATE,
                )
                for r in known.iter_rows(named=True)
            ]
        return pl.DataFrame(records, schema=ROWS_SCHEMA).sort("file_id")
    scans = [pl.scan_parquet(p) for p in source_files(dataset)]
    if dataset == "openvad-medium":
        scans = [scan.filter(pl.col("in_medium")) for scan in scans]
    # projected before the concat: other columns and other fields of `segments` need not match across sources
    projected = [s.select(PUBLISHED).rename({"sample_id": "file_id"}).cast(pl.Schema(ROWS_SCHEMA)) for s in scans]
    return pl.concat(projected).sort("file_id").collect()


def _read_cached(path: Path, rate: int) -> np.ndarray | None:
    if not path.is_file():
        return None
    try:
        audio, file_rate = sf.read(str(path), dtype="float32")
    except RuntimeError:
        return None
    return audio if file_rate == rate and audio.ndim == 1 else None


def _decode(row: dict) -> np.ndarray:
    audio = load_audio(row)
    if audio.dtype != np.float32 or audio.ndim != 1 or not audio.size:
        raise ValueError(f"load_audio returned {audio.dtype} {audio.shape}, not mono float32")
    return audio


def _write_cached(path: Path, audio: np.ndarray, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    wav = audio.size * 4 <= WAV_LIMIT_BYTES  # float32 on disk
    sf.write(str(tmp), audio, rate, subtype="FLOAT", format="WAV" if wav else "RF64")
    if (frames := sf.info(str(tmp)).frames) != len(audio):
        tmp.unlink()
        raise RuntimeError(f"{path}: {frames} frames were written for {len(audio)} samples")
    os.replace(tmp, path)


def _fill_item(job: tuple[Path, str, list[dict], dict[str, str]]) -> list[tuple[str, int, str]]:
    cache, dataset, rows, expected = job
    found = []
    for row in rows:
        file_id = row["file_id"]
        path = cache / cache_relpath(dataset, file_id)
        want = expected.get(file_id)
        audio = _read_cached(path, SAMPLE_RATE)
        if audio is not None and abs(len(audio) - round(row["duration"] * SAMPLE_RATE)) >= SHORTFALL_LIMIT:
            audio = None  # a file of another build of the dataset
        sha = samples_sha256(audio) if audio is not None else ""
        if audio is None or (want is not None and sha != want):
            try:
                audio = _decode(row)
            except Exception as e:
                raise RuntimeError(f"{file_id}: {e}") from e
            sha = samples_sha256(audio)
            if want is not None and sha != want:
                raise ValueError(
                    f"{file_id}: the decoded samples differ from the manifest; to rebuild, delete "
                    f"{prepared_dir(dataset)} and {cache / dataset}"
                )
            _write_cached(path, audio, SAMPLE_RATE)
        found.append((file_id, len(audio), sha))
    return found


def _fill_cache(dataset: str, rows: pl.DataFrame, expected: dict[str, str], workers: int) -> dict[str, tuple[int, str]]:
    jobs = [
        (cache_dir(), dataset, item, {r["file_id"]: expected[r["file_id"]] for r in item if r["file_id"] in expected})
        for item in work_items(rows.select("file_id", *POINTER).to_dicts())
    ]
    # spawn, not fork: the parent has polars threads running
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) if workers > 1 else None
    found: dict[str, tuple[int, str]] = {}
    step = max(1, len(jobs) // 10)
    try:
        results = map(_fill_item, jobs) if pool is None else pool.map(_fill_item, jobs)
        for done, item in enumerate(results, 1):
            found.update({file_id: (n_samples, sha) for file_id, n_samples, sha in item})
            if done % step == 0 or done == len(jobs):
                log.info("%s: %d of %d work items done", dataset, done, len(jobs))
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
    return found


def _write_parquet_atomic(frame: pl.DataFrame, path: Path, metadata: dict[str, str] | None = None) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    frame.write_parquet(tmp, compression="zstd", metadata=metadata)
    os.replace(tmp, path)


def _write_labels(path: Path, rows: pl.DataFrame, metadata: dict[str, str] | None = None) -> None:
    ids, labels, competing = [], [], []
    for row in rows.select("file_id", "labels", "segments", "codec_delay_ms").iter_rows(named=True):
        values = np.asarray(row["labels"] or [], dtype=np.uint8)
        if not values.size or values.max() > 2:
            raise ValueError(f"{row['file_id']}: labels must be 1 to n values of 0, 1 or 2")
        ids.append(row["file_id"])
        labels.append(values)
        competing.append(competing_frames(row["segments"], len(values), row["codec_delay_ms"] or 0))
    lengths = [len(values) for values in labels]
    frame = pl.DataFrame(
        {
            "file_id": pl.Series(ids, dtype=pl.String).gather(np.repeat(np.arange(len(ids)), lengths)),
            "frame": pl.Series(np.concatenate([np.arange(n, dtype=np.int32) for n in lengths]), dtype=pl.Int32),
            "label": pl.Series(np.concatenate(labels), dtype=pl.UInt8),
            "competing": pl.Series(np.concatenate(competing), dtype=pl.Boolean),
        }
    )
    for name, dtype in OPTIONAL_LABELS.items():  # a dataset with classes of frames or collars passes them as lists
        if name not in rows.columns:
            continue
        for file_id, size, n in zip(ids, rows[name].list.len().fill_null(0).to_list(), lengths, strict=True):
            if size != n:
                raise ValueError(f"{file_id}: {name} has {size} values for {n} frames")
        column = rows[name].explode().cast(dtype)
        if column.null_count():
            raise ValueError(f"{name} holds a null value")
        frame = frame.with_columns(column.alias(name))
    _write_parquet_atomic(frame, path, metadata)


def _write_g0_labels(dataset: str, rows: pl.DataFrame, out: Path) -> None:
    """Write `labels-g0.parquet` from the G = 0 sidecars when it is absent or was made from other ones. With no
    sidecar an existing file is left alone. It refuses (nothing is written) a sidecar that is not of the test parquet
    beside it, a row that no sidecar has and labels of another length."""
    digest = g0_digest(dataset)
    path = out / "labels-g0.parquet"
    if digest is None or (path.is_file() and pl.read_parquet_metadata(path).get(G0_DIGEST_KEY) == digest):
        return
    sidecars = []
    for sidecar in g0_files(dataset):
        sibling = sidecar.parent.parent / sidecar.name
        if pl.read_parquet_metadata(sidecar).get(SIDECAR_KEY) != file_hash(sibling, "sha256"):
            raise ValueError(f"{sidecar}: {SIDECAR_KEY} is not the SHA-256 of {sibling.name}; rebuild the sidecars")
        sidecars.append(pl.read_parquet(sidecar, columns=["sample_id", "labels_g0"]))
    joined = rows.join(pl.concat(sidecars), left_on="file_id", right_on="sample_id", how="left", maintain_order="left")
    if absent := joined.filter(pl.col("labels_g0").is_null())["file_id"].to_list():
        raise ValueError(
            f"{dataset}: {len(absent)} published rows have no G = 0 labels in the sidecars, {absent[0]} first"
        )
    for file_id, n_g0, n in joined.select(
        "file_id", pl.col("labels_g0").list.len(), pl.col("labels").list.len()
    ).iter_rows():
        if n_g0 != n:
            raise ValueError(f"{file_id}: labels_g0 has {n_g0} values for {n} labels")
    _write_labels(path, joined.with_columns(labels=pl.col("labels_g0")).drop("labels_g0"), {G0_DIGEST_KEY: digest})


def small_label_frames(raw: Path, file_id: str, n_samples: int) -> np.ndarray:
    """The label of every frame of one `librivad-small` file, 1 for speech and 0 else, by the rule of training. This is
    the one place that reads a label file; the tests replace it.
    """
    clip = Clip(
        clip_id=file_id,
        source="librivad-small",
        language="en",
        speaker=None,
        split="test",
        path="",
        offset_s=0.0,
        duration_s=n_samples / SAMPLE_RATE,
        licence="CC BY-NC-SA 4.0",
        transcript=None,
    )  # the label of a clip is found by its id alone
    return librivad.frame_labels(librivad.label_of_clip(adapter_small._labels(raw), clip), n_samples)


def _small_labels(raw: Path, manifest: pl.DataFrame) -> pl.DataFrame:
    """The labels of the files of `manifest` in the layout of `labels.parquet`: no frame is a competing talker's."""
    ids, labels = [], []
    for file_id, n_samples, n_frames in manifest.sort("file_id").select("file_id", "n_samples", "n_frames").iter_rows():
        frames = small_label_frames(raw, file_id, n_samples)
        if len(frames) != n_frames:
            raise ValueError(f"{file_id}: {len(frames)} label frames for the {n_frames} frames of the manifest")
        ids.append(file_id)
        labels.append(frames)
    lengths = [len(frames) for frames in labels]
    return pl.DataFrame(
        {
            "file_id": pl.Series(ids, dtype=pl.String).gather(np.repeat(np.arange(len(ids)), lengths)),
            "frame": pl.Series(np.concatenate([np.arange(n, dtype=np.int32) for n in lengths]), dtype=pl.Int32),
            "label": pl.Series(np.concatenate(labels), dtype=pl.UInt8),
            "competing": pl.Series(np.zeros(sum(lengths), dtype=bool), dtype=pl.Boolean),
        }
    )


def _manifest(
    dataset: str,
    rows: pl.DataFrame,
    found: dict[str, tuple[int, str]],
    samples_per_frame: int = SAMPLES_PER_FRAME,
) -> pl.DataFrame:
    records = []
    for row in rows.iter_rows(named=True):
        file_id = row["file_id"]
        n_samples, sha = found[file_id]
        n_frames = frame_count(n_samples) if dataset == "librivad-small" else len(row["labels"])
        if abs(n_samples - samples_per_frame * n_frames) > samples_per_frame:
            raise ValueError(f"{file_id}: {n_frames} frames for {n_samples} samples")
        if row["source"] in LIBRIVAD_SOURCES:
            strata = librivad_strata(file_id)
        else:
            snr_db = row["snr_db"]
            if snr_db is not None and not snr_db.is_integer():
                raise ValueError(f"{file_id}: snr_db {snr_db} is not a whole number of dB")
            strata = {"noise": None, "snr_db": None if snr_db is None else int(snr_db), "concat": None}
        records.append(
            {
                "file_id": file_id,
                "path": cache_relpath(dataset, file_id),
                "n_samples": n_samples,
                "n_frames": n_frames,
                "sha256": sha,
                "unit": unit_of(row),
                "source": row["source"],
                "condition": row["condition"],
                **strata,
            }
        )
    return pl.DataFrame(records, schema=MANIFEST_SCHEMA).sort("file_id")


def prepare(dataset: str, workers: int) -> None:
    """Fill the local audio cache of `dataset` and, on the first run, write its labels and then its manifest. A
    `librivad-small` whose manifest has no labels (the share before labels existed, or a fill that died between the two
    writes) gets only its labels; its manifest is never rewritten.
    """
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}, expected one of {tuple(DATASETS)}")
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    if dataset in PREPARERS:
        return importlib.import_module(PREPARERS[dataset]).prepare(dataset, workers)
    digest = source_digest(dataset)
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
            f"{dataset}: the share holds other source files than this dataset was prepared from; to rebuild, delete "
            f"{out} and {cache}"
        )
    if cached is None and filled and known is None:
        # no marker and no manifest: nothing tells which sources these files were decoded from
        raise ValueError(
            f"{dataset}: {cache} holds audio and no source digest file, and there is no manifest to check it "
            f"against; to rebuild, delete {cache}"
        )
    if known is not None and recorded is None:
        # accepted as it is: the share is not rewritten just to add the key
        log.warning("%s: no source digest in %s, so its source files are not checked", dataset, manifest_path)
    rows = published_rows(dataset, known)
    if not rows.height:
        read = raw_dir(dataset) if dataset == "librivad-small" else data_dir() / PROCESSED
        raise ValueError(f"{dataset}: no published rows under {read}")
    if rows["file_id"].n_unique() != rows.height:
        raise ValueError(f"{dataset}: duplicate file_id in the published rows")
    paths = {cache_relpath(dataset, f) for f in rows["file_id"]}
    if len(paths) != rows.height:
        raise ValueError(f"{dataset}: two file ids share a cache path")
    expected: dict[str, str] = {}
    if known is not None:
        if set(known["file_id"]) != set(rows["file_id"]):
            raise ValueError(
                f"{dataset}: the published rows no longer match {manifest_path}; to rebuild, delete "
                f"{out} and {cache_dir() / dataset}"
            )
        expected = dict(zip(known["file_id"], known["sha256"], strict=True))
    if cached is None and not filled:
        # before the first file, so that a run that dies mid-fill still leaves the sources its files come from
        cache.mkdir(parents=True, exist_ok=True)
        write_text_atomic(marker, f"{digest}\n")
        cached = digest
    found = _fill_cache(dataset, rows, expected, workers)
    if known is None:
        out.mkdir(parents=True, exist_ok=True)
        if dataset in ACCURACY_DATASETS:
            _write_labels(out / "labels.parquet", rows)
        manifest = _manifest(dataset, rows, found)
        if dataset == "librivad-small":
            _write_parquet_atomic(_small_labels(raw_dir(dataset), manifest), out / "labels.parquet")
        _write_parquet_atomic(manifest, manifest_path, {DIGEST_KEY: digest})
    elif dataset == "librivad-small" and not (out / "labels.parquet").is_file():
        _write_parquet_atomic(_small_labels(raw_dir(dataset), known), out / "labels.parquet")
    if cached is None and recorded == digest:
        # a cache that held audio before, checked against a manifest of these sources; a manifest without the digest
        # vouches for nothing, so that pair stays unmarked until a manifest with the key exists
        write_text_atomic(marker, f"{digest}\n")
    _write_g0_labels(dataset, rows, out)  # last, and never touching the manifest, the marker or the cache


def missing_cache(dataset: str) -> list[str]:
    """The manifest's `file_id`s whose cached file is absent, unreadable or holds other samples."""
    manifest_path = prepared_dir(dataset) / "manifest.parquet"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path}: no manifest, prepare {dataset} first")
    rate = DATASETS[dataset].rate
    missing = []
    for file_id, path, sha in pl.read_parquet(manifest_path, columns=["file_id", "path", "sha256"]).iter_rows():
        audio = _read_cached(cache_dir() / path, rate)
        if audio is None or samples_sha256(audio) != sha:
            missing.append(file_id)
    return missing
