# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Run a detector over a manifest in resumable parts and write predictions, events and meta.json."""

import hashlib
import importlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

from .digest import file_sha256, samples_sha256
from .hold import hold
from .machine import machine_record, peak_rss_mb
from .protocol import Detector, PairError
from .stream import chunk_bounds, chunk_digest, stream_file


SAMPLE_RATE = 16_000
RATES = (8_000, 16_000)
MANIFEST_COLUMNS = ["file_id", "path", "n_samples", "n_frames", "sha256"]
REQUIRED_META = ("system", "version", "weights_sha256", "runtime", "causal", "lookahead_ms", "default_threshold")
PREDICTION_SCHEMA = pa.schema([("file_id", pa.string()), ("frame", pa.int32()), ("speech_prob", pa.float32())])
EVENT_SCHEMA = pa.schema(
    [("file_id", pa.string()), ("emit_sample", pa.int64()), ("end_sample", pa.int64()), ("prob", pa.float32())]
)


def load_manifest(path: Path) -> list[dict]:
    """Return the manifest rows (MANIFEST_COLUMNS) sorted by file_id."""
    return pq.read_table(path, columns=MANIFEST_COLUMNS).sort_by("file_id").to_pylist()


def manifest_rate(path: Path) -> int:
    """Return the key-value metadata `sample_rate` of the manifest, 16_000 when absent; ValueError when not in RATES."""
    raw = (pq.read_metadata(path).metadata or {}).get(b"sample_rate", SAMPLE_RATE)
    takes = f"the driver takes {' or '.join(map(str, RATES))}"
    try:
        rate = int(raw)
    except ValueError:
        raise ValueError(f"{path} has sample_rate {raw!r}, not an integer; {takes}") from None
    if rate not in RATES:
        raise ValueError(f"{path} has sample_rate {rate}; {takes}")
    return rate


def load_audio_checked(cache: Path, row: dict, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Read a cached float32 WAV and check rate, length and samples_sha256 against the manifest row."""
    path = Path(cache) / row["path"]
    prepare = f"`just bench-prepare {Path(row['path']).parts[0]}`"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing from the cache; run {prepare}")
    audio, rate = sf.read(path, dtype="float32")
    if rate != sample_rate:
        raise ValueError(
            f"{path} differs from the manifest: it has {rate} Hz, the manifest says {sample_rate} Hz; run {prepare}"
        )
    if audio.ndim != 1 or len(audio) != row["n_samples"] or samples_sha256(audio) != row["sha256"]:
        raise ValueError(f"{path} differs from the manifest (shape or SHA-256 of the samples); run {prepare}")
    audio.flags.writeable = False  # reused across passes; the slices an adapter gets inherit this
    return audio


def run_chunk_sha256(rows: list[dict], chunk_samples: int | None) -> str:
    """Return the SHA-256 hex of the sorted per-file chunk digests, one per line; a non-causal file is one chunk."""
    digests = sorted(  # the `or 1` gives an empty file no chunk, as stream_file does
        chunk_digest(r["sha256"], chunk_bounds(r["n_samples"], chunk_samples or r["n_samples"] or 1)) for r in rows
    )
    return hashlib.sha256("".join(d + "\n" for d in digests).encode()).hexdigest()


def load_detector(adapter: str, system: str, weights_dir: Path) -> Detector:
    """Import the adapter module and build the detector of one SYSTEMS row, after checking its meta() keys."""
    module = importlib.import_module(adapter)
    if system not in module.SYSTEMS:
        raise ValueError(f"{adapter} has no system {system!r}; it has {', '.join(sorted(module.SYSTEMS))}")
    detector = module.make_detector(Path(weights_dir), **module.SYSTEMS[system])
    meta = detector.meta()
    missing = [key for key in REQUIRED_META if key not in meta]
    if missing:
        raise ValueError(f"{adapter} meta() lacks {', '.join(missing)}")
    lookahead = meta["lookahead_ms"]
    if isinstance(lookahead, bool) or not isinstance(lookahead, int | float) or not 0 <= lookahead < math.inf:
        raise ValueError(f"{adapter} meta() lookahead_ms must be a finite number >= 0, got {lookahead!r}")
    json.dumps(meta)  # fail now, not after hours of prediction
    return detector


def _atomic_write(path: Path, table: pa.Table) -> None:
    """Write the table to `<name>.tmp` and move it over `path`."""
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, path)


def _part_paths(out_dir: Path, k: int) -> tuple[Path, Path]:
    """Return the predictions and the events path of part k."""
    name = f"part-{k:04d}.parquet"
    return out_dir / "predictions" / name, out_dir / "events" / name


def _readable(path: Path) -> bool:
    """Whether `path` has a parquet footer: a missing, empty or truncated file does not."""
    try:
        pq.read_metadata(path)
    except (OSError, pa.ArrowInvalid):
        return False
    return True


def _check_parts(out_dir: Path, n_parts: int, part_size: int) -> None:
    """Refuse a run directory with parts of another part_size or past the last part, before any file is run."""
    for path in sorted((out_dir / "events").glob("part-*.parquet")):
        if _readable(path):
            written = pq.read_schema(path).metadata[b"part_size"].decode()
            if written != str(part_size):
                raise RuntimeError(f"{path} was written with part_size {written}; delete the run directory {out_dir}")
    for path in sorted(out_dir.glob("*/part-*.parquet")):
        if int(path.stem.removeprefix("part-")) >= n_parts:
            raise RuntimeError(f"{path} is past the last of {n_parts} parts; delete the run directory {out_dir}")


def _write_part(
    detector: Detector,
    rows: list[dict],
    k: int,
    out_dir: Path,
    cache: Path,
    chunk_samples: int | None,
    causal: bool,
    part_size: int,
    sample_rate: int,
) -> None:
    """Run the detector over the rows of part k at `sample_rate` and write its events and predictions files."""
    file_ids: list[str] = []
    frames: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    ev_ids: list[str] = []
    emit: list[int] = []
    end: list[int] = []
    ev_prob: list[float] = []
    for row in rows:
        audio = load_audio_checked(cache, row, sample_rate)
        try:
            events = stream_file(detector, audio, sample_rate, chunk_samples, causal)
        except PairError as error:
            raise PairError(f"{row['file_id']}: {error}") from error
        except Exception as error:
            error.add_note(f"while predicting {row['file_id']}")
            raise
        n_frames = row["n_frames"]
        file_ids += [row["file_id"]] * n_frames
        frames.append(np.arange(n_frames, dtype=np.int32))
        probs.append(hold(events, row["n_samples"], n_frames, causal, sample_rate))
        ev_ids += [row["file_id"]] * len(events)
        emit += [e.emit_sample for e in events]
        end += [e.end_sample for e in events]
        ev_prob += [e.prob for e in events]
    predictions = pa.table(
        {"file_id": file_ids, "frame": np.concatenate(frames), "speech_prob": np.concatenate(probs)},
        schema=PREDICTION_SCHEMA,
    )
    events_table = pa.table(
        {"file_id": ev_ids, "emit_sample": emit, "end_sample": end, "prob": np.asarray(ev_prob, np.float32)},
        schema=EVENT_SCHEMA,
    ).replace_schema_metadata(
        {"part_size": str(part_size), "n_files": str(len(rows)), "peak_rss_mb": f"{peak_rss_mb():.3f}"}
    )
    prediction_path, event_path = _part_paths(out_dir, k)
    _atomic_write(event_path, events_table)  # the predictions part is renamed last: it marks the part as done
    _atomic_write(prediction_path, predictions)


def _summarise_events(out_dir: Path, n_parts: int, n_files: int, causal: bool, system: str) -> tuple[int | None, float]:
    """Return (largest emit_sample - end_sample, highest recorded peak RSS in MB) from the parts on disk.

    The delay is None for a non-causal run. A run with no pair in any part is refused.
    """
    delay, peak, seen, pairs = None, 0.0, 0, 0
    for k in range(n_parts):
        path = _part_paths(out_dir, k)[1]
        meta = pq.read_schema(path).metadata
        seen += int(meta[b"n_files"])
        peak = max(peak, float(meta[b"peak_rss_mb"]))
        rows = pq.read_metadata(path).num_rows
        pairs += rows
        if causal and rows:
            table = pq.read_table(path, columns=["emit_sample", "end_sample"])
            delay = max(delay or 0, int(np.max(table["emit_sample"].to_numpy() - table["end_sample"].to_numpy())))
    if seen != n_files:
        raise RuntimeError(
            f"the parts in {out_dir} cover {seen} files, the manifest has {n_files}; delete the run directory"
        )
    if not pairs:  # all-zero predictions (and a delay of 0.0) would look like a result
        raise RuntimeError(f"{system} emitted no pair in the whole run; delete the run directory {out_dir}")
    return delay, peak


def predict(
    adapter: str,
    system: str,
    manifest: Path,
    cache: Path,
    out_dir: Path,
    chunk_samples: int | None,
    weights_dir: Path,
    part_size: int = 256,
) -> None:
    """Run one system over a manifest, resuming at the first missing part, and write meta.json last."""
    if part_size < 1:
        raise ValueError(f"part_size must be at least 1, got {part_size}")
    out_dir = Path(out_dir)
    if (out_dir / "meta.json").exists():
        return
    rows = load_manifest(manifest)
    if not rows:
        raise ValueError(f"{manifest} has no rows")
    rate = manifest_rate(manifest)
    detector = load_detector(adapter, system, Path(weights_dir))
    detector_meta = detector.meta()
    causal = bool(detector_meta["causal"])
    if causal != (chunk_samples is not None):
        raise ValueError(f"causal={causal} needs chunk_samples {'N' if causal else 'none'}, got {chunk_samples}")

    for sub in ("predictions", "events"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
        for stale in (out_dir / sub).glob("*.tmp"):
            stale.unlink()
    (out_dir / "meta.json.tmp").unlink(missing_ok=True)

    n_parts = math.ceil(len(rows) / part_size)
    _check_parts(out_dir, n_parts, part_size)
    for k in range(n_parts):
        if all(_readable(p) for p in _part_paths(out_dir, k)):
            continue
        _write_part(
            detector,
            rows[k * part_size : (k + 1) * part_size],
            k,
            out_dir,
            Path(cache),
            chunk_samples,
            causal,
            part_size,
            rate,
        )

    delay, peak = _summarise_events(out_dir, n_parts, len(rows), causal, system)
    buffering_ms = None if delay is None else delay * 1000 / rate
    meta = {
        **detector_meta,
        "system": system,  # the row name the front passed, not the adapter's own name
        "sample_rate": rate,
        "chunk_samples": chunk_samples,
        "causal": causal,
        "buffering_delay_ms": buffering_ms,
        "algorithmic_latency_ms": None if buffering_ms is None else buffering_ms + detector_meta["lookahead_ms"],
        "chunk_sha256": run_chunk_sha256(rows, chunk_samples),
        "manifest_sha256": file_sha256(manifest),
        "n_files": len(rows),
        "peak_rss_mb": max(peak, peak_rss_mb()),
        **machine_record(),
    }
    tmp = out_dir / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=2, sort_keys=True))
    os.replace(tmp, out_dir / "meta.json")
