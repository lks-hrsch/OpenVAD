# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Prepared datasets and prediction runs on disk for the scoring tests, with hand-countable content."""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from openvad_bench.paths import prepared_dir
from openvad_bench_driver.digest import file_sha256


NOISES = ("Babble", "Noise1", "Noise2", "Noise3", "Noise4", "Noise5", "Noise6", "Noise7", "Noise8")  # sorted order
SNRS = (-5, 0, 5, 10, 15, 20)


@dataclass(frozen=True)
class FakeFile:
    file_id: str
    unit: str
    labels: np.ndarray
    competing: np.ndarray
    source: str = "librivad"
    noise: str | None = None
    snr_db: int | None = None
    concat: bool | None = None
    stratum: tuple[str, ...] | None = None  # the class of every frame, "" for none; absent: the dataset has no classes
    collar: tuple[bool, ...] | None = None


def labels_of(n_frames: int = 40, masked: bool = True) -> np.ndarray:
    """Frames 0 to 9 silence, 10 to 29 speech, the rest silence; the last frame is masked (label 2) when `masked`."""
    labels = np.zeros(n_frames, np.uint8)
    labels[10:30] = 1
    if masked:
        labels[-1] = 2
    return labels


def ideal(labels: np.ndarray) -> np.ndarray:
    return (labels == 1).astype(np.float32)


def librivad_files(
    noises: Sequence[str] = NOISES, snrs: Sequence[int] = SNRS, n_frames: int = 40, masked: bool = True
) -> list[FakeFile]:
    """One file per noise, SNR and plain or concatenated (in that nesting order); file `i` is in unit `i % 12`."""
    files = []
    for noise in noises:
        for snr in snrs:
            for concat in (False, True):
                i = len(files)
                kind = "LibriSpeechConcat" if concat else "LibriSpeech"
                file_id = f"librivad/{kind}/test-clean/{noise}_noise/{snr}/utt{i}"
                labels = labels_of(n_frames, masked)
                unit = f"librivad:utt{i % 12}"
                files.append(FakeFile(file_id, unit, labels, np.zeros(n_frames, bool), "librivad", noise, snr, concat))
    return files


def openvad_files() -> list[FakeFile]:
    """Six plain files, and four (swc/A to swc/D) whose competing talker covers frames 0 to 19: frames 0 to 9 are
    labelled silence (background talker only), 10 to 19 speech with both talking, 20 to 29 speech alone."""
    files = [
        FakeFile(f"cv/plain{i}", f"common-voice:s{i}", labels_of(masked=False), np.zeros(40, bool), "common-voice")
        for i in range(6)
    ]
    for name in "ABCD":
        competing = np.zeros(40, bool)
        competing[:20] = True
        files.append(FakeFile(f"swc/{name}", f"swc:{name}", labels_of(masked=False), competing, "swc"))
    return files


def class_files() -> list[FakeFile]:
    """Four files, one unit each (u:a to u:d), 40 frames, speech in frames 10 to 29 of a, b, c.
    a and b: class "x" on frames 10-29. c: "y" on 10-19, "both" on 20-29. d: silence only."""
    none = ("",) * 10

    def file(name: str, labels: np.ndarray, classes: tuple[str, ...]) -> FakeFile:
        return FakeFile(f"cls/{name}", f"u:{name}", labels, np.zeros(40, bool), "cls", stratum=classes)

    return [
        file("a", labels_of(masked=False), (*none, *("x",) * 20, *none)),
        file("b", labels_of(masked=False), (*none, *("x",) * 20, *none)),
        file("c", labels_of(masked=False), (*none, *("y",) * 10, *("both",) * 10, *none)),
        file("d", np.zeros(40, np.uint8), ("",) * 40),
    ]


def write_prepared(dataset: str, files: Sequence[FakeFile]) -> Path:
    ordered = sorted(files, key=lambda f: f.file_id)
    manifest = pl.DataFrame(
        {
            "file_id": [f.file_id for f in ordered],
            "path": [f"{dataset}/{i:016x}.wav" for i in range(len(ordered))],
            "n_samples": pl.Series([160 * len(f.labels) for f in ordered], dtype=pl.Int64),
            "n_frames": pl.Series([len(f.labels) for f in ordered], dtype=pl.Int32),
            "sha256": ["0" * 64] * len(ordered),
            "unit": [f.unit for f in ordered],
            "source": [f.source for f in ordered],
            "condition": ["as_is"] * len(ordered),
            "noise": pl.Series([f.noise for f in ordered], dtype=pl.String),
            "snr_db": pl.Series([f.snr_db for f in ordered], dtype=pl.Int32),
            "concat": pl.Series([f.concat for f in ordered], dtype=pl.Boolean),
        }
    )
    labels = pl.DataFrame(
        {
            "file_id": [f.file_id for f in ordered for _ in f.labels],
            "frame": pl.Series([i for f in ordered for i in range(len(f.labels))], dtype=pl.Int32),
            "label": pl.Series([int(v) for f in ordered for v in f.labels], dtype=pl.UInt8),
            "competing": pl.Series([bool(v) for f in ordered for v in f.competing], dtype=pl.Boolean),
        }
    )
    if any(f.stratum is not None for f in ordered):  # a file without gets no class
        values = [f.stratum or ("",) * len(f.labels) for f in ordered]
        labels = labels.with_columns(stratum=pl.Series([v for per_file in values for v in per_file], dtype=pl.String))
    if any(f.collar is not None for f in ordered):
        values = [f.collar or (False,) * len(f.labels) for f in ordered]
        labels = labels.with_columns(collar=pl.Series([v for per_file in values for v in per_file], dtype=pl.Boolean))
    directory = prepared_dir(dataset)
    directory.mkdir(parents=True, exist_ok=True)
    manifest.write_parquet(directory / "manifest.parquet")
    labels.write_parquet(directory / "labels.parquet")
    return directory


def write_g0_labels(dataset: str, frames: range = range(10, 14)) -> Path:
    """`labels-g0.parquet` beside the labels of `dataset`: the same labels, with the speech `frames` of every file
    turned to silence."""
    directory = prepared_dir(dataset)
    labels = pl.read_parquet(directory / "labels.parquet")
    silent = pl.col("frame").is_in(list(frames))
    path = directory / "labels-g0.parquet"
    labels.with_columns(label=pl.when(silent).then(pl.lit(0, pl.UInt8)).otherwise(pl.col("label"))).write_parquet(path)
    return path


def write_events(run_dir: Path, part: int, events: Sequence[tuple[str, int, int]]) -> None:
    """One events part of (file_id, emit_sample, end_sample) in emission order."""
    schema = {"file_id": pl.String, "emit_sample": pl.Int64, "end_sample": pl.Int64}
    (run_dir / "events").mkdir(parents=True, exist_ok=True)
    pl.DataFrame(events, schema=schema, orient="row").with_columns(prob=pl.lit(0.5, pl.Float32)).write_parquet(
        run_dir / "events" / f"part-{part:04d}.parquet"
    )


def write_run(
    run_dir: Path,
    files: Sequence[FakeFile],
    prob_of: Callable[[FakeFile], np.ndarray],
    *,
    system: str,
    chunk_samples: int | None,
    causal: bool = True,
    latency_ms: float = 32.0,
    threshold: float = 0.5,
    part_size: int = 2,
    manifest: Path | None = None,
) -> Path:
    """A finished run as the driver leaves it: predictions and events in parts of `part_size` files, `meta.json` last,
    with the `manifest_sha256` of `manifest` when given. Every file has one event, `latency_ms` after its audio."""
    ordered = sorted(files, key=lambda f: f.file_id)
    (run_dir / "predictions").mkdir(parents=True, exist_ok=True)
    (run_dir / "events").mkdir(exist_ok=True)
    for part, start in enumerate(range(0, len(ordered), part_size)):
        chunk = ordered[start : start + part_size]
        pl.DataFrame(
            {
                "file_id": [f.file_id for f in chunk for _ in f.labels],
                "frame": pl.Series([i for f in chunk for i in range(len(f.labels))], dtype=pl.Int32),
                "speech_prob": pl.Series(np.concatenate([prob_of(f) for f in chunk]), dtype=pl.Float32),
            }
        ).write_parquet(run_dir / "predictions" / f"part-{part:04d}.parquet")
        emit = 10 * (chunk_samples or 512)
        write_events(run_dir, part, [(f.file_id, emit, emit - round(latency_ms * 16)) for f in chunk])
    meta = {"system": system, "chunk_samples": chunk_samples, "causal": causal, "algorithmic_latency_ms": latency_ms}
    meta |= {"sample_rate": 16_000, "lookahead_ms": 0.0}
    meta["default_threshold"] = threshold
    if manifest is not None:
        meta["manifest_sha256"] = file_sha256(manifest)
    (run_dir / "meta.json").write_text(json.dumps(meta | {"peak_rss_mb": 123.5}))
    return run_dir


def perfect(file: FakeFile) -> np.ndarray:
    return ideal(file.labels)


def babble_flipped(file: FakeFile) -> np.ndarray:
    """Perfect except for the Babble files, which are inverted; a masked frame scores 0.7 whatever the file."""
    probs = ideal(file.labels)
    if file.noise == "Babble":
        probs = 1.0 - probs
    probs = probs.astype(np.float32)
    probs[file.labels == 2] = 0.7
    return probs


def delayed(frames: int) -> Callable[[FakeFile], np.ndarray]:
    """Perfect, but `frames` frames late."""
    return lambda file: np.concatenate([np.zeros(frames, np.float32), ideal(file.labels)[:-frames]])


def never(file: FakeFile) -> np.ndarray:
    return np.zeros(len(file.labels), np.float32)


def write_audio(dataset: str, seed: int = 0) -> None:
    """Real float32 wavs in the cache at every manifest path (noise of 160 * n_frames samples) and the manifest's
    sha256 and n_samples rewritten to match, so a derived dataset can be built from the fake prepared dataset."""
    # imported here, so that the tests that only need the fake datasets do not import `prepare` with this module
    import hashlib

    from openvad_bench.paths import cache_dir
    from openvad_bench.prepare import _write_cached
    from openvad_bench_driver import samples_sha256

    path = prepared_dir(dataset) / "manifest.parquet"
    manifest = pl.read_parquet(path)
    n_samples, shas = [], []
    for file_id, relpath, n_frames in manifest.select("file_id", "path", "n_frames").iter_rows():
        # a stable hash, never hash(): the noise of a file must not change between runs
        key = int.from_bytes(hashlib.sha256(f"{seed}/{file_id}".encode()).digest()[:8], "big")
        audio = np.random.default_rng(key).uniform(-0.5, 0.5, 160 * n_frames).astype(np.float32)
        _write_cached(cache_dir() / relpath, audio, 16_000)
        n_samples.append(len(audio))
        shas.append(samples_sha256(audio))
    manifest.with_columns(
        n_samples=pl.Series(n_samples, dtype=pl.Int64), sha256=pl.Series(shas, dtype=pl.String)
    ).write_parquet(path)
