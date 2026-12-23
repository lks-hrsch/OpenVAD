# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Simsamu as a benchmark dataset: simulated emergency calls (native 8 kHz) upsampled to 16 kHz, with a role per frame.

Layout of the fetch: `<recording>/<recording>.{m4a,rttm}` below the raw tree (the fetcher mirrors the Hugging Face tree;
`prepare` is the one place that layout is written down). `metadata.csv` is not read: its cells are speaker ids, not the
RTTM labels.

Roles: the speaker label of an RTTM row (field 8) is the role. `medecin` is the regulator; `patient` and `patient_<N>`
(a recording with two callers has `patient_1` and `patient_2`) are the caller. Any other label is a `ValueError` naming
the label and the recording. Checked on all 61 recordings on 2026-12-12: no other label exists, and turns of different
roles never overlap (370 pairs abut exactly), so the stratum `both` is empty on the real data. An RTTM row has 10
space-separated fields: fields 2 and 3 are the literal text `<NA>`, start and duration have 2 decimals, and some files
use CRLF line ends. `prepare` resolves every recording's turns before anything is decoded, so a bad label stops the run
with nothing written.

A frame is speech when the turns cover more than half of it; Simsamu stays turn-level, with no gap rule. Its `stratum`
is the role with the larger share of the frame (a tie goes to the first of `ROLES`), `both` when any millisecond is
covered by the two roles, and empty for a frame that is not speech. The `collar` column marks the frames within
`COLLAR_MS` of a turn boundary, for the second scoring pass; the labels themselves carry no mask.

The audio is AAC-LC 8 kHz mono in m4a with one edit list, which ffmpeg applies, so there is no priming offset to
correct. The alignment of the decode against the RTTM labels was measured on three recordings (energy against label
correlation in 10 ms steps): the best lags were +10, +30 and +10 ms (positive: the audio is later than the labels), mean
+17 ms, within the error of the estimate (a resolution of about 30 ms); with the edit list ignored the peak moves to
+140 ms. The decode has `(nb_frames - 1) * 1024` samples, up to about 600 samples (75 ms) more than the container
duration; that tail lies after the last turn and is label 0.

The decoded audio is upsampled by the one OpenVAD interpolator, advanced by its group delay so the labels line up. That
delay is the system's latency and is recorded once as `resampler_delay_ms`.

`simsamu-8k-native` holds the decode at its own rate, cut from the prepared `simsamu`: the interpolator copies its
input, so every second sample from the first is the decode bit for bit, up to the zero tail (the last 16 samples, 2 ms).
"""

import hashlib
import re
import subprocess
from pathlib import Path

import numpy as np
import polars as pl

from openvad_bench.conditions import NATIVE_RATE, RESAMPLER_DELAY_MS, openvad_rs_version, read_base, taps_sha256
from openvad_bench.datasets import INTERPOLATE_2X, RESAMPLER_DELAY_KEY, UPSAMPLING_KEY
from openvad_bench.derived import FILLED, Built, build
from openvad_bench.paths import prepared_dir
from openvad_bench_driver.digest import file_sha256
from openvad_rs import GROUP_DELAY_16K, interpolate_2x
from openvad_train.dataset.labels import FRAME_MS, SAMPLES_PER_MS, rasterise
from openvad_train.raw import raw_digest, raw_dir


DATASET = "simsamu"
NATIVE_DATASET = "simsamu-8k-native"
ROLES = ("caller", "regulator")  # the order of a tie; the strata are these and "both"
BOTH = "both"
COLLAR_MS = 250
DECODE_ARGS = ("-ac", "1", "-ar", "8000", "-f", "f32le")
REGULATOR = "medecin"
CALLER = re.compile(r"patient(_[0-9]+)?")
FFMPEG_KEY = "ffmpeg_version"  # the manifest's key-value metadata, beside UPSAMPLING_KEY and RESAMPLER_DELAY_KEY
RTTM_FIELDS = 10


def read_turns(rttm_text: str) -> list[tuple[int, int, str]]:
    """The turns of an RTTM as `(start_ms, end_ms, label)`, in file order.

    The label is the RTTM speaker field, which is the role.

    A row that is not a `SPEAKER` row of `RTTM_FIELDS` fields with a number as start and duration is a `ValueError`
    with its line (a blank line counts).
    """
    turns = []
    for number, line in enumerate(rttm_text.splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != RTTM_FIELDS:
            raise ValueError(f"line {number}: {len(fields)} fields, expected {RTTM_FIELDS}: {line!r}")
        if fields[0] != "SPEAKER":
            raise ValueError(f"line {number}: the type is {fields[0]!r}, expected 'SPEAKER'")
        try:
            start_s, duration_s = float(fields[3]), float(fields[4])
            start, end = (round(t * 1000) for t in (start_s, start_s + duration_s))  # the end is rounded once
        except ValueError:
            raise ValueError(f"line {number}: the start or duration is not a number: {line!r}") from None
        if start_s < 0 or duration_s < 0:
            raise ValueError(f"line {number}: a negative start or duration: {line!r}")
        turns.append((start, end, fields[7]))
    return turns


def turns_by_role(recording: str, turns: list[tuple[int, int, str]]) -> dict[str, list[tuple[int, int]]]:
    """The `(start_ms, end_ms)` turns of every role in `ROLES`, by the RTTM label; any other label is a `ValueError`."""
    by_role: dict[str, list[tuple[int, int]]] = {role: [] for role in ROLES}
    for start, end, label in turns:
        if label == REGULATOR:
            by_role["regulator"].append((start, end))
        elif CALLER.fullmatch(label):
            by_role["caller"].append((start, end))
        else:
            raise ValueError(f"{recording}: the RTTM label {label!r} is not {REGULATOR!r}, 'patient' or 'patient_<N>'")
    return by_role


def frame_roles(turns: dict[str, list[tuple[int, int]]], n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """`(labels, roles)` of the 10 ms frames of `n_samples` 16 kHz samples, from the turns of each role in `ROLES`.

    The labels are uint8, 0 or 1 (never 2): the union of the turns through `rasterise`. The roles are strings, empty for
    a frame that is not speech. Per millisecond, so a handover inside a frame goes to the larger share.
    """
    if unknown := sorted(set(turns) - set(ROLES)):
        raise ValueError(f"unknown roles {unknown}, expected {ROLES}")
    labels = rasterise([span for spans in turns.values() for span in spans], [], n_samples)
    n_frames = len(labels)
    n_ms = n_frames * FRAME_MS
    real_ms = min(-(-n_samples // SAMPLES_PER_MS), n_ms)  # the milliseconds that hold audio
    covered = np.zeros((len(ROLES), n_ms), dtype=bool)
    for i, role in enumerate(ROLES):
        for start, end in turns.get(role, []):
            lo, hi = (min(max(t, 0), real_ms) for t in (start, end))
            covered[i, lo:hi] = True
    share = covered.reshape(len(ROLES), n_frames, FRAME_MS).sum(axis=2)
    overlap = (covered.sum(axis=0) > 1).reshape(n_frames, FRAME_MS).any(axis=1)
    roles = np.where(overlap, BOTH, np.array(ROLES)[share.argmax(axis=0)])  # argmax: the first wins a tie
    return labels, np.where(labels == 1, roles, "")


def collar_frames(turns: dict[str, list[tuple[int, int]]], n_samples: int) -> np.ndarray:
    """True for the frames that a `COLLAR_MS` interval around any turn start or end touches."""
    edges = [edge for spans in turns.values() for span in spans for edge in span]
    return rasterise([], [(edge - COLLAR_MS, edge + COLLAR_MS) for edge in edges], n_samples) == 2


def decode_8k(path: Path) -> np.ndarray:
    """`path` as float32 mono at 8 kHz (ffmpeg downmixes and resamples)."""
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path), *DECODE_ARGS, "pipe:1"]
    out = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(out, dtype="<f4").astype(np.float32)  # a copy: aligned, writable and native-endian


def to_16k(audio_8k: np.ndarray) -> np.ndarray:
    """`audio_8k` through the interpolator, advanced by its group delay: twice the length, aligned to the labels."""
    up = interpolate_2x(np.ascontiguousarray(audio_8k, np.float32))
    out = np.zeros_like(up)  # the tail, and everything for audio not longer than the delay, is zero
    out[: max(len(up) - GROUP_DELAY_16K, 0)] = up[GROUP_DELAY_16K:]
    return out


def ffmpeg_version() -> str:
    """The first line of `ffmpeg -version`."""
    return subprocess.run(["ffmpeg", "-version"], check=True, capture_output=True, text=True).stdout.splitlines()[0]


def source_digest() -> str:
    """SHA-256 hex over the fetched tree, the ffmpeg version, the decode arguments, the openvad-rs version and the taps.

    The taps are the interpolator's coefficients: a rebuilt wheel with other taps changes the audio without changing
    its version (as in `conditions.condition_digest`).

    The digest covers the audio only. To apply a changed label rule, delete the prepared directory and prepare again
    (`derived.build` returns before writing labels when a manifest exists); the run ids hold, because the labels are not
    part of the manifest bytes.
    """
    lines = [raw_digest(raw_dir(DATASET)), ffmpeg_version(), " ".join(DECODE_ARGS), openvad_rs_version()]
    text = "\n".join([*lines, f"taps={taps_sha256()}"])
    return hashlib.sha256(text.encode()).hexdigest()


def _make(job: tuple[str, str, dict[str, list[tuple[int, int]]]]) -> Built:
    """Decode and upsample one recording and label its frames; module level for the pool."""
    recording, path, turns = job
    audio = to_16k(decode_8k(Path(path)))
    labels, roles = frame_roles(turns, len(audio))
    file_id = f"{DATASET}/{recording}"
    return Built(
        audio=audio,
        record={
            "file_id": file_id,
            "n_frames": len(labels),
            "unit": f"{DATASET}:{recording}",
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
            "stratum": roles.tolist(),
            "collar": collar_frames(turns, len(audio)).tolist(),
        },
    )


def _cut(row: dict) -> Built:
    """One base file at 8 kHz; module level for the pool.

    The copies of the decode sit at the even indices, because `to_16k` advances by an odd 33 samples (a condition render
    by 66, so `conditions` cuts from index 1).
    """
    record = {k: v for k, v in row.items() if k not in FILLED}
    return Built(audio=read_base(DATASET, row)[::2].copy(), record=record)  # the labels are copied, not made


def prepare_native(workers: int) -> None:
    """Build `simsamu-8k-native` from the cached audio of the prepared `simsamu`: nothing is decoded or resampled."""
    base = prepared_dir(DATASET)
    manifest = base / "manifest.parquet"
    if not manifest.is_file():
        raise FileNotFoundError(f"{manifest} is missing: run `just bench-prepare {DATASET}` first")
    labels = base / "labels.parquet"
    # the labels too: a changed label rule leaves the manifest as it was, and the two rates must share their labels
    sources = f"base_manifest={file_sha256(manifest)}\nbase_labels={file_sha256(labels)}\nnative_offset=0"
    build(
        NATIVE_DATASET,
        hashlib.sha256(sources.encode()).hexdigest(),
        pl.read_parquet(manifest).sort("file_id").to_dicts(),
        _cut,
        workers,
        labels_from=labels,
        rate=NATIVE_RATE,
    )


def prepare(dataset: str, workers: int) -> None:
    """Build `simsamu` from the fetched tree: one unit per recording that has audio.

    `simsamu-8k-native` is built from the prepared `simsamu` instead (`prepare_native`).

    Every recording's turns and roles are resolved here, before `build` decodes anything, so an RTTM that does not fit
    stops the run with nothing written.
    """
    if dataset == NATIVE_DATASET:
        prepare_native(workers)
        return
    if dataset != DATASET:
        raise ValueError(f"{dataset!r} is not {DATASET!r}")
    raw = raw_dir(DATASET)
    recordings = sorted({path.parent.name for path in raw.glob("*/*.m4a")})
    if not recordings:
        raise FileNotFoundError(f"no recording below {raw}: run `just fetch simsamu`")
    items = []
    for recording in recordings:
        audio, rttm = (raw / recording / f"{recording}.{suffix}" for suffix in ("m4a", "rttm"))
        for path in (audio, rttm):
            if not path.is_file():
                raise FileNotFoundError(f"{path} is missing: run `just fetch simsamu`")
        try:
            turns = read_turns(rttm.read_text())
        except ValueError as error:
            raise ValueError(f"{rttm}: {error}") from None
        items.append((recording, str(audio), turns_by_role(recording, turns)))
    build(
        DATASET,
        source_digest(),
        items,
        _make,
        workers,
        metadata={
            FFMPEG_KEY: ffmpeg_version(),
            UPSAMPLING_KEY: INTERPOLATE_2X,
            RESAMPLER_DELAY_KEY: repr(RESAMPLER_DELAY_MS),
        },
    )
