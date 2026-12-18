# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Stage `verify`: check the published files and read every pointer back, failing on any that does not resolve.

It only checks: it changes no file, and a failure names the command that repairs it.
"""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, ThreadPoolExecutor, wait
from dataclasses import dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl
import soundfile as sf

from openvad_train.dataset.audio import SHORTFALL_LIMIT, _read_stored, load_audio
from openvad_train.dataset.config import (
    ACROSS_LANGUAGES_SOURCES,
    CONFIGS,
    TIER_SOURCES,
    TIERS,
    BuildConfig,
    add_source_argument,
    dataset_root,
    resolve_sources,
    work_dir,
)
from openvad_train.dataset.labels import frame_count
from openvad_train.dataset.parquet_io import read_parquet
from openvad_train.dataset.plan import NOISE_SET_OF
from openvad_train.dataset.publish import (
    _SOURCE_FILE,
    INDEX_COLUMNS,
    SPLITS,
    TALKER_COLUMNS,
    taken_talkers,
    talker_column,
)
from openvad_train.raw import (
    CHUNK,
    cache_dir,
    data_dir,
    raw_digest,
    raw_dir,
    read_manifest,
    take_share_lock,
)


# Rows per source of as-is files decoded in full (rate and label length); every as-is pointer is only checked to exist.
_AS_IS_SAMPLE = 200
# Problems of one kind that are listed (its count is always shown), so a kind with many cannot hide another.
_MAX_PER_KIND = 5
# At most this many processes read tars (and threads check as-is files) at once, fewer on a smaller machine; the work
# is reads from the share and FLAC decoding, so more than the cores gains nothing.
_MAX_WORKERS = 16
# Tars queued per process, so that none waits for its rows; each queued tar holds only the rows of that tar.
_QUEUED_PER_WORKER = 2
# As-is paths one thread checks for existence at a time: one future per path would hold millions of them.
_PATHS_PER_THREAD = 1024
# The size of a tar block: a member's header is the block before its data.
_TAR_BLOCK = 512
# What of a row's talker reads comes from the plan: `construct` changes none of it.
_PLANNED_TALKER_COLUMNS = ("condition", "segments", "noise_source_ids", "noise_offsets", "talker_spares")
# What verify reads from a source manifest, besides its per-split `samples`.
_MANIFEST_KEYS = ("state", "raw_sources", "licences", "samples", "complete_tiers")
# What the sample hours of a tier cell may differ by from `tiers.json`, which rounds them to 0.001 h.
_HOURS_TOLERANCE = 0.001
# What the hours check reads of a row.
_HOUR_COLUMNS = ("language", "split", "duration", *(f"in_{tier}" for tier in TIERS))


class VerifyError(Exception):
    """The published set would not load as described; the message lists what failed, `problems` has all of it, and
    `groups` has them by kind (`kinds` is the kind of each problem, in the same order; none puts all in one kind).
    `notes` are what verify found and does not count as a problem.
    """

    def __init__(
        self, message: str, problems: Sequence[str] = (), kinds: Sequence[str] = (), notes: Sequence[str] = ()
    ):
        super().__init__(message)
        self.problems = list(problems) or [message]
        self.groups: dict[str, list[str]] = {}
        for kind, problem in zip(kinds or ["problems"] * len(self.problems), self.problems, strict=True):
            self.groups.setdefault(kind, []).append(problem)
        self.notes = list(notes)


def listing(groups: dict[str, list[str]]) -> list[tuple[str, list[str]]]:
    """Per kind, `<kind>: <count>` and its first `_MAX_PER_KIND` problems, then `... and <n> more` if it has more."""
    return [
        (
            f"{kind}: {len(texts)}",
            texts[:_MAX_PER_KIND]
            + ([f"... and {len(texts) - _MAX_PER_KIND} more"] if len(texts) > _MAX_PER_KIND else []),
        )
        for kind, texts in groups.items()
    ]


class _Problems:
    """What the checks found, each with its kind, in the order found. `of(source)` is the same list, with the source
    put in front of the kind of what is added through it, so two sources never share a kind.
    """

    def __init__(self, source: str | None = None, found: list[tuple[str, str]] | None = None):
        self._source = source
        self._found: list[tuple[str, str]] = [] if found is None else found

    def of(self, source: str) -> "_Problems":
        return _Problems(source, self._found)

    def add(self, kind: str, text: str) -> None:
        self._found.append((kind if self._source is None else f"{self._source}: {kind}", text))

    def extend(self, kind: str, texts: Iterable[str]) -> None:
        for text in texts:
            self.add(kind, text)

    def __len__(self) -> int:
        return len(self._found)

    @property
    def kinds(self) -> list[str]:
        return [kind for kind, _ in self._found]

    @property
    def texts(self) -> list[str]:
        return [text for _, text in self._found]

    def groups(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = {}
        for kind, text in self._found:
            groups.setdefault(kind, []).append(text)
        return groups


@dataclass(frozen=True)
class VerifyReport:
    # Per source: `complete` or `interim`, as its manifest says.
    state: dict[str, str]
    # Per split, over the verified sources.
    samples: dict[str, int]
    tars_hashed: int
    constructed_decoded: int
    as_is_decoded: int
    # Per source and split: samples, mean `speech_ratio` column, mean speech share of the labels, condition shares.
    groups: list[dict]
    # Sources with no speaker ID in any row: their speaker disjointness cannot be checked (ADR 0018).
    speakers_unchecked: list[str]
    # What verify found and does not count as a problem: cross-language IDs shared by validation and test
    # (Common Voice and MLS).
    notes: list[str]


def _fragment_of(root: Path, work: Path, tar: Path) -> Path:
    return work / "fragments" / tar.relative_to(root / "data").with_suffix(".parquet")


def _workers(n: int) -> int:
    return max(1, min(os.cpu_count() or 1, _MAX_WORKERS, n))


def _labels_problem(sample_id: str, duration: float, n_decoded: int, n_labels: int) -> str | None:
    """What is wrong with the `n_labels` of a row of `duration` s whose audio decodes to `n_decoded` samples. `publish`
    counts labels from the length the row asks for (the plan's `total_n`), not from the decoded one, which an as-is
    chunk may fall short of by under `SHORTFALL_LIMIT` samples; so the count is taken from the same length here.
    """
    n = round(duration * 16000)
    if n - n_decoded >= SHORTFALL_LIMIT:
        return f"{sample_id}: {n_decoded} samples decoded of {n}"
    if frame_count(n) != n_labels:
        return f"{sample_id}: {n_decoded} samples and {n_labels} labels"
    return None


def _constructed_problem(row: dict, decode: Callable[[], np.ndarray]) -> str | None:
    """What is wrong with one constructed row, whose audio `decode` returns, against its duration and labels."""
    try:
        audio = decode()
    except Exception as e:
        return f"{row['sample_id']}: {type(e).__name__}: {e}"
    if len(audio) != round(row["duration"] * 16000):
        return f"{row['sample_id']}: {len(audio)} samples for a duration of {row['duration']} s"
    return _labels_problem(row["sample_id"], row["duration"], len(audio), row["n_labels"])


def _from_payload(path: Path, m: dict, payload: bytes) -> np.ndarray:
    """Audio of the `flac_tar` pointer `m`, whose bytes are `payload`: what `load_audio` does after its read."""
    if len(payload) != m["byte_length"]:
        raise ValueError(f"{path}: read {len(payload)} of {m['byte_length']} bytes at {m['byte_offset']}")
    return _read_stored(payload)


def _scan_tar(data: Path, name: str, members: list[dict]) -> tuple[str, dict[int, str]]:
    """Read one tar once, hashing it while each of its `members` (the rows pointing into it) is decoded from the same
    bytes. Returns the verdict on the tar, `missing` (the tar or its sidecar is not there, nothing is read), `differs`
    (its sha256 is not its sidecar's) or `ok`, and the problem of each member that has one, by its `i`. It runs in a
    worker process: it takes no lock and changes no file.
    """
    tar = data / name
    sidecar = tar.with_name(tar.name + ".sha256")
    if not tar.is_file() or not sidecar.is_file():
        return "missing", {}
    plain: list[dict] = []
    odd: list[dict] = []
    for m in members:
        ok = all(isinstance(m[k], int) and m[k] >= 0 for k in ("byte_offset", "byte_length"))
        (plain if ok else odd).append(m)
    problems: dict[int, str] = {}
    digest = hashlib.sha256()
    with tar.open("rb") as f:
        # The tar from byte `start` on, as far as it has been read and hashed; offsets only grow, so a member never
        # starts before it.
        window, start = bytearray(), 0
        for m in sorted(plain, key=lambda m: m["byte_offset"]):
            low, high = m["byte_offset"], m["byte_offset"] + m["byte_length"]
            while start + len(window) < high and (chunk := f.read(CHUNK)):
                digest.update(chunk)
                window += chunk
            # Keep the header block before the member: it names the sample the bytes belong to.
            drop = max(0, min(low - _TAR_BLOCK, start + len(window)) - start)
            del window[:drop]
            start += drop
            payload = bytes(window[low - start : high - start])
            member = bytes(window[max(0, low - _TAR_BLOCK - start) : low - start][:100]).partition(b"\0")[0]
            expected = f"{m['sample_id']}.flac".encode("ascii", "replace")[:100]
            if low < _TAR_BLOCK or member != expected:
                problems[m["i"]] = (
                    f"{m['sample_id']}: the tar member at byte {low} is named {member.decode(errors='replace')!r}, "
                    f"not {expected.decode()!r}"
                )
            elif (problem := _constructed_problem(m, partial(_from_payload, tar, m, payload))) is not None:
                problems[m["i"]] = problem
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    # A pointer that is not a pair of non-negative integers is left to `load_audio`, which says what is wrong with it.
    for m in odd:
        if (problem := _constructed_problem(m, partial(load_audio, m, data))) is not None:
            problems[m["i"]] = problem
    return ("ok" if digest.hexdigest() == sidecar.read_text().split()[0] else "differs"), problems


def _unreadable(e: Exception) -> tuple[str, dict[int, str]]:
    return f"unreadable: {type(e).__name__}: {e}", {}


def _scanned(scan: Callable[[], tuple[str, dict[int, str]]]) -> tuple[str, dict[int, str]]:
    """The result of `scan`, or for one that raises (a tar nobody may read, an empty sidecar, a worker that died) the
    verdict `unreadable: <error>`: one tar that cannot be read is one problem and the others go on. A pool that
    takes no more tars (`submit` raises once a worker has died) gives the same verdict to each tar it cannot take.
    """
    try:
        return scan()
    except Exception as e:
        return _unreadable(e)


def _scan_tars(data: Path, n: int, tars: Iterator[tuple[str, list[dict]]]) -> dict[str, tuple[str, dict[int, str]]]:
    """`_scan_tar` of each of the `n` `tars` (name and members), over a process pool; with one worker, in this
    process. `tars` is read as the workers take them, so only the tars queued hold their rows.
    """
    if (workers := _workers(n)) == 1:
        return {name: _scanned(partial(_scan_tar, data, name, members)) for name, members in tars}
    scans: dict[str, tuple[str, dict[int, str]]] = {}
    running: dict[Future, str] = {}
    # Spawn, because Polars' thread pool does not survive a fork.
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for name, members in tars:
            if len(running) >= workers * _QUEUED_PER_WORKER:
                for future in wait(running, return_when=FIRST_COMPLETED).done:
                    scans[running.pop(future)] = _scanned(future.result)
            try:
                running[pool.submit(_scan_tar, data, name, members)] = name
            except Exception as e:
                scans[name] = _unreadable(e)
        for future in wait(running).done:
            scans[running[future]] = _scanned(future.result)
    return scans


def _check_constructed(root: Path, work: Path, constructed: pl.DataFrame, problems: _Problems) -> tuple[int, int]:
    """Every tar the constructed rows point into, read once: its sha256 against its sidecar, and every row decoded
    from those bytes against its duration and labels. Nothing is deleted: a same-size copy with one flipped byte reads
    as a finished shard to `construct`, so the problem names the fragment whose removal makes it rebuild the shard.
    The rows of a tar that cannot be trusted are not reported. Returns the tars and the rows checked.
    """
    # The rows of a tar are a slice of one frame without the labels, and only its slice goes to its worker.
    indexed = constructed.with_row_index("i")
    pointing = (
        indexed.filter(pl.col("audio_format") == "flac_tar")
        .select(
            "i",
            "sample_id",
            "duration",
            pl.col("labels").list.len().alias("n_labels"),
            "audio_format",
            "audio_filepath",
            "byte_offset",
            "byte_length",
        )
        .sort("audio_filepath", maintain_order=True)
    )
    tars = pointing.group_by("audio_filepath", maintain_order=True).len()
    names, sizes = tars["audio_filepath"].to_list(), tars["len"].to_list()
    first = (tars["len"].cum_sum() - tars["len"]).to_list()
    scans = _scan_tars(
        data_dir(),
        len(names),
        ((n, pointing.slice(at, size).to_dicts()) for n, at, size in zip(names, first, sizes, strict=True)),
    )
    found: dict[int, str] = {}
    n_decoded = 0
    for name, size in zip(names, sizes, strict=True):
        verdict, member_problems = scans[name]
        if verdict == "missing":
            problems.add("tar or sha256 sidecar missing", f"{name}: the tar or its sha256 sidecar is missing")
        elif verdict == "differs":
            fragment = _fragment_of(root, work, data_dir() / name)
            problems.add(
                "tar differs from its sha256 sidecar",
                f"{name}: sha256 differs from its sidecar; delete {fragment} and rerun construct",
            )
        elif verdict != "ok":
            problems.add("tar unreadable", f"{name}: {verdict}")
        else:
            found |= member_problems
            n_decoded += size
    # Rows that point into no tar (none is built so) go through `load_audio`, which names an unknown format.
    for row in indexed.filter(pl.col("audio_format") != "flac_tar").iter_rows(named=True):
        n_decoded += 1
        if problem := _constructed_problem(row | {"n_labels": len(row["labels"])}, partial(load_audio, row)):
            found[row["i"]] = problem
    problems.extend("constructed row fails its decode, length or labels", (found[i] for i in sorted(found)))
    return len(names), n_decoded


def _check_as_is(rows: pl.DataFrame, problems: _Problems) -> int:
    """Every as-is path exists; a seeded sample of each source is decoded, at 16 kHz, with a label for each frame."""
    data = data_dir()

    def missing(paths: list[str]) -> list[str]:
        return [path for path in paths if not (data / path).exists()]

    def problem_of(absent: set[str], row: dict) -> str | None:
        if row["audio_filepath"] in absent:
            return None
        try:
            if row["audio_format"] == "file" and (rate := sf.info(data / row["audio_filepath"]).samplerate) != 16000:
                return f"{row['sample_id']}: raw file is {rate} Hz, not 16 kHz"
            audio = load_audio(row)
        except Exception as e:
            return f"{row['sample_id']}: {type(e).__name__}: {e}"
        return _labels_problem(row["sample_id"], row["duration"], len(audio), len(row["labels"]))

    paths = rows["audio_filepath"].unique().sort().to_list()
    # Per source: a single sample over all of them would miss a small source, and nothing else checks its files.
    sample = pl.concat([g.sample(min(_AS_IS_SAMPLE, g.height), seed=0) for g in rows.partition_by("source")])
    # Threads: a stat or a decode mostly waits for the share or for ffmpeg.
    with ThreadPoolExecutor(_workers(len(paths))) as pool:
        chunks = [paths[i : i + _PATHS_PER_THREAD] for i in range(0, len(paths), _PATHS_PER_THREAD)]
        absent = {path for found in pool.map(missing, chunks) for path in found}
        problems.extend(
            "as-is file missing",
            (f"{path}: an as-is row points at a file that does not exist" for path in sorted(absent)),
        )
        problems.extend(
            "as-is row fails its rate, decode or labels",
            (p for p in pool.map(partial(problem_of, absent), sample.iter_rows(named=True)) if p is not None),
        )
    return sample.height


def _check_index(source: str, rows: pl.DataFrame, index: pl.DataFrame, problems: _Problems) -> None:
    if index["sample_id"].n_unique() != index.height:
        problems.add("index repeats a sample id", f"{source}-index.parquet repeats a sample id")
    if rows["sample_id"].n_unique() != rows.height:
        problems.add(
            "sample id in more than one split", f"{source}: a sample id is in more than one split, or twice in one"
        )
    if not rows.select(INDEX_COLUMNS).sort("sample_id").equals(index.select(INDEX_COLUMNS).sort("sample_id")):
        problems.add(
            "index and split files disagree",
            f"{source}-index.parquet and the split files disagree on a sample, its split, tier, source or pointer",
        )


def _check_speakers(rows: pl.DataFrame, problems: _Problems) -> tuple[list[str], list[str]]:
    """No speaker is in two splits (ADR 0018): a speaker is a source, a language and a speaker ID, so the same ID in
    another language is another speaker. A source in `ACROSS_LANGUAGES_SOURCES` is also checked as its adapter builds
    it: a train speaker is a problem if the ID is in validation or test in any language, and an ID in validation and
    test of two languages is a note with its count (the official dev and test are per locale: owner decision). The
    same ID in validation and test of one language is a problem (`zh-HK` and `yue` are both `yue`: owner decision).
    Verify checks each source on its own, so the rule that LibriSpeech, LibriVAD and VOiCES count as one dataset
    (ADR 0018) is not verified; the adapters keep it (the VOiCES splits follow the LibriSpeech sets,
    `sources/voices/adapter.py`). Returns the sources with no speaker ID in any row, and the notes.
    """
    known = rows.filter(pl.col("speaker").is_not_null())
    across_source = pl.col("source").is_in(ACROSS_LANGUAGES_SOURCES)
    # Train of an `ACROSS_LANGUAGES_SOURCES` source is checked below, over every language.
    shared = (
        known.filter(~(across_source & (pl.col("split") == "train")))
        .group_by("source", "language", "speaker")
        .agg(splits=pl.col("split").n_unique())
        .filter(pl.col("splits") > 1)
        .sort("source", "language", "speaker")
    )
    problems.extend(
        "speaker in more than one split",
        (
            f"{r['source']} {r['language']}: speaker {r['speaker']!r} is in {r['splits']} splits"
            for r in shared.iter_rows(named=True)
        ),
    )
    across = (
        known.filter(across_source)
        .group_by("source", "speaker")
        .agg(
            train=(pl.col("split") == "train").any(),
            held=pl.col("split").filter(pl.col("split") != "train").unique().sort(),
        )
        .sort("source", "speaker")
    )
    problems.extend(
        "train speaker also in validation or test",
        (
            f"{r['source']}: speaker {r['speaker']!r} is in train and in {' and '.join(r['held'])}"
            for r in across.filter(pl.col("train") & (pl.col("held").list.len() > 0)).iter_rows(named=True)
        ),
    )
    # The IDs in validation and test that are not already a problem of one language.
    two_languages = across.filter(pl.col("held").list.len() == 2).join(
        shared.select("source", "speaker").unique(), on=["source", "speaker"], how="anti"
    )
    notes = [
        f"{source}: same ID in two languages across validation and test: {n}"
        for source, n in two_languages.group_by("source", maintain_order=True).len().iter_rows()
    ]
    return sorted(set(rows["source"]) - set(known["source"])), notes


def _all_rir_ids(rows: pl.DataFrame) -> list[str]:
    segment_rirs = (
        rows.select(segment="segments")
        .explode("segment")
        .drop_nulls("segment")
        .select(key=pl.col("segment").struct.field("rir_id"))
        .drop_nulls("key")["key"]
        .to_list()
    )
    return rows["rir_id"].drop_nulls().to_list() + segment_rirs


def _rooms(rir_ids: list[str]) -> dict[str, str]:
    """The room of each RIR (path under the data root) from `index.tsv` of the RIR tree, as `RirPool` reads it, or {}
    for no `rir_ids` or a tree with no index: the check then compares RIR files, not rooms.
    """
    index = raw_dir("rirs") / "index.tsv"
    if not rir_ids or not index.is_file():
        return {}
    prefix = index.parent.relative_to(data_dir()).as_posix()
    return {
        f"{prefix}/{path}": room for path, room in (line.split("\t") for line in index.read_text().splitlines()[1:])
    }


def _check_pools_by_split(rows: pl.DataFrame, rooms: dict[str, str], problems: _Problems) -> None:
    """What the splits may not share (ADR 0018, spec "Acoustic mix"): a RIR room, a DEMAND scene, a WHAM! folder and a
    reserved talker's file are each in the rows of one split. MUSAN is shared by all splits on purpose and is not
    checked. `rooms` maps a RIR path to its room; a RIR it lacks counts as its own room.
    """
    segment_rirs = (
        rows.select("split", segment="segments")
        .explode("segment")
        .drop_nulls("segment")
        .select("split", key=pl.col("segment").struct.field("rir_id"))
    )
    noise = (
        rows.filter(pl.col("condition").is_in(list(NOISE_SET_OF)))
        .select("split", path=pl.col("noise_source_ids"))
        .explode("path")
        .drop_nulls()
        .with_columns(parts=pl.col("path").str.split("#").list.first().str.split("/"))
    )
    pool = pl.col("parts").list.get(2, null_on_oob=True)
    talkers = rows.select("split").with_columns(talker_column(rows)).explode("talker")
    found = {
        "RIR room": pl.concat([rows.select("split", key="rir_id"), segment_rirs]).drop_nulls("key"),
        "DEMAND scene": noise.filter(pool == "demand").select(
            "split", key=pl.col("parts").list.get(3, null_on_oob=True)
        ),
        "WHAM! folder": noise.filter(pool == "wham").select("split", key=pl.col("parts").list.get(4, null_on_oob=True)),
        "talker file": talkers.select("split", key="talker"),
    }
    for kind, frame in found.items():
        pairs = frame.drop_nulls().unique()
        if kind == "RIR room":
            pairs = pairs.with_columns(
                key=pl.col("key").map_elements(lambda r: rooms.get(r, r), return_dtype=pl.String)
            ).unique()
        shared = (
            pairs.group_by("key").agg(splits=pl.col("split").sort()).filter(pl.col("splits").list.len() > 1).sort("key")
        )
        problems.extend(
            f"{kind} in more than one split",
            (f"{r['key']}: in {' and '.join(r['splits'])}" for r in shared.iter_rows(named=True)),
        )


def _check_talker_reads(cfg: BuildConfig, source: str, constructed: pl.DataFrame, problems: _Problems) -> None:
    """The talker reads of each constructed row, primaries and spares, are the plan's, and `talker_used` names one of
    them for each read (spec "Spare talker reads").
    """
    if constructed.is_empty():
        return
    plan = work_dir(cfg) / "plan" / f"{source}.parquet"
    columns = ["sample_id", *_PLANNED_TALKER_COLUMNS]
    ids = constructed["sample_id"].implode()
    planned = asyncio.run(read_parquet(plan, columns, pl.col("sample_id").is_in(ids)))
    differs = pl.any_horizontal(pl.col(c).ne_missing(pl.col(f"{c}_planned")) for c in _PLANNED_TALKER_COLUMNS)
    both = constructed.join(planned, on="sample_id", how="left", suffix="_planned", maintain_order="left")
    problems.extend(
        "talker reads differ from the plan's",
        (
            f"{sample_id}: its talker reads are not the plan's: run construct and publish again"
            for sample_id in both.filter(differs)["sample_id"]
        ),
    )
    for row in constructed.select("sample_id", *TALKER_COLUMNS).iter_rows(named=True):
        n_reads, used = len(taken_talkers(row)), row["talker_used"]
        counts = [len(spares) for spares in row["talker_spares"] or []] or [0] * n_reads
        # Not strict: `talker_spares` of another length differs from the plan's, which is reported above.
        if (
            used is None
            or len(used) != n_reads
            or not all(0 <= k <= count for k, count in zip(used, counts, strict=False))
        ):
            problems.add(
                "talker_used names no planned read",
                f"{row['sample_id']}: talker_used {used} does not name a planned read for each of its {n_reads} "
                "talker reads",
            )


def _check_speech_ratio(rows: pl.DataFrame, problems: _Problems) -> None:
    """`speech_ratio` is a share, and a row whose words cover none of it has no speech label. Nothing finer follows from
    the published columns: the labels come from the word union at the row's gap rule, shifted by the codec's delay and
    with the masked frames set to 2, none of which (nor the words) is published.
    """
    ratio = pl.col("speech_ratio")
    outside = ~ratio.is_between(0, 1) | ratio.is_null()
    problems.extend(
        "speech ratio outside 0 to 1",
        (
            f"{r['sample_id']}: speech ratio {r['speech_ratio']} outside 0 to 1"
            for r in rows.filter(outside).iter_rows(named=True)
        ),
    )
    speechless = rows.filter((ratio == 0) & pl.col("labels").list.contains(1))
    problems.extend(
        "speech label in a row with no speech",
        (f"{sample_id}: speech ratio 0.0 and a speech label" for sample_id in speechless["sample_id"]),
    )


def _summarise(rows: pl.DataFrame) -> list[dict]:
    speech_share = pl.col("labels").list.eval((pl.element() == 1).cast(pl.Float64)).list.mean()
    groups = (
        rows.group_by("source", "split")
        .agg(samples=pl.len(), speech_ratio=pl.col("speech_ratio").mean(), label_speech_ratio=speech_share.mean())
        .sort("source", "split")
    )
    shares = (
        rows.group_by("source", "split", "condition")
        .len()
        .with_columns(share=pl.col("len") / pl.col("len").sum().over("source", "split"))
    )
    return [
        g
        | {
            "condition_shares": dict(
                shares.filter((pl.col("source") == g["source"]) & (pl.col("split") == g["split"]))
                .sort("condition")
                .select("condition", "share")
                .iter_rows()
            )
        }
        for g in groups.iter_rows(named=True)
    ]


@dataclass(frozen=True)
class _Checked:
    """What `_check_source` found out about one source."""

    state: str
    samples: dict[str, int]
    tars: int
    constructed: int
    as_is: int
    groups: list[dict]
    speakers_unchecked: list[str]
    notes: list[str]


def _read_manifests(root: Path, sources: Sequence[str], problems: _Problems) -> dict[str, dict]:
    """`manifests/<source>.json` of each source, read once. One that cannot be read, is not an object or lacks a key is
    a problem and is left out.
    """
    manifests = {}
    for source in sources:
        try:
            manifest = json.loads((root / "manifests" / f"{source}.json").read_text())
        except (OSError, ValueError) as e:
            problems.of(source).add(
                "source manifest unreadable", f"manifests/{source}.json is unreadable ({e}): run publish again"
            )
            continue
        if not isinstance(manifest, dict):
            problems.of(source).add(
                "source manifest not an object", f"manifests/{source}.json is not a JSON object: run publish again"
            )
            continue
        # A KeyError would end the run and hide the other sources.
        lacking = [k for k in _MANIFEST_KEYS if k not in manifest]
        lacking += [f"samples.{split}" for split in SPLITS if split not in manifest.get("samples", {})]
        if lacking:
            problems.of(source).add(
                "source manifest lacks keys", f"manifests/{source}.json lacks {', '.join(lacking)}: run publish again"
            )
        else:
            manifests[source] = manifest
    return manifests


def _check_tiers(
    source: str,
    frames: dict[str, pl.DataFrame],
    index: pl.DataFrame,
    problems: _Problems,
    tiers_report: dict | None = None,
) -> bool:
    """`in_small` and `in_medium` (ADR 0028 and ADR 0029), as far as published rows can show them: never null, in a
    split file or in the index; no row in Small without being in Medium; an English tier row only in a source of
    `TIER_SOURCES`; and, with `tiers_report` (`plan/tiers.json`), no tier row in a language it leaves out. `plan` sets
    the flags per sample from the sizes of the whole build, which no published row carries, so the choice of rows is not
    checked here (the tests of `tiers.select_tiers` cover it; `_check_tier_hours` compares the hours chosen). False if
    a flag is unset, so no later check can read the flags.
    """
    files = {f"{source}-{name}.parquet": frame for name, frame in (*frames.items(), ("index", index))}
    unset = [
        f"{name} has rows without {column}: run plan and publish again"
        for name, frame in files.items()
        for column in ("in_small", "in_medium")
        if column not in frame.columns or frame[column].null_count()
    ]
    problems.extend("rows without in_small or in_medium", unset)
    if unset:
        return False  # a null is neither true nor false in the checks below
    rows = pl.concat(frames.values())
    if (found := rows.filter(pl.col("in_small") & ~pl.col("in_medium"))).height:
        problems.add(
            "in_small without in_medium",
            f"{source}: {found.height} rows are in Small and not in Medium, first {found['sample_id'][0]}: "
            "run plan and publish again",
        )
    tier_rows = rows.filter(pl.col("in_small") | pl.col("in_medium"))
    if source not in TIER_SOURCES["en"] and (found := tier_rows.filter(pl.col("language") == "en")).height:
        problems.add(
            "English tier row not LibriVAD",
            f"{source}: {found.height} English rows are in a tier, which takes English from "
            f"{', '.join(TIER_SOURCES['en'])} only, first {found['sample_id'][0]}: run plan and publish again",
        )
    if tiers_report is None:
        return True
    if (found := tier_rows.filter(~pl.col("language").is_in(tiers_report["languages"]))).height:
        problems.add(
            "tier row of an excluded language",
            f"{source}: {found.height} tier rows are in languages that tiers.json leaves out "
            f"({', '.join(sorted(found['language'].unique()))}), first {found['sample_id'][0]}: "
            "run plan and publish again",
        )
    return True


def _read_tiers(cfg: BuildConfig, problems: _Problems) -> dict | None:
    """`plan/tiers.json`. None, with the problem, if it cannot be read or is not an object with `languages` and
    `rows`.
    """
    path = work_dir(cfg) / "plan" / "tiers.json"
    try:
        report = json.loads(path.read_text())
        if not isinstance(report, dict) or not {"languages", "rows"} <= report.keys():
            raise ValueError("not an object with languages and rows")
        return report
    except (OSError, ValueError) as e:
        problems.add("tiers.json unreadable", f"{path} is unreadable ({e}): run plan and publish again")
        return None


def _tier_hour_differences(rows: pl.DataFrame, planned: list[dict], complete: Sequence[str]) -> list[str]:
    """For each tier of `complete`, the (language, split) cells where the sample hours of the flagged `rows` of one
    source are not those of `planned` (its `tiers.json` entries) to `_HOURS_TOLERANCE`. A cell that only one side has
    is 0 h on the other. The sum is in whole microseconds, as in `tiers.select_tiers`.
    """
    sample_us = (pl.col("duration") * 1e6).round().cast(pl.Int64)
    differences = []
    for tier in (t for t in TIERS if t in complete):
        sums = rows.filter(f"in_{tier}").group_by("language", "split").agg(sample_us.sum())
        have = {(language, split): us / 3.6e9 for language, split, us in sums.iter_rows()}
        want = {(e["language"], e["split"]): e["sample_h"] for e in planned if e["tier"] == tier}
        for cell in sorted(have.keys() | want.keys()):
            found, expected = have.get(cell, 0.0), want.get(cell, 0.0)
            if abs(found - expected) > _HOURS_TOLERANCE:
                differences.append(f"{tier} {' '.join(cell)}: {found:.3f} h, tiers.json {expected:.3f} h")
    return differences


def _failed_rows(cfg: BuildConfig, source: str, tiers: Sequence[str]) -> pl.DataFrame | None:
    """The plan rows of the samples `construct` left out of the shards of `tiers` of `source`, None if it left out none.
    The failures files are found by the plan's shard names, as `construct` counts them, so no directory is walked; a
    row of a tier is in a shard of that tier or a smaller one (`assign_shards`), so no other shard is looked at.
    """
    plan = work_dir(cfg) / "plan" / f"{source}.parquet"
    # `shard_tier`; an as-is row has no shard. `null_on_oob` keeps the filter in the read (see `construct`).
    of_tiers = pl.col("shard").str.split("/").list.get(2, null_on_oob=True).is_in(tiers)
    shards = asyncio.run(read_parquet(plan, ["shard"], of_tiers))["shard"].unique()
    paths = (work_dir(cfg) / "fragments" / f"{shard}.failures.jsonl" for shard in shards)
    ids = [json.loads(line)["sample_id"] for path in paths if path.is_file() for line in path.read_text().splitlines()]
    if not ids:
        return None
    return asyncio.run(read_parquet(plan, ["sample_id", *_HOUR_COLUMNS], pl.col("sample_id").is_in(ids)))


def _check_tier_hours(
    cfg: BuildConfig, source: str, manifest: dict, rows: pl.DataFrame, tiers_report: dict, problems: _Problems
) -> None:
    """Each tier that the source manifest's `complete_tiers` holds has the sample hours of `tiers.json`, counted over
    the published rows and the construct failures. Not for a plan with `max_samples`, which cuts rows after
    `tiers.json` counted them, and not for a source published under another tier selection than `tiers.json`'s, which
    is the problem instead.
    """
    complete = [tier for tier in TIERS if tier in manifest["complete_tiers"]]
    if not complete:
        return
    # Hours of another tier selection than the one published would be reported as a difference of hours.
    published, planned_under = manifest.get("tiers_sha256"), tiers_report.get("tiers_sha256")
    if published != planned_under:
        problems.add(
            "tier selection differs from tiers.json",
            f"{source}: manifests/{source}.json records the tier selection {published}, tiers.json {planned_under}: "
            "run plan, construct and publish again",
        )
        return
    plan_manifest = json.loads((work_dir(cfg) / "plan" / f"{source}.manifest.json").read_text())
    if plan_manifest["max_samples"] is not None:
        return
    failed = _failed_rows(cfg, source, complete)
    built = pl.concat([rows.select(_HOUR_COLUMNS), *([] if failed is None else [failed.select(_HOUR_COLUMNS)])])
    planned = [e for e in tiers_report["rows"] if e["source"] == source]
    problems.extend(
        "tier hours differ from tiers.json",
        (
            f"{source}: {difference} (published rows and construct failures): run plan, construct and publish again"
            for difference in _tier_hour_differences(built, planned, complete)
        ),
    )


def _check_planned_sources(
    cfg: BuildConfig,
    published: list[str],
    manifests: dict[str, dict],
    tiers_report: dict | None,
    problems: _Problems,
) -> None:
    """A source of the build with no `manifests/<source>.json` (never published, or skipped by `publish` for having no
    shard of the built tiers) must not make a tier read as whole. It is a problem if `tiers.json` gives it a tier row,
    or if every published manifest's `complete_tiers` holds `big`, since every row is in Big. A source whose plan has no
    row has nothing to publish.
    """
    in_a_tier = {e["source"] for e in tiers_report["rows"] if e["rows"]} if tiers_report else set()
    reads_as_big = all("big" in manifest["complete_tiers"] for manifest in manifests.values())
    for source in cfg.sources:
        if source in published or not (source in in_a_tier or reads_as_big):
            continue
        path = work_dir(cfg) / "plan" / f"{source}.manifest.json"
        # `.get`: a plan manifest without `samples` is not an empty plan, so the source is reported, not a KeyError that
        # ends the run and loses the problems found so far.
        if path.is_file() and json.loads(path.read_text()).get("samples") == 0:
            continue
        problems.add(
            "planned source not published",
            f"{source}: the build has no manifests/{source}.json: construct it to a tier it has rows in, then publish",
        )


# What a plan manifest records of the whole build and `publish` copies into the source manifest: the key, and what
# `verify` calls the thing when sources disagree on it.
_PLAN_DIGESTS = {"resplit_sha256": "re-split", "tiers_sha256": "tier selection"}


def _check_plan_digests(root: Path, published: list[str], problems: _Problems) -> None:
    """Every published source was planned under the same re-split and the same tier selection (`resplit_sha256` and
    `tiers_sha256` of its manifest): `plan` of one source rewrites both for the whole build, so a source planned before
    another one's align or index changed would stay published under the old moves or the old tiers, with a speaker in
    two splits across the sources of a language, or flags of another selection. A manifest without one is a problem. An
    unreadable manifest is left to the check of its own source.
    """
    manifests: dict[str, dict] = {}
    for source in published:
        try:
            manifest = json.loads((root / "manifests" / f"{source}.json").read_text())
        except (OSError, ValueError):
            continue
        if isinstance(manifest, dict):
            manifests[source] = manifest
    for key, what in _PLAN_DIGESTS.items():
        digests = {source: manifest.get(key) for source, manifest in manifests.items()}
        by_digest: dict[str, list[str]] = {}
        for source, digest in digests.items():
            if digest is not None:
                by_digest.setdefault(digest, []).append(source)
        if len(by_digest) > 1:
            groups = "; ".join(f"{digest} for {', '.join(sorted(by_digest[digest]))}" for digest in sorted(by_digest))
            problems.add(
                f"sources planned under different {what}s",
                f"the source manifests record the {what}s {groups}: plan and publish the sources of all but the "
                "newest again",
            )
        problems.extend(
            f"source manifest without a {what} digest",
            (
                f"manifests/{source}.json records no {key}: plan and publish {source} again"
                for source, digest in digests.items()
                if digest is None
            ),
        )


def _read_parquet(path: Path, problems: _Problems) -> pl.DataFrame | None:
    """The frame of `path`; None, with the problem, if it cannot be read."""
    try:
        return asyncio.run(read_parquet(path))
    except Exception as e:
        problems.add(
            "parquet file unreadable", f"{path.name} is unreadable ({type(e).__name__}: {e}): run publish again"
        )
        return None


def _check_source(
    cfg: BuildConfig, source: str, manifest: dict, tiers_report: dict | None, problems: _Problems
) -> _Checked | None:
    """Everything wrong with one source goes in `problems`; None if its split files are missing or unreadable."""
    problems = problems.of(source)
    root = dataset_root(cfg)
    files = {split: root / f"{source}-{split}.parquet" for split in SPLITS} | {
        "index": root / f"{source}-index.parquet"
    }
    # `publish` writes no file for an empty split.
    if absent := [f for name, f in files.items() if (name == "index" or manifest["samples"][name]) and not f.is_file()]:
        problems.extend("split file missing", (f"{f} is missing: run publish first" for f in absent))
        return None
    present = {name: f for name, f in files.items() if f.is_file()}
    frames = {name: frame for name, f in present.items() if (frame := _read_parquet(f, problems)) is not None}
    if len(frames) < len(present):
        return None
    index = frames.pop("index")
    flags_set = _check_tiers(source, frames, index, problems, tiers_report)
    rows = pl.concat([f.with_columns(split=pl.lit(s)) for s, f in frames.items()])
    samples = {split: frames[split].height if split in frames else 0 for split in SPLITS}
    for split, n in samples.items():
        if manifest["samples"][split] != n:
            problems.add(
                "manifest counts other samples than the file",
                f"manifests/{source}.json says {split} has {manifest['samples'][split]} samples, the file has {n}",
            )
    for name, recorded in manifest["raw_sources"].items():
        try:
            current = raw_digest(raw_dir(name))
        except (OSError, ValueError) as e:  # ValueError: unreadable, or without a digest
            problems.add(
                "raw manifest unreadable",
                f"{name}: the raw manifest is unreadable or has no digest ({e}), so {source} cannot be compared",
            )
            continue
        if current != recorded:
            problems.add(
                "raw manifest changed",
                f"{name}: the raw manifest changed since {source} was published, so the set is stale",
            )
    constructed = rows.filter(pl.col("treatment") == "augmented")
    n_tars, n_constructed = _check_constructed(root, work_dir(cfg), constructed, problems)
    as_is = rows.filter(pl.col("treatment") == "as_is")
    n_as_is = _check_as_is(as_is, problems) if as_is.height else 0
    _check_index(source, rows, index, problems)
    unchecked, notes = _check_speakers(rows, problems)
    _check_pools_by_split(rows, _rooms(_all_rir_ids(rows)), problems)
    _check_speech_ratio(rows, problems)
    if (top := rows.select(pl.col("labels").explode().max()).item()) is not None and top > 2:
        problems.add("label outside 0, 1, 2", f"{source}: a label is not 0, 1 or 2")
    if flags_set and tiers_report is not None:
        _check_tier_hours(cfg, source, manifest, rows, tiers_report, problems)
    # Last: it reads the plan, and a plan that cannot be read stops the checks of the source.
    _check_talker_reads(cfg, source, constructed, problems)
    return _Checked(manifest["state"], samples, n_tars, n_constructed, n_as_is, _summarise(rows), unchecked, notes)


def _licence_union(manifests: dict[str, dict]) -> dict[str, list[str]]:
    """The merged licence table of the source manifests, as `regenerate_shared` writes it."""
    merged: dict[str, set[str]] = {}
    for m in manifests.values():
        for key, values in m["licences"].items():
            merged.setdefault(key, set()).update(values)
    return {key: sorted(values) for key, values in sorted(merged.items())}


def _check_shared(root: Path, published: list[str], manifests: dict[str, dict], problems: _Problems) -> None:
    """`manifest.json` and `README.md` list exactly the sources that have a `manifests/<source>.json`, with the sample
    counts and the licence table those give, and every `incomplete_sources` entry (split files `publish` found
    without a manifest) is a problem, as is a `manifest.json` without the `incomplete_sources` key. `publish`
    regenerates both.
    """
    manifest = read_manifest(root)
    complete = len(manifests) == len(published)
    if not manifest:
        problems.add("manifest.json missing", "manifest.json is missing or unreadable: run publish to regenerate it")
    else:
        if set(manifest.get("sources", {})) != set(published):
            problems.add(
                "manifest.json lists other sources",
                f"manifest.json lists sources {sorted(manifest.get('sources', {}))}, manifests/ has {published}: "
                "run publish to regenerate it",
            )
        elif complete and manifest.get("samples") != {s: m["samples"] for s, m in manifests.items()}:
            problems.add(
                "manifest.json counts other samples",
                "manifest.json counts other samples than manifests/*.json: run publish to regenerate it",
            )
        if complete and manifest.get("licences") != _licence_union(manifests):
            problems.add(
                "manifest.json licence table differs",
                "manifest.json: the licence table differs from manifests/*.json: run publish to regenerate it",
            )
        if "incomplete_sources" not in manifest:  # `publish` always writes it, so a manifest without it is stale
            problems.add(
                "manifest.json lacks incomplete_sources",
                "manifest.json lacks incomplete_sources: run publish to regenerate it",
            )
        problems.extend(
            "incomplete source in manifest.json",
            (
                f"manifest.json lists {source}: its split files have no manifests/{source}.json, publish it again"
                for source in manifest.get("incomplete_sources", [])
            ),
        )
    try:
        readme = (root / "README.md").read_text()
    except (OSError, ValueError):
        problems.add(
            "README.md missing or unreadable", "README.md is missing or unreadable: run publish to regenerate it"
        )
        return
    configs = set(re.findall(r"^- config_name: (\S+)$", readme, re.MULTILINE)) - {"all"}
    in_all = set(re.findall(r"^    - (.+)-(train|validation|test)\.parquet$", readme, re.MULTILINE))
    # `all` lists explicit files, so each source's files are compared split by split.
    expected = {(s, split) for s, m in manifests.items() for split in SPLITS if m["samples"][split]}
    if configs != set(published) or {s for s, _ in in_all} != set(published) or (complete and in_all != expected):
        problems.add(
            "README.md lists other sources",
            f"README.md has configs {sorted(configs)} and `all` files {sorted(in_all)}, manifests/ has {published}: "
            "run publish to regenerate it",
        )


def _check_orphans(root: Path, published: list[str], recorded: set[str], problems: _Problems) -> None:
    """Split files whose source has no `manifests/<source>.json`: a publish killed before its manifest. Those that
    `manifest.json` already lists as incomplete (`recorded`) are reported with it.
    """
    on_disk = {m[1] for p in root.glob("*.parquet") if (m := _SOURCE_FILE.fullmatch(p.name))}
    problems.extend(
        "split files without a source manifest",
        (
            f"{source}: split files without manifests/{source}.json: publish {source} again"
            for source in sorted(on_disk - set(published) - recorded)
        ),
    )


def run_verify(cfg: BuildConfig, sources: Sequence[str] | None = None) -> VerifyReport:
    """Check the published files of each of `sources` (default: every source with a `manifests/<source>.json`, plus
    the shared `manifest.json` and `README.md`), and raise `VerifyError` once, after every check, with every failure
    in its `problems` (never empty), with or without `sources`: split files on disk without a manifest are among
    them. A source whose files cannot be read is one problem and the others go on. It changes no file.

    Over the published sources, whichever `sources` names: one `resplit_sha256` and one `tiers_sha256` in all of their
    manifests (`_check_plan_digests`). Without `sources`, also no source of the build that is missing from a tier
    (`_check_planned_sources`).

    Per source: the raw manifests against the hashes `publish` recorded; every tar's sha256 against its sidecar (a
    failing one is reported with the fragment to delete, see `_check_constructed`) and every constructed row decoded
    and its tar member name, length and labels checked, in one read of each tar, over a pool of processes; every as-is
    path exists and a sample of them decodes at 16 kHz, over threads; one index row per sample, agreeing with the split
    files; the tier flags (`_check_tiers`) and the hours of each whole tier against `plan/tiers.json`
    (`_check_tier_hours`); and no speaker in two splits, for a source that has speaker IDs (see
    `_check_speakers`: a speaker is a source, a language and an ID, and Common Voice and MLS are checked across
    languages); no RIR room, DEMAND scene, WHAM! folder or reserved talker file in two splits (`_check_pools_by_split`);
    the talker reads of every constructed row against the plan (`_check_talker_reads`); and a speech
    ratio that is a share (`_check_speech_ratio`). The report gives speech ratios and condition shares per source and
    split, and the notes (what is found and is not a problem).

    The error groups the problems by kind (and source), each kind with its count, and lists the first
    `_MAX_PER_KIND` of each kind.

    An interim source may have no validation or test sample and still pass, with its `missing_shards` in its manifest;
    `load_dataset` refuses a split without data, and this does not call it. A build with no train sample fails when
    every source is verified.

    It holds the construct lock of each checked source, not the build lock `publish` takes, so a run that overlaps a
    publish (of this or another source) can report a spurious failure: run it again.
    """
    root = dataset_root(cfg)
    published = sorted(p.stem for p in (root / "manifests").glob("*.json"))
    names = published if sources is None else list(resolve_sources(cfg, sources))
    unpublished = [s for s in names if s not in published]
    if not names or unpublished:
        raise VerifyError(f"{root} has no manifest for {', '.join(unpublished) or 'any source'}: run publish first")
    cache_dir().mkdir(parents=True, exist_ok=True)
    # The construct locks, because a running construct writes the shards this reads and may rebuild them.
    locks: list[Path] = []
    problems = _Problems()
    checked: dict[str, _Checked] = {}
    try:
        for source in names:
            locks.append(take_share_lock(f"construct-{cfg.name}-{source}"))
        # Under the locks: a publish that holds one cannot rewrite a manifest between its read and the checks.
        manifests = _read_manifests(root, names, problems)
        tiers_report = _read_tiers(cfg, problems)
        for source in manifests:
            try:
                found = _check_source(cfg, source, manifests[source], tiers_report, problems)
            except Exception as e:
                # What no check expects (split files with other schemas, say) ends this source's checks, not the run.
                problems.of(source).add("check stopped", f"{source}: the check stopped: {type(e).__name__}: {e}")
                continue
            if found is not None:
                checked[source] = found
        # `_check_shared` reports a manifest without the key; the empty default only lets `_check_orphans` report more.
        recorded = set((read_manifest(root) or {}).get("incomplete_sources", [])) if sources is None else set()
        _check_orphans(root, published, recorded, problems)
        _check_plan_digests(root, published, problems)
        if sources is None:
            _check_planned_sources(cfg, published, manifests, tiers_report, problems)
            _check_shared(root, published, manifests, problems)
            if len(checked) == len(names) and not sum(c.samples["train"] for c in checked.values()):
                problems.add("no train sample", "no source has a train sample")
    finally:
        for lock in locks:
            lock.unlink(missing_ok=True)
    notes = [n for c in checked.values() for n in c.notes]
    if problems:
        lines = [line for head, shown in listing(problems.groups()) for line in (head, *(f"  {s}" for s in shown))]
        message = f"{len(problems)} problems in {root}:\n" + "\n".join(lines + [f"note: {n}" for n in notes])
        raise VerifyError(message, problems.texts, problems.kinds, notes)
    return VerifyReport(
        {s: c.state for s, c in checked.items()},
        {split: sum(c.samples[split] for c in checked.values()) for split in SPLITS},
        sum(c.tars for c in checked.values()),
        sum(c.constructed for c in checked.values()),
        sum(c.as_is for c in checked.values()),
        [g for c in checked.values() for g in c.groups],
        sorted(u for c in checked.values() for u in c.speakers_unchecked),
        notes,
    )


def main(args: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="dataset verify", description=__doc__)
    parser.add_argument("--config", choices=tuple(CONFIGS), required=True)
    add_source_argument(parser)
    ns = parser.parse_args(args)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        report = run_verify(CONFIGS[ns.config], ns.source)
    except VerifyError as e:
        raise SystemExit(str(e)) from e
    print(f"verified: state {', '.join(f'{s} {v}' for s, v in report.state.items())}; samples {report.samples}")
    print(
        f"{report.tars_hashed} tars hashed, {report.constructed_decoded} constructed and "
        f"{report.as_is_decoded} as-is rows decoded"
    )
    for g in report.groups:
        shares = ", ".join(f"{c} {s:.2f}" for c, s in g["condition_shares"].items())
        print(
            f"{g['source']} {g['split']}: {g['samples']} samples, speech ratio {g['speech_ratio']:.3f} "
            f"(labels {g['label_speech_ratio']:.3f}); {shares}"
        )
    if report.speakers_unchecked:
        print(f"speaker disjointness not checkable (no speaker IDs): {', '.join(report.speakers_unchecked)}")
    for note in report.notes:
        print(f"note: {note}")
