# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""VoxPopuli transcribed (ASR) data: the annotation tables and the source session audio; segments are cut later.

The VoxPopuli code is CC BY-NC 4.0 and not vendored; this reimplements the two downloads it needs.
"""

import collections
import csv
import gzip
import tarfile
from pathlib import Path

from openvad_train.raw import (
    cache_dir,
    check_archive_end,
    download,
    download_ranges,
    marker_sha256,
    raw_dir,
    recorded_sha256,
    source,
    tar_filter,
    write_manifest,
)


VOXPOPULI_URL = "https://dl.fbaipublicfiles.com/voxpopuli"
# Transcribed languages with an MFA acoustic model (Slovak, Slovene and Lithuanian have none).
VOXPOPULI_LANGS = ("en", "de", "fr", "es", "pl", "ro", "it", "cs", "hu", "nl", "hr", "fi", "et")
# The transcribed segments all come from the "original" session audio of these years.
VOXPOPULI_YEARS = tuple(range(2009, 2021))
# SHA-256 per file name (`asr_<lang>.tsv.gz`, `original_<year>.tar`). None is published and the archives of the first
# fetch are gone, so there are no pins yet: the next fetch prints each hash and records it in the manifest, and they
# are committed here (`recorded_sha256`).
VOXPOPULI_SHA256: dict[str, str] = {}


def voxpopuli_stats(table: Path) -> dict:
    """Hours and speakers of the valid rows per official split (`invalid` rows do not match their text).

    A `speaker_id` of `None` means the speaker is unknown: those rows count towards no speaker and cannot be split
    by speaker, so ADR 0018 keeps them for train only. Their hours are in `hours` and in `unknown_speaker_hours`.
    """
    csv.field_size_limit(1 << 30)
    hours, unknown = collections.defaultdict(float), collections.defaultdict(float)
    speakers = collections.defaultdict(set)
    with gzip.open(table, "rt", newline="") as f:
        for row in csv.DictReader(f, delimiter="|", quoting=csv.QUOTE_NONE):
            duration = float(row["end_time"]) - float(row["start_time"])
            hours[row["split"]] += duration
            if row["speaker_id"] == "None":
                unknown[row["split"]] += duration
            else:
                speakers[row["split"]].add(row["speaker_id"])
    return {
        s: {
            "hours": round(hours[s] / 3600, 1),
            "speakers": len(speakers[s]),
            "unknown_speaker_hours": round(unknown[s] / 3600, 1),
        }
        for s in sorted(hours)
    }


def fetch_voxpopuli() -> None:
    out = raw_dir("voxpopuli")
    out.mkdir(parents=True, exist_ok=True)
    languages = {}
    sources = []
    for lang in VOXPOPULI_LANGS:
        name = f"asr_{lang}.tsv.gz"
        url = f"{VOXPOPULI_URL}/annotations/asr/{name}"
        table = download(url, out / "annotations" / name, sha256=VOXPOPULI_SHA256.get(name))
        sources.append(source(url, recorded_sha256(table, VOXPOPULI_SHA256, name)))
        languages[lang] = voxpopuli_stats(table)
    markers = []
    for year in VOXPOPULI_YEARS:
        markers.append(marker := out / f".original_{year}-extracted")
        name = f"original_{year}.tar"
        url = f"{VOXPOPULI_URL}/audios/{name}"
        archive = cache_dir() / f"voxpopuli-{name}"
        if marker.exists():
            archive.unlink(missing_ok=True)  # left behind by a crash after the marker
            sources.append(source(url, marker_sha256(marker, VOXPOPULI_SHA256, name)))
            continue
        # With a pin the download is checked against it; the tar end checks early ends and boundary holes either way.
        download_ranges(url, archive, sha256=VOXPOPULI_SHA256.get(name))
        sha256 = recorded_sha256(archive, VOXPOPULI_SHA256, name)
        sources.append(source(url, sha256))
        with tarfile.open(archive) as tar:
            tar.extractall(out / "raw_audios", filter=tar_filter)
            check_archive_end(tar, archive)
        marker.write_text(sha256)  # a resumed run records the hash that only this run's output shows
        archive.unlink()
    info = {
        "dataset": "voxpopuli",
        "licence": "CC0 (data); the code is CC BY-NC 4.0 and not used",
        "use": (
            "train, dev, test, unmodified (ADR 0018); our own split by speaker, the official splits share speakers; "
            "rows with speaker_id None train only"
        ),
        "sources": sources,
        "languages": languages,
    }
    write_manifest(out, info)
    for marker in markers:
        marker.unlink(missing_ok=True)
