# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""MUSAN (music, speech, noise) from OpenSLR 17, every file, with the committed per-file licence table."""

import csv
import tarfile
from pathlib import Path

from openvad_train.raw import cache_dir, download_ranges, raw_dir, tar_filter, write_manifest
from openvad_train.sources.noise_frames import noise_frames


MUSAN_URL = "https://openslr.elda.org/resources/17/musan.tar.gz"
# OpenSLR publishes no checksum; this is the MD5 of the archive as first fetched (2026-11-01).
MUSAN_MD5 = "0c472d4fc0c5141eca47ad1ffeb2a7df"
# The licence of every file, read from the per-source LICENSE files; "no statement" where they give none.
MUSAN_LICENCES = Path(__file__).with_name("musan_licences.tsv")


def musan_licences() -> dict[str, str]:
    """Licence per file ID."""
    with MUSAN_LICENCES.open() as f:
        return {row["file_id"]: row["licence"] for row in csv.DictReader(f, delimiter="\t")}


def fetch_musan() -> None:
    out = raw_dir("musan")
    out.mkdir(parents=True, exist_ok=True)
    archive = cache_dir() / "musan.tar.gz"
    licences = musan_licences()
    with tarfile.open(download_ranges(MUSAN_URL, archive, md5=MUSAN_MD5)) as tar:
        ids = sorted(Path(m.name).stem for m in tar.getmembers() if m.name.endswith(".wav"))
        if missing := [i for i in ids if i not in licences]:
            raise ValueError(f"MUSAN: {len(missing)} files have no entry in {MUSAN_LICENCES.name}, first: {missing[0]}")
        tar.extractall(out, filter=tar_filter)
    info = {
        "dataset": "musan",
        "licence": "per file: public domain, CC BY, CC BY-SA, CC BY-ND or no statement (see musan/*/*/LICENSE)",
        "use": "noise only for augmentation, one shared pool; music is not used (ADR 0018)",
        "sources": [{"url": MUSAN_URL, "md5": MUSAN_MD5}],
        "licences": {i: licences[i] for i in ids},
        "frames": noise_frames(out, "musan"),
    }
    # Before the manifest, which ends all cleanup: a crash after it would orphan the archive.
    archive.unlink()
    write_manifest(out, info)
