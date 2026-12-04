# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Lugosch's Montreal Forced Aligner alignments for LibriSpeech, from Zenodo."""

import zipfile

from openvad_train.raw import cache_dir, download, raw_dir, write_manifest


ALIGNMENTS_RECORD = 2619474
ALIGNMENTS_FILE = "librispeech_alignments.zip"
ALIGNMENTS_URL = f"https://zenodo.org/api/records/{ALIGNMENTS_RECORD}/files/{ALIGNMENTS_FILE}/content"
# The MD5 that the Zenodo record lists for the file, as of the fetch of 2026-11-04.
ALIGNMENTS_MD5 = "2bab567d0ace651a4ba254e813629f46"
# The 360 alignments label the VOiCES speakers from train-clean-360 (docs/project/spec/dataset-construction.md#labels),
# though the LibriSpeech 360 audio is not fetched.
ALIGNMENT_SPLITS = ("train-clean-100", "train-clean-360", "dev-clean", "test-clean")


def alignment_members(names: list[str]) -> list[str]:
    """Zip members (files only) in a LibriSpeech split we use; the zip also holds the other splits."""
    return [n for n in names if not n.endswith("/") and n.split("/", 1)[0] in ALIGNMENT_SPLITS]


def fetch_alignments() -> None:
    out = raw_dir("librispeech-alignments")
    out.mkdir(parents=True, exist_ok=True)
    archive = download(ALIGNMENTS_URL, cache_dir() / ALIGNMENTS_FILE, md5=ALIGNMENTS_MD5)
    with zipfile.ZipFile(archive) as z:
        z.extractall(out, members=alignment_members(z.namelist()))
    # Before the manifest, which ends all cleanup: a crash after it would orphan the archive.
    archive.unlink()
    write_manifest(
        out,
        {
            "dataset": "librispeech-alignments",
            "licence": "CC BY 4.0",
            "use": "source alignments of LibriSpeech, labels for VOiCES "
            "(docs/project/spec/dataset-construction.md#labels) and the test-clean benchmark (ADR 0020)",
            "record": ALIGNMENTS_RECORD,
            "sources": [{"url": ALIGNMENTS_URL, "md5": ALIGNMENTS_MD5}],
            "splits": list(ALIGNMENT_SPLITS),
        },
    )
