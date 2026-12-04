# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""VOiCES (re-recorded LibriSpeech in four rooms), the devkit only, from the public S3 bucket."""

import tarfile

from openvad_train.raw import (
    cache_dir,
    check_archive_end,
    download_ranges,
    marker_sha256,
    raw_dir,
    recorded_sha256,
    source,
    tar_filter,
    write_manifest,
)


VOICES_URL = "https://lab41openaudiocorpus.s3.amazonaws.com"
# The devkit (29.5 GB, mics 1 and 5, 2 utterances per speaker) extracts to VOiCES_devkit/. The full release
# (448.8 GB, 999,168 wavs) re-records the same 3,903 utterances 256 times, so it is not fetched.
VOICES_ARCHIVE = "VOiCES_devkit.tar.gz"
# SHA-256 per archive. The mirror publishes none and the archive of the first fetch is gone, so there is no pin yet:
# the next fetch prints the hash and records it in the manifest, and it is committed here (`recorded_sha256`).
VOICES_SHA256: dict[str, str] = {}


def fetch_voices() -> None:
    out = raw_dir("voices")
    out.mkdir(parents=True, exist_ok=True)
    url = f"{VOICES_URL}/{VOICES_ARCHIVE}"
    archive = cache_dir() / VOICES_ARCHIVE
    marker = out / ".devkit-extracted"
    if marker.exists():
        sha256 = marker_sha256(marker, VOICES_SHA256, VOICES_ARCHIVE)
    else:
        # With a pin the download is checked against it; the gzip CRC and the tar end check the bytes either way.
        download_ranges(url, archive, sha256=VOICES_SHA256.get(VOICES_ARCHIVE))
        sha256 = recorded_sha256(archive, VOICES_SHA256, VOICES_ARCHIVE)
        with tarfile.open(archive) as tar:
            tar.extractall(out, filter=tar_filter)
            check_archive_end(tar, archive)
        marker.write_text(sha256)  # a resumed run records the hash that only this run's output shows
    # Also after a skip, and before the manifest, which ends all cleanup: a crash after it would orphan the archive.
    archive.unlink(missing_ok=True)
    info = {
        "dataset": "voices",
        "licence": "CC BY 4.0",
        "use": (
            "train, dev, test, unmodified (ADR 0018); the 12 dev-clean speakers left out, "
            "the 64 train-clean-100 speakers train only"
        ),
        "sources": [source(url, sha256)],
    }
    write_manifest(out, info)
    marker.unlink(missing_ok=True)
