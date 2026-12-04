# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""LibriSpeech from the OpenSLR tarballs, checked against the published MD5s (copied into this file)."""

import tarfile

from openvad_train.raw import cache_dir, download, raw_dir, tar_filter, write_manifest


LIBRISPEECH_MIRROR = "https://openslr.elda.org/resources/12"
# The MD5s of https://www.openslr.org/resources/12/md5sum.txt as of 2026-10-31, the day of the fetch.
LIBRISPEECH_MD5 = {
    "train-clean-100": "2a93770f6d5c6c964bc36631d331a522",
    "dev-clean": "42e2234ba48799c1f50f24a7926300a1",
    "test-clean": "32fa31d27d2e1cad72775fee3f4849a9",
}
LIBRISPEECH_SPLITS = tuple(LIBRISPEECH_MD5)


def fetch_librispeech() -> None:
    out = raw_dir("librispeech")
    out.mkdir(parents=True, exist_ok=True)
    sources = []
    markers = []
    for split, md5 in LIBRISPEECH_MD5.items():
        name = f"{split}.tar.gz"
        url = f"{LIBRISPEECH_MIRROR}/{name}"
        sources.append({"url": url, "md5": md5})
        archive = cache_dir() / name
        # The marker lets a rerun skip a split that is already extracted (hours on a network share); it lives in
        # the tree, so deleting the tree to start over also forgets the extraction.
        markers.append(marker := out / f".{split}-extracted")
        if marker.exists():
            archive.unlink(missing_ok=True)  # left behind by a crash after the marker
            continue
        with tarfile.open(download(url, archive, md5=md5)) as tar:
            tar.extractall(out, filter=tar_filter)
        marker.touch()
        archive.unlink()
    info = {
        "dataset": "librispeech",
        "licence": "CC BY 4.0",
        "use": "source of LibriVAD and Picovoice only; test-clean is benchmark audio (ADR 0020), never used directly "
        "in dataset creation (ADR 0018)",
        "sources": sources,
        "splits": list(LIBRISPEECH_SPLITS),
    }
    write_manifest(out, info)
    # Markers stay until the manifest exists, so an interrupted run neither re-downloads nor re-extracts.
    for marker in markers:
        marker.unlink(missing_ok=True)
