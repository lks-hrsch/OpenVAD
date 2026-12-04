# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import hashlib

import pytest

from fetch_support import clean_run, git_blob, hf_server
from openvad_train import raw
from openvad_train.sources.simsamu import fetch as simsamu


def test_simsamu_verifies_lfs_audio_and_keeps_the_repo_layout(monkeypatch):
    audio, oid = b"audio", hashlib.sha256(b"audio").hexdigest()
    tree = [
        {"type": "directory", "path": "rec"},
        {"type": "file", "path": "rec/rec.m4a", "size": 5, "lfs": {"oid": oid}},
        {"type": "file", "path": "rec/rec.rttm", "size": 5, "oid": git_blob(b"turns")},
    ]
    listing = f"https://huggingface.co/api/datasets/medkit/simsamu/tree/{simsamu.SIMSAMU_REV}?recursive=true"
    base = f"https://huggingface.co/datasets/medkit/simsamu/resolve/{simsamu.SIMSAMU_REV}/rec"
    files = {f"{base}/rec.m4a": b"corrupt", f"{base}/rec.rttm": b"turns"}
    hf_server(monkeypatch, {listing: tree}, files)
    out = raw.raw_dir("simsamu")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        simsamu.fetch_simsamu()
    assert raw.read_manifest(out) is None

    files[f"{base}/rec.m4a"] = audio
    simsamu.fetch_simsamu()
    manifest = clean_run("simsamu")
    assert (out / "rec/rec.m4a").read_bytes() == audio
    assert (out / "rec/rec.rttm").read_bytes() == b"turns"
    assert manifest["recordings"] == 1
    assert manifest["sources"] == [
        {"url": f"{base}/rec.m4a", "sha256": oid},
        {"url": f"{base}/rec.rttm", "git_blob": git_blob(b"turns")},
    ]


def test_simsamu_checks_a_file_without_lfs_by_its_git_blob_hash(monkeypatch):
    tree = [{"type": "file", "path": "rec/rec.rttm", "size": 5, "oid": git_blob(b"turns")}]
    listing = f"https://huggingface.co/api/datasets/medkit/simsamu/tree/{simsamu.SIMSAMU_REV}?recursive=true"
    url = f"https://huggingface.co/datasets/medkit/simsamu/resolve/{simsamu.SIMSAMU_REV}/rec/rec.rttm"
    files = {url: b"turns"}
    hf_server(monkeypatch, {listing: tree}, files)
    out = raw.raw_dir("simsamu")
    (out / "rec").mkdir(parents=True)
    (out / "rec/rec.rttm.part").write_bytes(b"stale from an older revision")
    simsamu.fetch_simsamu()  # the stale part is restarted by the server's full answer, and the hash passes
    assert (out / "rec/rec.rttm").read_bytes() == b"turns"

    (out / "rec/rec.rttm").unlink()
    (out / "manifest.json").unlink()
    files[url] = b"turns, and more"
    with pytest.raises(ValueError, match=r"git-blob mismatch for rec\.rttm\.part"):
        simsamu.fetch_simsamu()
    assert raw.read_manifest(out) is None
