# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import re
import zipfile

import pytest

from fetch_support import clean_run, crash_at_manifest
from openvad_train import raw
from openvad_train.sources.alignments import fetch as alignments


USED = ["dev-clean/84/e.txt", "test-clean/61/f.txt", "train-clean-100/19/a.txt", "train-clean-360/20/g.txt"]


def _fake_alignments(monkeypatch):
    monkeypatch.setattr(alignments, "ALIGNMENTS_MD5", "1" * 32)
    fetched = []

    def fake_download(url, dest, *, md5=None):
        fetched.append((url, md5))
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest, "w") as z:
            for name in (*USED, "train-other-500/20/b.txt", "test-other/21/c.txt", "dev-other/22/d.txt"):
                z.writestr(name, b"x")
        return dest

    monkeypatch.setattr(alignments, "download", fake_download)
    return fetched


def test_fetch_alignments_extracts_only_the_used_splits(monkeypatch):
    fetched = _fake_alignments(monkeypatch)
    alignments.fetch_alignments()
    out = raw.raw_dir("librispeech-alignments")
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*.txt")) == USED
    assert fetched == [(alignments.ALIGNMENTS_URL, "1" * 32)]
    assert clean_run("librispeech-alignments")["sources"] == [{"url": alignments.ALIGNMENTS_URL, "md5": "1" * 32}]


def test_the_alignments_md5_is_written_in_the_code():
    assert re.fullmatch(r"[0-9a-f]{32}", alignments.ALIGNMENTS_MD5)
    assert alignments.ALIGNMENTS_URL.endswith("/records/2619474/files/librispeech_alignments.zip/content")


def test_fetch_alignments_crash_before_the_manifest_leaves_no_archive(monkeypatch):
    _fake_alignments(monkeypatch)
    crash_at_manifest(monkeypatch, alignments)
    with pytest.raises(OSError, match="share gone"):
        alignments.fetch_alignments()
    assert not list(raw.cache_dir().glob("*"))  # a finished fetch never looks at the cache again
