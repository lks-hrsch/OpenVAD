# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import re

import pytest

from fetch_support import archive_with, clean_run, crash_at_manifest
from openvad_train import raw
from openvad_train.sources.librispeech import fetch as librispeech


def test_librispeech_md5s_are_written_in_the_code():
    assert all(re.fullmatch(r"[0-9a-f]{32}", m) for m in librispeech.LIBRISPEECH_MD5.values())
    assert list(librispeech.LIBRISPEECH_MD5) == ["train-clean-100", "dev-clean", "test-clean"]


def test_librispeech_rerun_skips_extracted_splits_and_checks_each_md5(monkeypatch):
    md5s = {f"{s}.tar.gz": str(i) * 32 for i, s in enumerate(librispeech.LIBRISPEECH_SPLITS)}
    monkeypatch.setattr(librispeech, "LIBRISPEECH_MD5", {n.removesuffix(".tar.gz"): m for n, m in md5s.items()})
    downloaded = []
    fail_on = {"test-clean.tar.gz"}

    def fake_download(url, dest, *, md5):
        downloaded.append((dest.name, md5))
        if dest.name in fail_on:
            raise ConnectionError("boom")
        dest.parent.mkdir(parents=True, exist_ok=True)
        archive_with(dest, {f"LibriSpeech/{dest.name.removesuffix('.tar.gz')}/f.txt": b"x"})
        return dest

    monkeypatch.setattr(librispeech, "download", fake_download)
    with pytest.raises(ConnectionError):
        librispeech.fetch_librispeech()
    assert downloaded == list(md5s.items())
    out = raw.raw_dir("librispeech")
    assert (out / ".train-clean-100-extracted").exists()
    downloaded.clear()
    fail_on.clear()
    assert not (raw.cache_dir() / "train-clean-100.tar.gz").exists()  # gone as soon as it was extracted
    librispeech.fetch_librispeech()
    assert downloaded == [("test-clean.tar.gz", md5s["test-clean.tar.gz"])]
    assert (out / "LibriSpeech/train-clean-100/f.txt").exists()
    assert (out / "LibriSpeech/test-clean/f.txt").exists()
    clean_run("librispeech")


def test_librispeech_crash_before_the_manifest_leaves_no_archive_and_a_rerun_fetches_nothing(monkeypatch):
    downloaded = []

    def fake_download(url, dest, *, md5):
        downloaded.append(dest.name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        archive_with(dest, {f"LibriSpeech/{dest.name.removesuffix('.tar.gz')}/f.txt": b"x"})
        return dest

    monkeypatch.setattr(librispeech, "download", fake_download)
    write_manifest = crash_at_manifest(monkeypatch, librispeech)
    with pytest.raises(OSError, match="share gone"):
        librispeech.fetch_librispeech()
    assert not list(raw.cache_dir().glob("*"))  # a finished fetch never looks at the cache again
    downloaded.clear()
    monkeypatch.setattr(librispeech, "write_manifest", write_manifest)
    librispeech.fetch_librispeech()
    assert downloaded == []
    clean_run("librispeech")
