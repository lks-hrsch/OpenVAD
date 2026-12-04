# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import hashlib

import pytest

from fetch_support import INCOMPRESSIBLE_MEMBERS, archive_with, clean_run, crash_at_manifest, orphan_archive
from openvad_train import raw
from openvad_train.sources.voices import fetch as voices


def test_voices_with_a_bad_gzip_crc_keeps_the_archive_and_no_marker(monkeypatch):

    def fake_download_ranges(url, dest, **_):
        dest.parent.mkdir(parents=True, exist_ok=True)
        archive_with(dest, INCOMPRESSIBLE_MEMBERS, bad_crc=True)
        return dest

    monkeypatch.setattr(voices, "download_ranges", fake_download_ranges)
    with pytest.raises(RuntimeError, match="CRC check failed"):
        voices.fetch_voices()
    out = raw.raw_dir("voices")
    assert (raw.cache_dir() / voices.VOICES_ARCHIVE).exists()
    assert not (out / ".devkit-extracted").exists()
    assert raw.read_manifest(out) is None


def test_voices_does_not_download_or_extract_again_after_its_marker(monkeypatch):
    monkeypatch.setattr(voices, "download_ranges", lambda *_, **__: pytest.fail("must not download"))
    out = raw.raw_dir("voices")
    out.mkdir(parents=True)
    (out / ".devkit-extracted").touch()
    orphan_archive(voices.VOICES_ARCHIVE)
    voices.fetch_voices()
    clean_run("voices")


def _serve_archive(monkeypatch):
    """A `download_ranges` that writes a good archive and records the `sha256` it was asked to check."""
    asked = []

    def fake_download_ranges(url, dest, **kw):
        asked.append(kw.get("sha256"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        archive_with(dest, INCOMPRESSIBLE_MEMBERS)
        return dest

    monkeypatch.setattr(voices, "download_ranges", fake_download_ranges)
    return asked


def test_voices_first_fetch_records_the_sha256_and_prints_it_to_commit(monkeypatch, capsys):
    asked = _serve_archive(monkeypatch)
    monkeypatch.setattr(voices, "VOICES_SHA256", {})
    voices.fetch_voices()
    [source] = clean_run("voices")["sources"]
    assert asked == [None]
    assert len(source["sha256"]) == 64
    assert source["sha256"] in capsys.readouterr().out


def test_voices_checks_the_download_against_its_pin_and_records_it(monkeypatch, capsys):
    asked = _serve_archive(monkeypatch)
    monkeypatch.setattr(voices, "VOICES_SHA256", {voices.VOICES_ARCHIVE: hashlib.sha256(b"x").hexdigest()})
    voices.fetch_voices()
    assert asked == [hashlib.sha256(b"x").hexdigest()]
    assert clean_run("voices")["sources"][0]["sha256"] == hashlib.sha256(b"x").hexdigest()
    assert capsys.readouterr().out == ""


def test_voices_tree_without_its_archive_and_without_a_pin_records_no_hash(monkeypatch):
    monkeypatch.setattr(voices, "download_ranges", lambda *_, **__: pytest.fail("must not download"))
    monkeypatch.setattr(voices, "VOICES_SHA256", {})
    out = raw.raw_dir("voices")
    out.mkdir(parents=True)
    (out / ".devkit-extracted").touch()
    voices.fetch_voices()
    assert [set(s) for s in clean_run("voices")["sources"]] == [{"url"}]


def test_voices_crash_before_the_manifest_leaves_no_archive_and_a_rerun_records_the_first_hash(monkeypatch, capsys):
    _serve_archive(monkeypatch)
    monkeypatch.setattr(voices, "VOICES_SHA256", {})
    write_manifest = crash_at_manifest(monkeypatch, voices)
    with pytest.raises(OSError, match="share gone"):
        voices.fetch_voices()
    assert not list(raw.cache_dir().glob("*"))  # a finished fetch never looks at the cache again
    printed = capsys.readouterr().out
    monkeypatch.setattr(voices, "write_manifest", write_manifest)
    monkeypatch.setattr(voices, "download_ranges", lambda *_, **__: pytest.fail("must not download"))
    voices.fetch_voices()
    [source] = clean_run("voices")["sources"]
    assert len(source["sha256"]) == 64
    assert source["sha256"] in printed
