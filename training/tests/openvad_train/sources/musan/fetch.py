# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

from collections import Counter

import pytest

from fetch_support import archive_with, clean_run, crash_at_manifest, real_wav
from openvad_train import raw
from openvad_train.sources.musan import fetch as musan


def test_musan_licence_table_matches_the_audit():
    # Hand-audited from the per-source LICENSE files; an edit that loses a row or relabels one must be deliberate.
    assert Counter(musan.musan_licences().values()) == {
        "Public Domain": 1349,
        "CC BY-SA 3.0": 256,
        "CC BY 3.0": 254,
        "CC BY": 81,
        "CC BY-ND 3.0": 32,
        "no statement": 14,
        "CC BY-SA 4.0": 13,
        "CC BY-SA 2.5": 6,
        "CC BY 4.0": 4,
        "CC BY-SA 1.0": 4,
        "CC BY-SA": 3,
    }


def _fake_musan(monkeypatch, wavs):
    members = {f"musan/{w}": real_wav(3) for w in wavs} | {"musan/music/jamendo/LICENSE": b"..."}

    def fake_download_ranges(url, dest, *, md5):
        assert md5 == musan.MUSAN_MD5
        dest.parent.mkdir(parents=True, exist_ok=True)
        archive_with(dest, members)
        return dest

    monkeypatch.setattr(musan, "download_ranges", fake_download_ranges)


def test_fetch_musan_extracts_every_file_with_its_licence(monkeypatch):
    wavs = ["music/jamendo/music-jamendo-0009.wav", "music/jamendo/music-jamendo-0107.wav"]
    _fake_musan(monkeypatch, [*wavs, "noise/free-sound/noise-free-sound-0000.wav"])
    musan.fetch_musan()
    out = raw.raw_dir("musan")
    manifest = clean_run("musan")
    assert sorted(manifest["licences"]) == sorted(p.stem for p in out.rglob("*.wav"))
    assert manifest["licences"]["music-jamendo-0009"] == "CC BY-ND 3.0"
    assert manifest["licences"]["music-jamendo-0107"] == "no statement"
    assert manifest["licences"]["noise-free-sound-0000"] == "Public Domain"
    assert (out / "musan/music/jamendo/LICENSE").exists()
    # Only the noise files are drawn from, so only they are counted.
    assert manifest["frames"] == {"musan/noise/free-sound/noise-free-sound-0000.wav": 3}


def test_fetch_musan_crash_before_the_manifest_leaves_no_archive(monkeypatch):
    _fake_musan(monkeypatch, ["noise/free-sound/noise-free-sound-0000.wav"])
    write_manifest = crash_at_manifest(monkeypatch, musan)
    with pytest.raises(OSError, match="share gone"):
        musan.fetch_musan()
    assert not list(raw.cache_dir().glob("*"))  # a finished fetch never looks at the cache again
    monkeypatch.setattr(musan, "write_manifest", write_manifest)
    musan.fetch_musan()
    clean_run("musan")


def test_fetch_musan_rejects_a_file_without_licence_entry(monkeypatch):
    _fake_musan(monkeypatch, ["music/jamendo/music-jamendo-9999.wav"])
    with pytest.raises(ValueError, match="music-jamendo-9999"):
        musan.fetch_musan()
    assert not (raw.raw_dir("musan") / "manifest.json").exists()
