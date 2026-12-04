# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import struct
import zipfile

import pytest

from fetch_support import clean_run, crash_at_manifest, real_wav, wav_header
from openvad_train import raw
from openvad_train.sources.wham import fetch as wham


def test_wav_format_skips_chunks_before_fmt():
    header = wav_header(rate=16000, channels=2, bits=32, data=0, extra=b"JUNK" + struct.pack("<I", 3) + b"abc\0")
    assert wham.wav_format(header) == {"sample_rate": 16000, "channels": 2, "bits": 32}


@pytest.mark.parametrize(
    ("header", "match"),
    [
        (b"RIFX" + real_wav(2)[4:], "not a RIFF/WAVE"),
        (b"RIFF" + bytes(4) + b"WAVE" + struct.pack("<4sI", b"data", 0), "no fmt chunk"),
    ],
    ids=["not-riff", "no-fmt-chunk"],
)
def test_wav_format_refuses_a_header_that_is_not_riff_wave_or_has_no_fmt_chunk(header, match):
    with pytest.raises(ValueError, match=match):
        wham.wav_format(header)


def test_a_wham_archive_whose_splits_differ_in_format_is_refused_and_leaves_no_manifest(monkeypatch):
    def fake_download_ranges(url, dest, *, md5=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest, "w") as z:
            for split, rate in zip(wham.WHAM_SPLITS, (100, 100, 200), strict=True):
                z.writestr(f"wham_noise/{split}/a.wav", real_wav(2, rate=rate))
        return dest

    monkeypatch.setattr(wham, "download_ranges", fake_download_ranges)
    with pytest.raises(ValueError, match="differ in audio format"):
        wham.fetch_wham()
    out = raw.raw_dir("wham")
    assert raw.read_manifest(out) is None
    assert not list(out.rglob("*.wav"))


def test_fetch_wham_records_format_and_splits_and_skips_finder_files(monkeypatch):
    # 800 bytes per second, so 180 s per file is 0.05 h: large enough to survive the rounding to 0.01 h.
    frames = 180 * 100
    wav = real_wav(frames, channels=2, rate=100, subtype="FLOAT")
    members = {f"wham_noise/{s}/{i}.wav": wav for s, n in (("tr", 2), ("cv", 1), ("tt", 1)) for i in range(n)}
    members |= {"wham_noise/metadata/noise_meta_tt.csv": b"utterance_id\n", "wham_noise/.DS_Store": b"x"}

    def fake_download_ranges(url, dest, *, md5=None):
        assert (url, md5) == (wham.WHAM_URL, wham.WHAM_MD5)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest, "w") as z:
            for name, data in members.items():
                z.writestr(name, data)
        return dest

    monkeypatch.setattr(wham, "download_ranges", fake_download_ranges)
    wham.fetch_wham()
    manifest = clean_run("wham")
    assert manifest["format"] == {"sample_rate": 100, "channels": 2, "bits": 32}
    assert manifest["splits"] == {
        "tr": {"files": 2, "hours": 0.1},
        "cv": {"files": 1, "hours": 0.05},
        "tt": {"files": 1, "hours": 0.05},
    }
    assert manifest["frames"] == {
        f"wham_noise/{s}/{i}.wav": frames for s, n in (("tr", 2), ("cv", 1), ("tt", 1)) for i in range(n)
    }
    out = raw.raw_dir("wham")
    assert (out / "wham_noise/metadata/noise_meta_tt.csv").exists()
    assert not (out / "wham_noise/.DS_Store").exists()


def test_fetch_wham_does_not_extract_again_after_its_marker(monkeypatch):
    wav = real_wav(2)

    def fake_download_ranges(url, dest, *, md5=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest, "w") as z:
            for s in wham.WHAM_SPLITS:
                z.writestr(f"wham_noise/{s}/new.wav", wav)
        return dest

    monkeypatch.setattr(wham, "download_ranges", fake_download_ranges)
    out = raw.raw_dir("wham")
    for s in wham.WHAM_SPLITS:  # a crash after the marker: the tree is there
        (out / f"wham_noise/{s}").mkdir(parents=True)
        (out / f"wham_noise/{s}/old.wav").write_bytes(wav)
    (out / ".wham_noise-extracted").touch()
    wham.fetch_wham()
    assert not list(out.glob("wham_noise/*/new.wav"))
    assert clean_run("wham")["frames"] == {f"wham_noise/{s}/old.wav": 2 for s in wham.WHAM_SPLITS}


def test_fetch_wham_crash_before_the_manifest_leaves_no_archive(monkeypatch):
    wav = real_wav(2)

    def fake_download_ranges(url, dest, *, md5=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest, "w") as z:
            for s in wham.WHAM_SPLITS:
                z.writestr(f"wham_noise/{s}/a.wav", wav)
        return dest

    monkeypatch.setattr(wham, "download_ranges", fake_download_ranges)
    write_manifest = crash_at_manifest(monkeypatch, wham)
    with pytest.raises(OSError, match="share gone"):
        wham.fetch_wham()
    assert not list(raw.cache_dir().glob("*"))  # a finished fetch never looks at the cache again
    monkeypatch.setattr(wham, "write_manifest", write_manifest)
    wham.fetch_wham()  # the marker keeps the files from being extracted again; the zip is needed for the manifest
    clean_run("wham")
