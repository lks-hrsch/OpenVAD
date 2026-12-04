# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import re
import zipfile

import pytest
import soundfile as sf

from fetch_support import clean_run, orphan_archive, real_wav
from ffmpeg_support import needs_ffmpeg
from openvad_train import raw
from openvad_train.sources.demand import fetch as demand


RECORD = (("A_16k", "1"), ("B_16k", "2"), ("SCAFE_48k", "3"), ("A_48k", "4"))
ZENODO = "https://zenodo.org/api/records/1227121/files"


def serve(monkeypatch, scafe_channels=16, damaged_channel=None):
    """The MD5 table of `RECORD`, and a `download` that writes a tiny zip for each key it is asked for; the zip of
    SCAFE holds `scafe_channels` channel files of 4800 samples at 48 kHz (the one numbered `damaged_channel` is not a
    wav), the others one file of 5 samples at 16 kHz.
    Returns the list of (file name, md5) it was asked for.
    """
    monkeypatch.setattr(demand, "DEMAND_MD5", {f"{k}.zip": c * 32 for k, c in RECORD})
    fetched = []

    def fake_download(url, dest, *, md5=None):
        fetched.append((dest.name, md5))
        dest.parent.mkdir(parents=True, exist_ok=True)
        scene = dest.name.split("_")[0]
        with zipfile.ZipFile(dest, "w") as z:
            if scene == "SCAFE":
                for channel in range(1, scafe_channels + 1):
                    wav = b"not audio" if channel == damaged_channel else real_wav(4800, rate=48000)
                    z.writestr(f"SCAFE/ch{channel:02d}.wav", wav)
            else:
                z.writestr(f"{scene}/ch01.wav", real_wav(5))
        return dest

    monkeypatch.setattr(demand, "download", fake_download)
    return fetched


@needs_ffmpeg
def test_fetch_demand_extracts_each_zip_once_and_downsamples_the_48k_only_scene(monkeypatch):
    fetched = serve(monkeypatch)
    out = raw.raw_dir("demand")
    old = real_wav(3)
    # A crash after the marker of A_16k: its scene is on disk, and its archive is still in the cache.
    (out / "A").mkdir(parents=True)
    (out / "A/ch01.wav").write_bytes(old)
    (out / ".A_16k.zip-extracted").touch()
    orphan_archive("A_16k.zip")
    # A crash while SCAFE was being downsampled: no marker, and a half-written channel.
    (out / "SCAFE").mkdir()
    (out / "SCAFE/.ch03.wav.part").write_bytes(b"half")
    demand.fetch_demand()
    # SCAFE's 48 kHz zip is fetched because no 16 kHz one exists; A's is not, since A has its 16 kHz zip.
    assert fetched == [("B_16k.zip", "2" * 32), ("SCAFE_48k.zip", "3" * 32)]
    assert (out / "A/ch01.wav").read_bytes() == old
    assert sf.info(out / "B/ch01.wav").frames == 5
    for channel in range(1, 17):
        info = sf.info(out / f"SCAFE/ch{channel:02d}.wav")
        assert (info.samplerate, info.channels, info.subtype) == (16000, 1, "PCM_16")
        assert abs(info.frames - 1600) <= 1
    manifest = clean_run("demand")
    assert manifest["sources"] == [
        {"url": f"{ZENODO}/A_16k.zip/content", "md5": "1" * 32},
        {"url": f"{ZENODO}/B_16k.zip/content", "md5": "2" * 32},
        {"url": f"{ZENODO}/SCAFE_48k.zip/content", "md5": "3" * 32},
    ]
    [scene] = manifest["resampled"]
    assert (scene, manifest["resampled"][scene]["from"], manifest["resampled"][scene]["to_hz"]) == (
        "SCAFE",
        "SCAFE_48k.zip",
        16000,
    )
    assert manifest["resampled"]["SCAFE"]["ffmpeg"].startswith("ffmpeg version ")
    assert manifest["resampled"]["SCAFE"]["libswresample"].startswith("libswresample")
    assert "-ar 16000" in manifest["resampled"]["SCAFE"]["args"]
    assert {f: n for f, n in manifest["frames"].items() if not f.startswith("SCAFE")} == {
        "A/ch01.wav": 3,
        "B/ch01.wav": 5,
    }
    assert sorted(f for f in manifest["frames"] if f.startswith("SCAFE")) == [
        f"SCAFE/ch{c:02d}.wav" for c in range(1, 17)
    ]


@needs_ffmpeg
def test_a_tree_fetched_before_gets_only_scafe_by_the_marker_route_of_the_readme(monkeypatch):
    # data/README.md: touch `.<SCENE>_16k.zip-extracted` for every scene on disk, delete manifest.json, fetch again.
    fetched = serve(monkeypatch)
    out = raw.raw_dir("demand")
    for scene in ("A", "B"):
        (out / scene).mkdir(parents=True)
        (out / scene / "ch01.wav").write_bytes(real_wav(3))
        (out / f".{scene}_16k.zip-extracted").touch()
    demand.fetch_demand()
    assert fetched == [("SCAFE_48k.zip", "3" * 32)]  # no 16 kHz zip is downloaded or extracted again
    manifest = clean_run("demand")
    assert sorted(manifest["frames"]) == ["A/ch01.wav", "B/ch01.wav", *(f"SCAFE/ch{c:02d}.wav" for c in range(1, 17))]
    assert {"url": f"{ZENODO}/A_16k.zip/content", "md5": "1" * 32} in manifest["sources"]


@needs_ffmpeg
def test_a_48k_scene_without_its_16_channels_is_an_error(monkeypatch):
    serve(monkeypatch, scafe_channels=15)
    with pytest.raises(RuntimeError, match=r"SCAFE.*16"):
        demand.fetch_demand()
    out = raw.raw_dir("demand")
    assert not (out / "manifest.json").exists()
    assert (out / ".A_16k.zip-extracted").exists()  # the finished scenes keep their markers, so a re-run skips them
    assert not (out / ".SCAFE_48k.zip-extracted").exists()  # SCAFE has none, so a re-run downsamples it again


@needs_ffmpeg
def test_a_damaged_48k_channel_is_an_error_and_leaves_no_channel_file_and_no_marker(monkeypatch):
    serve(monkeypatch, damaged_channel=3)
    with pytest.raises(RuntimeError, match=r"SCAFE_48k\.zip/SCAFE/ch03\.wav: ffmpeg failed"):
        demand.fetch_demand()
    out = raw.raw_dir("demand")
    assert not (out / "SCAFE/ch03.wav").exists()
    assert not (out / ".SCAFE_48k.zip-extracted").exists()
    assert not (out / "manifest.json").exists()


def test_every_demand_zip_has_its_md5_in_the_code():
    assert all(re.fullmatch(r"[0-9a-f]{32}", m) for m in demand.DEMAND_MD5.values())
    entries, only_48k = demand.demand_entries(list(demand.DEMAND_MD5))
    assert (len(entries), only_48k) == (17, ["SCAFE_48k.zip"])


def test_without_ffmpeg_nothing_is_downloaded(monkeypatch):
    fetched = serve(monkeypatch)
    monkeypatch.setattr(demand.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="ffmpeg"):
        demand.fetch_demand()
    assert fetched == []
