# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import hashlib
import itertools
import time
import types
import zipfile

import pytest

from fetch_support import archive_with, clean_run, crash_at_manifest, orphan_archive
from openvad_train import raw
from openvad_train.sources.ami import fetch as ami


def test_ami_headsets_keep_partition_meetings_and_their_channels():
    xml = (
        '<meeting observation="ES2002a" duration="1"><speaker channel="0"/><speaker channel="1"/></meeting>'
        '<meeting observation="EN2001a" duration="1"><speaker channel="4"/><speaker channel="0"/></meeting>'
        '<meeting observation="IB4005" duration="1"><speaker channel="0"/></meeting>'
    )
    assert ami.ami_headsets(xml) == {"ES2002a": [0, 1], "EN2001a": [0, 4]}


def test_ami_partition_sessions_do_not_overlap():
    sets = [set(v) for v in ami.AMI_PARTITION.values()]
    assert not sets[0] & sets[1]
    assert not sets[0] & sets[2]
    assert not sets[1] & sets[2]


def _fake_ami(monkeypatch, meetings: dict[str, int], members: dict[str, bytes], *, damaged=False):
    """Fake both downloads, with `meetings` as meeting: headset count; returns the headset archive requests."""
    xml = "".join(
        f'<meeting observation="{m}" duration="1">'
        + "".join(f'<speaker channel="{c}"/>' for c in range(n))
        + "</meeting>"
        for m, n in meetings.items()
    )
    fetched = []

    def fake_download(url, dest, **_):
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest, "w") as z:
            # A ZipInfo has a fixed date; a bare name takes the clock, so a later rewrite would hash differently.
            z.writestr(zipfile.ZipInfo("corpusResources/meetings.xml"), xml)
        return dest

    def fake_download_ranges(url, dest, **_):
        fetched.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        archive_with(dest, members, bad_crc=damaged)
        return dest

    monkeypatch.setattr(ami, "download", fake_download)
    monkeypatch.setattr(ami, "download_ranges", fake_download_ranges)
    return fetched


def test_ami_extracts_only_partition_headsets_and_lists_missing(monkeypatch):
    # ES2002a.Headset-1 is absent; IB4005 is outside the partition; Array1-01 is not a headset.
    names = [
        "ES2002a/audio/ES2002a.Headset-0.wav",
        "EN2001a/audio/EN2001a.Headset-0.wav",
        "ES2004a/audio/ES2004a.Headset-0.wav",
        "IB4005/audio/IB4005.Headset-0.wav",
        "ES2002a/audio/ES2002a.Array1-01.wav",
    ]
    meetings = {"ES2002a": 2, "EN2001a": 1, "ES2004a": 1}
    fetched = _fake_ami(monkeypatch, meetings, {n: n.encode() for n in names})
    ami.fetch_ami()
    out = raw.raw_dir("ami")
    assert fetched == [ami.AMI_HEADSET_URL]
    assert sorted(p.relative_to(out / "audio").as_posix() for p in (out / "audio").rglob("*.wav")) == [
        "EN2001a/EN2001a.Headset-0.wav",
        "ES2002a/ES2002a.Headset-0.wav",
        "ES2004a/ES2004a.Headset-0.wav",
    ]
    assert (out / "audio/ES2002a/ES2002a.Headset-0.wav").read_bytes() == b"ES2002a/audio/ES2002a.Headset-0.wav"
    manifest = clean_run("ami")
    assert "CC BY-NC-SA 2.0 (modified)" in manifest["licence"]
    assert manifest["missing"] == ["ES2002a.Headset-1.wav"]
    assert manifest["meetings"] == {"train": ["EN2001a", "ES2002a"], "dev": [], "test": ["ES2004a"]}


def test_ami_keeps_the_archive_when_no_member_matches(monkeypatch):
    # A prefix on every member name, as a different archive layout would have.
    members = {"amicorpus/ES2002a/audio/ES2002a.Headset-0.wav": b"x"}
    _fake_ami(monkeypatch, {"ES2002a": 1}, members)
    with pytest.raises(RuntimeError, match="no wanted headset"):
        ami.fetch_ami()
    out = raw.raw_dir("ami")
    assert (raw.cache_dir() / "ami-headset.tar.gz").exists()
    assert not (out / ".headset-extracted").exists()
    assert not (out / "manifest.json").exists()


def test_ami_rejects_an_archive_with_a_bad_crc(monkeypatch):
    # OpenSLR 16 publishes no checksum, so the gzip CRC is the only check of the bytes.
    members = {"ES2002a/audio/ES2002a.Headset-0.wav": b"x"}
    _fake_ami(monkeypatch, {"ES2002a": 1}, members, damaged=True)
    with pytest.raises(RuntimeError, match="delete it to refetch"):
        ami.fetch_ami()
    out = raw.raw_dir("ami")
    assert (raw.cache_dir() / "ami-headset.tar.gz").exists()
    assert not (out / ".headset-extracted").exists()
    assert not (out / "manifest.json").exists()


def test_ami_marker_skips_the_archive_and_deletes_an_orphan(monkeypatch):
    # A crash after the marker: the audio is on disk and the archive is still in the cache.
    fetched = _fake_ami(monkeypatch, {"ES2002a": 1}, {})
    out = raw.raw_dir("ami")
    (out / "audio/ES2002a").mkdir(parents=True)
    (out / "audio/ES2002a/ES2002a.Headset-0.wav").write_bytes(b"old")
    (out / ".headset-extracted").touch()
    orphan_archive("ami-headset.tar.gz")
    ami.fetch_ami()
    assert fetched == []
    assert clean_run("ami")["missing"] == []


def test_ami_first_fetch_records_both_sha256s_and_a_pin_is_checked(monkeypatch, capsys):
    pin = hashlib.sha256(b"pinned").hexdigest()
    _fake_ami(monkeypatch, {"ES2002a": 1}, {"ES2002a/audio/ES2002a.Headset-0.wav": b"x"})
    asked = {}

    def spy(fake):
        def wrapper(url, dest, **kw):
            asked[dest.name] = kw.get("sha256")
            return fake(url, dest, **kw)

        return wrapper

    monkeypatch.setattr(ami, "download", spy(ami.download))
    monkeypatch.setattr(ami, "download_ranges", spy(ami.download_ranges))
    monkeypatch.setattr(ami, "AMI_SHA256", {"headset.tar.gz": pin})
    ami.fetch_ami()
    assert asked == {ami.AMI_ANNOTATIONS: None, "ami-headset.tar.gz": pin}
    zip_source, headset_source = clean_run("ami")["sources"]
    assert headset_source["sha256"] == pin
    assert len(zip_source["sha256"]) == 64
    assert zip_source["sha256"] in capsys.readouterr().out


def test_ami_resumed_after_a_crash_still_records_the_first_fetch_hash(monkeypatch, capsys):
    # A zip member holds the clock (to two seconds): this one moves two seconds per member, as a boundary would.
    ticks = itertools.count(1_800_000_000, 2)
    clock = types.SimpleNamespace(time=lambda: float(next(ticks)), localtime=time.localtime)
    monkeypatch.setattr(zipfile, "time", clock)
    fetched = _fake_ami(monkeypatch, {"ES2002a": 1}, {"ES2002a/audio/ES2002a.Headset-0.wav": b"x"})
    monkeypatch.setattr(ami, "AMI_SHA256", {})
    write_manifest = crash_at_manifest(monkeypatch, ami)
    with pytest.raises(OSError, match="share gone"):
        ami.fetch_ami()
    printed = capsys.readouterr().out
    monkeypatch.setattr(ami, "write_manifest", write_manifest)
    ami.fetch_ami()
    assert len(fetched) == 1  # the second run found the marker and downloaded no archive
    zip_source, headset_source = clean_run("ami")["sources"]
    assert len(headset_source["sha256"]) == 64
    assert headset_source["sha256"] in printed
    assert zip_source["sha256"] in printed
