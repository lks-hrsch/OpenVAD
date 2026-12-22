# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import gzip
import hashlib
import itertools
import types

import pytest

from fetch_support import clean_run, crash_at_manifest, orphan_archive, plain_tar, tar_with
from openvad_train import raw
from openvad_train.sources.voxpopuli import fetch as voxpopuli


HEADER = "id_|paragraph_id|session_id|speaker_id|original_text|normed_text|decoded"
HEADER += "|start_time|end_time|cer|wer|vad|split|gender"


def _write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    # mtime=0: the default gzip header holds the clock, so two writes a second apart would have different hashes.
    path.write_bytes(gzip.compress(("\n".join([HEADER, *rows]) + "\n").encode(), mtime=0))
    return path


def test_voxpopuli_stats_per_split(tmp_path):
    rows = [
        "a|p|s|1|t|t|t|3600|5400|0|0|[]|train|f",  # a non-zero start: the duration is end minus start
        "b|p|s|1|t|t|t|0|1800|0|0|[]|train|f",  # the same speaker again
        "c|p|s|None|t|t|t|0|1800|0|0|[]|train|m",
        "d|p|s|None|t|t|t|0|1800|0|0|[]|train|m",
        "e|p|s|2|t|t|t|0|360|0|0|[]|dev|m",
        "f|p|s|3|t|t|t|0|36|9|9|[]|invalid|m",
    ]
    assert voxpopuli.voxpopuli_stats(_write_table(tmp_path / "asr_xx.tsv.gz", rows)) == {
        "dev": {"hours": 0.1, "speakers": 1, "unknown_speaker_hours": 0.0},
        "invalid": {"hours": 0.0, "speakers": 1, "unknown_speaker_hours": 0.0},
        "train": {"hours": 2.0, "speakers": 1, "unknown_speaker_hours": 1.0},
    }


def test_voxpopuli_stats_read_a_field_that_starts_with_a_quote_like_the_adapter(tmp_path):
    rows = [
        'a|p|s|1|"t|t|t|0|1800|0|0|[]|train|f',  # a quote-leading field would swallow the next rows
        "b|p|s|2|t|t|t|0|1800|0|0|[]|train|f",
    ]
    stats = voxpopuli.voxpopuli_stats(_write_table(tmp_path / "asr_xx.tsv.gz", rows))
    assert stats["train"]["hours"] == 1.0
    assert stats["train"]["speakers"] == 2


def test_voxpopuli_with_a_truncated_tar_keeps_the_archive_and_no_marker(monkeypatch):
    monkeypatch.setattr(voxpopuli, "VOXPOPULI_LANGS", ())
    monkeypatch.setattr(voxpopuli, "VOXPOPULI_YEARS", (2009,))

    def fake_download_ranges(url, dest, **_):
        dest.parent.mkdir(parents=True, exist_ok=True)
        plain_tar(dest, hole=True)
        return dest

    monkeypatch.setattr(voxpopuli, "download_ranges", fake_download_ranges)
    with pytest.raises(RuntimeError, match="ends at byte"):
        voxpopuli.fetch_voxpopuli()
    out = raw.raw_dir("voxpopuli")
    assert (raw.cache_dir() / "voxpopuli-original_2009.tar").exists()
    assert not (out / ".original_2009-extracted").exists()
    assert not (out / "manifest.json").exists()


def _serve(monkeypatch, rows=("a|p|s|1|t|t|t|0|3600|0|0|[]|train|f",)):
    """Fake the table and the two year archives; returns the `sha256` each download was asked to check, by name."""
    monkeypatch.setattr(voxpopuli, "VOXPOPULI_LANGS", ("xx",))
    monkeypatch.setattr(voxpopuli, "VOXPOPULI_YEARS", (2009, 2010))
    asked = {}

    def fake_download(url, dest, **kw):
        asked[dest.name] = kw.get("sha256")
        return _write_table(dest, rows)

    def fake_download_ranges(url, dest, **kw):
        asked[dest.name] = kw.get("sha256")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tar_with(dest, f"{dest.stem.split('_')[1]}/s.ogg", b"o")
        return dest

    monkeypatch.setattr(voxpopuli, "download", fake_download)
    monkeypatch.setattr(voxpopuli, "download_ranges", fake_download_ranges)
    return asked


def test_fetch_voxpopuli_resumes_after_a_year_marker_and_records_stats_and_sources(monkeypatch):
    asked = _serve(monkeypatch, ["a|p|s|1|t|t|t|0|3600|0|0|[]|train|f", "b|p|s|None|t|t|t|0|1800|0|0|[]|train|m"])
    out = raw.raw_dir("voxpopuli")
    out.mkdir(parents=True)
    (out / ".original_2009-extracted").touch()  # a crash after the marker of 2009
    orphan_archive("voxpopuli-original_2009.tar")
    voxpopuli.fetch_voxpopuli()
    assert [name for name in asked if name.endswith(".tar")] == ["voxpopuli-original_2010.tar"]
    assert (out / "raw_audios/2010/s.ogg").exists()
    manifest = clean_run("voxpopuli")
    assert manifest["languages"]["xx"] == {"train": {"hours": 1.5, "speakers": 1, "unknown_speaker_hours": 0.5}}
    url = voxpopuli.VOXPOPULI_URL
    assert [x["url"] for x in manifest["sources"]] == [
        f"{url}/annotations/asr/asr_xx.tsv.gz",
        f"{url}/audios/original_2009.tar",
        f"{url}/audios/original_2010.tar",
    ]


def test_voxpopuli_first_fetch_records_every_sha256_and_a_pin_is_checked(monkeypatch, capsys):
    asked = _serve(monkeypatch)
    pin = hashlib.sha256(b"pinned").hexdigest()
    monkeypatch.setattr(voxpopuli, "VOXPOPULI_SHA256", {"original_2010.tar": pin})
    voxpopuli.fetch_voxpopuli()
    assert asked == {"asr_xx.tsv.gz": None, "voxpopuli-original_2009.tar": None, "voxpopuli-original_2010.tar": pin}
    sources = {x["url"].rsplit("/", 1)[1]: x["sha256"] for x in clean_run("voxpopuli")["sources"]}
    assert sources["original_2010.tar"] == pin
    assert all(len(h) == 64 for h in sources.values())
    printed = capsys.readouterr().out
    assert sources["original_2009.tar"] in printed
    assert sources["asr_xx.tsv.gz"] in printed
    assert pin not in printed


def test_voxpopuli_resumed_after_a_crash_still_records_every_first_fetch_hash(monkeypatch, capsys):
    # A gzip header holds the clock: this one moves a second per header, as a second boundary between the runs would.
    ticks = itertools.count(1_800_000_000)
    monkeypatch.setattr(gzip, "time", types.SimpleNamespace(time=lambda: float(next(ticks))))
    _serve(monkeypatch)
    monkeypatch.setattr(voxpopuli, "VOXPOPULI_SHA256", {})
    write_manifest = crash_at_manifest(monkeypatch, voxpopuli)
    with pytest.raises(OSError, match="share gone"):
        voxpopuli.fetch_voxpopuli()
    printed = capsys.readouterr().out
    monkeypatch.setattr(voxpopuli, "write_manifest", write_manifest)
    monkeypatch.setattr(voxpopuli, "download_ranges", lambda *_, **__: pytest.fail("must not download"))
    voxpopuli.fetch_voxpopuli()
    sources = clean_run("voxpopuli")["sources"]
    assert [x["url"].rsplit("/", 1)[1] for x in sources] == ["asr_xx.tsv.gz", "original_2009.tar", "original_2010.tar"]
    assert all(len(x["sha256"]) == 64 and x["sha256"] in printed for x in sources)
