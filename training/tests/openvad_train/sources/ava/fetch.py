# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import hashlib
import re
import subprocess
from pathlib import Path

import pytest

from fetch_support import FakeResp, clean_run
from openvad_train import raw
from openvad_train.raw import file_hash
from openvad_train.sources.ava import fetch as ava


def test_mirror_map_reports_missing():
    labels = "b,900,905.6,NO_SPEECH\na,900,901,CLEAN_SPEECH\na,901,910,NO_SPEECH\nc,900,950,X\nc,950,960,X\n"
    found, missing = ava.ava_mirror_map(ava.ava_video_ids(labels), "a.mkv\nb.mp4\nzz.webm\n")
    assert found == {"a": "a.mkv", "b": "b.mp4"}
    assert missing == ["c"]


def test_pin_table_is_seeded_and_well_formed():
    pins = ava.AVA_AUDIO_SHA256
    assert len(pins) == 151
    assert list(pins) == sorted(pins)
    assert all(video_id for video_id in pins)
    assert all(re.fullmatch(r"[0-9a-f]{64}", sha) for sha in pins.values())


def test_ffmpeg_cmd_cuts_labelled_span_without_resampling(tmp_path):
    cmd = ava.ava_ffmpeg_cmd("https://x/a.mkv", tmp_path / "a.flac")
    assert cmd[cmd.index("-ss") + 1] == "900"
    assert cmd.index("-ss") < cmd.index("-i")
    assert cmd[cmd.index("-t") + 1] == "900"
    assert cmd.index("-t") > cmd.index("-i")
    assert not {"-to", "-ar", "-ac"} & set(cmd)
    assert cmd[cmd.index("-rw_timeout") + 1] == ava.RW_TIMEOUT_US
    assert cmd.index("-rw_timeout") < cmd.index("-i")
    assert cmd[cmd.index("-vn") : cmd.index("-vn") + 3] == ["-vn", "-c:a", "flac"]


@pytest.mark.parametrize("missing", ["ffmpeg", "ffprobe"])
def test_fetch_ava_without_ffmpeg_or_ffprobe_downloads_nothing(monkeypatch, missing):
    monkeypatch.setattr(ava.shutil, "which", lambda name: None if name == missing else f"/usr/bin/{name}")
    monkeypatch.setattr(ava, "download", lambda *_, **__: pytest.fail("must not download"))
    with pytest.raises(RuntimeError, match="need both ffmpeg and ffprobe"):
        ava.fetch_ava()
    assert not raw.raw_dir("ava-speech").exists()


def test_fetch_ava_reports_cause_per_failed_video(monkeypatch):
    _, out = _ava_stub(monkeypatch, {})

    def fake_run(cmd, **_):
        if cmd[0] == "ffprobe" and cmd[-1].endswith("a.mkv"):
            raise subprocess.CalledProcessError(1, cmd, stderr="HTTP error 403 Forbidden\n")
        if "-i" in cmd:
            Path(cmd[-1]).write_bytes(b"partial")
            raise subprocess.CalledProcessError(1, cmd, stderr="Connection reset")
        return subprocess.CompletedProcess(cmd, 0, stdout="0.0\n")

    monkeypatch.setattr(ava.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="ffmpeg/ffprobe") as err:
        ava.fetch_ava()
    assert "a: ffprobe exited 1: HTTP error 403 Forbidden" in str(err.value)
    assert "b: ffmpeg exited 1: Connection reset" in str(err.value)
    assert not list((out / "audio").iterdir())


def _ava_stub(monkeypatch, durations):
    """Fake download and ffmpeg/ffprobe; `durations` maps video id to the cut's length, default full."""
    monkeypatch.setattr(ava, "require_ffmpeg", lambda: None)
    cmds: list[list[str]] = []

    def fake_download(url, dest, **_):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("a,900,901,X\nb,900,901,X\nc,900,901,X\n" if url == ava.AVA_LABELS else "a.mkv\nb.mkv\n")
        return dest

    def fake_run(cmd, **_):
        cmds.append(cmd)
        if cmd[:2] == ["ffmpeg", "-version"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="ffmpeg version 7.1 Copyright\nbuilt with clang\n")
        if cmd[0] == "ffmpeg":
            Path(cmd[-1]).write_bytes(Path(cmd[cmd.index("-i") + 1]).name.encode())
            return subprocess.CompletedProcess(cmd, 0, stdout="")
        if "format=duration" in cmd:
            stem = Path(cmd[-1]).name.split(".")[0]
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{durations.get(stem, 900.0)}\n")
        return subprocess.CompletedProcess(cmd, 0, stdout="0.5\n" if cmd[-1].endswith("a.mkv") else "N/A\n")

    monkeypatch.setattr(ava, "download", fake_download)
    monkeypatch.setattr(ava.subprocess, "run", fake_run)
    return cmds, raw.raw_dir("ava-speech")


def test_fetch_ava_records_provenance_and_uses_timeouts(monkeypatch):
    cmds, out = _ava_stub(monkeypatch, {})
    ava.fetch_ava()
    m = clean_run("ava-speech")
    assert m["ffmpeg"] == "ffmpeg version 7.1 Copyright"
    assert m["audio"] == {
        "a": {"sha256": file_hash(out / "audio/a.flac", "sha256"), "start_time": 0.5},
        "b": {"sha256": file_hash(out / "audio/b.flac", "sha256")},
    }
    assert (m["videos"], m["unpinned"], m["missing"]) == (2, 2, 1)
    assert (out / "missing.txt").read_text() == "c\n"
    probes = [c for c in cmds if "format=start_time" in c]
    assert len(probes) == 2
    assert all(c[c.index("-rw_timeout") + 1] == ava.RW_TIMEOUT_US and c[-1].startswith("https://") for c in probes)
    assert all(c.index("-rw_timeout") < len(c) - 2 for c in probes)


def _pin(name):
    """The SHA-256 of a cut file as the stub writes it: the bytes of its video file name."""
    return hashlib.sha256(f"{name}.mkv".encode()).hexdigest()


def _pins(monkeypatch, pins):
    monkeypatch.setattr(ava, "AVA_AUDIO_SHA256", pins)


@pytest.mark.parametrize("pinned", [(), ("a",), ("a", "b")], ids=["unpinned", "mixed", "pinned"])
def test_fetch_ava_prints_one_block_of_the_unpinned_hashes_and_records_every_cut(monkeypatch, capsys, pinned):
    _ava_stub(monkeypatch, {})
    _pins(monkeypatch, {name: _pin(name) for name in pinned})
    ava.fetch_ava()
    unpinned = [name for name in ("a", "b") if name not in pinned]
    header = (
        f"AVA-Speech: {len(unpinned)} of 2 videos have no pin yet; commit the first fetch's SHA-256 hashes to"
        " AVA_AUDIO_SHA256 in sources/ava/fetch.py:\n"
    )
    block = "".join(f'    "{name}": "{_pin(name)}",\n' for name in unpinned)
    assert capsys.readouterr().out == (header + block if unpinned else "")
    m = clean_run("ava-speech")
    assert m["unpinned"] == len(unpinned)
    assert {i: v["sha256"] for i, v in m["audio"].items()} == {"a": _pin("a"), "b": _pin("b")}


def test_fetch_ava_pinned_mismatch_fails_naming_video_hashes_and_keeps_the_file(monkeypatch, capsys):
    _, out = _ava_stub(monkeypatch, {})
    _pins(monkeypatch, {"a": "0" * 64, "b": _pin("b")})
    with pytest.raises(RuntimeError, match="1 cuts do not match their pin") as err:
        ava.fetch_ava()
    assert f"a: sha256 mismatch for a.flac: expected {'0' * 64}, got {_pin('a')}" in str(err.value)
    assert "ffmpeg/ffprobe" not in str(err.value)
    assert "b:" not in str(err.value)
    assert (out / "audio/a.flac").exists()
    assert not (out / "manifest.json").exists()
    assert capsys.readouterr().out == ""


def test_fetch_ava_pin_mismatch_names_the_way_to_re_pin(monkeypatch):
    _, out = _ava_stub(monkeypatch, {})
    _pins(monkeypatch, {"a": "0" * 64})
    with pytest.raises(RuntimeError) as err:
        ava.fetch_ava()
    hint = str(err.value).splitlines()[-1]
    assert str(out / "audio") in hint
    assert "AVA_AUDIO_SHA256" in hint
    assert "re-run" in hint


def test_fetch_ava_an_empty_pin_is_checked_not_skipped(monkeypatch):
    _ava_stub(monkeypatch, {})
    _pins(monkeypatch, {"a": "", "b": _pin("b")})
    with pytest.raises(RuntimeError, match="1 cuts do not match their pin") as err:
        ava.fetch_ava()
    assert f"a: sha256 mismatch for a.flac: expected , got {_pin('a')}" in str(err.value)


def test_fetch_ava_reports_short_cuts_and_pin_misses_under_their_own_headers(monkeypatch):
    _ava_stub(monkeypatch, {"a": 898.0})
    _pins(monkeypatch, {"b": "0" * 64})
    with pytest.raises(RuntimeError) as err:
        ava.fetch_ava()
    text = str(err.value)
    assert "AVA-Speech: ffmpeg/ffprobe failed for 1 videos:\n  a: short output: 898.0 s" in text
    assert "AVA-Speech: 1 cuts do not match their pin:\n  b: sha256 mismatch for b.flac" in text


def test_fetch_ava_finished_file_is_checked_against_its_pin(monkeypatch, capsys):
    cmds, out = _ava_stub(monkeypatch, {})
    (out / "audio").mkdir(parents=True)
    (out / "audio/a.flac").write_bytes(b"done")
    _pins(monkeypatch, {"a": hashlib.sha256(b"done").hexdigest(), "b": _pin("b")})
    ava.fetch_ava()
    assert not [c for c in cmds if c[0] == "ffmpeg" and "-i" in c and c[c.index("-i") + 1].endswith("a.mkv")]
    assert clean_run("ava-speech")["audio"]["a"]["sha256"] == hashlib.sha256(b"done").hexdigest()
    assert capsys.readouterr().out == ""


def test_fetch_ava_finished_file_without_a_pin_is_recorded_and_printed(monkeypatch, capsys):
    _, out = _ava_stub(monkeypatch, {})
    (out / "audio").mkdir(parents=True)
    (out / "audio/a.flac").write_bytes(b"done")
    _pins(monkeypatch, {"b": _pin("b")})
    ava.fetch_ava()
    assert clean_run("ava-speech")["audio"]["a"]["sha256"] == hashlib.sha256(b"done").hexdigest()
    assert capsys.readouterr().out.splitlines()[1:] == [f'    "a": "{hashlib.sha256(b"done").hexdigest()}",']


def test_fetch_ava_finished_file_that_misses_its_pin_fails_and_is_not_deleted(monkeypatch):
    _, out = _ava_stub(monkeypatch, {})
    (out / "audio").mkdir(parents=True)
    (out / "audio/a.flac").write_bytes(b"done")
    _pins(monkeypatch, {"a": "0" * 64})
    with pytest.raises(RuntimeError, match=r"do not match their pin:\n  a: sha256 mismatch for a\.flac"):
        ava.fetch_ava()
    assert (out / "audio/a.flac").read_bytes() == b"done"


def test_fetch_ava_short_cut_is_failed_and_removed(monkeypatch):
    _, out = _ava_stub(monkeypatch, {"a": 898.0})
    with pytest.raises(RuntimeError, match="ffmpeg/ffprobe") as err:
        ava.fetch_ava()
    assert "a: short output: 898.0 s" in str(err.value)
    assert not list((out / "audio").glob("a*"))
    assert (out / "audio/b.flac").exists()
    assert not (out / "manifest.json").exists()


def test_fetch_ava_short_finished_file_is_reported_not_deleted(monkeypatch):
    _, out = _ava_stub(monkeypatch, {"a": 5.0})
    (out / "audio").mkdir(parents=True)
    (out / "audio/a.flac").write_bytes(b"short")
    with pytest.raises(RuntimeError, match=r"a: short output: 5\.0 s"):
        ava.fetch_ava()
    assert (out / "audio/a.flac").read_bytes() == b"short"


@pytest.mark.parametrize("changed", ["labels", "file list"])
def test_fetch_ava_rejects_a_changed_list(monkeypatch, changed):
    served = {ava.AVA_LABELS: b"a,900,901,X\n", ava.AVA_FILE_LIST: b"a.mkv\n"}
    pins = {url: hashlib.sha256(body).hexdigest() for url, body in served.items()}
    pins[ava.AVA_LABELS if changed == "labels" else ava.AVA_FILE_LIST] = "0" * 64
    monkeypatch.setattr(ava, "AVA_LABELS_SHA256", pins[ava.AVA_LABELS])
    monkeypatch.setattr(ava, "AVA_FILE_LIST_SHA256", pins[ava.AVA_FILE_LIST])
    monkeypatch.setattr(ava, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(raw.urllib.request, "urlopen", lambda req, **_: FakeResp([served[req.full_url]]))

    def no_subprocess(cmd, **_):
        pytest.fail(f"subprocess.run called: {cmd}")

    monkeypatch.setattr(ava.subprocess, "run", no_subprocess)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        ava.fetch_ava()
    assert not (raw.raw_dir("ava-speech") / "manifest.json").exists()
