# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import datetime
import gzip
import hashlib
import io
import json
import os
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import urllib.error
import urllib.request
import zlib
from email.message import Message
from http.client import HTTPMessage
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from fetch_support import INCOMPRESSIBLE_MEMBERS, FakeResp, archive_with, http_error, plain_tar, tar_gz_bytes, tar_with
from openvad_train import raw


@pytest.mark.parametrize(("env", "expected"), [(None, "data"), ("rel", "rel")])
def test_data_dir_is_absolute(monkeypatch, tmp_path, env, expected):
    monkeypatch.chdir(tmp_path)
    if env is None:
        monkeypatch.delenv("OPENVAD_DATA_DIR", raising=False)
    else:
        monkeypatch.setenv("OPENVAD_DATA_DIR", env)
    assert raw.data_dir().is_absolute()
    assert raw.data_dir().resolve() == (tmp_path / expected).resolve()


OPENVAD_BLOB = "08e785a026ab86e2655e1fcb295a81b30255004a"  # `printf openvad | git hash-object --stdin`
MD5_ZERO = "0" * 32


@pytest.mark.parametrize(
    ("hash_kw", "message"),
    [
        pytest.param({"md5": MD5_ZERO}, MD5_ZERO, id="md5"),
        pytest.param(
            {"git_blob": OPENVAD_BLOB}, rf"git-blob mismatch for f\.bin\.part: expected {OPENVAD_BLOB}", id="git-blob"
        ),
    ],
)
def test_download_refuses_a_file_that_fails_its_hash_and_keeps_nothing(monkeypatch, tmp_path, hash_kw, message):
    monkeypatch.setattr(raw.urllib.request, "urlopen", lambda req, **_: FakeResp([b"openvad and more"]))
    with pytest.raises(ValueError, match=message):
        raw.download("https://x/f", tmp_path / "f.bin", **hash_kw)
    assert not (tmp_path / "f.bin").exists()
    assert not (tmp_path / "f.bin.part").exists()


def test_download_through_the_real_urllib_writes_the_file_and_leaves_no_part(tmp_path):
    # A file:// response has status None and no length, unlike the FakeResp of the other download tests.
    src = tmp_path / "src.bin"
    src.write_bytes(b"openvad")
    out = raw.download(src.as_uri(), tmp_path / "f.bin", md5=hashlib.md5(b"openvad").hexdigest())
    assert out.read_bytes() == b"openvad"
    assert not (tmp_path / "f.bin.part").exists()


def test_download_truncated_close_keeps_part_for_resume(monkeypatch, tmp_path):
    seen = {}

    def fake_urlopen(req, **kw):
        seen.update(kw)
        return FakeResp([b"abc"], length=7)

    monkeypatch.setattr(raw.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(ConnectionError, match="7 bytes missing"):
        raw.download("https://x/f", tmp_path / "f.bin")
    assert (tmp_path / "f.bin.part").read_bytes() == b"abc"
    assert not (tmp_path / "f.bin").exists()
    assert seen["timeout"] == raw.TIMEOUT_S


def test_hf_tree_refuses_a_paginated_listing(monkeypatch):
    headers = Message()
    headers["Link"] = '<https://huggingface.co/api/next>; rel="next"'
    monkeypatch.setattr(raw.urllib.request, "urlopen", lambda *_, **__: FakeResp([b"[]"], headers=headers))
    with pytest.raises(RuntimeError, match="paginated"):
        raw.hf_tree("o/r", "rev")


@pytest.mark.parametrize(
    "hash_kw", [{"md5": hashlib.md5(b"openvad").hexdigest()}, {"git_blob": OPENVAD_BLOB}], ids=["md5", "git-blob"]
)
def test_download_416_on_complete_part_finishes(monkeypatch, tmp_path, hash_kw):
    (tmp_path / "f.bin.part").write_bytes(b"openvad")

    def fake_urlopen(req, **_):
        raise http_error(416)  # no Content-Range: only the hash can tell

    monkeypatch.setattr(raw.urllib.request, "urlopen", fake_urlopen)
    out = raw.download("https://x/f", tmp_path / "f.bin", **hash_kw)
    assert out.read_bytes() == b"openvad"
    assert not (tmp_path / "f.bin.part").exists()


@pytest.mark.parametrize(
    ("content_range", "hash_kw", "requests"),
    [
        pytest.param("bytes */18", {}, ["bytes=18-"], id="no-hash-same-size"),
        pytest.param("bytes */7", {}, ["bytes=18-", None], id="no-hash-other-size"),
        pytest.param(None, {}, ["bytes=18-", None], id="no-hash-no-size"),
        pytest.param(
            None, {"md5": hashlib.md5(b"openvad").hexdigest()}, ["bytes=18-", None], id="hash-refuses-the-part"
        ),
    ],
)
def test_download_416_on_a_stale_part_restarts_unless_its_size_matches(
    monkeypatch, tmp_path, content_range, hash_kw, requests
):
    part = tmp_path / "f.bin.part"
    part.write_bytes(b"stale-and-too-long")
    calls = []

    def fake_urlopen(req, **_):
        calls.append(req.get_header("Range"))
        if len(calls) == 1:
            raise http_error(416, content_range)
        return FakeResp([b"openvad"])

    monkeypatch.setattr(raw.urllib.request, "urlopen", fake_urlopen)
    out = raw.download("https://x/f", tmp_path / "f.bin", **hash_kw)
    assert out.read_bytes() == (b"stale-and-too-long" if content_range == "bytes */18" else b"openvad")
    assert calls == requests
    assert not part.exists()


def test_download_sends_headers_on_resume(monkeypatch, tmp_path):
    (tmp_path / "f.bin.part").write_bytes(b"ope")
    seen = []

    def fake_urlopen(req, **_):
        seen.append((req.get_header("Authorization"), req.get_header("Range")))
        return FakeResp([b"nvad"], status=206)

    monkeypatch.setattr(raw.urllib.request, "urlopen", fake_urlopen)
    out = raw.download("https://x/f", tmp_path / "f.bin", headers={"Authorization": "Bearer t"})
    assert out.read_bytes() == b"openvad"
    assert seen == [("Bearer t", "bytes=3-")]


def _length(size):
    headers = Message()
    headers["Content-Length"] = str(size)
    return headers


def _range_server(monkeypatch, data, fail_starts=(), short_starts=(), seen=None):
    """Fake urlopen serving `data` by Range only (HEAD is refused); it requires a timeout on every request.

    Pieces starting in `fail_starts` always fail, those in `short_starts` end after one byte. Returns the piece starts
    requested; the size probe is not among them. `seen` collects every request's Authorization.
    """
    requested = []

    def fake_urlopen(req, *, timeout):
        assert timeout
        assert req.get_method() == "GET"
        if seen is not None:
            seen.append(req.get_header("Authorization"))
        if req.get_header("Range") == "bytes=0-0":
            headers = Message()
            headers["Content-Range"] = f"bytes 0-0/{len(data)}"
            return FakeResp([data[:1]], status=206, headers=headers)
        start, end = map(int, req.get_header("Range").removeprefix("bytes=").split("-"))
        requested.append(start)
        if start in fail_starts:
            raise ConnectionResetError("reset")
        return FakeResp([data[start : start + 1 if start in short_starts else end + 1]], status=206)

    monkeypatch.setattr(raw.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(raw, "PIECE", 4)
    monkeypatch.setattr(raw.time, "sleep", lambda _: None)
    return requested


def test_download_ranges_resumes_only_missing_pieces(monkeypatch, tmp_path):
    data = b"0123456789abcdefghij"
    _range_server(monkeypatch, data, fail_starts={8})
    dest = tmp_path / "a.tar"
    with pytest.raises(ConnectionError, match="1 pieces failed"):
        raw.download_ranges("https://x/a.tar", dest, jobs=2)
    assert not dest.exists()
    assert sorted(map(int, (tmp_path / "a.tar.pieces").read_text().split())) == [0, 4, 12, 16]
    requested = _range_server(monkeypatch, data)
    assert raw.download_ranges("https://x/a.tar", dest, jobs=2).read_bytes() == data
    assert requested == [8]
    assert not (tmp_path / "a.tar.pieces").exists()


def test_fetch_piece_retries_a_transient_error_with_growing_backoff(monkeypatch, tmp_path):
    part = tmp_path / "a.part"
    part.write_bytes(bytes(4))
    answers = [http_error(500), ConnectionResetError("reset"), FakeResp([b"data"], status=206)]
    sleeps = []

    def fake_urlopen(req, **_):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(raw.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(raw.time, "sleep", sleeps.append)
    monkeypatch.setattr(raw, "PIECE_TRIES", 3)
    raw._fetch_piece("https://x/a", part, 0, 4)
    assert part.read_bytes() == b"data"
    assert 0 < sleeps[0] < sleeps[1]


@pytest.mark.parametrize("code", [401, 403])
def test_fetch_piece_raises_an_expired_link_at_once(monkeypatch, tmp_path, code):
    calls = []

    def fake_urlopen(req, **_):
        calls.append(1)
        raise http_error(code)

    monkeypatch.setattr(raw.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(raw.time, "sleep", lambda _: pytest.fail("must not back off"))
    with pytest.raises(urllib.error.HTTPError) as err:
        raw._fetch_piece("https://x/a", tmp_path / "a.part", 0, 4)
    assert err.value.code == code
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("new_url", "keeps"),
    [("https://hf.co/g", True), ("https://cdn.example/f", False), ("http://hf.co/g", False)],
)
def test_redirect_keeps_authorization_only_on_the_same_https_host(new_url, keeps):
    handler = raw._DropAuthOnCrossHostRedirect()
    req = urllib.request.Request("https://hf.co/f", headers={"Authorization": "Bearer t", "Range": "bytes=0-"})
    new = handler.redirect_request(req, io.BytesIO(), 302, "Found", HTTPMessage(), new_url)
    assert new is not None
    assert new.has_header("Authorization") == keeps
    assert new.get_header("Range") == "bytes=0-"


def test_the_auth_dropping_redirect_handler_is_installed():
    # The handler is tested alone above; this checks that urlopen uses it instead of urllib's default.
    opener = urllib.request._opener  # pyright: ignore[reportAttributeAccessIssue]
    assert opener is not None
    assert any(isinstance(h, raw._DropAuthOnCrossHostRedirect) for h in opener.handlers)


def test_download_ranges_rejects_ignored_range(monkeypatch, tmp_path):
    def fake_urlopen(req, **_):
        return FakeResp([b"0123456789"], headers=_length(10))

    monkeypatch.setattr(raw.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(raw.time, "sleep", lambda _: None)
    with pytest.raises(ConnectionError, match="ignored the range"):
        raw.download_ranges("https://x/a.tar", tmp_path / "a.tar")


def test_download_ranges_sends_headers_on_every_request(monkeypatch, tmp_path):
    data = b"0123456789abcdefghij"
    seen = []
    requested = _range_server(monkeypatch, data, seen=seen)
    out = raw.download_ranges(
        "https://x/a.tar",
        tmp_path / "a.tar",
        sha256=hashlib.sha256(data).hexdigest(),
        headers={"Authorization": "Bearer t"},
    )
    assert out.read_bytes() == data
    assert sorted(requested) == [0, 4, 8, 12, 16]
    assert seen == ["Bearer t"] * 6


@pytest.mark.parametrize("algo", ["md5", "sha256"])
def test_download_ranges_hash_mismatch_restarts_cleanly(monkeypatch, tmp_path, algo):
    _range_server(monkeypatch, b"0123456789")
    expected: dict[str, Any] = {algo: "0" * 32}
    with pytest.raises(ValueError, match=f"{algo} mismatch"):
        raw.download_ranges("https://x/a.zip", tmp_path / "a.zip", **expected)
    assert not list(tmp_path.iterdir())


def test_short_piece_is_not_logged_and_fails(monkeypatch, tmp_path):
    # Without the length check the hole stays zero-filled and, with no hash, is renamed to dest.
    _range_server(monkeypatch, b"0123456789ab", short_starts={4})
    with pytest.raises(ConnectionError, match="1 pieces failed"):
        raw.download_ranges("https://x/a.tar", tmp_path / "a.tar", jobs=1)
    assert not (tmp_path / "a.tar").exists()
    assert sorted(map(int, (tmp_path / "a.tar.pieces").read_text().split())) == [0, 8]


def _record_synced_offsets(monkeypatch):
    # The file position of the synced descriptor shows the bytes were written and flushed before the sync.
    synced = []
    monkeypatch.setattr(raw.os, "fsync", lambda fd: synced.append(os.lseek(fd, 0, os.SEEK_CUR)))
    return synced


def test_download_syncs_the_part_before_the_rename(monkeypatch, tmp_path):
    monkeypatch.setattr(raw.urllib.request, "urlopen", lambda *_, **__: FakeResp([b"openvad"]))
    synced = _record_synced_offsets(monkeypatch)
    raw.download("https://x/f", tmp_path / "f.bin")
    assert synced == [7]
    assert (tmp_path / "f.bin").read_bytes() == b"openvad"


def test_pieces_are_synced_before_they_are_logged(monkeypatch, tmp_path):
    _range_server(monkeypatch, b"0123456789ab")
    synced = _record_synced_offsets(monkeypatch)
    raw.download_ranges("https://x/a.tar", tmp_path / "a.tar", jobs=1)
    assert synced == [4, 8, 12]


@pytest.mark.parametrize(
    ("fetch", "answer"),
    [
        pytest.param(raw.download, {"length": 7}, id="download-truncated"),
        pytest.param(raw.download_ranges, {"status": 206, "headers": _length(8)}, id="ranges-short-piece"),
        pytest.param(raw.download_ranges, {"headers": _length(8)}, id="ranges-ignored"),
    ],
)
def test_error_messages_hide_the_query_string(monkeypatch, tmp_path, fetch, answer):
    monkeypatch.setattr(raw.urllib.request, "urlopen", lambda *_, **__: FakeResp([b"0"], **answer))
    monkeypatch.setattr(raw.time, "sleep", lambda _: None)
    with pytest.raises(ConnectionError) as err:
        fetch("https://x/a?sig=SECRET", tmp_path / "a.tar")
    assert "SECRET" not in str(err.value)
    assert "https://x/a" in str(err.value)


def test_download_ranges_keeps_a_bad_dest_and_says_how_to_recover(tmp_path):
    (tmp_path / "a.tar").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match=r"sha256 mismatch.*delete it to refetch"):
        raw.download_ranges("https://x/a.tar", tmp_path / "a.tar", sha256="0" * 64)
    assert (tmp_path / "a.tar").read_bytes() == b"corrupt"


@pytest.mark.parametrize("sha256", [hashlib.sha256(b"openvad").hexdigest(), None], ids=["matching-hash", "no-hash"])
def test_download_ranges_returns_an_existing_dest_without_a_request(monkeypatch, tmp_path, sha256):
    (tmp_path / "a.tar").write_bytes(b"openvad")
    monkeypatch.setattr(raw.urllib.request, "urlopen", lambda *_, **__: pytest.fail("must not download"))
    assert raw.download_ranges("https://x/a.tar", tmp_path / "a.tar", sha256=sha256) == tmp_path / "a.tar"
    assert (tmp_path / "a.tar").read_bytes() == b"openvad"


def test_stale_pieces_log_is_dropped_when_the_size_changes(monkeypatch, tmp_path):
    # A log from an older, different-sized file must not mark pieces of the new one done.
    data = b"0123456789ab"
    (tmp_path / "a.tar.part").write_bytes(b"\0" * 20)
    (tmp_path / "a.tar.pieces").write_text("0\n4\n")
    _range_server(monkeypatch, data)
    assert raw.download_ranges("https://x/a.tar", tmp_path / "a.tar", jobs=1).read_bytes() == data


def test_resume_that_server_ignores_restarts_the_part(monkeypatch, tmp_path):
    # A 200 answer to a Range request must overwrite the part, not append to it.
    (tmp_path / "f.bin.part").write_bytes(b"ope")
    monkeypatch.setattr(raw.urllib.request, "urlopen", lambda req, **_: FakeResp([b"openvad"], status=200))
    assert raw.download("https://x/f", tmp_path / "f.bin").read_bytes() == b"openvad"


@pytest.mark.parametrize(
    "hash_kw", [{"md5": hashlib.md5(b"openvad").hexdigest()}, {"git_blob": OPENVAD_BLOB}], ids=["md5", "git-blob"]
)
def test_download_replaces_a_dest_that_fails_its_hash(monkeypatch, tmp_path, hash_kw):
    (tmp_path / "f.bin").write_bytes(b"corrupt")
    monkeypatch.setattr(raw.urllib.request, "urlopen", lambda req, **_: FakeResp([b"openvad"]))
    assert raw.download("https://x/f", tmp_path / "f.bin", **hash_kw).read_bytes() == b"openvad"


def test_download_returns_a_valid_dest_without_a_request(monkeypatch, tmp_path):
    (tmp_path / "f.bin").write_bytes(b"openvad")
    monkeypatch.setattr(raw.urllib.request, "urlopen", lambda *_, **__: pytest.fail("must not download"))
    out = raw.download("https://x/f", tmp_path / "f.bin", sha256=hashlib.sha256(b"openvad").hexdigest())
    assert out.read_bytes() == b"openvad"


@pytest.mark.parametrize(
    ("data", "oid"),
    [(b"", "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"), (b"hello\n", "ce013625030ba8dba906f756967f9e9ca394464a")],
)
def test_the_git_blob_hash_is_the_one_git_gives_a_file(tmp_path, data, oid):
    (tmp_path / "f").write_bytes(data)
    assert raw.file_hash(tmp_path / "f", "git-blob") == oid


def test_recorded_sha256_gives_a_pin_and_otherwise_prints_the_first_fetch_hash(tmp_path, capsys):
    (tmp_path / "f.bin").write_bytes(b"openvad")
    digest = hashlib.sha256(b"openvad").hexdigest()
    assert raw.recorded_sha256(tmp_path / "f.bin", {"f.bin": "1" * 64}, "f.bin") == "1" * 64
    assert capsys.readouterr().out == ""
    assert raw.recorded_sha256(tmp_path / "f.bin", {}, "f.bin") == digest
    assert digest in capsys.readouterr().out


def test_marker_sha256_takes_the_pin_then_the_hash_in_the_marker_then_nothing(tmp_path):
    marker = tmp_path / ".x-extracted"
    marker.write_text("2" * 64)
    assert raw.marker_sha256(marker, {"x": "1" * 64}, "x") == "1" * 64
    assert raw.marker_sha256(marker, {}, "x") == "2" * 64
    marker.write_text("")  # a marker of older code is empty
    assert raw.marker_sha256(marker, {}, "x") is None


def test_a_source_without_a_known_hash_has_only_its_url():
    assert raw.source("https://x/a", None) == {"url": "https://x/a"}
    assert raw.source("https://x/a", "1" * 64) == {"url": "https://x/a", "sha256": "1" * 64}


def test_download_resumes_a_part_that_the_git_blob_hash_then_checks(monkeypatch, tmp_path):
    (tmp_path / "f.bin.part").write_bytes(b"ope")
    ranges = []

    def fake_urlopen(req, **_):
        ranges.append(req.get_header("Range"))
        return FakeResp([b"nvad"], status=206)

    monkeypatch.setattr(raw.urllib.request, "urlopen", fake_urlopen)
    assert raw.download("https://x/f", tmp_path / "f.bin", git_blob=OPENVAD_BLOB).read_bytes() == b"openvad"
    assert ranges == ["bytes=3-"]
    # A stale part of the same length gets the same resume, and the hash then refuses the mixed file.
    (tmp_path / "f.bin").unlink()
    (tmp_path / "f.bin.part").write_bytes(b"stale")
    with pytest.raises(ValueError, match="git-blob mismatch"):
        raw.download("https://x/f", tmp_path / "f.bin", git_blob=OPENVAD_BLOB)


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        pytest.param({"path": "a", "oid": "1" * 40, "lfs": {"oid": "2" * 64}}, {"sha256": "2" * 64}, id="lfs"),
        pytest.param({"path": "a", "oid": "1" * 40}, {"git_blob": "1" * 40}, id="git"),
    ],
)
def test_a_hugging_face_entry_is_checked_by_its_sha256_or_its_git_blob_hash(entry, expected):
    assert raw.hf_hash(entry) == expected
    assert raw.hf_source("https://x", entry) == {"url": "https://x/a", **expected}


def test_a_hugging_face_entry_with_no_hash_is_refused():
    with pytest.raises(ValueError, match="a: the listing gives neither"):
        raw.hf_hash({"path": "a", "size": 3})


def test_http_error_on_resume_keeps_the_part_and_raises(monkeypatch, tmp_path):
    # Only a 416 can mean the part is complete; any other error must not rename it to dest.
    (tmp_path / "f.bin.part").write_bytes(b"ope")

    def fake_urlopen(req, **_):
        raise http_error(500)

    monkeypatch.setattr(raw.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(urllib.error.HTTPError):
        raw.download("https://x/f", tmp_path / "f.bin")
    assert (tmp_path / "f.bin.part").read_bytes() == b"ope"
    assert not (tmp_path / "f.bin").exists()


def test_hf_token_from_the_token_file(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    assert raw.hf_token() is None
    (tmp_path / "token").write_text("hf_abc\n")
    assert raw.hf_token() == "hf_abc"


def test_hf_token_from_the_environment_wins_over_the_token_file(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    (tmp_path / "token").write_text("hf_file\n")
    monkeypatch.setenv("HF_TOKEN", "hf_env")
    assert raw.hf_token() == "hf_env"


def test_tar_filter_extracts_without_setting_mtime(tmp_path):
    tar_with(tmp_path / "a.tar", "d/f.txt", b"hello", mtime=1_000_000_000)
    out = tmp_path / "out"
    with tarfile.open(tmp_path / "a.tar") as tar:
        tar.extractall(out, filter=raw.tar_filter)
    f = out / "d/f.txt"
    assert f.read_bytes() == b"hello"
    assert f.stat().st_mtime != 1_000_000_000


def test_tar_filter_rejects_unsafe_members(tmp_path):
    tar_with(tmp_path / "a.tar", "../escape.txt")
    with tarfile.open(tmp_path / "a.tar") as tar, pytest.raises(tarfile.FilterError):
        tar.extractall(tmp_path / "out", filter=raw.tar_filter)


def test_manifest_round_trip(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"12345")
    raw.write_manifest(tmp_path, {"dataset": "x", "licence": "CC BY 4.0"})
    m = json.loads((tmp_path / "manifest.json").read_text())
    assert (m["files"], m["bytes"], m["dataset"]) == (1, 5, "x")
    assert raw.is_complete(tmp_path)
    (tmp_path / "b.txt").write_bytes(b"1")
    assert not raw.is_complete(tmp_path)


def test_the_manifest_digest_lists_paths_and_sizes_and_not_the_date(tmp_path, monkeypatch):
    # Review finding 5: the same bytes fetched on another day give the same digest, so two people can compare.
    (tmp_path / "a.txt").write_bytes(b"12345")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub/b.txt").write_bytes(b"1")
    (tmp_path / ".DS_Store").write_bytes(b"junk")
    raw.write_manifest(tmp_path, {"dataset": "x"})
    m = json.loads((tmp_path / "manifest.json").read_text())
    assert m["tree_sha256"] == hashlib.sha256(b"a.txt\t5\nsub/b.txt\t1\n").hexdigest()
    day = datetime.date(2001, 1, 1)
    monkeypatch.setattr(raw.datetime, "date", SimpleNamespace(today=lambda: day))
    raw.write_manifest(tmp_path, {"dataset": "x"})
    later = json.loads((tmp_path / "manifest.json").read_text())
    assert (later["tree_sha256"], later["retrieved"]) == (m["tree_sha256"], "2001-01-01")
    assert raw.raw_digest(tmp_path) == m["tree_sha256"]


@pytest.mark.parametrize(
    "text",
    [
        "{not json",
        '{"dataset": "x", "files": 1, "bytes": 5}',
        '{"dataset": "x", "files": 1, "bytes": 5, "tree_sha256": null}',
    ],
)
def test_raw_digest_only_reads_and_refuses_a_manifest_without_a_digest(tmp_path, text):
    # A manifest that is unreadable or has no digest (absent or null) is refused, never rewritten here.
    (tmp_path / "manifest.json").write_text(text)
    with pytest.raises(ValueError, match=r"unreadable|has no tree_sha256: fetch the tree again"):
        raw.raw_digest(tmp_path)
    assert (tmp_path / "manifest.json").read_text() == text
    with pytest.raises(FileNotFoundError):
        raw.raw_digest(tmp_path / "absent")


@pytest.mark.parametrize(
    ("directory", "fetch_name", "deleted"),
    [
        ("swc", "swc", "swc/manifest.json"),
        ("ava-speech", "ava", "ava-speech"),
        ("librispeech-alignments", "alignments", "librispeech-alignments/manifest.json"),
    ],
)
def test_the_refusal_names_what_to_delete_and_the_fetch_to_run(tmp_path, directory, fetch_name, deleted):
    root = tmp_path / directory
    root.mkdir()
    (root / "manifest.json").write_text('{"dataset": "x"}')
    with pytest.raises(ValueError, match="has no tree_sha256") as e:
        raw.raw_digest(root)
    assert str(e.value).endswith(f"(delete {tmp_path / deleted}, then run `just fetch {fetch_name}`)")


def test_same_count_other_size_is_incomplete(tmp_path):
    # A file truncated in place keeps the count and changes only the bytes.
    (tmp_path / "a.txt").write_bytes(b"12345")
    raw.write_manifest(tmp_path, {"dataset": "x"})
    (tmp_path / "a.txt").write_bytes(b"12")
    assert not raw.is_complete(tmp_path)


def test_corrupt_manifest_reads_as_empty(tmp_path):
    (tmp_path / "manifest.json").write_text("{not json")
    assert raw.read_manifest(tmp_path) == {}
    assert not raw.is_complete(tmp_path)


def test_stray_files_do_not_break_completeness(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"12345")
    raw.write_manifest(tmp_path, {"dataset": "x"})
    (tmp_path / ".DS_Store").write_bytes(b"junk")
    (tmp_path / "sub/__pycache__").mkdir(parents=True)
    (tmp_path / "sub/__pycache__/m.pyc").write_bytes(b"junk")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden/f").write_bytes(b"junk")
    assert raw.is_complete(tmp_path)


def test_check_archive_end_rejects_a_bad_gzip_crc(tmp_path):
    archive = tmp_path / "a.tar.gz"
    archive_with(archive, INCOMPRESSIBLE_MEMBERS, bad_crc=True)
    with tarfile.open(archive) as tar:
        tar.extractall(tmp_path / "out", filter=raw.tar_filter)
        with pytest.raises(RuntimeError, match="delete it to refetch"):
            raw.check_archive_end(tar, archive)


def test_check_archive_end_rejects_a_corrupt_deflate_stream_after_the_members(tmp_path):
    tar_bytes = gzip.decompress(tar_gz_bytes({"big": bytes(1 << 20)}))  # more than the 128 KiB that one read inflates
    deflate = zlib.compressobj(wbits=-15)
    body = deflate.compress(tar_bytes) + deflate.flush(zlib.Z_SYNC_FLUSH)
    archive = tmp_path / "a.tar.gz"
    # A gzip header, the whole tar, then a block of the reserved type 3 where the stream should end.
    archive.write_bytes(b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff" + body + b"\x07\x00")
    with tarfile.open(archive) as tar:
        tar.next()  # the first header only; the rest of the stream is unread
        with pytest.raises(RuntimeError, match=r"invalid block type.*delete it to refetch"):
            raw.check_archive_end(tar, archive)


def test_check_archive_end_rejects_a_truncated_plain_tar(tmp_path):
    archive = tmp_path / "a.tar"
    plain_tar(archive, hole=True)
    with tarfile.open(archive) as tar:
        tar.extractall(tmp_path / "out", filter=raw.tar_filter)
        with pytest.raises(RuntimeError, match="ends at byte"):
            raw.check_archive_end(tar, archive)


@pytest.mark.parametrize("gz", [False, True])
def test_check_archive_end_accepts_a_good_archive(tmp_path, gz):
    archive = tmp_path / ("a.tar.gz" if gz else "a.tar")
    if gz:
        archive_with(archive, INCOMPRESSIBLE_MEMBERS)
    else:
        plain_tar(archive)
    with tarfile.open(archive) as tar:
        tar.extractall(tmp_path / "out", filter=raw.tar_filter)
        raw.check_archive_end(tar, archive)


def test_download_ranges_keyboard_interrupt_cancels_and_reraises(monkeypatch, tmp_path):
    _range_server(monkeypatch, b"0123456789abcdefghij")  # five pieces of four bytes
    started, release, ran = threading.Event(), threading.Event(), []

    def blocked_piece(url, part, start, end, headers=None):
        ran.append(start)
        started.set()
        assert release.wait(5)  # opens once the four queued pieces are cancelled

    def interrupted(futures):
        def on_done(_):
            if sum(f.cancelled() for f in futures) == len(futures) - 1:
                release.set()

        for future in futures:
            future.add_done_callback(on_done)
        assert started.wait(5)
        raise KeyboardInterrupt

    monkeypatch.setattr(raw, "_fetch_piece", blocked_piece)
    monkeypatch.setattr(raw.concurrent.futures, "as_completed", interrupted)
    with pytest.raises(KeyboardInterrupt):
        raw.download_ranges("https://x/a.tar", tmp_path / "a.tar", jobs=1)
    assert ran == [0]  # one piece was running; the queued ones were cancelled, none started
    assert not (tmp_path / "a.tar").exists()


def test_take_share_lock_refuses_a_lock_held_by_a_live_process():
    raw.cache_dir().mkdir(parents=True)
    path = raw.take_share_lock("x")
    assert path.read_text() == f"host={socket.gethostname()} pid={os.getpid()}"
    with pytest.raises(SystemExit, match=f"x: held by host {socket.gethostname()}, pid {os.getpid()}"):
        raw.take_share_lock("x")


def test_try_share_lock_writes_this_host_and_pid():
    raw.cache_dir().mkdir(parents=True)
    path, holder = raw.try_share_lock("x")
    assert (path, holder) == (raw.cache_dir() / "x.fetching", None)
    assert path.read_text() == f"host={socket.gethostname()} pid={os.getpid()}"


def _dead_pid() -> int:
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


@pytest.mark.parametrize(
    ("held", "holder"),
    [
        # A pid from another host says nothing here, even if it is dead here.
        pytest.param("host=elsewhere pid={dead}", "host elsewhere, pid {dead}", id="other-host"),
        pytest.param("not a lock file", "host unknown, pid unknown", id="garbage"),
        pytest.param("host={this} pid={me}", "host {this}, pid {me}", id="self"),
        pytest.param("host={this} pid=1", "host {this}, pid 1", id="pid-1-alive-under-another-user"),
    ],
)
def test_try_share_lock_leaves_a_lock_it_cannot_take_and_names_the_holder(held, holder):
    ids = {"this": socket.gethostname(), "me": os.getpid(), "dead": _dead_pid()}
    raw.cache_dir().mkdir(parents=True)
    path = raw.cache_dir() / "x.fetching"
    path.write_text(held.format(**ids))
    assert raw.try_share_lock("x") == (path, holder.format(**ids))
    assert path.read_text() == held.format(**ids)


def test_try_share_lock_takes_over_from_a_dead_process_on_this_host():
    raw.cache_dir().mkdir(parents=True)
    (raw.cache_dir() / "x.fetching").write_text(f"host={socket.gethostname()} pid={_dead_pid()}")
    path, holder = raw.try_share_lock("x")
    assert holder is None
    assert path.read_text().endswith(f"pid={os.getpid()}")


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="process start times come from /proc")
def test_try_share_lock_takes_over_a_lock_whose_pid_a_newer_process_has_reused():
    raw.cache_dir().mkdir(parents=True)
    path = raw.cache_dir() / "x.fetching"
    path.write_text(f"host={socket.gethostname()} pid={os.getpid()}")  # written by a process of an earlier boot
    os.utime(path, (0, 0))  # long before this process started
    assert raw.try_share_lock("x") == (path, None)
    assert path.read_text().endswith(f"pid={os.getpid()}")
    assert path.stat().st_mtime > 0


def test_try_share_lock_keeps_the_lock_of_a_live_process_that_started_before_it():
    raw.cache_dir().mkdir(parents=True)
    path = raw.cache_dir() / "x.fetching"
    path.write_text(f"host={socket.gethostname()} pid={os.getppid()}")  # our parent has run since before the lock
    assert raw.try_share_lock("x") == (path, f"host {socket.gethostname()}, pid {os.getppid()}")
    assert path.read_text() == f"host={socket.gethostname()} pid={os.getppid()}"


def test_a_start_time_that_proc_cannot_give_never_makes_a_lock_stale():
    assert raw._started_after(2**30, 0) is False  # no such process: nothing is known


def test_try_share_lock_retries_when_the_holder_removes_its_lock_while_it_is_read(monkeypatch):
    raw.cache_dir().mkdir(parents=True)
    path = raw.cache_dir() / "x.fetching"
    path.write_text("host=elsewhere pid=7")
    read_text = Path.read_text

    def vanishing(self, *args, **kwargs):
        if self == path:
            self.unlink()
            raise FileNotFoundError(self)
        return read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", vanishing)
    assert raw.try_share_lock("x") == (path, None)
    assert read_text(path).endswith(f"pid={os.getpid()}")


def test_try_share_lock_does_not_take_a_fresh_lock_that_another_run_wrote_while_it_judged_the_stale_one(monkeypatch):
    raw.cache_dir().mkdir(parents=True)
    path = raw.cache_dir() / "x.fetching"
    path.write_text(f"host={socket.gethostname()} pid={_dead_pid()}")
    fresh = f"host={socket.gethostname()} pid={os.getppid()}"  # a live process that started long before this lock
    kill = os.kill

    def other_run_takes_over_first(pid, sig):
        # This run has read the stale lock and found its process dead; now the other run replaces it.
        if not path.read_text().endswith(f"pid={os.getppid()}"):
            path.unlink()
            path.write_text(fresh)
        return kill(pid, sig)

    monkeypatch.setattr(raw.os, "kill", other_run_takes_over_first)
    assert raw.try_share_lock("x") == (path, f"host {socket.gethostname()}, pid {os.getppid()}")
    assert path.read_text() == fresh
    assert [p.name for p in raw.cache_dir().iterdir()] == ["x.fetching"]  # no guard is left


def test_try_share_lock_leaves_no_guard_after_a_takeover():
    raw.cache_dir().mkdir(parents=True)
    (raw.cache_dir() / "x.fetching").write_text(f"host={socket.gethostname()} pid={_dead_pid()}")
    assert raw.try_share_lock("x")[1] is None
    assert [p.name for p in raw.cache_dir().iterdir()] == ["x.fetching"]


def test_try_share_lock_reports_a_stale_lock_as_held_while_a_takeover_guard_exists():
    raw.cache_dir().mkdir(parents=True)
    path = raw.cache_dir() / "x.fetching"
    stale = f"host={socket.gethostname()} pid={_dead_pid()}"
    path.write_text(stale)
    guard = raw.cache_dir() / "x.fetching.takeover"
    guard.touch()  # another run is taking the lock over, or died doing so
    _, holder = raw.try_share_lock("x")
    assert holder is not None
    assert holder.startswith(f"host {socket.gethostname()}, pid ")
    assert str(guard) in holder
    assert path.read_text() == stale
    assert guard.exists()


def test_try_share_lock_removes_its_guard_when_the_takeover_fails(monkeypatch):
    raw.cache_dir().mkdir(parents=True)
    path = raw.cache_dir() / "x.fetching"
    stale = f"host={socket.gethostname()} pid={_dead_pid()}"
    path.write_text(stale)
    unlink = Path.unlink

    def failing(self, *args, **kwargs):
        if self == path:
            raise PermissionError(self)
        return unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", failing)
    with pytest.raises(PermissionError):
        raw.try_share_lock("x")
    assert [p.name for p in raw.cache_dir().iterdir()] == ["x.fetching"]
    assert path.read_text() == stale


def test_count_tree_skips_a_file_that_vanishes_between_listing_and_stat(monkeypatch, tmp_path):
    (tmp_path / "a.bin").write_bytes(b"123")
    (tmp_path / "gone.bin").write_bytes(b"45")
    is_file = Path.is_file

    def vanishing(self, **kwargs):
        found = is_file(self, **kwargs)
        if self.name == "gone.bin" and found:
            self.unlink()  # another host renames its temporary file after the listing saw it
        return found

    monkeypatch.setattr(Path, "is_file", vanishing)
    assert raw.count_tree(tmp_path) == (1, 3)


def test_write_json_atomic_writes_sorted_json_and_leaves_no_temp_file(tmp_path):
    raw.write_json_atomic(tmp_path / "a.json", {"b": 1, "a": [2]})
    assert (tmp_path / "a.json").read_text() == '{\n  "a": [\n    2\n  ],\n  "b": 1\n}\n'
    assert [p.name for p in tmp_path.iterdir()] == ["a.json"]


def test_write_text_atomic_writes_utf_8_beside_the_file_and_a_kill_leaves_the_old_one(tmp_path, monkeypatch):
    path = tmp_path / "a.txt"
    raw.write_text_atomic(path, "old\n")
    raw.write_text_atomic(path, "gr\u00fcn \u0283\n")
    assert path.read_bytes() == "gr\u00fcn \u0283\n".encode()
    assert [p.name for p in tmp_path.iterdir()] == ["a.txt"]

    def killed(src, dst):
        assert Path(src) == tmp_path / ".a.txt.tmp"  # a dotfile in the same directory
        raise KeyboardInterrupt

    monkeypatch.setattr(raw.os, "replace", killed)
    with pytest.raises(KeyboardInterrupt):
        raw.write_text_atomic(path, "new\n")
    assert path.read_text(encoding="utf-8") == "gr\u00fcn \u0283\n"


@pytest.fixture
def _signal_handlers():
    """Restore this process's SIGTERM and SIGHUP handlers after a test that calls `stop_on_signals`."""
    saved = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGHUP)}
    yield
    os.close(signal.set_wakeup_fd(-1))  # the end of the pipe ends the resend thread
    for thread in threading.enumerate():
        if thread.name == "stop-signal-resend":
            thread.join()  # before a resent signal could meet a restored default handler
    for sig, handler in saved.items():
        signal.signal(sig, handler)


@pytest.mark.usefixtures("_signal_handlers")
def test_the_first_stop_signal_interrupts_and_ignores_both_from_then_on():
    signal.signal(signal.SIGHUP, signal.SIG_DFL)
    raw.stop_on_signals()
    with pytest.raises(KeyboardInterrupt):
        signal.raise_signal(signal.SIGTERM)
    signal.raise_signal(signal.SIGHUP)
    signal.raise_signal(signal.SIGTERM)


_STOP_TAKEN_BY_ANOTHER_THREAD = """
import signal, threading, time
from openvad_train import raw

def take_it():
    time.sleep(0.2)  # until the main thread sleeps, so only a wakeup can stop it
    signal.pthread_kill(threading.get_ident(), signal.SIGTERM)

raw.stop_on_signals()
try:
    threading.Thread(target=take_it).start()
    time.sleep(60)
except KeyboardInterrupt as e:
    print("stopped", e)
"""


def test_a_stop_signal_another_thread_takes_still_stops_the_main_thread():
    # The kernel hands a process signal to any thread (numpy's BLAS pool), and CPython then only flags the main thread.
    script = [sys.executable, "-c", _STOP_TAKEN_BY_ANOTHER_THREAD]
    proc = subprocess.run(script, capture_output=True, text=True, timeout=10)
    assert proc.stdout == "stopped SIGTERM\n", proc.stderr


@pytest.mark.usefixtures("_signal_handlers")
def test_a_sighup_ignored_at_start_stays_ignored():
    signal.signal(signal.SIGHUP, signal.SIG_IGN)  # as `nohup` starts a run
    raw.stop_on_signals()
    assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
    assert callable(signal.getsignal(signal.SIGTERM))
