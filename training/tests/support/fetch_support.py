# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Helpers shared by the tests of several fetch modules."""

import hashlib
import io
import json
import random
import struct
import tarfile
import urllib.error
import urllib.request
from email.message import Message

import numpy as np
import soundfile as sf

from openvad_train import raw


def assert_manifest_shape(m: dict) -> None:
    """The keys every fetcher's manifest has, and a non-empty `sources` list of `{url, ...}` dicts."""
    assert {"dataset", "licence", "use", "sources", "files", "bytes", "retrieved"} <= m.keys()
    assert isinstance(m["use"], str)
    assert isinstance(m["sources"], list)
    assert m["sources"]
    assert all(isinstance(x, dict) and isinstance(x.get("url"), str) for x in m["sources"])
    assert all(set(x) <= {"url", "md5", "sha256", "git_blob"} for x in m["sources"])


def git_blob(data: bytes) -> str:
    """The hash git gives a file with this content, which Hugging Face lists as `oid` for a file outside LFS."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class FakeResp:
    def __init__(self, chunks, *, status=200, length=0, headers=None):
        self.chunks, self.status, self.length = list(chunks), status, length
        self.headers = headers or Message()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self, _=-1):
        return self.chunks.pop(0) if self.chunks else b""


def http_error(code, content_range=None):
    headers = Message()
    if content_range is not None:
        headers["Content-Range"] = content_range
    return urllib.error.HTTPError("https://x/f", code, "err", headers, None)


def tar_with(path, name, data=b"x", mtime=0):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = mtime
    with tarfile.open(path, "w") as tar:
        tar.addfile(info, io.BytesIO(data))


def tar_gz_bytes(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def archive_with(path, members: dict[str, bytes], *, bad_crc=False):
    data = bytearray(tar_gz_bytes(members))
    if bad_crc:
        data[-8] ^= 0xFF  # the CRC32 in the gzip trailer
    path.write_bytes(data)


# Members that gzip cannot shrink, from a fixed seed so every run writes the same bytes.
INCOMPRESSIBLE_MEMBERS = {f"f{i}": random.Random(i).randbytes(5000) for i in range(3)}


def wav_header(*, rate: int, channels: int, bits: int, data: int, extra: bytes = b"") -> bytes:
    block = channels * bits // 8
    fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, channels, rate, rate * block, block, bits)
    body = b"WAVE" + extra + fmt + struct.pack("<4sI", b"data", data)
    return struct.pack("<4sI", b"RIFF", len(body) + data) + body


def real_wav(frames: int = 4, *, channels: int = 1, rate: int = 16000, subtype: str = "PCM_16") -> bytes:
    """A wav that `soundfile` reads, of `frames` frames of silence."""
    buf = io.BytesIO()
    sf.write(buf, np.zeros((frames, channels), np.float32), rate, format="WAV", subtype=subtype)
    return buf.getvalue()


def plain_tar(path, *, hole=False):
    # Three 16 KiB members, so a hole over the second header leaves more than the 20 KiB of end padding unread.
    with tarfile.open(path, "w") as tar:
        for i in range(3):
            info = tarfile.TarInfo(f"g{i}")
            info.size = 16384
            tar.addfile(info, io.BytesIO(b"y" * info.size))
    if hole:
        data = bytearray(path.read_bytes())
        second = 512 + 16384
        data[second : second + 1024] = bytes(1024)
        path.write_bytes(data)


def clean_run(name):
    """The manifest of a finished fetch, after checking it is complete and leaves no marker or cache file."""
    out = raw.raw_dir(name)
    manifest = raw.read_manifest(out)
    assert manifest is not None
    assert_manifest_shape(manifest)
    assert manifest["dataset"] == name
    assert raw.is_complete(out)
    assert not list(out.glob(".*"))
    assert not list(raw.cache_dir().glob("*"))
    return manifest


def crash_at_manifest(monkeypatch, module):
    """Make `module.write_manifest` fail, as a kill after the extraction would; returns the real one to put back."""
    real = module.write_manifest

    def crash(*_):
        raise OSError("share gone")

    monkeypatch.setattr(module, "write_manifest", crash)
    return real


def orphan_archive(name):
    """A cache archive that a crash after the marker left behind."""
    raw.cache_dir().mkdir(parents=True, exist_ok=True)
    (raw.cache_dir() / name).write_bytes(b"orphan")


def hf_server(monkeypatch, listings: dict[str, list], files: dict[str, bytes]):
    """Fake urlopen for the Hugging Face API (by listing URL) and resolve URLs; returns the requests it served."""
    served = []

    def fake_urlopen(req, **_):
        served.append(req)
        if req.full_url in listings:
            return FakeResp([json.dumps(listings[req.full_url]).encode()])
        return FakeResp([files[req.full_url]])

    monkeypatch.setattr(raw.urllib.request, "urlopen", fake_urlopen)
    return served
