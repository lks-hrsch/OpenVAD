# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import hashlib
import io
import zipfile

import pytest

from fetch_support import clean_run, hf_server
from openvad_train import raw
from openvad_train.sources.voxcommunis import fetch as voxcommunis


_ARCHIVES = {"aa": "aa_xpf_textgrids17_acoustic17", "hy": "hy-AM_xpf_textgrids17_acoustic17"}
_LISTING = (
    f"https://huggingface.co/api/datasets/{voxcommunis.VOXCOMMUNIS_REPO}/tree/{voxcommunis.VOXCOMMUNIS_REV}"
    "/textgrids?recursive=true"
)


def _zip(member: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(member, "File type = ...")
    return buf.getvalue()


def _server(monkeypatch, *, oid=None, leave_out=None, lfs=True):
    """Serve two archives, a Hugging Face file that is none of ours and a README over a fake Hugging Face."""
    monkeypatch.setattr(voxcommunis, "VOXCOMMUNIS_ARCHIVES", _ARCHIVES)
    monkeypatch.setattr(voxcommunis, "hf_token", lambda: "tok")
    base = f"https://huggingface.co/datasets/{voxcommunis.VOXCOMMUNIS_REPO}/resolve/{voxcommunis.VOXCOMMUNIS_REV}"
    tree, files = [{"type": "file", "path": "textgrids/other_textgrids17_acoustic17.zip", "lfs": {"oid": "0" * 64}}], {}
    for name in _ARCHIVES.values():
        data = _zip(f"common_voice_{name[:2]}_1.TextGrid")
        files[f"{base}/textgrids/{name}.zip"] = data
        entry: dict = {"type": "file", "path": f"textgrids/{name}.zip"}
        if lfs:
            entry["lfs"] = {"oid": oid or hashlib.sha256(data).hexdigest()}
        if name != leave_out:
            tree.append(entry)
    return hf_server(monkeypatch, {_LISTING: tree}, files)


def test_fetch_voxcommunis_keeps_the_zips_and_records_where_each_came_from(monkeypatch):
    served = _server(monkeypatch)
    voxcommunis.fetch_voxcommunis()
    out = raw.raw_dir("voxcommunis")
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*.zip")) == [
        f"textgrids/{name}.zip" for name in sorted(_ARCHIVES.values())
    ]
    assert not list(out.rglob("*.TextGrid"))  # not unpacked
    assert voxcommunis.archive_path("hy").is_file()
    assert voxcommunis.archive_path("hy").name == "hy-AM_xpf_textgrids17_acoustic17.zip"
    assert all(r.get_header("Authorization") == "Bearer tok" for r in served)
    assert not any("other_textgrids" in r.full_url for r in served if "/resolve/" in r.full_url)
    manifest = clean_run("voxcommunis")
    assert manifest["licence"] == "CC0-1.0"
    assert manifest["revision"] == voxcommunis.VOXCOMMUNIS_REV
    assert manifest["languages"] == _ARCHIVES
    assert {s["url"].rsplit("/", 1)[1] for s in manifest["sources"]} == {f"{n}.zip" for n in _ARCHIVES.values()}
    assert all(len(s["sha256"]) == 64 for s in manifest["sources"])
    assert raw.raw_digest(out) == manifest["tree_sha256"]


def test_an_archive_missing_from_the_listing_is_an_error_naming_it(monkeypatch):
    _server(monkeypatch, leave_out=_ARCHIVES["hy"])
    with pytest.raises(RuntimeError, match=r"lacks 1 of 2 archives: textgrids/hy-AM"):
        voxcommunis.fetch_voxcommunis()
    assert not (raw.raw_dir("voxcommunis") / "manifest.json").exists()


def test_a_file_outside_lfs_is_refused_because_it_has_no_sha256(monkeypatch):
    _server(monkeypatch, lfs=False)
    with pytest.raises(RuntimeError, match="no SHA-256"):
        voxcommunis.fetch_voxcommunis()


def test_an_archive_that_fails_its_sha256_is_an_error_and_leaves_no_manifest(monkeypatch):
    _server(monkeypatch, oid="0" * 64)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        voxcommunis.fetch_voxcommunis()
    out = raw.raw_dir("voxcommunis")
    assert not (out / "manifest.json").exists()
    assert not list(out.rglob("*.zip"))


def test_every_language_has_one_archive_with_the_pinned_naming():
    names = list(voxcommunis.VOXCOMMUNIS_ARCHIVES.values())
    assert len(set(names)) == len(names)
    assert "ca" not in voxcommunis.VOXCOMMUNIS_ARCHIVES  # defective model (owner, 2026-11-21)
    assert {"es", "fr", "it", "ja", "nl", "pl"} <= voxcommunis.VOXCOMMUNIS_ARCHIVES.keys()
    assert all("_textgrid" in n for n in names)
