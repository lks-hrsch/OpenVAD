# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Pinned, hash-checked download of weights files. Nothing unverified is ever left in the weights directory."""

import hashlib
import shutil
import urllib.parse
import urllib.request
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class _DropAuthorisationOnRedirect(urllib.request.HTTPRedirectHandler):
    """Hugging Face redirects to a signed CDN URL that rejects a second credential."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlparse(newurl).netloc != urllib.parse.urlparse(req.full_url).netloc:
            new.headers.pop("Authorization", None)
        return new


def fetch_file(url: str, dest: Path, sha256: str, token: str | None = None) -> None:
    """Download `url` to `dest` unless it already has the pinned hash; `dest` appears only after the hash matched."""
    if dest.is_file() and sha256_file(dest) == sha256:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"} if token else {})
    opener = urllib.request.build_opener(_DropAuthorisationOnRedirect)
    try:
        with opener.open(request, timeout=120) as response, part.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        got = sha256_file(part)
        if got != sha256:
            raise RuntimeError(f"{url}: sha256 {got}, pinned {sha256}")
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)  # an interrupted or wrong download leaves nothing behind


def require_file(path: Path, sha256: str, row: str) -> None:
    """Refuse a missing or altered weights file; always called before anything is loaded from it."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run `just bench-fetch {row}`")
    got = sha256_file(path)
    if got != sha256:
        raise ValueError(f"{path}: sha256 {got}, pinned {sha256}; delete it and run `just bench-fetch {row}`")
