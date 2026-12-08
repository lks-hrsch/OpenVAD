# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""SHA-256 helpers: audio samples, files and adapter source trees."""

import hashlib
from pathlib import Path

import numpy as np


def samples_sha256(audio: np.ndarray) -> str:
    """Return the SHA-256 hex of the audio as contiguous little-endian float32 samples, never of file bytes."""
    return hashlib.sha256(np.ascontiguousarray(audio, "<f4").tobytes()).hexdigest()


def file_sha256(path: Path) -> str:
    """Return the SHA-256 hex of a file's bytes, read in 1 MiB blocks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def source_digest(root: Path) -> str:
    """Return the SHA-256 hex over the sorted `relative path\\0bytes` of root/src/**/*.py and root/system.toml."""
    root = Path(root)
    if not (root / "src").is_dir():
        raise FileNotFoundError(f"{root / 'src'} is not a directory")
    files = {p.relative_to(root).as_posix(): p for p in (root / "src").rglob("*.py")}
    if (root / "system.toml").is_file():
        files["system.toml"] = root / "system.toml"
    h = hashlib.sha256()
    for rel in sorted(files):
        h.update(rel.encode() + b"\0" + files[rel].read_bytes())
    return h.hexdigest()
