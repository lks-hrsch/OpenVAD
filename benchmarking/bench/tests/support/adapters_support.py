# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Adapter trees, rows and manifest stubs for the front's tests."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from openvad_bench.paths import prepared_dir
from openvad_bench.systems import Row


_SYSTEM_TOML = """\
upstream = "https://example.invalid/{name}"
pin = "1.0"
version = "{version}"
code_licence = "MIT"
weights_licence = "MIT"
weights_sha256 = "{weights_sha256}"
needs_weights = {needs_weights}
causal = {causal}
binary = {binary}
lookahead_ms = {lookahead_ms}
lookahead_source = "test"
default_threshold = {default_threshold}
default_threshold_source = "none: 0.5"
peak_rss_mb = {peak_rss_mb}
module = "openvad_adapter_{name}"
"""

_PYPROJECT = """\
[project]
name = "openvad-adapter-{name}"
version = "0.1.0"
dependencies = ["openvad-bench-driver", "numpy==2.5.5"]
"""

_UV_LOCK = """\
version = 1

[[package]]
name = "numpy"
version = "2.5.5"

[[package]]
name = "openvad-bench-driver"
version = "0.1.0"
"""


def write_adapter(
    root: Path,
    name: str,
    rows: list[tuple[str, str] | tuple[str, str, bool] | tuple[str, str, dict[str, Any]]] | None = None,
    **fields: Any,
) -> Path:
    """`root/<name>` with `system.toml`, a minimal `pyproject.toml`, a `uv.lock` (numpy 2.5.5 and the driver) and one
    source file. `rows` are (row name, inline variant table) or (row name, inline variant table, extra) tuples,
    default one row called like the adapter with an empty variant; a bool `extra` is written as the row's `default`
    key, a dict as its row-level keys."""
    values: dict[str, Any] = {
        "version": "1.0",
        "weights_sha256": "ab" * 32,
        "needs_weights": True,
        "causal": True,
        "binary": False,
        "lookahead_ms": 0,
        "default_threshold": 0.5,
        "peak_rss_mb": 400,
    } | fields
    shown = {key: str(value).lower() if isinstance(value, bool) else value for key, value in values.items()}
    text = _SYSTEM_TOML.format(name=name, **shown)
    for row_name, variant, *extra in rows or [(name, "{}")]:
        text += f'\n[[row]]\nname = "{row_name}"\nvariant = {variant}\n'
        keys = extra[0] if extra else {}
        for key, value in (keys if isinstance(keys, dict) else {"default": keys}).items():
            text += f"{key} = {json.dumps(value)}\n"  # JSON scalars are TOML scalars
    directory = root / name
    source = directory / "src" / f"openvad_adapter_{name}"
    source.mkdir(parents=True)
    (directory / "system.toml").write_text(text)
    (directory / "pyproject.toml").write_text(_PYPROJECT.format(name=name))
    (directory / "uv.lock").write_text(_UV_LOCK)
    (source / "__init__.py").write_text("")
    return directory


def make_row(name: str = "silero", **changes: Any) -> Row:
    """A row without any file behind it."""
    row = Row(
        name=name,
        adapter_dir=Path("/adapters") / name,
        module=f"openvad_adapter_{name}",
        variant={},
        causal=True,
        binary=False,
        needs_weights=True,
        lookahead_ms=0.0,
        default_threshold=0.5,
        peak_rss_mb=400,
        version="1.0",
        weights_sha256="ab" * 32,
        upstream=f"https://example.invalid/{name}",
        pin="1.0",
    )
    return replace(row, **changes)


def write_manifest_stub(dataset: str, content: bytes = b"manifest") -> Path:
    """A `manifest.parquet` that is only bytes: enough for hashing and planning, not for reading."""
    directory = prepared_dir(dataset)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.parquet"
    path.write_bytes(content)
    return path
