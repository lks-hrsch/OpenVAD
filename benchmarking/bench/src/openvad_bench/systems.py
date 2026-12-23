# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The rows of the benchmark, read from each adapter's `system.toml`."""

import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openvad_bench.paths import data_dir


ADAPTERS_ROOT = Path(__file__).resolve().parents[3] / "adapters"


def _text(value: object) -> bool:
    return isinstance(value, str) and value != ""


def _flag(value: object) -> bool:
    return isinstance(value, bool)


def _within(value: object, high: float) -> bool:
    # bool is an int, so it is refused by hand; NaN fails the comparison
    return not isinstance(value, bool) and isinstance(value, int | float) and 0 <= value <= high


# the required top-level keys, each with its check and what the value must be
_FIELDS = {
    "version": (_text, "a non-empty string"),
    "weights_sha256": (_text, "a non-empty string"),
    "needs_weights": (_flag, "true or false"),
    "causal": (_flag, "true or false"),
    "binary": (_flag, "true or false"),
    # the driver's rule for lookahead_ms
    "lookahead_ms": (lambda value: _within(value, sys.float_info.max), "a finite number >= 0"),
    "default_threshold": (lambda value: _within(value, 1.0), "a number in [0, 1]"),
    "peak_rss_mb": (lambda value: type(value) is int and value > 0, "an integer > 0"),
    "module": (_text, "a non-empty string"),
    "upstream": (_text, "a non-empty string"),
    "pin": (_text, "a non-empty string"),
}


@dataclass(frozen=True)
class Row:
    name: str
    adapter_dir: Path
    module: str
    variant: dict[str, Any]
    causal: bool
    binary: bool
    needs_weights: bool
    lookahead_ms: float
    default_threshold: float
    peak_rss_mb: int
    version: str
    weights_sha256: str
    upstream: str
    pin: str
    model_source: Path | None = None  # code of ours that the adapter imports: its source is in the run id


def load_rows(adapters_root: Path) -> list[Row]:
    rows: dict[str, Row] = {}
    for path in sorted(adapters_root.glob("*/system.toml")):
        adapter_dir = path.parent
        where = f"{adapter_dir.name}/system.toml"
        try:
            with path.open("rb") as file:
                system = tomllib.load(file)
        except ValueError as error:  # TOMLDecodeError and UnicodeDecodeError name no file
            raise ValueError(f"{where}: {error}") from error
        tables = system.get("row")
        if not tables:
            raise ValueError(f"{where}: no [[row]] table")
        if not isinstance(tables, list) or not all(isinstance(table, dict) for table in tables):
            raise ValueError(f"{where}: row must be a list of [[row]] tables, got {tables!r}")
        model_source = system.get("model_source")
        if model_source is not None and not _text(model_source):
            raise ValueError(f"{where}: model_source must be a non-empty string, got {model_source!r}")
        for table in tables:
            name = table.get("name")
            if not _text(name):
                raise ValueError(f"{where}: a [[row]] table needs a non-empty string 'name', got {name!r}")
            for key in table:
                if key not in ("name", "variant", "weights_sha256"):
                    raise ValueError(f"{where}: row '{name}' may not set '{key}'")
            variant = table.get("variant", {})
            if not isinstance(variant, dict):
                raise ValueError(f"{where}: row '{name}': variant must be a table, got {variant!r}")
            for key, (valid, wanted) in _FIELDS.items():
                if key not in system:
                    raise ValueError(f"{where}: missing key '{key}' (row '{name}')")
                if not valid(system[key]):
                    raise ValueError(f"{where}: row '{name}': {key} must be {wanted}, got {system[key]!r}")
            weights_sha256 = table.get("weights_sha256", system["weights_sha256"])  # the system value is checked above
            if not _text(weights_sha256):
                raise ValueError(
                    f"{where}: row '{name}': weights_sha256 must be a non-empty string, got {weights_sha256!r}"
                )
            if system["binary"] and system["default_threshold"] == 0:  # every 0/1 output would be speech
                raise ValueError(f"{where}: row '{name}': default_threshold must be > 0 for a binary system, got 0")
            if name in rows:
                first = rows[name].adapter_dir.name
                raise ValueError(f"row '{name}' is defined in both {first}/system.toml and {where}")
            rows[name] = Row(
                name=name,
                adapter_dir=adapter_dir,
                module=system["module"],
                variant=variant,
                causal=system["causal"],
                binary=system["binary"],
                needs_weights=system["needs_weights"],
                lookahead_ms=float(system["lookahead_ms"]),
                default_threshold=float(system["default_threshold"]),
                peak_rss_mb=system["peak_rss_mb"],
                version=system["version"],
                weights_sha256=weights_sha256,
                upstream=system["upstream"],
                pin=system["pin"],
                model_source=None if model_source is None else adapter_dir / model_source,
            )
    if not rows:
        raise SystemExit(f"no rows: no */system.toml under {adapters_root}")
    return list(rows.values())


def find_row(rows: list[Row], name: str) -> Row:
    for row in rows:
        if row.name == name:
            return row
    raise SystemExit(f"unknown system '{name}'; known: {', '.join(row.name for row in rows)}")


def select_rows(rows: list[Row], names: list[str] | None) -> list[Row]:
    if not names:
        return rows
    wanted = {find_row(rows, name).name for name in names}
    return [row for row in rows if row.name in wanted]


def weights_dir(row: Row) -> Path:
    return data_dir() / "models" / row.adapter_dir.name
