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

_REQUIRED = (
    "version",
    "weights_sha256",
    "needs_weights",
    "causal",
    "binary",
    "lookahead_ms",
    "default_threshold",
    "peak_rss_mb",
    "module",
)
# key, largest allowed value, wording; lookahead_ms follows the driver's rule, the threshold is a probability
_NUMBERS = (
    ("lookahead_ms", sys.float_info.max, "a finite number >= 0"),
    ("default_threshold", 1.0, "a number in [0, 1]"),
)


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


def load_rows(adapters_root: Path) -> list[Row]:
    rows: dict[str, Row] = {}
    for path in sorted(adapters_root.glob("*/system.toml")):
        adapter_dir = path.parent
        where = f"{adapter_dir.name}/system.toml"
        with path.open("rb") as file:
            system = tomllib.load(file)
        if not system.get("row"):
            raise ValueError(f"{where}: no [[row]] table")
        for table in system["row"]:
            name = table.get("name")
            if name is None:
                raise ValueError(f"{where}: a [[row]] table is missing key 'name'")
            for key in table:
                if key not in ("name", "variant"):
                    raise ValueError(f"{where}: row '{name}' may not set '{key}'")
            for key in _REQUIRED:
                if key not in system:
                    raise ValueError(f"{where}: missing key '{key}' (row '{name}')")
            for key, high, wanted in _NUMBERS:
                value = system[key]
                # NaN fails the comparison; bool is an int, so it is refused by hand
                if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= high:
                    raise ValueError(f"{where}: row '{name}': {key} must be {wanted}, got {value!r}")
            if name in rows:
                first = rows[name].adapter_dir.name
                raise ValueError(f"row '{name}' is defined in both {first}/system.toml and {where}")
            rows[name] = Row(
                name=name,
                adapter_dir=adapter_dir,
                module=system["module"],
                variant=table.get("variant", {}),
                causal=system["causal"],
                binary=system["binary"],
                needs_weights=system["needs_weights"],
                lookahead_ms=float(system["lookahead_ms"]),
                default_threshold=float(system["default_threshold"]),
                peak_rss_mb=int(system["peak_rss_mb"]),
                version=system["version"],
                weights_sha256=system["weights_sha256"],
            )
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
