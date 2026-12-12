# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The thresholds file: tuned decision thresholds per system, and the settings each results table is scored at."""

import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from openvad_bench.systems import Row, find_row


_REQUIRED = ("system", "version", "value")  # `dataset` is the one optional key


@dataclass(frozen=True)
class Entry:
    system: str
    version: str  # the row version the threshold was tuned for
    value: float
    dataset: str | None = None  # None: transferred, applies to every dataset


@dataclass(frozen=True)
class Setting:
    threshold: float | None  # None: the row's own default threshold
    only_all: bool  # score the `all` stratum only


def load_thresholds(path: Path, rows: Sequence[Row]) -> list[Entry]:
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except OSError as error:
        raise SystemExit(f"{path}: {error.strerror}") from error
    except ValueError as error:  # TOMLDecodeError and UnicodeDecodeError name no file
        raise SystemExit(f"{path}: {error}") from error
    if unknown := [key for key in data if key != "threshold"]:  # a misspelt table would read as an empty file
        raise SystemExit(f"{path}: unknown key '{unknown[0]}'; the file holds [[threshold]] tables only")
    tables = data.get("threshold", [])
    if not isinstance(tables, list) or not all(isinstance(table, dict) for table in tables):
        raise SystemExit(f"{path}: threshold must be a list of [[threshold]] tables, got {tables!r}")
    entries: list[Entry] = []
    seen: set[tuple[str, str | None]] = set()
    for number, table in enumerate(tables, 1):
        where = f"{path}: entry {number}"
        for key in table:
            if key not in (*_REQUIRED, "dataset"):
                raise SystemExit(f"{where}: unknown key '{key}'")
        for key in _REQUIRED:
            if key not in table:
                raise SystemExit(f"{where}: missing key '{key}'")
        for key in ("system", "version", "dataset"):
            if key in table and not (isinstance(table[key], str) and table[key]):
                raise SystemExit(f"{where}: {key} must be a non-empty string, got {table[key]!r}")
        value = table["value"]
        # bool is an int, so it is refused by hand; NaN fails the comparison
        if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= 1:
            raise SystemExit(f"{where}: value must be a number in [0, 1], got {value!r}")
        row = find_row(list(rows), table["system"])
        if row.binary:
            raise SystemExit(f"{where}: '{row.name}' is a binary system and takes no threshold")
        if table["version"] != row.version:
            raise SystemExit(
                f"{where}: the threshold of '{row.name}' is for version '{table['version']}', the row is at "
                f"'{row.version}'; tune again"
            )
        entry = Entry(row.name, table["version"], float(value), table.get("dataset"))  # `value = 1` is 1.0
        if (entry.system, entry.dataset) in seen:
            raise SystemExit(
                f"{where}: '{entry.system}' is listed twice for "
                f"{'every dataset' if entry.dataset is None else f'dataset {entry.dataset!r}'}"
            )
        seen.add((entry.system, entry.dataset))
        entries.append(entry)
    return entries


def settings_for(entries: Sequence[Entry], row: Row, dataset: str) -> list[Setting]:
    """What to score `row` at on `dataset`. A transferred threshold gives every stratum; the system's own threshold on
    this dataset alone gives them all; with both, the own one scores the `all` stratum only, so the strata tables keep
    one threshold."""
    transferred = next((e.value for e in entries if e.system == row.name and e.dataset is None), None)
    own = next((e.value for e in entries if e.system == row.name and e.dataset == dataset), None)
    first = own if transferred is None else transferred
    if first is None:
        return [Setting(None, False)]
    if transferred is not None and own is not None and own != transferred:
        return [Setting(transferred, False), Setting(own, True)]
    return [Setting(first, False)]


def wanted(
    row: Row, settings: Sequence[Setting], references: Sequence[str] = ("g200",)
) -> frozenset[tuple[float, str, str]]:
    """The (threshold, source, reference) triples `score_run` stores for `settings`: the very floats it is given. The
    G = 200 reference has every setting, any other one the first (primary) setting only."""
    pairs = [(row.default_threshold, "default") if s.threshold is None else (s.threshold, "dev") for s in settings]
    return frozenset(
        (*pair, reference) for reference in references for pair in (pairs if reference == "g200" else pairs[:1])
    )
