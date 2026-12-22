# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Fail if a notebook keeps outputs: they hold dataset audio, which must not reach Git (ADR 0024).

``python notebook_outputs.py FILE...``; standard library only, so the pre-commit hook needs no workspace.
"""

import json
import sys
from pathlib import Path


def _cell_keeps_something(cell: dict) -> bool:
    return bool(cell.get("outputs") or cell.get("attachments")) or cell.get("execution_count") is not None


def _keeps_something(notebook: dict) -> bool:
    # ["cells"], not .get: a notebook of a format this cannot read must fail, not pass as clean.
    return any(map(_cell_keeps_something, notebook["cells"])) or "widgets" in notebook.get("metadata", {})


def main(argv: list[str]) -> int:
    found = [name for name in argv if _keeps_something(json.loads(Path(name).read_bytes()))]
    for name in found:
        print(f"{name}: has outputs, execution counts, attachments or widget state")
    if found:
        print(
            "clear with: uv run --group notebooks jupyter nbconvert --clear-output --inplace FILE"
            " (remove attachments and metadata.widgets by hand)"
        )
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
