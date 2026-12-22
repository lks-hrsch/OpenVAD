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


def _keeps_something(cell: dict) -> bool:
    return bool(cell.get("outputs") or cell.get("attachments")) or cell.get("execution_count") is not None


def main(argv: list[str]) -> int:
    # ["cells"], not .get: a notebook of a format this cannot read must fail, not pass as clean.
    found = [name for name in argv if any(map(_keeps_something, json.loads(Path(name).read_bytes())["cells"]))]
    for name in found:
        print(f"{name}: has outputs, execution counts or attachments")
    if found:
        print(
            "clear with: uv run --group notebooks jupyter nbconvert --clear-output --inplace FILE"
            " (remove attachments by hand)"
        )
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
