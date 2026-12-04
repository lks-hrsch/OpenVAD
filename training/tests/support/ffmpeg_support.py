# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The one place a test decides to skip for a missing ffmpeg, ffprobe or encoder.

Plain `pytest` and `just test` skip such a test. `just check` sets `OPENVAD_REQUIRE_FFMPEG=1`, which turns every one
of these skips into a failure, so a machine without the pinned ffmpeg (8.1.3 with the AMR encoders, `data/README.md`)
cannot pass the check by skipping the codec and construct tests.
"""

import os
import shutil
from typing import NoReturn

import pytest

from openvad_train.dataset.codecs import MissingCodec, preflight


REQUIRE_ENV = "OPENVAD_REQUIRE_FFMPEG"

# Marks a test that spawns ffmpeg. The fixture is in conftest.py, which cannot be imported from here.
needs_ffmpeg = pytest.mark.usefixtures("ffmpeg_required")


def required() -> bool:
    return os.environ.get(REQUIRE_ENV) == "1"


def fail_if_required(reason: str) -> None:
    if required():
        pytest.fail(
            f"{reason}; {REQUIRE_ENV}=1 forbids going without: install the ffmpeg of data/README.md", pytrace=False
        )


def skip_or_fail(reason: str) -> NoReturn:
    fail_if_required(reason)
    pytest.skip(reason)


def require_tool(name: str) -> None:
    if shutil.which(name) is None:
        skip_or_fail(f"{name} is not installed")


def require_encoders(*names: str) -> None:
    try:
        preflight(set(names))
    except MissingCodec as e:
        skip_or_fail(f"this ffmpeg lacks {', '.join(names)}: {e}")
