# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

# A conftest is pytest's hook point, not a shared helper, so it does not belong in support/.
import pytest

from ffmpeg_support import require_tool


@pytest.fixture(autouse=True)
def _data_dir_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path / "data"))


@pytest.fixture
def ffmpeg_required():
    """The fixture behind `ffmpeg_support.needs_ffmpeg`."""
    require_tool("ffmpeg")
