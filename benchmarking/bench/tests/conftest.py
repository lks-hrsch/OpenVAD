# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import pytest


@pytest.fixture(autouse=True)
def _bench_dirs_in_tmp(tmp_path, monkeypatch):
    # no test reads or writes the share or the real audio cache
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("OPENVAD_BENCH_CACHE", str(tmp_path / "cache"))
