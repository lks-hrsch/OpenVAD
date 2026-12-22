# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

# A conftest is pytest's hook point, not a shared helper, so it does not belong in support/.
import contextlib
import os
import sys

import pytest

from openvad_bench_driver.machine import single_thread_env


@pytest.fixture
def one_thread(monkeypatch):
    """The environment a child of the front gets: what the CLI's single-thread guard checks."""
    for name, value in single_thread_env().items():
        monkeypatch.setenv(name, value)


@pytest.fixture
def restore_affinity():
    """Give every thread of the test process its original CPU set back, so later tests are not left pinned."""
    original = os.sched_getaffinity(0) if sys.platform == "linux" else set()
    yield original
    if sys.platform == "linux":
        for entry in os.listdir("/proc/self/task"):
            with contextlib.suppress(ProcessLookupError):
                os.sched_setaffinity(int(entry), original)
