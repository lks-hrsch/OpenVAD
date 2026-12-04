# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Run a stage entry point in a child process that holds a share lock, and stop it with a signal."""

import os
import signal
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path


def stop_while_holding(script: str, env: dict[str, str], sigs: Sequence[signal.Signals], lock: Path) -> str:
    """Start `python -c script`, which prints `held` once it holds `lock`, send it `sigs` back to back (as a systemd
    scope stop sends SIGTERM and then SIGHUP) and return its stderr.

    The script runs the entry point as `python -m` does (`runpy` with `__main__`), after patching the stage it calls.
    """
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        env=os.environ | env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline()
        if line != "held\n":
            proc.kill()
            raise AssertionError(f"the child never held its lock: {line!r}\n{proc.communicate()[1]}")
        assert lock.is_file()
        for sig in sigs:
            proc.send_signal(sig)
        _, err = proc.communicate()  # no deadline: a child that ignores the signals hangs the test
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    return err
