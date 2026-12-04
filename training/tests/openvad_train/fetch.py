# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import fcntl
import importlib
import inspect
import os
import pkgutil
import signal
import socket
import subprocess
from pathlib import Path

import pytest

from openvad_train import fetch as cli
from openvad_train import raw, sources
from signal_support import stop_while_holding


@pytest.fixture(autouse=True)
def _isolated_locks(monkeypatch, tmp_path):
    # The per-user lock lives under HOME; keep every run off the real home, temp dir and data dir.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path))


def _fetch_lock(name: str) -> Path:
    path = Path.home() / ".cache/openvad" / f"fetch-{name}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _share_lock(name: str) -> Path:
    return raw.cache_dir() / f"{name}.fetching"


def _hold_share_lock(name: str, content: str) -> Path:
    path = _share_lock(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def test_every_public_fetch_function_of_the_package_is_registered_and_every_raw_name_belongs_to_one():
    found = set()
    for info in pkgutil.walk_packages(sources.__path__, "openvad_train.sources."):
        module = importlib.import_module(info.name)
        found |= {
            fn
            for name, fn in vars(module).items()
            if name.startswith("fetch_") and inspect.isfunction(fn) and fn.__module__ == module.__name__
        }
    assert found == set(cli.FETCHERS.values())
    assert raw.RAW_NAMES.keys() <= cli.FETCHERS.keys()


def test_main_refuses_to_refetch_a_mismatching_manifest(monkeypatch):
    root = raw.raw_dir("librispeech")
    root.mkdir(parents=True)
    (root / "a.txt").write_bytes(b"12345")
    raw.write_manifest(root, {"dataset": "x"})
    (root / "b.txt").write_bytes(b"12")
    monkeypatch.setitem(cli.FETCHERS, "librispeech", lambda: pytest.fail("must not refetch"))
    with pytest.raises(
        RuntimeError, match=r"expected 1 files, 5 bytes; found 2 files, 7 bytes.*delete .*manifest.json"
    ):
        cli.main(["librispeech"])


@pytest.mark.parametrize("name", ["ava", "picovoice"])
def test_main_tells_a_file_existence_fetcher_to_delete_the_tree_not_only_the_manifest(monkeypatch, name: str):
    root = raw.raw_dir(raw.RAW_NAMES.get(name, name))
    root.mkdir(parents=True)
    (root / "a.txt").write_bytes(b"12345")
    raw.write_manifest(root, {"dataset": "x"})
    (root / "a.txt").write_bytes(b"12")
    monkeypatch.setitem(cli.FETCHERS, name, lambda: pytest.fail("must not refetch"))
    with pytest.raises(RuntimeError, match=rf"delete {root} to refetch") as exc:
        cli.main([name])
    assert "manifest.json to refetch" not in str(exc.value)


def test_main_resumes_without_manifest(monkeypatch):
    partial = raw.raw_dir("librispeech") / "partial.flac"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"x")
    ran = []
    monkeypatch.setitem(cli.FETCHERS, "librispeech", lambda: ran.append(partial.exists()))
    cli.main(["librispeech"])
    assert ran == [True]


def test_main_refuses_a_dataset_that_is_already_being_fetched(monkeypatch):
    monkeypatch.setitem(cli.FETCHERS, "librispeech", lambda: pytest.fail("must not run"))
    with _fetch_lock("librispeech").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(SystemExit, match="librispeech: another fetch"):
            cli.main(["librispeech"])


def test_main_refuses_a_held_share_lock(monkeypatch):
    content = f"host={socket.gethostname()} pid={os.getpid()}"
    monkeypatch.setitem(cli.FETCHERS, "librispeech", lambda: pytest.fail("must not run"))
    path = _hold_share_lock("librispeech", content)
    with pytest.raises(SystemExit) as exc:
        cli.main(["librispeech"])
    assert str(path) in str(exc.value)
    assert path.read_text() == content


def test_main_takes_over_a_dead_lock_from_this_host(monkeypatch):
    proc = subprocess.Popen(["true"])
    proc.wait()
    path = _hold_share_lock("librispeech", f"host={socket.gethostname()} pid={proc.pid}")
    ran = []
    monkeypatch.setitem(cli.FETCHERS, "librispeech", lambda: ran.append(path.read_text()))
    cli.main(["librispeech"])
    assert ran == [f"host={socket.gethostname()} pid={os.getpid()}"]
    assert not path.exists()


def test_main_removes_the_share_lock_when_the_fetcher_raises(monkeypatch):
    def boom():
        assert _share_lock("librispeech").exists()
        raise RuntimeError("boom")

    monkeypatch.setitem(cli.FETCHERS, "librispeech", boom)
    with pytest.raises(RuntimeError, match="boom"):
        cli.main(["librispeech"])
    assert not _share_lock("librispeech").exists()


@pytest.mark.parametrize(("name", "dirname"), [("ava", "ava-speech"), ("alignments", "librispeech-alignments")])
def test_main_removes_leftover_markers_from_a_complete_tree(monkeypatch, name, dirname):
    root = raw.raw_dir(dirname)
    root.mkdir(parents=True)
    (root / "a.txt").write_bytes(b"12345")
    raw.write_manifest(root, {"dataset": "x"})
    markers = [root / ".medium-extracted", root / ".setup-done", root / ".generate-done"]
    for marker in markers:
        marker.touch()
    monkeypatch.setitem(cli.FETCHERS, name, lambda: pytest.fail("must not refetch"))
    cli.main([name])
    assert not any(marker.exists() for marker in markers)
    assert (root / "a.txt").exists()


_FETCH_HOLDING_ITS_LOCKS = """
import runpy, sys, time
from openvad_train.sources.swc import fetch as swc

def fetch():
    try:
        print("held", flush=True)
        time.sleep(60)
    finally:
        time.sleep(0.5)  # a fetcher's own cleanup, which a second signal must not cut short

swc.fetch_swc = fetch
sys.argv = ["openvad_train.fetch", "swc"]
runpy.run_module("openvad_train.fetch", run_name="__main__")
"""


_SIGNALS = [
    pytest.param([signal.SIGTERM], id="SIGTERM"),
    pytest.param([signal.SIGHUP], id="SIGHUP"),
    pytest.param([signal.SIGTERM, signal.SIGHUP], id="SIGTERM-then-SIGHUP"),
]


@pytest.mark.parametrize("sigs", _SIGNALS)
def test_a_shutdown_or_a_closed_terminal_stops_a_fetch_as_ctrl_c_does_and_releases_its_share_lock(tmp_path, sigs):
    env = {"OPENVAD_DATA_DIR": str(tmp_path), "HOME": str(tmp_path / "home")}
    err = stop_while_holding(_FETCH_HOLDING_ITS_LOCKS, env, sigs, _share_lock("swc"))
    assert "KeyboardInterrupt" in err
    assert "During handling" not in err  # a second signal did not interrupt the cleanup
    assert not _share_lock("swc").exists()
