# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from fetch_support import clean_run
from openvad_train import raw
from openvad_train.sources.picovoice import fetch as picovoice


needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def test_picovoice_cmd_is_isolated_and_pinned(tmp_path):
    cmd = picovoice.picovoice_cmd(tmp_path / "tc", tmp_path / "demand", tmp_path / "s.wav", tmp_path / "l.txt")
    uv_flags = cmd[: cmd.index("python")]
    assert "--no-project" in uv_flags
    assert set(picovoice.PICOVOICE_DEPS) <= set(uv_flags)
    assert cmd[-4:] == [str(tmp_path / p) for p in ("tc", "demand", "s.wav", "l.txt")]


def _picovoice_inputs():
    """Finished LibriSpeech and DEMAND trees, as the Picovoice mixer needs them."""
    for name, rel in (("librispeech", "LibriSpeech/test-clean/f.flac"), ("demand", "DKITCHEN/ch01.wav")):
        root = raw.raw_dir(name)
        (root / rel).parent.mkdir(parents=True)
        (root / rel).write_bytes(b"x")
        raw.write_manifest(root, {"dataset": name})


def _picovoice_stub(monkeypatch, tmp_path):
    fetched, runs = [], []
    (tmp_path / "tmp").mkdir(exist_ok=True)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))  # the DEMAND view goes under tmp_path

    def fake_checkout_commit(url, rev, dest):
        fetched.append((url, rev))
        dest.mkdir(parents=True)
        (dest / "mixer.py").write_bytes(b"#")

    def fake_run(cmd, *, cwd, check):
        test_clean, view, speech, labels = map(Path, cmd[-4:])
        assert view.parent == tmp_path / "tmp"
        runs.append(
            {"cwd": cwd, "check": check, "test_clean": test_clean, "scenes": sorted(p.name for p in view.iterdir())}
        )
        speech.write_bytes(b"s")
        labels.write_text("2\n")

    monkeypatch.setattr(picovoice, "checkout_commit", fake_checkout_commit)
    monkeypatch.setattr(picovoice.subprocess, "run", fake_run)
    return fetched, runs


def test_fetch_picovoice_mixes_librispeech_with_the_demand_scenes_only(monkeypatch, tmp_path):
    _picovoice_inputs()
    fetched, runs = _picovoice_stub(monkeypatch, tmp_path)
    picovoice.fetch_picovoice()
    out = raw.raw_dir("picovoice")
    assert fetched == [(picovoice.PICOVOICE_URL, picovoice.PICOVOICE_REV)]
    # The DEMAND manifest is hidden from the mixer, which lists every entry of the folder as a scene.
    assert runs == [
        {
            "cwd": out / "repo",
            "check": True,
            "test_clean": raw.raw_dir("librispeech") / "LibriSpeech/test-clean",
            "scenes": ["DKITCHEN"],
        }
    ]
    assert (out / "repo/mixer.py").exists()
    manifest = clean_run("picovoice")
    assert manifest["revision"] == picovoice.PICOVOICE_REV
    assert "DEMAND (CC BY-SA 3.0)" in manifest["licence"]
    assert (out / "benchmark_speech.wav").exists()
    assert (out / "benchmark_labels.txt").exists()
    (out / "manifest.json").unlink()
    picovoice.fetch_picovoice()  # the repo and the mixed audio are kept: a refetch only writes the manifest again
    assert (len(fetched), len(runs)) == (1, 1)
    assert raw.is_complete(out)


def test_fetch_picovoice_mixes_again_when_the_labels_file_is_missing(monkeypatch, tmp_path):
    _picovoice_inputs()
    out = raw.raw_dir("picovoice")
    (out / "repo").mkdir(parents=True)
    (out / "benchmark_speech.wav").write_bytes(b"half")  # a run killed between the two outputs
    _, runs = _picovoice_stub(monkeypatch, tmp_path)
    picovoice.fetch_picovoice()
    assert len(runs) == 1
    assert (out / "benchmark_speech.wav").read_bytes() == b"s"
    assert (out / "benchmark_labels.txt").exists()
    clean_run("picovoice")


def test_fetch_picovoice_failed_mix_leaves_no_output_and_reruns(monkeypatch, tmp_path):
    _picovoice_inputs()
    _, runs = _picovoice_stub(monkeypatch, tmp_path)
    working_run = picovoice.subprocess.run

    def killed_run(cmd, *, cwd, check):
        speech, labels = map(Path, cmd[-2:])
        speech.write_bytes(b"half")
        labels.write_text("2\n")
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(picovoice.subprocess, "run", killed_run)
    with pytest.raises(subprocess.CalledProcessError):
        picovoice.fetch_picovoice()
    out = raw.raw_dir("picovoice")
    assert not any((out / name).exists() for name in ("benchmark_speech.wav", "benchmark_labels.txt", "manifest.json"))

    monkeypatch.setattr(picovoice.subprocess, "run", working_run)
    picovoice.fetch_picovoice()
    assert len(runs) == 1
    assert (out / "benchmark_speech.wav").read_bytes() == b"s"
    assert (out / "benchmark_labels.txt").exists()
    assert not list(out.glob("*.part.*"))
    clean_run("picovoice")


@pytest.mark.parametrize("unfinished", ["librispeech", "demand"])
def test_fetch_picovoice_needs_finished_librispeech_and_demand(monkeypatch, tmp_path, unfinished):
    _picovoice_inputs()
    (raw.raw_dir(unfinished) / "manifest.json").unlink()
    _, runs = _picovoice_stub(monkeypatch, tmp_path)
    with pytest.raises(RuntimeError, match="fetch `librispeech` and `demand` first"):
        picovoice.fetch_picovoice()
    assert runs == []
    assert not raw.raw_dir("picovoice").exists()


def _upstream(tmp_path):
    """A local git repo with one commit, like the one on GitHub: returns its URL and the full hash of the commit."""
    repo = tmp_path / "upstream"
    (repo / "sub").mkdir(parents=True)
    (repo / "mixer.py").write_bytes(b"line\r\n")  # the bytes must come out as committed
    (repo / "sub/data.txt").write_bytes(b"x")
    commit = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    for cmd in (["git", "init", "-q"], ["git", "add", "."], [*commit, "commit", "-q", "-m", "m"]):
        subprocess.run(cmd, cwd=repo, check=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True)
    return repo.as_uri(), head.stdout.strip()


@needs_git
def test_the_pinned_commit_is_fetched_as_a_tree_without_git_metadata(tmp_path):
    url, rev = _upstream(tmp_path)
    dest = tmp_path / "out/repo"
    dest.parent.mkdir()
    picovoice.checkout_commit(url, rev, dest)
    assert (dest / "mixer.py").read_bytes() == b"line\r\n"
    assert (dest / "sub/data.txt").read_bytes() == b"x"
    assert sorted(p.name for p in dest.parent.iterdir()) == ["repo"]
    assert sorted(p.name for p in dest.iterdir()) == ["mixer.py", "sub"]


@needs_git
def test_a_stale_part_of_a_killed_fetch_is_replaced(tmp_path):
    url, rev = _upstream(tmp_path)
    dest = tmp_path / "out/repo"
    (tmp_path / "out/.repo.part").mkdir(parents=True)
    (tmp_path / "out/.repo.part/old.txt").write_bytes(b"old")
    picovoice.checkout_commit(url, rev, dest)
    assert sorted(p.name for p in dest.iterdir()) == ["mixer.py", "sub"]


@needs_git
@pytest.mark.parametrize(
    ("rev", "error"),
    [("f" * 40, subprocess.CalledProcessError), ("HEAD", RuntimeError)],
    ids=["commit-missing", "not-the-full-hash"],
)
def test_a_commit_that_is_not_the_pinned_one_leaves_no_tree(tmp_path, rev, error):
    url, _ = _upstream(tmp_path)
    dest = tmp_path / "out/repo"
    dest.parent.mkdir()
    with pytest.raises(error):
        picovoice.checkout_commit(url, rev, dest)
    assert list(dest.parent.iterdir()) == []


def test_the_pinned_commit_is_a_full_hash():
    assert len(picovoice.PICOVOICE_REV) == 40
    assert picovoice.PICOVOICE_URL == "https://github.com/Picovoice/voice-activity-benchmark.git"
