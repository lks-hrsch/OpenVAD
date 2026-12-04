# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Picovoice voice-activity-benchmark test audio, built by its own mixer at a pinned commit (Apache-2.0)."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from openvad_train.raw import is_complete, raw_dir, write_manifest


PICOVOICE_REPO = "Picovoice/voice-activity-benchmark"
PICOVOICE_URL = f"https://github.com/{PICOVOICE_REPO}.git"
PICOVOICE_REV = "38351b25ba883d4ae414bd48e16e8d4999813edf"
# The mixer imports only these, pinned as in requirements.txt at PICOVOICE_REV.
PICOVOICE_DEPS = ("numpy==2.3.3", "soundfile==0.13.1")
# Upstream main() without the engine run: mix test-clean with DEMAND at its default 0 dB.
PICOVOICE_SCRIPT = (
    "import sys; from dataset import Dataset, Datasets; from mixer import create_test_files; "
    "create_test_files(speech_path=sys.argv[3], label_path=sys.argv[4], "
    "speech_dataset=Dataset.create(Datasets.LIBRI_SPEECH, sys.argv[1]), "
    "noise_dataset=Dataset.create(Datasets.DEMAND, sys.argv[2]))"
)


def picovoice_cmd(test_clean: Path, demand: Path, speech: Path, labels: Path) -> list[str]:
    deps = [arg for dep in PICOVOICE_DEPS for arg in ("--with", dep)]
    cmd = ["uv", "run", "--no-project", "--python", "3.12", *deps, "python", "-c", PICOVOICE_SCRIPT]
    return [*cmd, str(test_clean), str(demand), str(speech), str(labels)]


def checkout_commit(url: str, rev: str, dest: Path) -> None:
    """The commit `rev` (the full hash) of the git repo `url` as the tree `dest`, without `.git`.

    The commit hash covers every file and git checks what it fetches against it, so the hash is the integrity check;
    a codeload tarball has no such check because its bytes are not stable. The tree appears at `dest` only when whole.
    """
    part = dest.with_name(f".{dest.name}.part")  # a dotfile, which `count_tree` skips
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)

    def git(*args: str) -> str:
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}  # a repo that went away must fail, not ask for a password
        # stderr is not captured: it shows why a fetch failed, as git writes it
        return subprocess.run(
            ["git", "-C", str(part), *args], check=True, stdout=subprocess.PIPE, text=True, env=env
        ).stdout.strip()

    try:
        git("init", "-q")
        git("fetch", "-q", "--depth", "1", url, rev)
        git("-c", "core.autocrlf=false", "-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD")
        if (head := git("rev-parse", "HEAD")) != rev:
            raise RuntimeError(f"{url}: fetched commit {head}, not {rev}")
        shutil.rmtree(part / ".git")
        part.rename(dest)
    finally:
        shutil.rmtree(part, ignore_errors=True)


def fetch_picovoice() -> None:
    librispeech, demand = raw_dir("librispeech"), raw_dir("demand")
    if not (is_complete(librispeech) and is_complete(demand)):
        raise RuntimeError("Picovoice mixes LibriSpeech test-clean with DEMAND; fetch `librispeech` and `demand` first")
    out = raw_dir("picovoice")
    repo = out / "repo"
    if not repo.exists():
        out.mkdir(parents=True, exist_ok=True)
        checkout_commit(PICOVOICE_URL, PICOVOICE_REV, repo)
    speech, labels = out / "benchmark_speech.wav", out / "benchmark_labels.txt"
    if not (speech.exists() and labels.exists()):
        with tempfile.TemporaryDirectory() as view:
            # Upstream lists every entry of the DEMAND folder as an environment, so hide our manifest.
            for scene in sorted(p for p in demand.iterdir() if p.is_dir()):
                (Path(view) / scene.name).symlink_to(scene)
            test_clean = librispeech / "LibriSpeech/test-clean"
            # Final names appear only after the mixer succeeds; soundfile picks the format from the `.wav` suffix.
            speech_part, labels_part = out / "benchmark_speech.part.wav", out / "benchmark_labels.part.txt"
            speech_part.unlink(missing_ok=True)
            labels_part.unlink(missing_ok=True)
            subprocess.run(picovoice_cmd(test_clean, Path(view), speech_part, labels_part), cwd=repo, check=True)
            labels_part.rename(labels)
            speech_part.rename(speech)
    info = {
        "dataset": "picovoice",
        "licence": "Apache-2.0 (code); audio from LibriSpeech test-clean (CC BY 4.0) and DEMAND (CC BY-SA 3.0)",
        "use": "evaluation only",
        "revision": PICOVOICE_REV,
        "sources": [{"url": PICOVOICE_URL}],
        "deps": list(PICOVOICE_DEPS),
        "snr_db": 0,
        "labels": "one line per 512-sample frame: 0 silence, 1 unknown (not scored), 2 voice",
    }
    write_manifest(out, info)
