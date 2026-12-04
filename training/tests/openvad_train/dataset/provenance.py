# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import dataclasses
import subprocess

import pytest

from openvad_train.dataset import provenance
from openvad_train.dataset.config import FULL, SLICE
from openvad_train.dataset.provenance import ProvenanceError, commit_state, git_state


def test_git_state_names_head_and_sees_every_change_except_ignored_files(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    for args in (["init", "-q"], ["config", "core.excludesFile", "/dev/null"]):
        subprocess.run([*git, *args], cwd=repo, check=True)
    (repo / ".gitignore").write_text("ignored.txt\n")
    (repo / "a.txt").write_text("a")
    subprocess.run([*git, "add", "."], cwd=repo, check=True)
    subprocess.run([*git, "commit", "-q", "-m", "x"], cwd=repo, check=True)
    head = subprocess.run(
        [*git, "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    (repo / "ignored.txt").write_text("x")
    assert git_state(repo) == (head, False)
    (repo / "a.txt").write_text("changed")
    assert git_state(repo) == (head, True)
    subprocess.run([*git, "checkout", "-q", "a.txt"], cwd=repo, check=True)
    (repo / "new.txt").write_text("untracked")
    assert git_state(repo) == (head, True)


def test_git_state_without_a_repository_is_none(tmp_path):
    assert git_state(tmp_path) == (None, None)


def test_the_full_build_needs_a_clean_tree_and_every_other_build_records_it(monkeypatch):
    # Owner, Q12 (2026-11-20): the final plan and construct run from one signed tag on a clean tree.
    monkeypatch.setattr(provenance, "git_state", lambda _repo: ("abc", True))
    with pytest.raises(ProvenanceError, match=r"openvad-v1.*abc has uncommitted changes"):
        commit_state(FULL, "plan")
    assert commit_state(SLICE, "plan") == {"commit": "abc", "commit_dirty": True}
    monkeypatch.setattr(provenance, "git_state", lambda _repo: (None, None))
    with pytest.raises(ProvenanceError, match="not a git checkout"):
        commit_state(dataclasses.replace(SLICE, name=FULL.name), "construct")
    monkeypatch.setattr(provenance, "git_state", lambda _repo: ("abc", False))
    assert commit_state(FULL, "plan") == {"commit": "abc", "commit_dirty": False}


def test_status_lines_names_the_first_five_changes_and_counts_the_rest(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "core.excludesFile", "/dev/null"], cwd=tmp_path, check=True)
    for i in range(7):
        (tmp_path / f"f{i}.txt").write_text("x")
    assert provenance.status_lines(tmp_path) == [f"?? f{i}.txt" for i in range(5)] + ["and 2 more"]
    assert provenance.status_lines(tmp_path, limit=7) == [f"?? f{i}.txt" for i in range(7)]  # at the limit: no tail


def test_status_lines_without_a_repository_is_empty(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))  # tmp_path is not in a surrounding work tree
    assert provenance.status_lines(tmp_path) == []
