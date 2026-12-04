# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The OpenVAD commit a stage ran at. `plan` and `construct` record it in their manifests and
`publish` copies it from them. The final plan, construct and publish of the full build run from one signed tag on a
clean tree (owner, Q12, 2026-11-20), so for the full configuration a dirty tree is refused; every other build records
it and goes on.
"""

import subprocess
from pathlib import Path

from openvad_train.dataset.config import FULL, BuildConfig


class ProvenanceError(RuntimeError):
    """The tree or the commit is not the one this stage may run at."""


def git_state(repo: Path) -> tuple[str | None, bool | None]:
    """`HEAD` of the repository around `repo` and whether the working tree differs from it (ignored files do not
    count), so a manifest never names a commit that could not have written it. Both are None without git.
    """
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True)
        status = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return head.stdout.strip(), bool(status.stdout.strip())


def status_lines(repo: Path, limit: int = 5) -> list[str]:
    """The first `limit` lines of `git status --porcelain` around `repo`, and how many more; none without git."""
    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return []
    lines = out.stdout.splitlines()
    return lines[:limit] + ([f"and {len(lines) - limit} more"] if len(lines) > limit else [])


def is_strict(cfg: BuildConfig) -> bool:
    """Whether `cfg` is the full build, which runs from one signed tag."""
    return cfg.name == FULL.name


def commit_state(cfg: BuildConfig, stage: str) -> dict:
    """`commit` and `commit_dirty` of the code running `stage`; for the full build a tree that is not a clean git
    checkout raises `ProvenanceError`.
    """
    repo = Path(__file__).parent
    commit, dirty = git_state(repo)
    if is_strict(cfg) and dirty is not False:
        what = "this is not a git checkout" if dirty is None else f"{commit} has uncommitted changes"
        listed = "".join(f"\n  {line}" for line in status_lines(repo))
        raise ProvenanceError(
            f"{stage} of {cfg.name} runs from the signed tag on a clean tree, and {what}: commit or remove them{listed}"
        )
    return {"commit": commit, "commit_dirty": dirty}
