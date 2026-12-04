# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The frame counts of the noise files, kept in the `frames` key of the raw manifest of DEMAND, WHAM! and MUSAN.

The noise pool needs the exact length of every file it draws from. A header read costs about 1.5 s cold over the
share, so the plan takes the counts from the manifest, which the fetch writes. For a tree fetched before the counts
existed, `python -m openvad_train.sources.noise_frames <dataset>...` reads every header once and adds them.
"""

import argparse
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

from openvad_train.raw import MANIFEST, raw_dir, read_manifest, write_json_atomic


# The files the noise pool draws from, under the raw directory of each dataset.
NOISE_FILES = {"demand": "*/ch*.wav", "wham": "wham_noise/*/*.wav", "musan": "musan/noise/*/*.wav"}
HEADER_WORKERS = 32


def read_frames(files: Sequence[Path]) -> list[int]:
    """The frame count of each file, as its header says; read in parallel, since each read waits on the share."""
    with ThreadPoolExecutor(HEADER_WORKERS) as threads:
        return list(threads.map(lambda f: sf.info(f).frames, files))


def noise_frames(root: Path, name: str) -> dict[str, int]:
    """The frame count of every noise file of the raw dataset `name` at `root`, by path under `root`."""
    files = sorted(root.glob(NOISE_FILES[name]))
    if not files:
        raise RuntimeError(f"{name}: no file matches {NOISE_FILES[name]} under {root}")
    return {f.relative_to(root).as_posix(): n for f, n in zip(files, read_frames(files), strict=True)}


def record_frames(name: str) -> int:
    """Write (or replace) `frames` in the manifest of the raw dataset `name`, leaving the rest of it as it is, and
    return the number of files counted.
    """
    root = raw_dir(name)
    if not (manifest := read_manifest(root)):
        raise RuntimeError(f"{name}: no readable {MANIFEST} in {root}; fetch it first")
    frames = noise_frames(root, name)
    write_json_atomic(root / MANIFEST, {**manifest, "frames": frames})
    return len(frames)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=sorted(NOISE_FILES))
    for name in parser.parse_args(argv).datasets:
        print(f"{name}: recorded the frame counts of {record_frames(name)} files")


if __name__ == "__main__":
    main()
