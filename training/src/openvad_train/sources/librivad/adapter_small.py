# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""LibriVAD `small`: the same mixtures and labels as `librivad`, from the official `small` files, in
`train-clean-100` (train) and `test-clean` (test); `small` has no validation split. The full build does not plan it,
as it re-mixes the utterances of LibriVAD `medium` (ADR 0018).

Adapter contract as in `librivad`. `raw` is `datasets/raw/librivad-small`, whose labels sit in the `librivad` tree
that its manifest names (`labels_dir`). It never reads `librivad-val`.
"""

from collections.abc import Iterable, Iterator
from pathlib import Path

from openvad_train.dataset.schema import Clip, Timing
from openvad_train.raw import read_manifest
from openvad_train.sources.librivad import adapter as librivad


SOURCE = "librivad-small"
CUTTING = None
# Never moves: as `librivad`.
RESPLIT_UNIT = None
MFA_ALIGNED = False
REPORTS = True
# As `librivad`: an as-is source adds no augmented row, so a reserved speaker would feed no talker pool and be lost.
# Not every file is kept: `librivad.read_clips` drops a wav whose label is neither as long as it nor one sample shorter.
RESERVES_SPEAKERS = False
LANGUAGE = librivad.LANGUAGE
FOLDERS = ("train-clean-100", "test-clean")


def _labels(raw: Path) -> Path:
    """The labels directory the manifest of `raw` names, which is relative to `raw`."""
    manifest = read_manifest(raw)
    if not manifest or not manifest.get("labels_dir"):
        raise FileNotFoundError(f"{raw}: no manifest with a labels_dir; run `just fetch librivad-small`")
    return raw / manifest["labels_dir"]


def clips(raw: Path, languages: set[str] | None = None, report: dict | None = None) -> Iterator[Clip]:
    """`librivad.read_clips` of the train and test folders under `raw`, as `source` `librivad-small`."""
    if languages is not None and LANGUAGE not in languages:
        return
    yield from librivad.read_clips(SOURCE, [(raw, _labels(raw), FOLDERS)], report)


def timings(raw: Path, clips: Iterable[Clip]) -> Iterator[Timing]:
    labels = _labels(raw)
    return librivad.read_timings(clips, lambda clip: librivad.label_of_clip(labels, clip))
