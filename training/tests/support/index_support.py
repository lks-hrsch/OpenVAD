# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Index tables written by hand for the tests of `plan` and `verify`, with adapters that give the re-split speakers."""

import asyncio
import json
from itertools import count
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from openvad_train.dataset import index
from openvad_train.dataset import plan as plan_module
from openvad_train.dataset.config import SPEAKER_CAP_HOURS, BuildConfig, work_dir
from openvad_train.dataset.parquet_io import read_parquet, write_parquet
from openvad_train.dataset.schema import Clip, Split, Timing, rank


def write_index(cfg: BuildConfig, source: str, clips: list[Clip], reserved: set[str]) -> None:
    """The index of `source` under the work dir of `cfg`: `clips`, and the speakers of those named in `reserved`."""
    out = work_dir(cfg) / "index"
    out.mkdir(parents=True, exist_ok=True)
    frame = index._frame(clips, {(c.split, c.language, str(c.speaker)) for c in clips if c.clip_id in reserved})
    asyncio.run(write_parquet({out / f"{source}.parquet": frame}))
    # What `run_index` records of the cap, which `plan` checks for a source that is not MFA-aligned.
    (out / f"{source}.manifest.json").write_text(json.dumps({"stage": "index", "speaker_cap_hours": SPEAKER_CAP_HOURS}))


def speaker_clip(source: str, language: str, speaker: str, split: Split, seconds: float = 2.0) -> Clip:
    """One clip of `speaker`, named after both; its timing is a word at 100 to 1750 ms."""
    name = f"{language}-{speaker}"
    return Clip(name, source, language, speaker, split, f"datasets/raw/{source}/{name}.wav", 0.0, seconds, "CC0", None)


def patch_adapters(cfg: BuildConfig, monkeypatch) -> None:
    """Every source of `cfg` is read as one that gives speakers to the re-split and a word to each clip."""
    adapter = SimpleNamespace(
        MFA_ALIGNED=False,
        RESPLIT_UNIT="speaker",
        timings=lambda raw, clips: [Timing(c.clip_id, "word", [(100, 1750)], [], None, "t") for c in clips],
    )
    for name in cfg.sources:
        monkeypatch.setitem(plan_module.SOURCES, name, adapter)


def shared_speaker(source: str) -> str:
    """A speaker name that the re-split of `source` takes before every other speaker of `make_resplit_build`."""
    others = [f"{prefix}{j}" for prefix in "df" for j in range(40)] + ["v", "e"]
    floor = min(rank(f"resplit:{source}:{o}") for o in others)
    return next(n for n in (f"s{i}" for i in count()) if rank(f"resplit:{source}:{n}") < floor)


def make_resplit_build(cfg: BuildConfig, monkeypatch, n: int = 40) -> None:
    """An index for each source of `cfg` whose German is `n` train speakers (`d0`, `d1`, ...), one validation and one
    test speaker, so the re-split moves speakers out of train. The first source also has a French of the same shape
    (`f0`, ...), and a speaker (`shared_speaker`) with a clip in each language, which the re-split tries first.
    """
    patch_adapters(cfg, monkeypatch)
    for i, name in enumerate(cfg.sources):
        clips = [speaker_clip(name, "de", f"d{j}", "train") for j in range(n)]
        clips += [speaker_clip(name, "de", "v", "validation"), speaker_clip(name, "de", "e", "test")]
        if i == 0:
            clips += [speaker_clip(name, "fr", f"f{j}", "train") for j in range(n)]
            clips += [speaker_clip(name, "fr", "v", "validation"), speaker_clip(name, "fr", "e", "test")]
            shared = shared_speaker(name)
            clips += [speaker_clip(name, "de", shared, "train"), speaker_clip(name, "fr", shared, "train")]
        write_index(cfg, name, clips, set())


def make_resplit_audio(cfg: BuildConfig, root) -> None:
    """The raw files of the clips `make_resplit_build` indexed (a tone each), the raw manifest of each source and the
    raw tree digest in its index manifest, so `construct`, `publish` and `verify` run on the plan. `root` is the data
    directory.
    """
    tone = (0.3 * np.sin(2 * np.pi * 440 * np.arange(32000) / 16000)).astype(np.float32)
    for name in cfg.sources:
        indexed = asyncio.run(read_parquet(work_dir(cfg) / "index" / f"{name}.parquet", ["path"]))
        for path in indexed["path"]:
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            sf.write(root / path, tone, 16000, subtype="PCM_16")
        (root / "datasets/raw" / name / "manifest.json").write_text(
            json.dumps({"dataset": name, "tree_sha256": "f" * 64})
        )
        manifest = work_dir(cfg) / "index" / f"{name}.manifest.json"
        manifest.write_text(json.dumps(json.loads(manifest.read_text()) | {"raw_tree_sha256": "f" * 64}))
