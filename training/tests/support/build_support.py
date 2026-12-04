# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""A synthetic planned build for the construct, publish, report and verify tests: tone files, a plan of five
constructed rows over four shards, and optionally as-is rows. `construct` and `publish` then run on it as on real data
(`build`).
"""

import asyncio
import dataclasses
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import numpy as np
import polars as pl
import pytest
import soundfile as sf

from openvad_train.dataset.config import SLICE, TIERS, BuildConfig, config_hash, work_dir
from openvad_train.dataset.construct import run_construct
from openvad_train.dataset.parquet_io import read_parquet, write_parquet
from openvad_train.dataset.plan import PLAN_SCHEMA, draw_sample
from openvad_train.dataset.publish import run_publish
from openvad_train.dataset.schema import Clip, Split, Timing
from openvad_train.raw import file_hash, raw_dir, write_json_atomic
from rir_support import synthetic_rir


FAKE_MFA_VERSION = "3.4.3"
FAKE_ALIGNERS = [
    {"mfa": FAKE_MFA_VERSION, "commit": "0" * 40, "first_batch": 0},
    {"mfa": "3.4.4", "commit": "1" * 40, "first_batch": 2},
]
FAKE_MODELS = {"acoustic": {"name": "german_mfa", "release": "v3.0.0", "version": "3.0.0", "sha256": "ab" * 32}}
Kind = Literal["word", "turn", "frame"]
CHAIN_OFF = {"room": False, "handset": None, "agc": None, "clip_drive_db": None, "suppression": None, "transients": []}
CLEAN = {"condition": "clean", "snr_db": None, "noise_source_ids": [], "noise_offsets": [], "dither_dbfs": -80.0}
NOISE_FILE = "datasets/raw/demand/OOFFICE/ch01.wav"
RIR_FILE = "datasets/raw/rirs/but/room/rir.wav"
OFFICE = {"condition": "office", "snr_db": 5.0, "noise_source_ids": [NOISE_FILE], "noise_offsets": [1000]}


def _tone(seconds: float) -> np.ndarray:
    return (0.3 * np.sin(2 * np.pi * 440 * np.arange(round(seconds * 16000)) / 16000)).astype(np.float32)


def tiers(split: Split) -> dict[str, bool]:
    """Flags of every tier for the rows of the synthetic build, by split: train rows are in Small (and so in Medium),
    validation rows in Medium only and test rows in Big only. `plan` would choose them by `tiers.select_tiers`.
    """
    return {"in_small": split == "train", "in_medium": split != "test"}


def _row(
    root: Path,
    source: str,
    name: str,
    split: Split,
    speaker: str | None,
    seconds: float,
    speech,
    kind: Kind = "word",
    raw: str | None = None,
    language: str = "de",
    **override,
):
    path = root / "datasets/raw" / (raw or source) / f"{name}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, _tone(seconds), 16000, subtype="PCM_16")
    (path.parent / "manifest.json").write_text(json.dumps({"dataset": source, "tree_sha256": "f" * 64}))
    clip = Clip(name, source, language, speaker, split, path.relative_to(root).as_posix(), 0.0, seconds, "CC0", None)
    row = draw_sample(clip, Timing(name, kind, list(speech), [], None, "test"), SLICE) | tiers(split)
    if row["treatment"] == "augmented":
        row = row | CHAIN_OFF | CLEAN | {"codec": "none", "bitrate": None, "band": "wide"} | override
    return row


# What `plan` records of the re-split and the tier selection (a digest of each) and of its commit, which a real plan
# takes from their contents and from git.
PLAN_DIGEST = "ab" * 32
PLAN_COMMIT = {"commit": "0" * 40, "commit_dirty": False}


def write_plan(cfg: BuildConfig, rows: list[dict]) -> None:
    """The files of `plan`: a plan file and manifest for each source the rows name, and the re-split and tier
    selection of the whole build (`plan/resplit.json` and `plan/tiers.json`, the latter as far as `verify` reads it,
    from the flags of every plan file in the folder), each source's manifest naming their digests. Each source also
    gets the index manifest `publish` compares the raw tree digest with, naming the digest of its raw manifest.
    """
    out = work_dir(cfg) / "plan"
    out.mkdir(parents=True, exist_ok=True)
    (work_dir(cfg) / "index").mkdir(parents=True, exist_ok=True)
    for source in dict.fromkeys(row["source"] for row in rows):
        raw = raw_dir(source) / "manifest.json"
        digest = json.loads(raw.read_text()).get("tree_sha256") if raw.is_file() else None
        write_json_atomic(
            work_dir(cfg) / "index" / f"{source}.manifest.json", {"stage": "index", "raw_tree_sha256": digest}
        )
        mine = [row for row in rows if row["source"] == source]
        asyncio.run(write_parquet({out / f"{source}.parquet": pl.DataFrame(mine, schema=PLAN_SCHEMA).lazy()}))
        write_json_atomic(
            out / f"{source}.manifest.json",
            {
                "stage": "plan",
                "source": source,
                "config_sha256": config_hash(cfg),
                "plan_version": cfg.plan_version,
                "global_seed": cfg.global_seed,
                **PLAN_COMMIT,
                "max_samples": cfg.max_samples,
                "samples": len(mine),
                "resplit_sha256": PLAN_DIGEST,
                "tiers_sha256": PLAN_DIGEST,
                "plan_sha256": file_hash(out / f"{source}.parquet", "sha256"),
            },
        )
    write_json_atomic(out / "resplit.json", {"stage": "plan", "resplit_sha256": PLAN_DIGEST})
    plan = pl.concat([asyncio.run(read_parquet(path)) for path in sorted(out.glob("*.parquet"))])
    flagged = pl.concat([plan.filter(f"in_{tier}").with_columns(tier=pl.lit(tier)) for tier in TIERS])
    cells = ["tier", "language", "source", "split"]
    entries = flagged.group_by(cells).agg(rows=pl.len(), sample_h=(pl.col("duration").sum() / 3600).round(3))
    write_json_atomic(
        out / "tiers.json",
        {"tiers_sha256": PLAN_DIGEST, "languages": sorted(plan["language"].unique()), "rows": entries.to_dicts()},
    )


def write_words_manifest(cfg: BuildConfig, source: str) -> None:
    """The stage manifest of `align` for a source with MFA, as far as `publish` reads it."""
    out = work_dir(cfg) / "words" / source
    out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        out / "manifest.json",
        {
            "stage": "align",
            "source": source,
            "aligner": {"mfa": FAKE_MFA_VERSION, "commit": "0" * 40},
            "languages": {
                "de": {"models": FAKE_MODELS, "aligners": FAKE_ALIGNERS},
                "fr": {"models": None, "aligners": None},
            },
        },
    )


WHAM_FILE = "datasets/raw/wham/wham_noise/tr/a.wav"
MUSAN_FILE = "datasets/raw/musan/musan/noise/sound-bible/noise-sound-bible-0003.wav"
DONORS = [f"datasets/raw/mls/d{i}.wav" for i in range(6)]


def write_noise_kinds(root: Path) -> list[dict]:
    """The raw files, manifests and mls index of the noise kinds, and the rows that use them: city (WHAM!), a MUSAN
    file, babble, SSN and a competing talker, each with a transient. Needs the RIR of `room=True`.
    """
    rng = np.random.default_rng(11)
    for path, channels in ((WHAM_FILE, 2), (MUSAN_FILE, 1), *((d, 1) for d in DONORS)):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        sf.write(root / path, 0.1 * rng.standard_normal((48000, channels)).astype(np.float32), 16000, subtype="PCM_16")
    for name, licence in (("wham", "CC BY-NC 4.0"), ("musan", "per file"), ("mls", "CC BY 4.0")):
        (root / f"datasets/raw/{name}/manifest.json").write_text(
            json.dumps({"dataset": name, "licence": licence, "tree_sha256": "f" * 64})
        )
    index = work_dir(dataclasses.replace(SLICE, name="test-build")) / "index"
    index.mkdir(parents=True, exist_ok=True)
    clips = pl.DataFrame({"path": DONORS, "licence": ["CC BY 4.0"] * 6})
    asyncio.run(write_parquet({index / "mls.parquet": clips.lazy()}))
    click = [{"kind": "click", "offset_n": 100, "peak_db": -6.0}]
    segment = {
        "clip_id": "mls/d0",
        "start_n": 0,
        "end_n": 20000,
        "rir_id": RIR_FILE,
        "lowpass_hz": 2000.0,
        "source_path": DONORS[0],
        "source_offset_n": 0,
    }
    snr = {"snr_db": 5.0, "dither_dbfs": None}
    return [
        _row(root, "swc", "k0", "train", "t1", 3.0, [(500, 2500)], **snr, condition="city", transients=click)
        | {"noise_source_ids": [WHAM_FILE + "#1"], "noise_offsets": [100], "shard": "swc/train/small/00002"},
        _row(root, "swc", "k1", "train", "t1", 3.0, [(500, 2500)], **snr, condition="nature", transients=click)
        | {"noise_source_ids": [MUSAN_FILE], "noise_offsets": [100], "shard": "swc/train/small/00002"},
        _row(root, "swc", "k2", "train", "t1", 3.0, [(500, 2500)], **snr, condition="babble", transients=click)
        | {"noise_source_ids": DONORS, "noise_offsets": [0] * 6, "shard": "swc/train/small/00002"},
        _row(root, "swc", "k3", "train", "t1", 3.0, [(500, 2500)], **snr, condition="ssn", transients=click)
        | {"noise_source_ids": DONORS[:1], "noise_offsets": [0], "shard": "swc/train/small/00002"},
        _row(
            root,
            "swc",
            "k4",
            "train",
            "t1",
            3.0,
            [(500, 2500)],
            condition="competing",
            snr_db=None,
            dither_dbfs=-80.0,
            transients=click,
        )
        | {"segments": [segment], "tir_db": 6.0, "shard": "swc/train/small/00002"},
    ]


QUIET_TALKER = "datasets/raw/mls/quiet.wav"


def silence_the_competing_primary(cfg: BuildConfig, root: Path) -> None:
    """In a `kinds` build, give the competing row a silent primary talker that the mls index does not hold, with
    `DONORS[1]` as its one spare read, so `construct` takes the spare and no later stage may look the primary up.
    """
    sf.write(root / QUIET_TALKER, np.zeros(48000, np.float32), 16000, subtype="PCM_16")
    rows = asyncio.run(read_parquet(work_dir(cfg) / "plan/swc.parquet")).to_dicts()
    (row,) = [r for r in rows if r["sample_id"] == "swc/k4"]
    row["segments"][0]["source_path"] = QUIET_TALKER
    row["talker_spares"] = [[{"source_path": DONORS[1], "source_offset_n": 0}]]
    write_plan(cfg, rows)


def make_build(
    root: Path,
    *,
    as_is: bool = False,
    val: bool = False,
    room: bool = False,
    kinds: bool = False,
    name: str = "test-build",
    max_samples: int | None = None,
) -> BuildConfig:
    """Write the raw files and the plan under `root`, which must be `$OPENVAD_DATA_DIR`.

    `room` puts a RIR, with a raw manifest, under `datasets/raw/rirs` and gives the first row a room. `kinds` also
    adds a row of each noise kind (`write_noise_kinds`) and needs `room`. The build is uncapped unless `max_samples`
    says so, since `verify` compares no tier hours of a capped plan.
    """
    noise = root / NOISE_FILE
    noise.parent.mkdir(parents=True)
    sf.write(
        noise, (0.1 * np.random.default_rng(7).standard_normal(400_000)).astype(np.float32), 16000, subtype="PCM_16"
    )
    (root / "datasets/raw/demand/manifest.json").write_text(
        json.dumps({"dataset": "demand", "licence": "CC BY-SA 3.0", "tree_sha256": "f" * 64})
    )
    if room:
        (root / RIR_FILE).parent.mkdir(parents=True)
        sf.write(root / RIR_FILE, synthetic_rir(), 16000, subtype="FLOAT")
        (root / "datasets/raw/rirs/manifest.json").write_text(
            json.dumps({"dataset": "rirs", "licences": {"but": "CC BY 4.0"}, "tree_sha256": "f" * 64})
        )
    rows = [
        _row(
            root, "swc", "c0", "train", "t1", 3.0, [(500, 2500)], **({"room": True, "rir_id": RIR_FILE} if room else {})
        )
        | {"shard": "swc/train/small/00000"},
        _row(root, "swc", "c1", "train", "t2", 2.0, [(100, 1800)], **OFFICE) | {"shard": "swc/train/small/00000"},
        _row(root, "swc", "c2", "train", "t1", 3.0, [(0, 3000)]) | {"shard": "swc/train/small/00001"},
        _row(root, "swc", "c3", "validation", "v1", 2.0, [(200, 1500)]) | {"shard": "swc/validation/medium/00000"},
        _row(root, "swc", "c4", "test", "x1", 2.0, [(200, 1500)]) | {"shard": "swc/test/big/00000"},
    ]
    if kinds:
        rows += write_noise_kinds(root)
    if as_is:
        rows += [
            _row(root, "ami", "a0", "train", "ma", 4.0, [(500, 1500), (2000, 3000)]),
            _row(root, "ami", "a1", "validation", "mb", 2.0, [(100, 900)]),
            # A gap of 100 ms, under G: frame labels keep it open.
            _row(root, "librivad", "l0", "train", None, 3.0, [(300, 1000), (1100, 2700)], kind="frame"),
            _row(root, "librivad", "l1", "test", None, 3.0, [(300, 2700)], kind="frame"),
        ]
    if val:
        # A `librivad` row read from the validation tree, which has its own raw manifest.
        rows.append(
            _row(root, "librivad", "l2", "validation", None, 3.0, [(300, 2700)], kind="frame", raw="librivad-val")
        )
    # The sources are those the rows name, so a stage run without `--source` meets only sources that have a plan.
    cfg = dataclasses.replace(
        SLICE, name=name, sources=tuple(dict.fromkeys(row["source"] for row in rows)), max_samples=max_samples
    )
    write_plan(cfg, rows)
    write_words_manifest(cfg, "swc")
    return cfg


def only_big(root: Path, **kwargs) -> BuildConfig:
    """The synthetic build with every `swc` row in Big only, so no smaller tier has a shard of `swc`."""
    cfg = make_build(root, **kwargs)
    plan = asyncio.run(read_parquet(work_dir(cfg) / "plan/swc.parquet")).with_columns(
        in_small=pl.lit(False), in_medium=pl.lit(False), shard=pl.col("shard").str.replace("/(small|medium)/", "/big/")
    )
    write_plan(cfg, plan.to_dicts())
    return cfg


def build(tmp_path: Path, **kwargs) -> BuildConfig:
    """`make_build`, constructed and published."""
    cfg = make_build(tmp_path, **kwargs)
    run_construct(cfg, workers=1)
    run_publish(cfg)
    return cfg


@pytest.fixture(autouse=True, name="data")
def data_root(tmp_path, monkeypatch) -> Path:
    """The fixture `data`, named apart from its function so that importing it does not shadow the `data` parameters.
    It is the data root of every test of the module that imports it, so no test can reach the share by forgetting a
    fixture, and the test machine's real disk does not decide whether a shard is built.
    """
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: SimpleNamespace(free=10**16))
    return tmp_path
