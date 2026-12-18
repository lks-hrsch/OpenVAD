# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import asyncio
import dataclasses
import hashlib
import json
import re
import shutil
from concurrent.futures import FIRST_COMPLETED
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import soundfile as sf

from build_support import (  # noqa: F401 (data_root is the fixture `data`)
    _row,
    build,
    data_root,
    make_build,
    only_big,
    silence_the_competing_primary,
    write_plan,
)
from demand_support import make_demand_tree
from index_support import make_resplit_audio, make_resplit_build, shared_speaker
from openvad_train.dataset import __main__ as cli
from openvad_train.dataset import publish, tiers, verify
from openvad_train.dataset.audio import load_audio
from openvad_train.dataset.config import SLICE, BuildConfig, dataset_root, work_dir
from openvad_train.dataset.construct import run_construct
from openvad_train.dataset.parquet_io import read_parquet, write_parquet
from openvad_train.dataset.plan import run_plan
from openvad_train.dataset.publish import SPLITS, regenerate_shared, run_publish
from openvad_train.dataset.verify import VerifyError, run_verify
from openvad_train.raw import data_dir, file_hash, read_manifest, take_share_lock
from rir_support import make_rir_tree


@pytest.fixture
def built(data) -> BuildConfig:
    return build(data, as_is=True)


def edit(cfg: BuildConfig, name: str, change) -> None:
    """Rewrite one published Parquet file (`<source>-<split>` or `<source>-index`) through `change(frame) -> frame`."""
    path = dataset_root(cfg) / f"{name}.parquet"
    asyncio.run(write_parquet({path: change(asyncio.run(read_parquet(path))).lazy()}))


def test_a_good_build_passes_and_reports_shares_and_speech_ratios(built):
    report = run_verify(built)
    assert report.state == {"swc": "complete", "ami": "complete", "librivad": "complete"}
    assert report.samples == {"train": 5, "validation": 2, "test": 2}
    assert (report.tars_hashed, report.constructed_decoded, report.as_is_decoded) == (4, 5, 4)
    groups = {(g["source"], g["split"]): g for g in report.groups}
    assert set(groups) == {
        ("swc", "train"),
        ("swc", "validation"),
        ("swc", "test"),
        ("ami", "train"),
        ("ami", "validation"),
        ("librivad", "train"),
        ("librivad", "test"),
    }
    train = groups["swc", "train"]
    assert train["samples"] == 3
    assert train["condition_shares"] == pytest.approx({"clean": 2 / 3, "office": 1 / 3})
    assert 0 < train["speech_ratio"] < 1
    assert 0 < train["label_speech_ratio"] < 1
    assert groups["ami", "train"]["speech_ratio"] == pytest.approx(2000 / 4000)
    # Neither AMI here nor LibriVAD has all-null speakers except LibriVAD.
    assert report.speakers_unchecked == ["librivad"]


def test_verify_before_publish_is_refused(data):
    cfg = make_build(data)
    with pytest.raises(VerifyError, match="run publish"):
        run_verify(cfg)


def test_broken_pointer_fails_verify(built, data):
    (data / "datasets/raw/ami/a1.wav").unlink()
    with pytest.raises(VerifyError, match=r"ami/a1.wav"):
        run_verify(built)


def test_a_missing_tar_fails_verify(built):
    (dataset_root(built) / "data/swc/validation/medium/00000.tar").unlink()
    with pytest.raises(VerifyError, match=r"swc/validation/medium/00000.tar"):
        run_verify(built)


def test_a_tar_without_its_sidecar_fails_verify(built):
    (dataset_root(built) / "data/swc/test/big/00000.tar.sha256").unlink()
    with pytest.raises(VerifyError, match="sidecar"):
        run_verify(built)


@pytest.mark.parametrize(
    ("name", "sample_id"), [("swc-train", "swc/c0"), ("ami-validation", "ami/a1")], ids=["constructed", "as-is"]
)
def test_a_label_mismatch_fails_verify(built, name, sample_id):
    edit(
        built,
        name,
        lambda f: f.with_columns(
            labels=pl.when(pl.col("sample_id") == sample_id)
            .then(pl.col("labels").list.head(5))
            .otherwise(pl.col("labels"))
        ),
    )
    with pytest.raises(VerifyError, match=rf"{sample_id}: .* labels"):
        run_verify(built)


def as_is_problems(data: Path, monkeypatch, n: int, decoded: int, n_labels: int) -> list[str]:
    """What `_check_as_is` reports for one as-is row of `n` samples whose audio decodes to `decoded` samples."""
    (data / "datasets/raw/ami").mkdir(parents=True, exist_ok=True)
    (data / "datasets/raw/ami/x.wav").touch()
    row = {
        "sample_id": "ami/x",
        "source": "ami",
        "audio_filepath": "datasets/raw/ami/x.wav",
        "audio_format": "callhome_parquet",
        "duration": n / 16000,
        "labels": [0] * n_labels,
    }
    monkeypatch.setattr(verify, "load_audio", lambda row, *a: np.zeros(decoded, np.float32))
    problems = verify._Problems()
    verify._check_as_is(pl.DataFrame([row]), problems)
    return problems.texts


# 560 samples are 3.5 frames, which `rasterise` rounds to 4; the 552 an as-is chunk may decode to (up to 15 short) are
# 3.45 frames, which a count from the decoded length rounds to 3.
@pytest.mark.parametrize("short", [0, 1, 8, 15])
def test_an_as_is_row_that_decodes_a_few_samples_short_keeps_the_labels_publish_derived(data, monkeypatch, short):
    assert as_is_problems(data, monkeypatch, 560, 560 - short, 4) == []


@pytest.mark.parametrize(
    ("decoded", "n_labels", "problem"),
    [(544, 4, "ami/x: 544 samples decoded of 560"), (552, 3, "ami/x: 552 samples and 3 labels")],
    ids=["decodes-16-samples-short", "wrong-label-count"],
)
def test_an_as_is_row_off_by_a_frame_fails_verify(data, monkeypatch, decoded, n_labels, problem):
    assert as_is_problems(data, monkeypatch, 560, decoded, n_labels) == [problem]


def test_a_label_outside_zero_to_two_fails_verify(built):
    edit(built, "swc-test", lambda f: f.with_columns(labels=pl.col("labels").list.eval(pl.element() + 3)))
    with pytest.raises(VerifyError, match="swc: a label is not 0, 1 or 2"):
        run_verify(built)


def test_an_index_that_disagrees_fails_verify(built):
    edit(
        built,
        "swc-index",
        lambda f: f.with_columns(
            source=pl.when(pl.col("sample_id") == "swc/c0").then(pl.lit("mls")).otherwise(pl.col("source"))
        ),
    )
    with pytest.raises(VerifyError, match=r"swc-index.parquet and the split files disagree"):
        run_verify(built)


def test_an_index_with_a_sample_twice_fails_verify(built):
    edit(built, "swc-index", lambda f: pl.concat([f, f.head(1)]))
    with pytest.raises(VerifyError, match=r"swc-index.parquet repeats a sample id"):
        run_verify(built)


def test_a_sample_in_two_splits_fails_verify(built):
    edit(
        built,
        "swc-test",
        lambda f: pl.concat([f, asyncio.run(read_parquet(dataset_root(built) / "swc-validation.parquet")).head(1)]),
    )
    with pytest.raises(VerifyError, match="more than one split"):
        run_verify(built)


def test_a_speaker_in_two_splits_fails_verify(built):
    edit(
        built,
        "swc-test",
        lambda f: f.with_columns(
            speaker=pl.when(pl.col("source") == "swc").then(pl.lit("t1")).otherwise(pl.col("speaker"))
        ),
    )
    with pytest.raises(VerifyError, match="speaker 't1' is in 2 splits"):
        run_verify(built)


def speakers_of(*rows: tuple[str, str, str | None, str]) -> tuple[list[str], list[str], list[str]]:
    """What `_check_speakers` finds in rows of (source, language, speaker, split): its problems, the sources it could
    not check and its notes."""
    frame = pl.DataFrame(rows, schema=["source", "language", "speaker", "split"], orient="row")
    problems = verify._Problems()
    unchecked, notes = verify._check_speakers(frame, problems)
    return problems.texts, unchecked, notes


@pytest.mark.parametrize("splits", [("train", "test"), ("validation", "test")])
def test_the_same_speaker_id_in_another_language_is_another_speaker_and_reports_no_note(splits):
    problems, _, notes = speakers_of(("ami", "de", "7", splits[0]), ("ami", "fr", "7", splits[1]))
    assert (problems, notes) == ([], [])


def test_the_same_speaker_id_in_two_splits_of_one_language_is_a_problem():
    problems, _, _ = speakers_of(("ami", "de", "7", "train"), ("ami", "de", "7", "test"), ("ami", "fr", "7", "test"))
    assert problems == ["ami de: speaker '7' is in 2 splits"]


def test_a_source_without_speaker_ids_is_unchecked():
    assert speakers_of(("fleurs", "de", None, "train"))[1] == ["fleurs"]


def test_common_voice_train_is_checked_against_validation_and_test_in_every_language():
    problems, _, notes = speakers_of(
        ("common-voice", "de", "a", "train"),
        ("common-voice", "fr", "a", "validation"),
        ("common-voice", "de", "b", "train"),
        ("common-voice", "en", "b", "test"),
        ("common-voice", "de", "c", "train"),
        ("common-voice", "de", "c", "validation"),
        ("common-voice", "de", "d", "train"),
    )
    assert problems == [
        "common-voice: speaker 'a' is in train and in validation",
        "common-voice: speaker 'b' is in train and in test",
        "common-voice: speaker 'c' is in train and in validation",
    ]
    assert notes == []


def test_common_voice_validation_and_test_may_share_an_id_across_languages_and_that_is_one_counted_note():
    problems, _, notes = speakers_of(
        ("common-voice", "de", "a", "validation"),
        ("common-voice", "fr", "a", "test"),
        ("common-voice", "de", "b", "validation"),
        ("common-voice", "en", "b", "test"),
        ("common-voice", "de", "c", "validation"),
        ("common-voice", "de", "d", "test"),
    )
    assert problems == []
    assert notes == ["common-voice: same ID in two languages across validation and test: 2"]


def test_common_voice_validation_and_test_sharing_an_id_in_one_language_is_a_problem():
    """`zh-HK` and `yue` are both language `yue`: the 17 speakers of the full index that are in the dev of one and
    the test of the other are not covered by the waiver of 2026-11-14, which is for two languages (owner 2026-11-18)."""
    problems, _, notes = speakers_of(("common-voice", "yue", "a", "validation"), ("common-voice", "yue", "a", "test"))
    assert problems == ["common-voice yue: speaker 'a' is in 2 splits"]
    assert notes == []


def test_a_common_voice_id_with_both_splits_in_one_language_is_a_problem_and_not_also_counted_as_two_languages():
    problems, _, notes = speakers_of(
        ("common-voice", "yue", "a", "validation"),
        ("common-voice", "yue", "a", "test"),
        ("common-voice", "de", "a", "validation"),
        ("common-voice", "de", "b", "validation"),
        ("common-voice", "fr", "b", "test"),
    )
    assert problems == ["common-voice yue: speaker 'a' is in 2 splits"]
    assert notes == ["common-voice: same ID in two languages across validation and test: 1"]


def test_mls_is_checked_across_languages_like_common_voice():
    problems, _, notes = speakers_of(
        ("mls", "de", "a", "train"),
        ("mls", "fr", "a", "validation"),
        ("mls", "de", "b", "validation"),
        ("mls", "fr", "b", "test"),
    )
    assert problems == ["mls: speaker 'a' is in train and in validation"]
    assert notes == ["mls: same ID in two languages across validation and test: 1"]


@pytest.fixture
def re_split_plan(data, monkeypatch) -> pl.DataFrame:
    """The plan of two Common Voice and MLS style sources whose speakers the re-split moved out of train, with a
    speaker that has clips in two languages."""
    make_demand_tree(data / "datasets/raw/demand")
    make_rir_tree(data / "datasets/raw/rirs")
    cfg = dataclasses.replace(SLICE, name="re-split", sources=("common-voice", "mls"), languages=None, max_samples=None)
    make_resplit_build(cfg, monkeypatch)
    run_plan(cfg)
    plan = pl.concat([asyncio.run(read_parquet(work_dir(cfg) / f"plan/{s}.parquet")) for s in cfg.sources])
    indexed = pl.concat([asyncio.run(read_parquet(work_dir(cfg) / f"index/{s}.parquet")) for s in cfg.sources])
    assert (
        plan.join(indexed, on=["source", "clip_id"], suffix="_index")
        .filter(pl.col("split") != pl.col("split_index"))
        .height
        > 10
    )
    return plan


def test_a_plan_whose_speakers_the_resplit_moved_passes_the_speaker_checks(re_split_plan):
    problems = verify._Problems()
    verify._check_speakers(re_split_plan, problems)
    assert problems.texts == []
    assert {"validation", "test"} <= set(re_split_plan["split"])


def test_a_resplit_that_left_a_speaker_of_two_languages_in_two_splits_would_fail_the_check(re_split_plan):
    speaker = shared_speaker("common-voice")
    moved_to = re_split_plan.filter(pl.col("speaker") == speaker)["split"][0]
    assert moved_to != "train"  # the re-split moved it in both languages
    in_fr = (pl.col("speaker") == speaker) & (pl.col("language") == "fr")
    broken = re_split_plan.with_columns(split=pl.when(in_fr).then(pl.lit("train")).otherwise(pl.col("split")))
    problems = verify._Problems()
    verify._check_speakers(broken, problems)
    assert problems.texts == [f"common-voice: speaker {speaker!r} is in train and in {moved_to}"]


def clean_resplit_config(name: str) -> BuildConfig:
    """Two sources with no noise, room or codec, so `construct` needs only the tone files, and no `max_samples`."""
    return dataclasses.replace(
        SLICE,
        name=name,
        sources=("common-voice", "mls"),
        noise=(),
        languages=None,
        max_samples=None,
        condition_shares={"clean": 1.0},
        room_p=0.0,
        handset_p=0.0,
        agc_p=0.0,
        clip_p=0.0,
        suppression_p=0.0,
        transient_p=0.0,
        codec_shares={"none": 1.0},
    )


def test_a_build_whose_plan_moved_speakers_constructs_publishes_and_verifies(data, monkeypatch):
    # The rows are those of a plan that moved speakers, in shards named after their new splits.
    cfg = clean_resplit_config("re-split-build")
    make_resplit_build(cfg, monkeypatch)
    make_resplit_audio(cfg, data)
    run_plan(cfg)
    run_construct(cfg, workers=1)
    run_publish(cfg)
    report = run_verify(cfg)  # raises on any problem, among them a speaker in two splits
    assert report.notes == []
    plan = pl.concat([asyncio.run(read_parquet(work_dir(cfg) / f"plan/{s}.parquet")) for s in cfg.sources])
    indexed = pl.concat([asyncio.run(read_parquet(work_dir(cfg) / f"index/{s}.parquet")) for s in cfg.sources])
    moved = plan.join(indexed, on=["source", "clip_id"], suffix="_index").filter(
        pl.col("split") != pl.col("split_index")
    )
    assert moved.height > 10
    published = {
        (s, split): asyncio.run(read_parquet(dataset_root(cfg) / f"{s}-{split}.parquet"))
        for s in cfg.sources
        for split in SPLITS
    }
    # Every moved row is published in its new split and nowhere else.
    for row in moved.iter_rows(named=True):
        in_files = [
            split
            for (s, split), frame in published.items()
            if s == row["source"] and row["sample_id"] in frame["sample_id"]
        ]
        assert in_files == [row["split"]]


def test_the_common_voice_overlap_of_a_correct_build_is_a_note_that_the_command_prints(built, monkeypatch, capsys):
    """The overlap of a correct Common Voice build must not fail verify; SWC stands in for it here."""
    monkeypatch.setitem(verify.CONFIGS, "slice", built)
    monkeypatch.setattr(verify, "ACROSS_LANGUAGES_SOURCES", ("swc",))
    edit(built, "swc-validation", lambda f: f.with_columns(speaker=pl.lit("o"), language=pl.lit("es")))
    edit(built, "swc-test", lambda f: f.with_columns(speaker=pl.lit("o"), language=pl.lit("fr")))
    # The Medium row of the validation file is now Spanish, so tiers.json must know it as such.
    path = work_dir(built) / "plan/tiers.json"
    report = json.loads(path.read_text())
    for entry in report["rows"]:
        if (entry["source"], entry["split"]) == ("swc", "validation"):
            entry["language"] = "es"
    path.write_text(json.dumps(report | {"languages": ["de", "es"]}))
    note = "swc: same ID in two languages across validation and test: 1"
    assert run_verify(built).notes == [note]
    cli.main(["verify", "--config", "slice"])
    assert note in capsys.readouterr().out


def rows_of(*rows: dict) -> pl.DataFrame:
    """Published-looking rows with only the columns the pool and speech-ratio checks read."""
    base = {
        "sample_id": "s/x",
        "split": "train",
        "condition": "clean",
        "noise_source_ids": [],
        "rir_id": None,
        "segments": [],
        "talker_spares": [],
        "talker_used": [],
        "speech_ratio": 0.5,
        "labels": [0, 1],
    }
    segment = pl.Struct({"rir_id": pl.String, "source_path": pl.String})
    schema = {
        "sample_id": pl.String,
        "split": pl.String,
        "condition": pl.String,
        "noise_source_ids": pl.List(pl.String),
        "rir_id": pl.String,
        "segments": pl.List(segment),
        "talker_spares": pl.List(pl.List(pl.Struct({"source_path": pl.String, "source_offset_n": pl.Int64}))),
        "talker_used": pl.List(pl.Int64),
        "speech_ratio": pl.Float64,
        "labels": pl.List(pl.UInt8),
    }
    return pl.DataFrame([base | r for r in rows], schema=schema)


def pool_problems(*rows: dict, rooms: dict[str, str] | None = None) -> list[str]:
    problems = verify._Problems()
    verify._check_pools_by_split(rows_of(*rows), rooms or {}, problems)
    return sorted(problems.texts)


DEMAND = "datasets/raw/demand/{}/ch01.wav"
ROOMS = {"datasets/raw/rirs/but/A/r0.wav": "but-A", "datasets/raw/rirs/but/A/r1.wav": "but-A"}


def test_a_demand_scene_in_two_splits_is_a_problem_and_one_scene_per_split_is_not():
    own = [
        {"split": "train", "condition": "office", "noise_source_ids": [DEMAND.format("OHALLWAY")]},
        {"split": "validation", "condition": "office", "noise_source_ids": [DEMAND.format("OOFFICE")]},
    ]
    assert pool_problems(*own) == []
    shared = {"split": "test", "condition": "office", "noise_source_ids": [DEMAND.format("OOFFICE")]}
    assert pool_problems(*own, shared) == ["OOFFICE: in test and validation"]


def test_a_wham_folder_in_two_splits_is_a_problem():
    wham = "datasets/raw/wham/wham_noise/{}/a.wav#0"
    rows = [
        {"split": s, "condition": "city", "noise_source_ids": [wham.format(f)]}
        for s, f in (("train", "tr"), ("validation", "cv"), ("test", "tr"))
    ]
    assert pool_problems(*rows) == ["tr: in test and train"]


def test_musan_is_shared_between_splits_on_purpose():
    musan = "datasets/raw/musan/musan/noise/sound-bible/noise-sound-bible-0003.wav"
    rows = [{"split": s, "condition": "nature", "noise_source_ids": [musan]} for s in ("train", "test")]
    assert pool_problems(*rows) == []


def test_a_talker_file_of_babble_ssn_or_a_competing_segment_in_two_splits_is_a_problem():
    talker = "datasets/raw/mls/d{}.wav"
    segment = {"rir_id": None, "source_path": talker.format(2)}
    rows = [
        {"split": "train", "condition": "babble", "noise_source_ids": [talker.format(0), talker.format(1)]},
        {"split": "test", "condition": "ssn", "noise_source_ids": [talker.format(1)]},
        {"split": "train", "condition": "competing", "segments": [segment]},
        {"split": "validation", "condition": "competing", "segments": [segment]},
    ]
    assert pool_problems(*rows) == [
        "datasets/raw/mls/d1.wav: in test and train",
        "datasets/raw/mls/d2.wav: in train and validation",
    ]


def test_the_talker_files_of_the_splits_are_those_the_reads_took():
    talker = "datasets/raw/mls/d{}.wav"
    segment = {"rir_id": None, "source_path": talker.format(0)}
    spare = [[{"source_path": talker.format(1), "source_offset_n": 0}]]
    primary = {"split": "validation", "condition": "competing", "segments": [segment], "talker_used": [0]}
    took_the_spare = {"split": "train", "condition": "competing", "segments": [segment], "talker_spares": spare}
    # d0 is the silent primary of the train row, which did not read it.
    assert pool_problems(primary, took_the_spare | {"talker_used": [1]}) == []
    elsewhere = {"split": "test", "condition": "ssn", "noise_source_ids": [talker.format(1)], "talker_used": [0]}
    assert pool_problems(took_the_spare | {"talker_used": [1]}, elsewhere) == [f"{talker.format(1)}: in test and train"]


def test_a_rir_room_in_two_splits_is_a_problem_whichever_file_of_it_is_read():
    segment = {"rir_id": "datasets/raw/rirs/but/A/r1.wav", "source_path": "datasets/raw/mls/d0.wav"}
    rows = [
        {"split": "train", "rir_id": "datasets/raw/rirs/but/A/r0.wav"},
        {"split": "test", "condition": "competing", "segments": [segment]},
    ]
    assert pool_problems(*rows, rooms=ROOMS) == ["but-A: in test and train"]
    # _all_rir_ids also collects segment-only RIRs when every row's top-level rir_id is null.
    seg_only = pl.DataFrame(
        [
            {"rir_id": None, "segments": [{"rir_id": "datasets/raw/rirs/but/A/r0.wav"}]},
            {"rir_id": None, "segments": [{"rir_id": "datasets/raw/rirs/but/A/r1.wav"}]},
        ],
        schema={"rir_id": pl.String, "segments": pl.List(pl.Struct({"rir_id": pl.String}))},
    )
    assert verify._all_rir_ids(seg_only) == ["datasets/raw/rirs/but/A/r0.wav", "datasets/raw/rirs/but/A/r1.wav"]
    # Without the room index only the file is known, and two files of a room are two keys.
    assert pool_problems(*rows) == []


def test_a_row_with_no_speech_ratio_but_a_speech_label_is_a_problem():
    problems = verify._Problems()
    verify._check_speech_ratio(
        rows_of(
            {"sample_id": "s/a", "speech_ratio": 0.0, "labels": [0, 1]},
            {"sample_id": "s/b", "speech_ratio": 0.0, "labels": [0, 2]},
            {"sample_id": "s/c", "speech_ratio": 0.2, "labels": [0, 0]},
            {"sample_id": "s/d", "speech_ratio": 1.2, "labels": [1, 1]},
            {"sample_id": "s/e", "speech_ratio": None, "labels": [1, 1]},
        ),
        problems,
    )
    assert problems.texts == [
        "s/d: speech ratio 1.2 outside 0 to 1",
        "s/e: speech ratio None outside 0 to 1",
        "s/a: speech ratio 0.0 and a speech label",
    ]


def test_a_good_build_passes_the_pool_and_speech_ratio_checks_with_every_noise_kind(data):
    cfg = make_build(data, as_is=True, room=True, kinds=True)
    run_construct(cfg, workers=1)
    run_publish(cfg)
    run_verify(cfg)


@pytest.fixture
def spare_build(data) -> BuildConfig:
    """Every noise kind, published, with a competing row that `construct` gave its spare talker read."""
    cfg = make_build(data, room=True, kinds=True)
    silence_the_competing_primary(cfg, data)
    run_construct(cfg, workers=1)
    run_publish(cfg)
    return cfg


def set_cell(cfg: BuildConfig, sample_id: str, column: str, change) -> None:
    """Replace one value of the published train file of `swc` by `change(value)`."""

    def rewrite(f: pl.DataFrame) -> pl.DataFrame:
        rows = f.to_dicts()
        (row,) = [r for r in rows if r["sample_id"] == sample_id]
        row[column] = change(row[column])
        return pl.DataFrame(rows, schema=f.schema)

    edit(cfg, "swc-train", rewrite)


def test_a_recorded_spare_talker_read_passes_verify(spare_build):
    run_verify(spare_build)


@pytest.mark.parametrize(
    ("sample_id", "used"),
    [("swc/k4", [2]), ("swc/k4", [-1]), ("swc/k4", []), ("swc/k4", [1, 0]), ("swc/c0", [0])],
)
def test_a_talker_used_that_names_no_planned_read_fails_verify(spare_build, sample_id, used):
    set_cell(spare_build, sample_id, "talker_used", lambda _: used)
    problems = problems_of(spare_build, ["swc"])
    assert [p for p in problems if "talker_used" in p] == problems
    assert len(problems) == 1
    assert problems[0].startswith(f"{sample_id}: talker_used {used} ")


@pytest.mark.parametrize(
    ("sample_id", "column", "change"),
    [
        ("swc/k4", "talker_spares", lambda v: [[v[0][0] | {"source_offset_n": 1}]]),
        ("swc/k4", "talker_spares", lambda v: [v[0] + v[0]]),
        ("swc/k4", "segments", lambda v: [v[0] | {"source_offset_n": 1}]),
        ("swc/k2", "noise_offsets", lambda v: [1, *v[1:]]),
        ("swc/k3", "condition", lambda _: "babble"),
    ],
)
def test_talker_reads_that_are_not_the_plans_fail_verify(spare_build, sample_id, column, change):
    set_cell(spare_build, sample_id, column, change)
    assert f"{sample_id}: its talker reads are not the plan's: run construct and publish again" in problems_of(
        spare_build, ["swc"]
    )


def test_a_published_split_that_shares_a_demand_scene_with_another_fails_verify(built):
    # c1 is the one train row with noise, from the OOFFICE scene.
    edit(
        built,
        "swc-test",
        lambda f: f.with_columns(
            condition=pl.lit("office"), noise_source_ids=pl.lit(["datasets/raw/demand/OOFFICE/ch01.wav"])
        ),
    )
    assert "OOFFICE: in test and train" in problems_of(built, ["swc"])


def test_a_published_row_without_speech_ratio_but_with_speech_labels_fails_verify(built):
    edit(built, "swc-test", lambda f: f.with_columns(speech_ratio=pl.lit(0.0)))
    assert "swc/c4: speech ratio 0.0 and a speech label" in problems_of(built, ["swc"])


def test_a_raw_file_that_is_not_16_khz_fails_verify(built, data):
    sf.write(data / "datasets/raw/ami/a0.wav", np.zeros(8000, np.float32), 8000, subtype="PCM_16")
    with pytest.raises(VerifyError, match="ami/a0: raw file is 8000 Hz"):
        run_verify(built)


@pytest.mark.parametrize("source", ["ami", "librivad"])
def test_every_as_is_source_is_sampled_not_only_the_set_as_a_whole(built, data, monkeypatch, source):
    monkeypatch.setattr(verify, "_AS_IS_SAMPLE", 1)
    assert run_verify(built).as_is_decoded == 2
    for path in (data / "datasets/raw" / source).glob("*.wav"):
        sf.write(path, np.zeros(8000, np.float32), 8000, subtype="PCM_16")
    with pytest.raises(VerifyError, match=f"{source}/.*: raw file is 8000 Hz"):
        run_verify(built)


def test_changed_raw_data_makes_the_set_stale(built, data):
    # A re-fetch writes a manifest with the digest of what it fetched.
    (data / "datasets/raw/swc/manifest.json").write_text(json.dumps({"dataset": "swc", "tree_sha256": "0" * 64}))
    with pytest.raises(VerifyError, match="swc: the raw manifest changed since swc was published"):
        run_verify(built)


def test_problems_are_all_listed_and_long_lists_are_cut(built, data, monkeypatch):
    monkeypatch.setattr(verify, "_MAX_PER_KIND", 1)
    (data / "datasets/raw/ami/a1.wav").unlink()
    (data / "datasets/raw/ami/a0.wav").unlink()
    with pytest.raises(VerifyError, match=r"(?s)^2 problems.*and 1 more") as e:
        run_verify(built)
    assert len(e.value.problems) == 2


def test_the_cap_cuts_each_kind_of_problem_and_never_hides_another_kind_or_source(built, data, monkeypatch):
    """Two missing AMI files fill the cap of their kind; the speaker clash of SWC is a kind of its own and shows."""
    monkeypatch.setattr(verify, "_MAX_PER_KIND", 1)
    (data / "datasets/raw/ami/a1.wav").unlink()
    (data / "datasets/raw/ami/a0.wav").unlink()
    edit(built, "swc-test", lambda f: f.with_columns(speaker=pl.lit("t1")))
    with pytest.raises(VerifyError) as e:
        run_verify(built)
    message = str(e.value)
    assert message.startswith(f"3 problems in {dataset_root(built)}:")
    assert "ami: as-is file missing: 2" in message
    assert "ami/a0.wav: an as-is row" in message
    assert "ami/a1.wav" not in message  # the second of the kind is cut
    assert "swc: speaker in more than one split: 1" in message
    assert "speaker 't1' is in 2 splits" in message
    assert message.count("... and 1 more") == 1
    assert len(e.value.problems) == 3


def test_a_flipped_byte_is_reported_with_its_fragment_and_a_rerun_of_construct_repairs_it(built):
    root = dataset_root(built)
    tar = root / "data/swc/train/small/00001.tar"
    other = root / "data/swc/train/small/00000.tar"
    raw = bytearray(tar.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    tar.write_bytes(bytes(raw))
    before = other.stat().st_mtime_ns
    fragment = work_dir(built) / "fragments/swc/train/small/00001.parquet"
    # Same size, same names: construct takes the shard for finished until its fragment is deleted.
    run_construct(built, workers=1)
    assert tar.read_bytes() == bytes(raw)

    with pytest.raises(
        VerifyError,
        match=rf"swc/train/small/00001.tar: sha256 differs from its sidecar; delete {fragment} and rerun construct",
    ):
        run_verify(built)
    assert fragment.is_file()

    fragment.unlink()
    run_construct(built, workers=1)
    assert tar.read_bytes() != bytes(raw)
    assert other.stat().st_mtime_ns == before
    run_publish(built)
    assert run_verify(built).tars_hashed == 4


def test_a_publish_killed_before_its_manifest_leaves_no_published_source(data):
    cfg = make_build(data)
    run_construct(cfg, workers=1)

    def killed(path, content):
        raise KeyboardInterrupt

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(publish, "write_json_atomic", killed)
        with pytest.raises(KeyboardInterrupt):
            run_publish(cfg)
    with pytest.raises(VerifyError, match="run publish"):
        run_verify(cfg)


def test_a_manifest_that_counts_other_samples_than_the_files_fails_verify(built):
    edit(built, "swc-train", lambda f: f.head(2))
    with pytest.raises(VerifyError, match=r"manifests/swc.json says train has 3 samples, the file has 2"):
        run_verify(built)


def test_a_build_with_no_train_sample_fails_verify(built):
    for source in ("swc", "ami", "librivad"):
        edit(built, f"{source}-train", lambda f: f.head(0))
    with pytest.raises(VerifyError, match=r"no source has a train sample"):
        run_verify(built)


def test_a_source_without_a_test_shard_passes_and_says_so_in_its_manifest(data):
    cfg = make_build(data)
    run_construct(cfg, workers=1)
    (work_dir(cfg) / "fragments/swc/test/big/00000.parquet").unlink()
    run_publish(cfg)
    report = run_verify(cfg)
    assert (report.state, report.samples["test"]) == ({"swc": "interim"}, 0)
    manifest = json.loads((dataset_root(cfg) / "manifests/swc.json").read_text())
    assert manifest["missing_shards"] == ["swc/test/big/00000"]


def test_verify_of_one_source_checks_only_its_files(built, data):
    root = dataset_root(built)
    (root / "librivad-train.parquet").write_bytes(b"not parquet")
    (data / "datasets/raw/ami/manifest.json").write_text(json.dumps({"dataset": "ami", "tree_sha256": "0" * 64}))
    report = run_verify(built, ["swc"])
    assert set(report.state) == {"swc"}
    assert {g["source"] for g in report.groups} == {"swc"}
    with pytest.raises(VerifyError, match="ami: the raw manifest changed since ami was published"):
        run_verify(built, ["ami"])


def test_a_source_the_configuration_does_not_have_is_refused(built):
    with pytest.raises(ValueError, match="has no source 'mls'"):
        run_verify(built, ["mls"])


def test_a_source_that_is_not_published_is_refused_and_the_default_checks_the_published_ones(data):
    cfg = make_build(data, as_is=True)
    run_construct(cfg, workers=1)
    run_publish(cfg, ["swc"])
    with pytest.raises(VerifyError, match="no manifest for ami: run publish first"):
        run_verify(cfg, ["ami"])
    assert set(run_verify(cfg, ["swc"]).state) == {"swc"}
    assert list(groups_of(cfg)) == [UNPUBLISHED]


def test_a_bad_tar_is_reported_and_nothing_is_deleted(built):
    root = dataset_root(built)
    tar = root / "data/swc/train/small/00000.tar"
    raw = bytearray(tar.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    tar.write_bytes(bytes(raw))
    before = {p: p.stat().st_mtime_ns for p in [*root.rglob("*"), *work_dir(built).rglob("*")] if p.is_file()}
    with pytest.raises(VerifyError) as e:
        run_verify(built, ["swc"])
    assert any("delete" in p and "fragments/swc/train/small/00000.parquet" in p for p in e.value.problems)
    assert {p: p.stat().st_mtime_ns for p in before} == before


def test_verify_flags_shared_files_that_miss_a_published_source(built):
    root = dataset_root(built)
    manifest = read_manifest(root) or {}
    manifest["sources"].pop("ami")
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(VerifyError, match=r"manifest.json lists sources \['librivad', 'swc'\]"):
        run_verify(built)
    assert set(run_verify(built, ["swc"]).state) == {"swc"}
    regenerate_shared(built)
    run_verify(built)


def test_verify_flags_a_readme_that_misses_or_adds_a_source(built):
    root = dataset_root(built)
    readme = (root / "README.md").read_text()
    (root / "README.md").write_text(re.sub(r"    - ami-\w+\.parquet\n", "", readme))
    with pytest.raises(VerifyError, match=r"README.md has configs"):
        run_verify(built)
    (root / "README.md").write_text(
        readme.replace(
            "- config_name: swc",
            "- config_name: x\n  data_files:\n  - split: train\n    path: x-train.parquet\n- config_name: swc",
        )
    )
    with pytest.raises(VerifyError, match=r"README.md has configs"):
        run_verify(built)


def test_verify_flags_samples_in_the_shared_manifest_that_the_source_manifests_do_not_give(built):
    root = dataset_root(built)
    manifest = read_manifest(root) or {}
    manifest["samples"]["swc"]["train"] += 1
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(VerifyError, match=r"manifest.json counts other samples"):
        run_verify(built)


def test_verify_flags_a_shared_manifest_without_incomplete_sources(built):
    root = dataset_root(built)
    manifest = read_manifest(root) or {}
    del manifest["incomplete_sources"]
    (root / "manifest.json").write_text(json.dumps(manifest))
    assert problems_of(built) == ["manifest.json lacks incomplete_sources: run publish to regenerate it"]


def test_verify_reports_every_incomplete_source_of_the_shared_manifest(built, data):
    root = dataset_root(built)
    for kind in ("train", "index"):
        shutil.copy(root / f"swc-{kind}.parquet", root / f"x-{kind}.parquet")
        shutil.copy(root / f"swc-{kind}.parquet", root / f"y-{kind}.parquet")
    regenerate_shared(built)
    with pytest.raises(VerifyError) as e:
        run_verify(built)
    assert [p for p in e.value.problems if "no manifests/" in p] == [
        "manifest.json lists x: its split files have no manifests/x.json, publish it again",
        "manifest.json lists y: its split files have no manifests/y.json, publish it again",
    ]
    # Reported once each, by the shared manifest where it records them; a run of one source finds them on disk.
    assert [p for p in problems_of(built, ["swc"]) if "manifests/" in p] == [
        "x: split files without manifests/x.json: publish x again",
        "y: split files without manifests/y.json: publish y again",
    ]


def test_a_source_checks_under_its_own_construct_lock_and_releases_it(built, data):
    lock = take_share_lock(f"construct-{built.name}-swc")
    try:
        run_verify(built, ["ami"])
        with pytest.raises(SystemExit, match="held by"):
            run_verify(built, ["ami", "swc"])
        assert not (data / "cache" / f"construct-{built.name}-ami.fetching").exists()
    finally:
        lock.unlink()
    run_verify(built)
    assert not list((data / "cache").glob("construct-*"))


def test_the_command_prints_the_report(built, monkeypatch, capsys):
    monkeypatch.setitem(verify.CONFIGS, "slice", built)
    cli.main(["verify", "--config", "slice"])
    out = capsys.readouterr().out
    assert "verified: state ami complete, librivad complete, swc complete" in out
    assert "swc train: 3 samples" in out
    assert "no speaker IDs): librivad" in out


def test_the_command_exits_with_the_problems(built, data, monkeypatch):
    monkeypatch.setitem(verify.CONFIGS, "slice", built)
    (data / "datasets/raw/ami/a1.wav").unlink()
    with pytest.raises(SystemExit, match="1 problems"):
        cli.main(["verify", "--config", "slice"])


def test_the_command_takes_a_source(built, monkeypatch, capsys):
    monkeypatch.setitem(verify.CONFIGS, "slice", built)
    cli.main(["verify", "--config", "slice", "--source", "ami"])
    out = capsys.readouterr().out
    assert "ami train: 1 samples" in out
    assert "swc" not in out


def test_a_source_manifest_over_other_rows_than_its_split_file_fails_verify(built):
    """A crash between the parquet renames and the manifest write leaves an old manifest over new rows."""
    edit(built, "swc-validation", lambda f: f.head(0))
    with pytest.raises(VerifyError, match=r"manifests/swc.json says validation has 1 samples, the file has 0"):
        run_verify(built, ["swc"])


def problems_of(cfg: BuildConfig, sources=None) -> list[str]:
    with pytest.raises(VerifyError) as e:
        run_verify(cfg, sources)
    return e.value.problems


def test_a_missing_split_file_is_a_problem_of_its_source_and_the_other_sources_are_still_checked(built, data):
    (dataset_root(built) / "swc-validation.parquet").unlink()
    (data / "datasets/raw/ami/a1.wav").unlink()
    problems = problems_of(built)
    assert any("swc-validation.parquet is missing" in p for p in problems)
    assert any("ami/a1.wav" in p for p in problems)


def test_an_unreadable_source_manifest_is_a_problem_and_the_other_sources_are_still_checked(built, data):
    (dataset_root(built) / "manifests/swc.json").write_text("{")
    (data / "datasets/raw/ami/a1.wav").unlink()
    problems = problems_of(built)
    assert any("manifests/swc.json is unreadable" in p for p in problems)
    assert any("ami/a1.wav" in p for p in problems)


@pytest.mark.parametrize("name", ["swc-validation", "swc-index"])
def test_an_unreadable_parquet_file_is_one_problem_and_the_other_sources_are_still_checked(built, data, name):
    (dataset_root(built) / f"{name}.parquet").write_bytes(b"not a parquet file")
    (data / "datasets/raw/ami/a1.wav").unlink()
    problems = problems_of(built)
    assert len([p for p in problems if p.startswith(f"{name}.parquet is unreadable")]) == 1
    assert any("ami/a1.wav" in p for p in problems)


def test_a_readme_that_cannot_be_read_is_a_problem_not_a_traceback(built):
    (dataset_root(built) / "README.md").write_bytes(b"\xff\xfe not utf-8 \xff")
    assert any(p.startswith("README.md is missing or unreadable") for p in problems_of(built))


def test_split_files_that_cannot_be_combined_are_one_problem_and_the_other_sources_are_still_checked(built, data):
    edit(built, "swc-validation", lambda f: f.drop("condition"))
    (data / "datasets/raw/ami/a1.wav").unlink()
    problems = problems_of(built)
    assert len([p for p in problems if p.startswith("swc: the check stopped")]) == 1
    assert any("ami/a1.wav" in p for p in problems)


def test_a_pool_that_cannot_take_a_tar_makes_it_one_problem_and_the_other_checks_go_on(built, data, monkeypatch):
    class Dead:
        def __init__(self, *args, **kwargs): ...

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def submit(self, *args):
            raise BrokenProcessPool("a worker died")

    monkeypatch.setattr(verify, "_MAX_WORKERS", 4)
    monkeypatch.setattr(verify, "ProcessPoolExecutor", Dead)
    (data / "datasets/raw/ami/a1.wav").unlink()
    problems = problems_of(built)
    assert len([p for p in problems if p.endswith("unreadable: BrokenProcessPool: a worker died")]) == 4
    assert any("ami/a1.wav" in p for p in problems)


def test_an_unreadable_raw_manifest_is_one_problem_and_the_other_checks_go_on(built, data):
    (data / "datasets/raw/swc/manifest.json").unlink()
    (data / "datasets/raw/ami/a1.wav").unlink()
    problems = problems_of(built)
    assert len([p for p in problems if p.startswith("swc: the raw manifest is unreadable")]) == 1
    assert any("ami/a1.wav" in p for p in problems)


@pytest.mark.parametrize("workers", [1, 4])
def test_a_tar_that_cannot_be_read_is_one_problem_and_the_other_tars_are_still_checked(
    built, data, monkeypatch, workers
):
    monkeypatch.setattr(verify, "_MAX_WORKERS", workers)
    root = dataset_root(built)
    # An empty sidecar makes the worker raise (no hash to compare with) on the first tar by name.
    (root / "data/swc/train/small/00000.tar.sha256").write_text("")
    (data / "datasets/raw/ami/a1.wav").unlink()
    problems = problems_of(built)
    assert len([p for p in problems if "swc/train/small/00000.tar: unreadable" in p]) == 1
    assert any("ami/a1.wav" in p for p in problems)


@pytest.mark.parametrize("text", ["5", "null", '"text"', "[]"])
def test_a_source_manifest_that_is_not_an_object_is_a_problem_and_the_other_sources_are_still_checked(
    built, data, text
):
    (dataset_root(built) / "manifests/swc.json").write_text(text)
    (data / "datasets/raw/ami/a1.wav").unlink()
    problems = problems_of(built)
    assert "manifests/swc.json is not a JSON object: run publish again" in problems
    assert any("ami/a1.wav" in p for p in problems)


def test_the_source_manifests_are_read_under_the_construct_locks(built, data, monkeypatch):
    held = []
    real = verify._read_manifests

    def spy(root, sources, problems):
        held.append(sorted(p.name for p in (data / "cache").glob("construct-*")))
        return real(root, sources, problems)

    monkeypatch.setattr(verify, "_read_manifests", spy)
    run_verify(built, ["ami", "swc"])
    assert held == [[f"construct-{built.name}-ami.fetching", f"construct-{built.name}-swc.fetching"]]


def test_every_error_of_verify_carries_its_problems(data):
    cfg = make_build(data, as_is=True)
    assert problems_of(cfg) == [f"{dataset_root(cfg)} has no manifest for any source: run publish first"]
    run_construct(cfg, workers=1)
    run_publish(cfg, ["swc"])
    assert problems_of(cfg, ["ami"]) == [f"{dataset_root(cfg)} has no manifest for ami: run publish first"]


def groups_of(cfg: BuildConfig, sources=None) -> dict[str, list[str]]:
    with pytest.raises(VerifyError) as e:
        run_verify(cfg, sources)
    return e.value.groups


@pytest.mark.parametrize(
    ("name", "column", "how"),
    [
        ("swc-train", "in_small", "null"),
        ("swc-validation", "in_medium", "null"),
        ("librivad-test", "in_small", "absent"),
        ("ami-validation", "in_medium", "absent"),
        ("swc-index", "in_small", "null"),
        ("librivad-index", "in_medium", "absent"),
    ],
)
def test_a_null_or_missing_flag_in_a_split_file_or_the_index_fails_verify(built, name, column, how):
    null = pl.lit(None, dtype=pl.Boolean)
    edit(built, name, lambda f: f.with_columns(**{column: null}) if how == "null" else f.drop(column))
    assert f"{name}.parquet has rows without {column}: run plan and publish again" in problems_of(built)


@pytest.mark.parametrize("name", ["swc-validation", "ami-validation", "librivad-test"])
def test_a_row_in_small_but_not_in_medium_fails_verify(built, name):
    run_verify(built)
    edit(built, name, lambda f: f.with_columns(in_small=pl.lit(True), in_medium=pl.lit(False)))
    assert f"{name.split('-')[0]}: in_small without in_medium" in groups_of(built)


def test_the_samples_of_one_clip_may_be_in_different_tiers():
    # The tiers take rows, not clips: a long clip cut into several samples can lend one to Small and keep the rest.
    found = pl.DataFrame(
        {"sample_id": ["mls/k@0", "mls/k@500", "mls/j"], "in_small": [True, False, False], "in_medium": True}
    ).with_columns(language=pl.lit("de"))
    problems = verify._Problems()
    verify._check_tiers("mls", {"train": found}, found, problems)
    assert problems.texts == []


def test_an_index_whose_flags_differ_from_the_split_files_fails_verify(built):
    edit(built, "swc-index", lambda f: f.with_columns(in_small=~pl.col("in_small")))
    assert any("swc-index.parquet and the split files disagree" in p for p in problems_of(built))
    edit(built, "swc-index", lambda f: f.with_columns(in_small=~pl.col("in_small"), in_medium=~pl.col("in_medium")))
    assert any("swc-index.parquet and the split files disagree" in p for p in problems_of(built))


def stamp_digest(cfg: BuildConfig, key: str = "resplit_sha256", **digests: str | None) -> None:
    """Each source manifest of `cfg` named in `digests` with that `key` (None: the key left out)."""
    for source, digest in digests.items():
        path = dataset_root(cfg) / f"manifests/{source}.json"
        manifest = {k: v for k, v in json.loads(path.read_text()).items() if k != key}
        path.write_text(json.dumps(manifest | ({} if digest is None else {key: digest})))


def stamp_resplit(cfg: BuildConfig, **digests: str | None) -> None:
    stamp_digest(cfg, "resplit_sha256", **digests)


def stamp_tiers(cfg: BuildConfig, **digests: str | None) -> None:
    stamp_digest(cfg, "tiers_sha256", **digests)


def test_sources_published_under_the_same_resplit_pass(built):
    stamp_resplit(built, swc="cd" * 32, ami="cd" * 32, librivad="cd" * 32)
    run_verify(built)


def test_sources_published_under_different_resplits_fail_verify_with_or_without_a_source(built):
    stamp_resplit(built, swc="ab" * 32, ami="ab" * 32, librivad="cd" * 32)
    expected = f"the source manifests record the re-splits {'ab' * 32} for ami, swc; {'cd' * 32} for librivad: "
    for sources in (None, ["swc"], ["librivad"]):
        (problem,) = [p for p in problems_of(built, sources) if "re-splits" in p]
        assert problem.startswith(expected)


def test_a_manifest_without_a_resplit_digest_is_a_problem(built):
    stamp_resplit(built, swc=None)
    assert [p for p in problems_of(built) if "resplit_sha256" in p] == [
        "manifests/swc.json records no resplit_sha256: plan and publish swc again"
    ]
    stamp_resplit(built, ami=None, librivad=None)
    assert [p.partition(" records")[0] for p in problems_of(built) if "resplit_sha256" in p] == [
        "manifests/ami.json",
        "manifests/librivad.json",
        "manifests/swc.json",
    ]


def test_sources_published_under_different_tier_selections_fail_verify_with_or_without_a_source(built):
    stamp_resplit(built, swc="ab" * 32, ami="ab" * 32, librivad="ab" * 32)  # the re-split is one, the selection not
    stamp_tiers(built, swc="ab" * 32, ami="ab" * 32, librivad="cd" * 32)
    expected = f"the source manifests record the tier selections {'ab' * 32} for ami, swc; {'cd' * 32} for librivad: "
    for sources in (None, ["swc"], ["librivad"]):
        problems = problems_of(built, sources)
        (problem,) = [p for p in problems if "tier selections" in p]
        assert problem.startswith(expected)
        assert not any("re-splits" in p for p in problems)


def test_a_manifest_without_a_tiers_digest_is_a_problem(built):
    stamp_tiers(built, ami=None)
    assert [p for p in problems_of(built) if "tiers_sha256" in p] == [
        "manifests/ami.json records no tiers_sha256: plan and publish ami again"
    ]


def test_split_files_without_a_source_manifest_are_found_on_disk_with_or_without_a_source(built):
    """A first publish killed after its files and before its manifest, so no regeneration recorded it."""
    root = dataset_root(built)
    shutil.copy(root / "swc-train.parquet", root / "x-train.parquet")
    shutil.copy(root / "swc-index.parquet", root / "x-index.parquet")
    expected = ["x: split files without manifests/x.json: publish x again"]
    assert [p for p in problems_of(built) if "manifests/x.json" in p] == expected
    assert [p for p in problems_of(built, ["swc"]) if "manifests/x.json" in p] == expected
    (root / "x-train.parquet").unlink()
    (root / "x-index.parquet").unlink()
    run_verify(built)


@pytest.mark.parametrize("drop", ["samples.validation", "raw_sources", "state", "licences", "complete_tiers"])
def test_a_hand_edited_source_manifest_missing_a_key_is_a_problem_not_a_key_error(built, data, drop):
    path = dataset_root(built) / "manifests/swc.json"
    manifest = json.loads(path.read_text())
    key, _, split = drop.partition(".")
    if split:
        del manifest[key][split]
    else:
        del manifest[key]
    path.write_text(json.dumps(manifest))
    (data / "datasets/raw/ami/a1.wav").unlink()
    problems = problems_of(built)
    assert f"manifests/swc.json lacks {drop}: run publish again" in problems
    assert any("ami/a1.wav" in p for p in problems)


def test_verify_flags_a_licence_table_that_is_not_the_union_of_the_source_manifests(built):
    root = dataset_root(built)
    shared = read_manifest(root) or {}
    union = shared["licences"]
    assert union
    key = next(iter(union))
    (root / "manifest.json").write_text(json.dumps(shared | {"licences": {k: v for k, v in union.items() if k != key}}))
    with pytest.raises(VerifyError, match=r"manifest.json: the licence table differs from manifests/\*.json"):
        run_verify(built)
    (root / "manifest.json").write_text(json.dumps(shared | {"licences": union | {key: [*union[key], "CC0"]}}))
    with pytest.raises(VerifyError, match=r"manifest.json: the licence table differs from manifests/\*.json"):
        run_verify(built)
    (root / "manifest.json").write_text(json.dumps(shared))
    run_verify(built)


def test_verify_flags_an_all_config_that_lost_one_split_file_of_a_source(built):
    root = dataset_root(built)
    readme = (root / "README.md").read_text()
    assert "    - swc-validation.parquet\n" in readme
    (root / "README.md").write_text(readme.replace("    - swc-validation.parquet\n", ""))
    with pytest.raises(VerifyError, match=r"README.md has configs"):
        run_verify(built)


def member_of(cfg: BuildConfig, split: str, sample_id: str) -> dict:
    frame = asyncio.run(read_parquet(dataset_root(cfg) / f"swc-{split}.parquet"))
    return frame.filter(pl.col("sample_id") == f"swc/{sample_id}").row(0, named=True)


def damage(tar: Path, change, *, reseal: bool) -> None:
    """Rewrite `tar` through `change(bytearray)`; `reseal` also writes the sidecar to match, so the hash agrees."""
    raw = bytearray(tar.read_bytes())
    change(raw)
    tar.write_bytes(bytes(raw))
    if reseal:
        tar.with_name(tar.name + ".sha256").write_text(f"{hashlib.sha256(raw).hexdigest()}  {tar.name}\n")


def no_flac_header(row: dict):
    """A change that wipes the `fLaC` marker of the member `row` points at, so that it cannot be decoded."""

    def change(raw: bytearray) -> None:
        raw[row["byte_offset"] : row["byte_offset"] + 4] = bytes(4)

    return change


def renamed(row: dict, name: bytes):
    """A change that writes `name` into the tar header of the member `row` points at (the 512 bytes before its data)."""

    def change(raw: bytearray) -> None:
        start = row["byte_offset"] - 512
        raw[start : start + 100] = name.ljust(100, b"\0")

    return change


@pytest.mark.parametrize("workers", [1, 4])
def test_a_tar_member_named_for_another_sample_fails_verify(built, monkeypatch, workers):
    monkeypatch.setattr(verify, "_MAX_WORKERS", workers)
    row = member_of(built, "train", "c1")
    damage(dataset_root(built) / "data/swc/train/small/00000.tar", renamed(row, b"swc/c0.flac"), reseal=True)
    assert problems_of(built, ["swc"]) == [
        f"swc/c1: the tar member at byte {row['byte_offset']} is named 'swc/c0.flac', not 'swc/c1.flac'"
    ]


def two_pass_problems(cfg: BuildConfig) -> list[str]:
    """What the previous `verify` said about the constructed rows of `swc`: every tar hashed first, in name order, then
    every row of a trusted tar read back through `load_audio`, in row order. The addresses in messages are masked.
    """
    rows = pl.concat([asyncio.run(read_parquet(dataset_root(cfg) / f"swc-{s}.parquet")) for s in SPLITS])
    constructed = rows.filter(pl.col("treatment") == "augmented")
    problems, bad = [], set()
    for name in sorted(set(constructed["audio_filepath"])):
        tar = data_dir() / name
        if file_hash(tar, "sha256") != tar.with_name(tar.name + ".sha256").read_text().split()[0]:
            fragment = work_dir(cfg) / "fragments" / tar.relative_to(dataset_root(cfg) / "data").with_suffix(".parquet")
            problems.append(f"{name}: sha256 differs from its sidecar; delete {fragment} and rerun construct")
            bad.add(name)
    for row in constructed.filter(~pl.col("audio_filepath").is_in(bad)).iter_rows(named=True):
        try:
            audio = load_audio(row)
        except Exception as e:
            problems.append(f"{row['sample_id']}: {type(e).__name__}: {e}")
            continue
        if len(audio) != round(row["duration"] * 16000):
            problems.append(f"{row['sample_id']}: {len(audio)} samples for a duration of {row['duration']} s")
        elif round(len(audio) / 160) != len(row["labels"]):
            problems.append(f"{row['sample_id']}: {len(audio)} samples and {len(row['labels'])} labels")
    return [re.sub(r"0x[0-9a-f]+", "0x", p) for p in problems]


@pytest.mark.parametrize("workers", [1, 4])
def test_a_corrupt_member_of_a_later_tar_is_reported_as_the_two_pass_check_did(built, monkeypatch, workers):
    monkeypatch.setattr(verify, "_MAX_WORKERS", workers)
    root = dataset_root(built)
    c2, c3, c4 = (member_of(built, split, c) for split, c in (("train", "c2"), ("validation", "c3"), ("test", "c4")))
    # The only tar that fails its hash, last by name; its member would not decode either, and is not reported.
    damage(root / "data/swc/validation/medium/00000.tar", no_flac_header(c3), reseal=False)
    # A member that cannot be decoded in the second train tar, and a pointer cut off by the end of the test tar.
    damage(root / "data/swc/train/small/00001.tar", no_flac_header(c2), reseal=True)
    damage(
        root / "data/swc/test/big/00000.tar",
        lambda raw: raw.__delitem__(slice(c4["byte_offset"] + 100, None)),
        reseal=True,
    )
    problems = problems_of(built, ["swc"])
    assert [re.sub(r"0x[0-9a-f]+", "0x", p) for p in problems] == two_pass_problems(built)
    # Row order is train, validation, test but name order is test, train, validation: hashes, then rows in row order.
    assert len(problems) == 3
    assert "validation/medium/00000.tar: sha256 differs from its sidecar" in problems[0]
    assert problems[1].startswith("swc/c2: ")
    assert re.fullmatch(
        rf"swc/c4: ValueError: .*test/big/00000.tar: read 100 of {c4['byte_length']} bytes at \d+", problems[2]
    )


@pytest.mark.parametrize("workers", [1, 4])
def test_the_rows_of_a_tar_that_fails_its_hash_are_not_decoded(built, monkeypatch, workers):
    monkeypatch.setattr(verify, "_MAX_WORKERS", workers)
    row = member_of(built, "train", "c1")
    damage(dataset_root(built) / "data/swc/train/small/00000.tar", no_flac_header(row), reseal=False)
    fragment = work_dir(built) / "fragments/swc/train/small/00000.parquet"
    assert problems_of(built, ["swc"]) == [
        f"{row['audio_filepath']}: sha256 differs from its sidecar; delete {fragment} and rerun construct"
    ]


def test_a_pointer_that_is_not_an_offset_and_a_length_is_left_to_load_audio(built, monkeypatch):
    # `edit` cannot make a null in a non-null column of the published file, so the rows are altered where they are read.
    real = verify._scan_tar
    monkeypatch.setattr(verify, "_MAX_WORKERS", 1)
    monkeypatch.setattr(
        verify, "_scan_tar", lambda data, name, members: real(data, name, [m | {"byte_offset": None} for m in members])
    )
    problems = problems_of(built, ["swc"])
    assert len(problems) == 5
    assert all(re.fullmatch(r"swc/c\d: TypeError: .*", p) for p in problems), problems


def test_a_serial_and_a_pooled_run_report_the_same(built, monkeypatch):
    pooled = run_verify(built)
    monkeypatch.setattr(verify, "_MAX_WORKERS", 1)
    assert run_verify(built) == pooled


def test_no_tar_is_read_by_a_second_pass(built, monkeypatch):
    """Every tar goes through `_scan_tar` once; `load_audio` is not called for one."""
    monkeypatch.setattr(verify, "_MAX_WORKERS", 1)
    seen = []
    real_load = verify.load_audio
    monkeypatch.setattr(verify, "load_audio", lambda row, *a: seen.append(row["audio_format"]) or real_load(row, *a))
    run_verify(built)
    assert seen
    assert not [x for x in seen if str(x).endswith(".tar") or x == "flac_tar"]


@pytest.mark.parametrize("text", [None, "{"])
def test_a_missing_or_unreadable_shared_manifest_is_a_problem_to_regenerate_not_a_traceback(built, text):
    path = dataset_root(built) / "manifest.json"
    if text is None:
        path.unlink()
    else:
        path.write_text(text)
    assert "manifest.json is missing or unreadable: run publish to regenerate it" in problems_of(built)


def test_an_as_is_file_that_cannot_be_decoded_is_a_problem_not_a_traceback(built, data):
    (data / "datasets/raw/ami/a0.wav").write_bytes(b"not audio")
    problems = problems_of(built)
    assert len([p for p in problems if p.startswith("ami/a0: ")]) == 1
    assert any("ami/a0" in p and "LibsndfileError" in p for p in problems)


def test_a_constructed_row_with_a_pointer_format_other_than_flac_tar_is_left_to_load_audio(built):
    edit(
        built,
        "swc-train",
        lambda f: f.with_columns(
            audio_format=pl.when(pl.col("sample_id") == "swc/c0").then(pl.lit("zip")).otherwise(pl.col("audio_format"))
        ),
    )
    assert "swc/c0: ValueError: unknown audio_format 'zip'" in problems_of(built, ["swc"])


def test_a_pool_that_holds_fewer_tars_than_there_are_still_names_the_tar_that_fails(built, monkeypatch):
    # Two workers with one tar queued each: the four tars of the build go through the wait for a finished one.
    monkeypatch.setattr(verify, "_workers", lambda n: 2)  # not the CPU count: a 1-CPU host takes the in-process path
    monkeypatch.setattr(verify, "_QUEUED_PER_WORKER", 1)
    waits = []
    real_wait = verify.wait

    def spy(futures, **kwargs):
        waits.append(kwargs)
        return real_wait(futures, **kwargs)

    monkeypatch.setattr(verify, "wait", spy)
    row = member_of(built, "validation", "c3")
    damage(dataset_root(built) / "data/swc/validation/medium/00000.tar", no_flac_header(row), reseal=False)
    fragment = work_dir(built) / "fragments/swc/validation/medium/00000.parquet"
    assert problems_of(built, ["swc"]) == [
        f"{row['audio_filepath']}: sha256 differs from its sidecar; delete {fragment} and rerun construct"
    ]
    assert {"return_when": FIRST_COMPLETED} in waits


HOURS = "tier hours differ from tiers.json"
UNPUBLISHED = "planned source not published"


def publish_tiers(cfg: BuildConfig, tier: str = "big") -> None:
    run_construct(cfg, workers=1, tier=tier)
    run_publish(cfg)


@pytest.fixture
def tiered(data) -> BuildConfig:
    cfg = make_build(data, as_is=True)
    publish_tiers(cfg)
    return cfg


def set_keys(path: Path, **keys) -> None:
    path.write_text(json.dumps(json.loads(path.read_text()) | keys))


def unflag_small_train(cfg: BuildConfig) -> None:
    """Takes the three `swc` train rows, 20 s of samples and so over the tolerance of 0.001 h, out of Small."""
    edit(cfg, "swc-train", lambda f: f.with_columns(in_small=pl.lit(False)))


def test_verify_clean_tier_medium_build(data, monkeypatch):
    # A real plan, so the flags and `tiers.json` are those of `select_tiers`. No language is under the bar, and the
    # tiny targets divide the 2 s clips between Small, Medium and Big.
    monkeypatch.setattr(tiers, "TIER_MIN_KEPT_HOURS", 0.0)
    monkeypatch.setattr(tiers, "TIER_TRAIN_SAMPLE_HOURS", {"small": 40 / 3600, "medium": 80 / 3600})
    cfg = clean_resplit_config("tier-medium")
    make_resplit_build(cfg, monkeypatch)
    make_resplit_audio(cfg, data)
    run_plan(cfg)
    run_construct(cfg, workers=1, tier="medium")
    run_publish(cfg)
    assert run_verify(cfg).state == {"common-voice": "interim", "mls": "interim"}
    for source in cfg.sources:
        manifest = json.loads((dataset_root(cfg) / f"manifests/{source}.json").read_text())
        assert manifest["complete_tiers"] == ["small", "medium"]
    # The hours were compared: an hour more in `tiers.json` is found.
    path = work_dir(cfg) / "plan/tiers.json"
    report = json.loads(path.read_text())
    entry = next(e for e in report["rows"] if e["tier"] == "medium" and e["rows"])
    entry["sample_h"] += 1
    path.write_text(json.dumps(report))
    assert list(groups_of(cfg)) == [f"{entry['source']}: {HOURS}"]


def test_a_build_with_a_tiers_json_passes(tiered):
    run_verify(tiered)


def test_a_tier_row_of_an_excluded_language_fails_verify(tiered):
    edit(tiered, "swc-train", lambda f: f.with_columns(language=pl.lit("xx")))
    (problem,) = groups_of(tiered)["swc: tier row of an excluded language"]
    assert problem.startswith("swc: 3 tier rows are in languages that tiers.json leaves out (xx), first swc/c")


def test_a_row_in_no_tier_may_be_of_an_excluded_language(tiered):
    edit(tiered, "swc-test", lambda f: f.with_columns(language=pl.lit("xx")))  # test rows are in Big only
    run_verify(tiered)


def test_an_english_tier_row_outside_librivad_fails_verify(tiered):
    for name in ("swc-train", "librivad-train"):
        edit(tiered, name, lambda f: f.with_columns(language=pl.lit("en")))
    groups = groups_of(tiered)
    assert "swc: English tier row not LibriVAD" in groups
    assert "librivad: English tier row not LibriVAD" not in groups


def test_tier_rows_with_other_hours_than_tiers_json_fail_verify(tiered):
    unflag_small_train(tiered)
    (problem,) = groups_of(tiered)[f"swc: {HOURS}"]
    assert problem.startswith("swc: small de train: 0.000 h, tiers.json 0.006 h")


def test_the_hours_of_a_capped_plan_are_not_compared(tiered):
    set_keys(work_dir(tiered) / "plan/swc.manifest.json", max_samples=500)
    unflag_small_train(tiered)
    assert f"swc: {HOURS}" not in groups_of(tiered)  # the edit still fails the index check


def test_the_hours_of_an_incomplete_tier_are_not_compared(data):
    cfg = make_build(data)
    run_construct(cfg, workers=1)
    # The shard holds 11 of the 20 train sample seconds, over the tolerance; without it no tier is whole.
    (work_dir(cfg) / "fragments/swc/train/small/00000.parquet").unlink()
    run_publish(cfg)
    run_verify(cfg)


def test_the_rows_construct_left_out_count_towards_the_tier_hours(data):
    cfg = make_build(data)
    plan = asyncio.run(read_parquet(work_dir(cfg) / "plan/swc.parquet"))
    # 10 s of silence under the words, which construct fails: well over the tolerance.
    silent = _row(data, "swc", "s0", "train", "t1", 10.0, [(500, 2500)]) | {"shard": "swc/train/small/00001"}
    sf.write(data / silent["source_path"], np.zeros(160000, np.float32), 16000, subtype="PCM_16")
    write_plan(cfg, [*plan.to_dicts(), silent])
    publish_tiers(cfg)
    assert "swc/s0" in (work_dir(cfg) / "fragments/swc/train/small/00001.failures.jsonl").read_text()
    run_verify(cfg)


def test_a_failures_file_no_plan_shard_names_is_not_counted(tiered):
    plan = asyncio.run(read_parquet(work_dir(tiered) / "plan/swc.parquet"))
    sample_id = plan.filter("in_small")["sample_id"][0]
    # Not a file construct writes: counting it would count a published Small row twice.
    stray = work_dir(tiered) / "fragments/swc/train/stray.failures.jsonl"
    stray.write_text(json.dumps({"sample_id": sample_id}) + "\n")
    run_verify(tiered)


def test_the_tier_hours_read_only_the_shards_of_a_plan_that_has_no_failures(tiered, monkeypatch):
    read, plan_reads = verify.read_parquet, []

    def recording(path, columns=None, where=None):
        if path.parent.name == "plan":
            plan_reads.append((path.name, columns))
        return read(path, columns, where)

    monkeypatch.setattr(verify, "read_parquet", recording)
    run_verify(tiered)
    talkers = ("swc.parquet", ["sample_id", *verify._PLANNED_TALKER_COLUMNS])
    assert sorted(plan_reads) == sorted(
        [talkers] + [(f"{source}.parquet", ["shard"]) for source in ("ami", "librivad", "swc")]
    )


def test_the_talker_check_reads_only_the_plan_rows_of_the_constructed_samples(data, monkeypatch):
    cfg = make_build(data, as_is=True)
    publish_tiers(cfg, "small")  # `swc/c3` is in Medium and `swc/c4` in Big, so neither is constructed
    read, talker_rows = verify.read_parquet, {}

    async def recording(path, columns=None, where=None):
        frame_ = await read(path, columns, where)
        if path.parent.name == "plan" and "talker_spares" in (columns or []):
            talker_rows[path.name] = sorted(frame_["sample_id"])
        return frame_

    monkeypatch.setattr(verify, "read_parquet", recording)
    run_verify(cfg)
    assert talker_rows["swc.parquet"] == ["swc/c0", "swc/c1", "swc/c2"]


def test_a_source_with_no_constructed_row_reads_no_talker_column_of_its_plan(tiered, monkeypatch):
    read, columns_read = verify.read_parquet, {"ami": set(), "librivad": set()}

    def recording(path, columns=None, where=None):
        if path.parent.name == "plan" and path.stem in columns_read:
            columns_read[path.stem] |= set(columns or ["every column"])
        return read(path, columns, where)

    monkeypatch.setattr(verify, "read_parquet", recording)
    run_verify(tiered)
    assert columns_read == {"ami": {"shard"}, "librivad": {"shard"}}


def test_a_source_published_under_another_tier_selection_than_tiers_json_is_named(tiered):
    path = work_dir(tiered) / "plan/tiers.json"
    report = json.loads(path.read_text())
    entry = next(e for e in report["rows"] if e["source"] == "swc" and e["rows"])
    entry["sample_h"] += 1  # a plan run since, with other tiers, that was not published
    path.write_text(json.dumps(report | {"tiers_sha256": "cd" * 32}))
    groups = groups_of(tiered)
    assert f"swc: {HOURS}" not in groups
    (problem,) = groups["swc: tier selection differs from tiers.json"]
    assert problem == (
        f"swc: manifests/swc.json records the tier selection {'ab' * 32}, tiers.json {'cd' * 32}: run plan, "
        "construct and publish again"
    )


def test_tier_hours_are_compared_per_tier_language_and_split_in_both_directions():
    rows = pl.DataFrame(
        {
            "language": ["de", "de", "fr"],
            "split": ["train", "validation", "train"],
            "duration": [7200.0, 900.0, 3600.0],
            "in_small": [True, False, True],
            "in_medium": [True, True, True],
        }
    )
    keys = ("tier", "language", "split", "sample_h")
    planned = [
        dict(zip(keys, cell, strict=True))
        for cell in (
            ("small", "de", "train", 2.0),
            ("small", "fr", "train", 1.0009),  # within 0.001 h
            ("small", "it", "train", 0.5),  # planned, no row
            ("medium", "de", "train", 2.002),
            ("medium", "de", "validation", 0.25),  # fr train has rows and no entry
        )
    ]
    assert verify._tier_hour_differences(rows, planned, ["small", "medium"]) == [
        "small it train: 0.000 h, tiers.json 0.500 h",
        "medium de train: 2.000 h, tiers.json 2.002 h",
        "medium fr train: 1.000 h, tiers.json 0.000 h",
    ]
    assert verify._tier_hour_differences(rows, planned, ["small"]) == ["small it train: 0.000 h, tiers.json 0.500 h"]


@pytest.mark.parametrize("text", [None, "{", "[1]", '{"languages": []}'])
def test_a_missing_or_unreadable_tiers_json_is_a_problem(tiered, text):
    path = work_dir(tiered) / "plan/tiers.json"
    path.unlink() if text is None else path.write_text(text)
    assert list(groups_of(tiered)) == ["tiers.json unreadable"]


def test_a_source_a_tier_run_skipped_is_reported_when_every_published_source_holds_big(data):
    cfg = only_big(data, as_is=True)  # `ami` and `librivad` are as-is, so they hold every tier
    publish_tiers(cfg, "medium")
    assert groups_of(cfg) == {
        UNPUBLISHED: ["swc: the build has no manifests/swc.json: construct it to a tier it has rows in, then publish"]
    }
    run_verify(cfg, ["ami"])


def test_a_skipped_source_with_no_tier_row_passes_while_the_build_is_not_whole_to_big(data):
    cfg = only_big(data, as_is=True)
    publish_tiers(cfg, "medium")
    set_keys(dataset_root(cfg) / "manifests/ami.json", complete_tiers=["small", "medium"])
    run_verify(cfg)


def test_an_unpublished_source_with_tier_rows_is_reported_whatever_the_published_ones_hold(data):
    cfg = make_build(data, as_is=True)
    run_publish(cfg, ["ami", "librivad"])
    for source in ("ami", "librivad"):
        set_keys(dataset_root(cfg) / f"manifests/{source}.json", complete_tiers=["small"])
    assert [p.partition(":")[0] for p in groups_of(cfg)[UNPUBLISHED]] == ["swc"]


def test_a_source_whose_plan_has_no_row_is_not_reported_as_unpublished(data):
    cfg = make_build(data, as_is=True)
    run_publish(cfg, ["ami", "librivad"])
    set_keys(work_dir(cfg) / "plan/swc.manifest.json", samples=0)  # a `max_samples` can empty a source
    run_verify(cfg)
