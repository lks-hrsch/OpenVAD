# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import asyncio
import dataclasses
import gc
import hashlib
import json
import random
import zipfile
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest
import soundfile as sf

from align_support import make_clip
from openvad_train.dataset import __main__ as cli
from openvad_train.dataset import align, index, lexicon, train_model
from openvad_train.dataset.config import FULL, work_dir
from openvad_train.dataset.models import load_models, spec_for
from openvad_train.dataset.parquet_io import write_parquet
from openvad_train.dataset.schema import Clip, Split, _blake2_64, rank
from openvad_train.dataset.train_model import (
    SplitDrops,
    generalisation,
    run_train,
    select_clips,
    split_drops,
)


# ---------------------------------------------------------------------------------------------------- selection


def clip(clip_id: str, speaker: str | None, hours: float = 0.5, split: Split = "train", text: str | None = "bon dia"):
    return Clip(clip_id, "common-voice", "ca", speaker, split, f"x/{clip_id}.mp3", 0.0, hours * 3600, "CC0", text)


def test_only_train_clips_whose_transcript_reaches_mfa_are_selected():
    clips = [
        clip("t0", "a"),
        clip("v0", "b", split="validation"),
        clip("e0", "c", split="test"),
        clip("n0", "a", text="any 2024"),  # a numeral never reaches MFA
        clip("p0", "a", text="... !"),  # `prepare_transcript` leaves no word
        clip("x0", "a", text=None),
    ]
    assert [c.clip_id for c in select_clips(clips, "ca", 0)] == ["t0"]


def test_a_speaker_keeps_its_leading_clips_in_rank_order_within_10_h():
    clips = [clip(f"a{i}", "a", hours=1.0) for i in range(12)]
    chosen = select_clips(clips, "ca", 0)
    assert len(chosen) == 10
    assert {c.clip_id for c in chosen} == {c.clip_id for c in sorted(clips, key=lambda c: rank(c.clip_id))[:10]}


def test_the_first_clip_over_a_speakers_cap_ends_it_even_if_a_smaller_one_follows():
    ordered = sorted((clip(f"a{i}", "a", hours=1.0) for i in range(11)), key=lambda c: rank(c.clip_id))
    clips = [*ordered[:9], dataclasses.replace(ordered[9], duration_s=1.5 * 3600), ordered[10]]
    assert {c.clip_id for c in select_clips(clips, "ca", 0)} == {c.clip_id for c in ordered[:9]}


def many_speakers() -> list[Clip]:
    return [clip(f"s{s}/c{i}", f"s{s}") for s in range(60) for i in range(8)]  # 60 speakers of 4 h: 240 h


def test_the_subset_is_100_h_of_the_lowest_seeded_ranks():
    clips = many_speakers()
    chosen = select_clips(clips, "ca", 7)
    assert sum(c.duration_s for c in chosen) == pytest.approx(100 * 3600)
    by_seed = sorted(clips, key=lambda c: _blake2_64("7", "mfa-train", c.clip_id))
    assert {c.clip_id for c in chosen} == {c.clip_id for c in by_seed[:200]}


def test_the_subset_is_stable_across_runs_and_input_order_and_moves_with_the_seed():
    clips = many_speakers()
    first = select_clips(clips, "ca", 0)
    shuffled = clips[:]
    random.Random(1).shuffle(shuffled)
    assert select_clips(shuffled, "ca", 0) == first
    assert {c.clip_id for c in select_clips(clips, "ca", 1)} != {c.clip_id for c in first}


def test_the_cap_applies_before_the_draw():
    clips = [clip(f"big/{i}", "big", hours=1.0) for i in range(50)] + [clip(f"s{i}", f"s{i}") for i in range(40)]
    chosen = select_clips(clips, "ca", 0)
    big = sum(c.duration_s for c in chosen if c.speaker == "big")
    assert big == 10 * 3600  # the pool after the cap is 30 h, all drawn


# ---------------------------------------------------------------------------------------------------- the command


@pytest.fixture
def trainer(monkeypatch, tmp_path):
    root = tmp_path / "data"
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(root))
    tools = align.Tools(Path("."), "3.4.4", "b" * 40)
    monkeypatch.setattr(align, "check_tools", lambda: tools)
    monkeypatch.setattr(lexicon, "_epitran", lambda language: lambda word: list(word))  # one phone per letter
    seen: dict = {"order": []}

    def git_state(repo: Path) -> tuple[str, bool]:
        seen["order"].append("git")
        return "c" * 40, False

    monkeypatch.setattr(train_model, "git_state", git_state)

    def mfa(_tools, mfa_root: Path, *args: str) -> None:
        seen["order"].append("mfa")
        corpus, dictionary, model = (Path(a) for a in args[-3:])
        seen["args"], seen["mfa_root"] = list(args), mfa_root
        seen["labs"] = {p.relative_to(corpus).as_posix(): p.read_text() for p in sorted(corpus.glob("*/*.lab"))}
        seen["wavs"] = {p.relative_to(corpus).as_posix(): sf.info(p).samplerate for p in sorted(corpus.glob("*/*.wav"))}
        seen["dictionary"] = dictionary.read_text(encoding="utf-8")
        with zipfile.ZipFile(model, "w") as z:
            z.writestr("ca_openvad/meta.json", json.dumps({"version": "3.4.4", "phones": ["b", "o", "n"]}))
        if seen.get("fail"):
            raise align.MfaFailedError("`mfa train` exited 1")

    monkeypatch.setattr(align, "_mfa", mfa)
    clips = [
        make_clip(root, "s0/c0", "s0", "Bon dia!", language="ca"),
        make_clip(root, "s0/c1", "s0", "Bona nit", language="ca"),
        make_clip(root, "s1/c0", "s1", "Dia", language="ca"),
        dataclasses.replace(make_clip(root, "v0/c0", "v0", "Val", language="ca"), split="validation"),
        make_clip(root, "s1/c1", "s1", "dia 3", language="ca"),
    ]
    clips = [dataclasses.replace(c, source="common-voice") for c in clips]
    out = work_dir(FULL) / "index"
    out.mkdir(parents=True)
    asyncio.run(write_parquet({out / "common-voice.parquet": index._frame(clips, set())}))
    return SimpleNamespace(root=root, tmp=tmp_path, seen=seen)


def placed(trainer) -> Path:
    return trainer.root / "models/mfa/acoustic/ca_openvad" / train_model.RELEASE


def test_the_corpus_is_one_folder_per_speaker_of_16_khz_wavs_and_prepared_labs(trainer):
    run_train(FULL, "ca", trainer.tmp / "stage", ["train-model"])
    labs, wavs = trainer.seen["labs"], trainer.seen["wavs"]
    assert sorted(labs.values()) == ["Bon dia\n", "Bona nit\n", "Dia\n"]  # train only, no numeral
    assert {k.split("/")[0] for k in labs} == {"s0", "s1"}  # one folder per speaker
    assert sorted(wavs) == sorted(k.replace(".lab", ".wav") for k in labs)
    assert set(wavs.values()) == {16000}
    assert trainer.seen["dictionary"] == "bon\tb o n\nbona\tb o n a\ndia\td i a\nnit\tn i t\n"


def test_mfa_trains_with_a_pinned_job_count_and_clean_inside_the_work_dir_which_is_removed_after(trainer):
    stage = trainer.tmp / "stage"
    run_train(FULL, "ca", stage, ["train-model"])
    args = trainer.seen["args"]
    assert args[:4] == ["train", "--clean", "-j", str(train_model.JOBS)]
    assert all(stage in Path(a).parents for a in args[-3:])
    assert stage in trainer.seen["mfa_root"].parents
    assert list(stage.iterdir()) == []


def test_the_model_is_placed_with_its_provenance_and_align_finds_it(trainer):
    run_train(FULL, "ca", trainer.tmp / "stage", ["train-model", "--config", "full", "--language", "ca"])
    model = placed(trainer) / "ca_openvad.zip"
    prov = json.loads((placed(trainer) / "ca_openvad.zip.provenance.json").read_text())
    assert prov["openvad_commit"] == "c" * 40
    assert prov["openvad_commit_dirty"] is False
    assert trainer.seen["order"] == ["git", "mfa"]  # the commit is read before the run, not after it
    assert (prov["mfa_version"], prov["mfa_commit"]) == ("3.4.4", "b" * 40)
    assert prov["command"] == ["train-model", "--config", "full", "--language", "ca"]
    assert prov["mfa_command"][:4] == ["train", "--clean", "-j", str(train_model.JOBS)]
    assert prov["seed"] == FULL.global_seed
    assert (prov["clips"], prov["speakers"]) == (3, 2)
    assert prov["hours"] == pytest.approx(3 * 1.5 / 3600)
    assert prov["lexicon"]["sha256"] == hashlib.sha256(trainer.seen["dictionary"].encode()).hexdigest()
    assert prov["lexicon"]["name"] == "epitran:cat-Latn"
    assert prov["model_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
    index_file = work_dir(FULL) / "index/common-voice.parquet"
    assert prov["index_sha256"] == hashlib.sha256(index_file.read_bytes()).hexdigest()
    assert set(prov["machine"]) == {"host", "cpu"}
    assert prov["started"] <= prov["ended"]
    assert prov["wall_s"] >= 0
    clips = (placed(trainer) / "ca_openvad.zip.clips.txt").read_text().splitlines()
    assert clips == ["s0/c0", "s0/c1", "s1/c0"]
    assert prov["clips_digest"] == align._digest(clips)
    assert sorted(p.name for p in placed(trainer).iterdir()) == [
        "ca_openvad.zip",
        "ca_openvad.zip.clips.txt",
        "ca_openvad.zip.provenance.json",
    ]
    assert (prov["source"], prov["split"], prov["speaker_cap_hours"], prov["target_hours"]) == (
        "common-voice",
        "train",
        10.0,
        100.0,
    )
    assert align._placed("acoustic", "ca_openvad", train_model.RELEASE) == model
    models = align.fetch_models(align.check_tools(), spec_for(load_models(), "ca"))
    assert models.acoustic == model
    assert models.info["acoustic"]["sha256"] == prov["model_sha256"]


def kept_dir(stage: Path) -> Path:
    (kept,) = stage.iterdir()
    assert kept.name.startswith("ca_openvad-failed-")
    return kept


def test_a_failed_mfa_run_keeps_the_work_files_names_them_and_places_nothing(trainer):
    trainer.seen["fail"] = True
    stage = trainer.tmp / "stage"
    with pytest.raises(align.MfaFailedError) as failed:
        run_train(FULL, "ca", stage, ["train-model"])
    gc.collect()  # the TemporaryDirectory is gone; its cleanup must not reach the kept folder
    kept = kept_dir(stage)
    assert str(kept) in "\n".join(failed.value.__notes__)
    assert (kept / "lexicon.dict").is_file()
    assert len(list((kept / "corpus").glob("*/*.wav"))) == 3
    assert not placed(trainer).exists()


def test_a_failed_placement_keeps_the_trained_model_locally_and_places_nothing(trainer, monkeypatch):
    def broken(src, dst):
        raise OSError("share unreachable")

    monkeypatch.setattr(train_model.shutil, "copyfile", broken)
    stage = trainer.tmp / "stage"
    with pytest.raises(OSError, match="share unreachable") as failed:
        run_train(FULL, "ca", stage, ["train-model"])
    kept = kept_dir(stage)
    assert str(kept) in "\n".join(failed.value.__notes__)
    assert (kept / "ca_openvad.zip").is_file()
    assert not placed(trainer).exists()


def test_a_partial_release_left_by_an_earlier_placement_is_replaced(trainer):
    partial = placed(trainer).with_name(f".{train_model.RELEASE}.partial")
    partial.mkdir(parents=True)
    (partial / "ca_openvad.zip").write_bytes(b"half a model")
    run_train(FULL, "ca", trainer.tmp / "stage", ["train-model"])
    assert not partial.exists()
    model = placed(trainer) / "ca_openvad.zip"
    prov = json.loads((placed(trainer) / "ca_openvad.zip.provenance.json").read_text())
    assert (
        prov["model_sha256"]
        == hashlib.sha256(model.read_bytes()).hexdigest()
        != hashlib.sha256(b"half a model").hexdigest()
    )


def test_a_language_whose_row_is_not_self_trained_is_refused_before_any_work(trainer):
    stage = trainer.tmp / "stage"
    with pytest.raises(ValueError, match="nl is not a self-trained language: the row names nl_epi_acoustic16"):
        run_train(FULL, "nl", stage, ["train-model"])
    with pytest.raises(ValueError, match="xx is not a self-trained language: no row"):
        run_train(FULL, "xx", stage, ["train-model"])
    assert not stage.exists()
    assert trainer.seen["order"] == []


@pytest.mark.parametrize(
    "fields", [{"dictionary": "ca_lexicon", "dictionary_version": "1"}, {"g2p": "ca_openvad", "g2p_version": "1"}]
)
def test_a_self_trained_row_that_names_a_dictionary_or_a_g2p_is_refused(trainer, monkeypatch, fields):
    """Training builds its lexicon with Epitran alone, and align would use the named dictionary or G2P instead, so the
    two would not build the same lexicon."""
    table = load_models()
    table["ca"] = dataclasses.replace(table["ca"], **fields)
    monkeypatch.setattr(train_model, "load_models", lambda *_: table)
    stage = trainer.tmp / "stage"
    with pytest.raises(ValueError, match="ca: a self-trained row names no dictionary and no G2P"):
        run_train(FULL, "ca", stage, ["train-model"])
    assert not stage.exists()
    assert trainer.seen["order"] == []


def test_an_epitran_error_surfaces_before_the_decode(trainer, monkeypatch):
    def missing(language):
        raise lexicon.EpitranMissingError("Epitran is not installed")

    monkeypatch.setattr(lexicon, "_epitran", missing)
    monkeypatch.setattr(align, "_decode_round", lambda *a, **k: pytest.fail("decoded before Epitran was checked"))
    with pytest.raises(lexicon.EpitranMissingError):
        run_train(FULL, "ca", trainer.tmp / "stage", ["train-model"])


def test_a_placed_model_is_never_overwritten(trainer):
    placed(trainer).mkdir(parents=True)
    (placed(trainer) / "ca_openvad.zip").write_bytes(b"x")
    with pytest.raises(FileExistsError, match="ca_openvad"):
        run_train(FULL, "ca", trainer.tmp / "stage", ["train-model"])
    assert "args" not in trainer.seen


def test_the_work_dir_is_never_inside_the_data_dir(trainer):
    with pytest.raises(ValueError, match="local"):
        run_train(FULL, "ca", trainer.root / "stage", ["train-model"])
    assert "args" not in trainer.seen


def test_the_command_takes_the_work_dir_from_the_flag_or_openvad_stage_dir(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(
        train_model, "run_train", lambda cfg, language, work, command: seen.append((cfg, language, work))
    )
    cli.main(["train-model", "--config", "full", "--language", "ca", "--work-dir", str(tmp_path / "a")])
    monkeypatch.setenv("OPENVAD_STAGE_DIR", str(tmp_path / "b"))
    cli.main(["train-model", "--config", "full", "--language", "ca"])
    assert seen == [(FULL, "ca", tmp_path / "a"), (FULL, "ca", tmp_path / "b")]
    monkeypatch.delenv("OPENVAD_STAGE_DIR")
    with pytest.raises(SystemExit):
        cli.main(["train-model", "--config", "full", "--language", "ca"])


def test_catalans_row_names_the_trained_model():
    spec = spec_for(load_models(), "ca")
    assert (spec.acoustic, spec.acoustic_version, spec.status) == ("ca_openvad", train_model.RELEASE, "external")
    assert (spec.dictionary, spec.g2p) == ("", None)  # Epitran cat-Latn, as in training


# ---------------------------------------------------------------------------------------------------- generalisation


def test_validation_more_than_5_pp_above_train_goes_to_the_owner():
    assert generalisation(SplitDrops(25, 100), SplitDrops(30, 100)) == "ok"  # exactly 5 pp
    assert generalisation(SplitDrops(25, 100), SplitDrops(31, 100)) == "owner"
    assert generalisation(SplitDrops(30, 100), SplitDrops(10, 100)) == "ok"
    with pytest.raises(ValueError, match="validation"):
        generalisation(SplitDrops(1, 10), SplitDrops(0, 0))


def _table(path: Path, frame: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(write_parquet({path: frame.lazy()}))


def test_split_drops_count_loglik_and_fixed_rules_over_the_clips_sent_in_finished_batches(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path))
    clips = [clip(f"t{i}", "a") for i in range(8)] + [clip(f"v{i}", "b", split="validation") for i in range(4)]
    _table(work_dir(FULL) / "index/common-voice.parquet", index._frame(clips, set()).collect())
    words = work_dir(FULL) / "words/common-voice/ca"
    kept = pl.DataFrame({"clip_id": ["t0", "t1", "v0"]}, schema={"clip_id": pl.String})
    _table(words / "00000.parquet", kept.with_columns(pl.lit("word").alias("kind")))
    dropped = {
        "t2": "low_loglik",
        "t3": "word_too_long",
        "t4": "no_alignment",  # sent, a failure, not a rule drop
        "t5": "numeral",  # never sent
        "t6": "rate_outlier",  # sent, not one of the rules the check counts
        "v1": "low_coverage",
        "v2": "decode_failed",  # never sent
    }
    rows = [{"clip_id": k, "reason": r} for k, r in dropped.items()]
    _table(words / "dropped/00000.parquet", pl.DataFrame(rows))
    _table(words / "dropped/00001.parquet", pl.DataFrame([{"clip_id": "t7", "reason": "low_loglik"}]))  # unfinished
    shares = split_drops(FULL, "ca")
    assert shares == {"train": SplitDrops(2, 6), "validation": SplitDrops(1, 2)}


@pytest.mark.parametrize(
    ("validation", "verdict"),
    [(4, "gap +30.0 pp, goes to the owner: validation is more than 5 pp above train"), (1, "gap +0.0 pp, ok")],
)
def test_the_check_prints_its_figures_and_verdict(monkeypatch, capsys, validation, verdict):
    drops = {"train": SplitDrops(1, 10), "validation": SplitDrops(validation, 10)}
    monkeypatch.setattr(train_model, "split_drops", lambda cfg, language: drops)
    cli.main(["train-model-check", "--config", "full", "--language", "ca"])
    out = capsys.readouterr().out
    assert "train 1 of 10 (10.0%)" in out
    assert f"validation {validation} of 10 ({validation * 10:.1f}%)" in out
    assert verdict in out


def test_the_check_refuses_a_language_that_is_not_self_trained_and_one_with_nothing_sent(monkeypatch):
    monkeypatch.setattr(train_model, "split_drops", lambda cfg, language: {"train": SplitDrops(1, 10)})
    with pytest.raises(SystemExit, match="nl is not a self-trained language"):
        cli.main(["train-model-check", "--config", "full", "--language", "nl"])
    with pytest.raises(SystemExit, match="no validation clip was sent to MFA in a finished batch"):
        cli.main(["train-model-check", "--config", "full", "--language", "ca"])
    monkeypatch.setattr(train_model, "split_drops", lambda cfg, language: {})
    with pytest.raises(SystemExit, match="no train clip was sent to MFA in a finished batch"):
        cli.main(["train-model-check", "--config", "full", "--language", "ca"])


def test_a_language_with_no_train_clip_is_refused_before_any_decode_or_work_file(trainer, monkeypatch):
    validation = dataclasses.replace(
        make_clip(trainer.root, "v0/c0", "v0", "Val", language="ca"), source="common-voice", split="validation"
    )
    frame = index._frame([validation], set())
    asyncio.run(write_parquet({work_dir(FULL) / "index" / "common-voice.parquet": frame}))
    monkeypatch.setattr(align, "_decode_round", lambda *a, **k: pytest.fail("decoded with nothing to train on"))
    stage = trainer.tmp / "stage"
    with pytest.raises(ValueError, match="common-voice has no train clip of ca to train on"):
        run_train(FULL, "ca", stage, ["train-model"])
    assert not stage.exists()
    assert "args" not in trainer.seen
