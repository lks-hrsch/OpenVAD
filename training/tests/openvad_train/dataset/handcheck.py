# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import asyncio
import dataclasses
import datetime
import errno
import json
import os
import shutil
from collections import Counter
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import soundfile as sf

from align_support import make_clip
from openvad_train.dataset import align, handcheck, index
from openvad_train.dataset.align import parse_textgrid
from openvad_train.dataset.codecs import decode_16k
from openvad_train.dataset.config import CONFIGS, SLICE, QualityBar, work_dir
from openvad_train.dataset.handcheck import (
    LABELLING_README,
    add_user,
    assign_clips,
    bar_figures,
    clips_dir,
    drift_line,
    dropped_pairs,
    handcheck_dir,
    language_verdict,
    main_add_user,
    main_assign,
    main_score,
    manual_dir,
    pair_boundaries,
    parse_names,
    pool_hours,
    read_index,
    sample_handcheck,
    sample_new_languages,
    sample_voxpopuli_zero_start,
    score_handcheck,
    user_dir,
)
from openvad_train.dataset.labels import apply_gap_rule
from openvad_train.dataset.parquet_io import write_parquet
from openvad_train.dataset.schema import Timing
from openvad_train.raw import cache_dir, data_dir, file_hash, take_share_lock


WORDS = [(200, 500), (600, 900), (1300, 1500)]  # the second gap is 400 ms, the first 100 ms: G = 200 merges the first
TOTAL_S = 1.6
OWNER = "LHI"


@pytest.fixture
def sampled(monkeypatch, tmp_path):
    """A config with 40 aligned German and 30 aligned English clips whose log-likelihoods run from -1 up."""
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path / "data"))
    cfg = dataclasses.replace(SLICE, name="handcheck-test", sources=("fake",), languages=None)
    monkeypatch.setitem(CONFIGS, cfg.name, cfg)  # the stages take the name of a configuration
    monkeypatch.setitem(index.SOURCES, "fake", SimpleNamespace(MFA_ALIGNED=True, clips=lambda raw, languages: iter(())))
    root = tmp_path / "data"
    clips, timings = [], {}
    for language, n in (("de", 40), ("en", 30)):
        for i in range(n):
            clip = make_clip(root, f"fake/{language}{i:02d}", f"s{i}", language=language, total=TOTAL_S)
            clips.append(clip)
            timings.setdefault(language, []).append(
                Timing(clip.clip_id, "word", WORDS, [], {"loglik": -1.0 - i}, "provenance")
            )
    base = work_dir(cfg)
    (base / "index").mkdir(parents=True)
    asyncio.run(write_parquet({base / "index" / "fake.parquet": index._frame(clips, set())}))
    for language, items in timings.items():
        words_dir = base / "words" / "fake" / language
        words_dir.mkdir(parents=True)
        asyncio.run(write_parquet({words_dir / "00000.parquet": align._table(items)}))
    return cfg


def _key(cfg) -> dict:
    return json.loads((handcheck_dir(cfg) / "key.json").read_text())


def _files(cfg) -> dict:
    return _key(cfg)["files"]


def _write_key(cfg, key: dict) -> None:
    (handcheck_dir(cfg) / "key.json").write_text(json.dumps(key))


def _reset(cfg) -> None:
    """Forget the sample of `cfg` and the store, as if nothing was drawn."""
    shutil.rmtree(manual_dir(), ignore_errors=True)
    shutil.rmtree(handcheck_dir(cfg), ignore_errors=True)


def _copy_build(cfg, name: str = "handcheck-test-2"):
    """Another build with the tables of `cfg` and no sample of its own."""
    other = dataclasses.replace(cfg, name=name)
    shutil.copytree(work_dir(cfg), work_dir(other), ignore=shutil.ignore_patterns("handcheck"))
    return other


def hand_out(names, user: str = OWNER) -> None:
    """Hand the clips `names` to `user`, whose directory is made first if it is not there."""
    if not user_dir(user).is_dir():
        add_user(user)
    assign_clips(user, names)


# ---------------------------------------------------------------------------------------------------- the draw


def test_the_sample_has_the_asked_number_per_language_across_the_scores(sampled):
    sample_handcheck(sampled, languages=("de", "en"), per_language=10)
    for language, n in (("de", 40), ("en", 30)):
        scores = [f["score"] for f in _files(sampled).values() if f["language"] == language]
        assert len(scores) == 10
        # strata of the sorted scores: the lowest and the highest decile are both drawn from
        assert min(scores) < -1.0 - 0.1 * n
        assert max(scores) > -1.0 - 0.9 * n
        assert (max(scores) - min(scores)) / n > 0.7


def test_the_store_has_every_clip_once_and_tells_a_labeller_nothing_of_mfa(sampled):
    names = sample_handcheck(sampled, languages=("de", "en"), per_language=5)
    assert names == [f"h{n:04d}" for n in range(1, 11)]
    assert sorted(p.name for p in manual_dir().iterdir()) == ["README.md", "clips", "index.json"]  # no labeller yet
    assert sorted(p.name for p in clips_dir().iterdir()) == [f"{n}.wav" for n in names]
    assert (manual_dir() / "README.md").read_text() == LABELLING_README
    index_text = (manual_dir() / "index.json").read_text()
    for name, f in _files(sampled).items():
        audio, rate = sf.read(clips_dir() / f"{name}.wav")
        assert rate == 16000
        assert len(audio) == f["n_samples"] == round(TOTAL_S * 16000)
        entry = read_index()[name]
        assert entry == {
            "source": "fake",
            "language": f["language"],
            "clip_id": f["clip_id"],
            "n_samples": f["n_samples"],
            "sha256": file_hash(clips_dir() / f"{name}.wav", "sha256"),
        }
        assert (clips_dir() / f"{name}.wav").stat().st_mode & 0o777 == 0o444  # an editor cannot rewrite the audio
        assert str(f["score"]) not in index_text
    assert "speech_ms" not in index_text
    assert "mask_ms" not in index_text


def test_numbering_continues_from_first_number_and_changes_nothing_else(sampled):
    sample_handcheck(sampled, languages=("de", "en"), per_language=5)
    keyed = _files(sampled)
    _reset(sampled)
    names = sample_handcheck(sampled, languages=("de", "en"), per_language=5, first_number=76)
    assert names == [f"h{n:04d}" for n in range(76, 86)]
    shifted = _files(sampled)
    assert [f["clip_id"] for _, f in sorted(shifted.items())] == [f["clip_id"] for _, f in sorted(keyed.items())]
    assert sorted(p.name for p in clips_dir().iterdir()) == [f"{n}.wav" for n in names]


def test_the_sample_is_a_function_of_the_tables_alone(sampled):
    sample_handcheck(sampled, languages=("de",), per_language=7)
    first = sorted(f["clip_id"] for f in _files(sampled).values())
    _reset(sampled)  # a clip the store has is never drawn again
    again = _copy_build(sampled)
    sample_handcheck(again, languages=("de",), per_language=7)
    assert sorted(f["clip_id"] for f in _files(again).values()) == first


def test_the_draw_holds_scores_only_and_reads_intervals_and_clips_of_its_picks_only(sampled, monkeypatch):
    # A full build's language has millions of clips: the strata need their ids and scores, nothing else.
    rows_calls, index_calls, frames = [], [], []
    real_rows, real_index, real_tables = handcheck._words_rows, handcheck._read_index, handcheck._read_tables

    def rows(*args, **kwargs):
        wanted = kwargs.get("wanted")
        rows_calls.append((kwargs.get("columns"), None if wanted is None else set(wanted)))
        return real_rows(*args, **kwargs)

    def index_(*args, **kwargs):
        index_calls.append((args[1], set(kwargs["clip_ids"])))
        return real_index(*args, **kwargs)

    def tables(*args, **kwargs):
        frames.append(real_tables(*args, **kwargs))
        return frames[-1]

    for name, spy in (("_words_rows", rows), ("_read_index", index_), ("_read_tables", tables)):
        monkeypatch.setattr(handcheck, name, spy)
    sample_handcheck(sampled, languages=("de",), per_language=3)
    picked = {f["clip_id"] for f in _files(sampled).values()}
    assert rows_calls == [(["clip_id", "metrics"], None), (None, picked)]
    assert [f.columns for f in frames] == [["clip_id", "metrics"], handcheck._WORDS_COLUMNS]
    assert [f.height for f in frames] == [40, 3]  # the picks only, filtered while the table was read
    assert index_calls == [("fake", picked)]


def _varied_tables(cfg) -> None:
    """Give every clip of `two_sources` its own intervals, mask and score, a score of None for some, and a second
    batch of German in `fake` that repeats thirty clips with other values (the later table wins), so that a pick
    which reads the wrong row shows in its intervals.
    """
    base = work_dir(cfg) / "words"

    def timings(source: str, language: str, n: int, first: int = 0, last: int | None = None, shift: int = 0):
        return [
            Timing(
                f"{source}/{language}{i:02d}",
                "word",
                [(100 + 3 * i + shift + 7 * len(source) + ord(language[0]), 400 + 11 * i + shift)],
                [(0, i + 1 + shift)],
                {"loglik": None if i % 13 == 12 else -1.0 - (i * 17 + len(source)) % 41 - i / 100 - shift},
                "provenance",
            )
            for i in range(first, n if last is None else last)
        ]

    tables = {
        base / "fake/de/00000.parquet": timings("fake", "de", 40),
        base / "fake/de/00001.parquet": timings("fake", "de", 40, last=30, shift=9),
        base / "fake/en/00000.parquet": timings("fake", "en", 30),
        base / "other/de/00000.parquet": timings("other", "de", 40),
    }
    asyncio.run(write_parquet({path: align._table(items) for path, items in tables.items()}))


def _drawn_from_full_rows(cfg, per_language, languages, exclude, already) -> dict[str, dict]:
    """The draw as it was before it read scores and intervals apart: every row of a language held whole."""
    picked = {}
    for language in languages:
        by_id = {r["clip_id"]: (source, r) for source, r in handcheck._words_rows(work_dir(cfg), language)}
        skip = {c for c, (source, _) in by_id.items() if (source, language) in exclude or c in already}
        scored = [(json.loads(r["metrics"])["loglik"], r["clip_id"]) for _, r in by_id.values()]
        for clip_id in handcheck._stratified(scored, per_language, language, skip):
            source, r = by_id[clip_id]
            picked[clip_id] = handcheck._pick(language, source, r)
    return picked


@pytest.mark.parametrize(
    ("per_language", "languages", "exclude", "already"),
    [
        pytest.param(5, ("de", "en"), set(), (), id="plain"),
        pytest.param(
            7, ("de",), {("other", "de")}, ("fake/de03", "other/de10"), id="excluded-and-already-in-the-sample"
        ),
        pytest.param(28, ("en",), set(), (), id="every-clip-with-a-score"),
    ],
)
def test_the_draw_from_filtered_reads_is_the_draw_from_full_rows(
    two_sources, per_language, languages, exclude, already
):
    _varied_tables(two_sources)
    drawn_ = handcheck._draw(two_sources, per_language, languages, exclude, already)
    expected = _drawn_from_full_rows(two_sources, per_language, languages, exclude, already)
    assert len(expected) == per_language * len(languages)
    assert list(drawn_.items()) == list(expected.items())  # the same clips in the same order, with the same rows
    assert len({tuple(map(tuple, p["speech_ms"])) for p in drawn_.values()}) == len(drawn_)  # the rows do differ
    if "de" in languages:
        assert {f"fake/de{i:02d}" for i in range(30)} & drawn_.keys()  # a clip with two rows is among the picks


def test_names_are_used_once_across_builds(sampled):
    sample_handcheck(sampled, languages=("de",), per_language=3)
    other = _copy_build(sampled)
    names = sample_handcheck(other, languages=("en",), per_language=2)
    assert names == ["h0004", "h0005"]  # the first free run from h0001 on
    assert all("build" not in e for e in read_index().values())  # nothing keys the store to a build
    assert sorted(_files(other)) == names


def test_a_plain_draw_does_not_take_a_clip_the_store_has_already(sampled):
    sample_handcheck(sampled, languages=("de",), per_language=3)
    other = _copy_build(sampled)
    sample_handcheck(other, languages=("de",), per_language=3)  # the same tables, another build
    assert not {f["clip_id"] for f in _files(sampled).values()} & {f["clip_id"] for f in _files(other).values()}
    assert len({e["clip_id"] for e in read_index().values()}) == len(read_index()) == 6


def test_a_sample_that_was_drawn_is_never_drawn_again_for_the_build(sampled):
    sample_handcheck(sampled, languages=("de",), per_language=3)
    hand_out(["h0001"])
    (user_dir(OWNER) / "h0001.TextGrid").write_text("the owner's work")
    with pytest.raises(FileExistsError, match="drawn for handcheck-test already"):
        sample_handcheck(sampled, languages=("de",), per_language=3)
    assert (user_dir(OWNER) / "h0001.TextGrid").read_text() == "the owner's work"


def test_the_wav_is_the_16_bit_quantisation_of_the_decoded_clip(sampled):
    sample_handcheck(sampled, languages=("de",), per_language=3)
    clips = {c.clip_id: c for c in align._read_index(work_dir(sampled), "fake")}
    for name, f in _files(sampled).items():
        clip = clips[f["clip_id"]]
        decoded = decode_16k(str(data_dir() / clip.path), clip.offset_s, clip.duration_s)
        expected = np.clip(np.rint(decoded * 32768), -32768, 32767).astype(np.int16)
        written, rate = sf.read(clips_dir() / f"{name}.wav", dtype="int16")
        assert rate == 16000
        assert np.array_equal(written, expected)


def test_duplicate_clips_do_not_count_towards_the_size(sampled):
    base = work_dir(sampled) / "words" / "fake" / "de"
    shutil.copy(base / "00000.parquet", base / "00001.parquet")  # the same 40 clips again
    with pytest.raises(ValueError, match=r"de \(40\)"):
        sample_handcheck(sampled, languages=("de",), per_language=41)


def test_the_default_languages_leave_out_those_the_config_holds_out(sampled):
    held = dataclasses.replace(sampled, held_out={"it": "owner hold", "ca": "owner hold"})
    sample_handcheck(held, per_language=5)  # the default is en, de, it, ca less the held-out two
    assert {f["language"] for f in _files(held).values()} == {"de", "en"}


def test_a_language_with_too_few_clips_is_an_error_naming_it(sampled):
    with pytest.raises(ValueError, match=r"en \(30\), ca \(0\)"):
        sample_handcheck(sampled, languages=("de", "en", "ca"), per_language=31)
    assert not handcheck_dir(sampled).exists()
    assert not manual_dir().exists()


# ---------------------------------------------------------------------------------------------------- exclusion

EXCLUDED = {("other", "de")}


def _write_source(cfg, source: str, clip_ids: list[str], logliks: list[float], language: str = "de") -> None:
    """Index `source` and give it a words table of `language` (German by default) with these clips and
    log-likelihoods.
    """
    clips = [
        dataclasses.replace(make_clip(data_dir(), cid, f"{source}{i}", language=language, total=TOTAL_S), source=source)
        for i, cid in enumerate(clip_ids)
    ]
    timings = [
        Timing(c.clip_id, "word", WORDS, [], {"loglik": s}, "provenance") for c, s in zip(clips, logliks, strict=True)
    ]
    base = work_dir(cfg)
    (base / "index").mkdir(parents=True, exist_ok=True)
    asyncio.run(write_parquet({base / "index" / f"{source}.parquet": index._frame(clips, set())}))
    (base / "words" / source / language).mkdir(parents=True)
    asyncio.run(write_parquet({base / "words" / source / language / "00000.parquet": align._table(timings)}))


@pytest.fixture
def two_sources(sampled):
    """`sampled` plus the source `other`: 40 more German clips whose log-likelihoods interleave with those of `fake`."""
    _write_source(sampled, "other", [f"other/de{i:02d}" for i in range(40)], [-1.5 - i for i in range(40)])
    return sampled


def test_an_excluded_pair_is_never_drawn_and_only_the_picks_on_it_change(two_sources):
    sample_handcheck(two_sources, languages=("de",), per_language=10)
    before = _files(two_sources)
    on_pair = {f["clip_id"] for f in before.values() if f["source"] == "other"}
    assert on_pair, "the fixture must draw from the pair it excludes"
    _reset(two_sources)
    sample_handcheck(two_sources, languages=("de",), per_language=10, exclude=EXCLUDED)
    after = _files(two_sources)
    ids_before, ids_after = {f["clip_id"] for f in before.values()}, {f["clip_id"] for f in after.values()}
    assert {f["source"] for f in after.values()} == {"fake"}
    assert len(ids_after) == 10
    assert ids_before - ids_after == on_pair


def test_the_size_counts_the_clips_that_can_be_drawn(two_sources):
    with pytest.raises(ValueError, match=r"de \(40\)"):
        sample_handcheck(two_sources, languages=("de",), per_language=41, exclude=EXCLUDED)


def test_a_stratum_of_only_excluded_clips_is_an_error_naming_the_language(sampled):
    # `other` holds the 40 lowest scores, so the first five strata of ten hold nothing else
    _write_source(sampled, "other", [f"other/de{i:02d}" for i in range(40)], [-100.0 - i for i in range(40)])
    with pytest.raises(ValueError, match="language de: stratum 1 of 10 has only skipped clips"):
        sample_handcheck(sampled, languages=("de",), per_language=10, exclude=EXCLUDED)
    assert not handcheck_dir(sampled).exists()


def test_the_dropped_pairs_are_those_the_plans_record(sampled):
    plan = work_dir(sampled) / "plan"
    plan.mkdir()
    (plan / "fake.manifest.json").write_text(json.dumps({"failure_rule": "applied", "failed_languages": ["de"]}))
    (plan / "other.manifest.json").write_text(json.dumps({"failure_rule": "not applied: no quality bar set"}))
    both = dataclasses.replace(sampled, sources=("fake", "other", "unplanned"))
    # `other` and `unplanned` have no words tables, so what their plans say does not matter
    assert dropped_pairs(both, ("de", "en")) == {("fake", "de")}


def test_the_dropped_pairs_include_the_holds_of_each_source(sampled):
    plan = work_dir(sampled) / "plan"
    plan.mkdir()
    (plan / "fake.manifest.json").write_text(json.dumps({"failure_rule": "applied", "failed_languages": ["de"]}))
    held = dataclasses.replace(
        sampled,
        sources=("fake", "other"),
        held_out={"it": "every source"},
        held_out_pairs={"fake/en": "one source", "other/ca": "another source"},
    )
    # `other` has no words tables, so its missing plan manifest does not matter, but its holds still count
    assert dropped_pairs(held, ("de", "en")) == {
        ("fake", "de"),
        ("fake", "en"),
        ("fake", "it"),
        ("other", "it"),
        ("other", "ca"),
    }


@pytest.mark.parametrize(
    ("manifest", "message"),
    [
        (None, "source fake: no plan manifest"),
        ({"failure_rule": "not applied: no quality bar set"}, "source fake: .*not applied: no quality bar set"),
        ({}, "source fake: .*not recorded"),
    ],
)
def test_a_source_with_words_tables_and_no_applied_failure_rule_is_an_error_naming_it(sampled, manifest, message):
    plan = work_dir(sampled) / "plan"
    plan.mkdir()
    if manifest is not None:
        (plan / "fake.manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=message):
        dropped_pairs(sampled, ("de",))
    assert dropped_pairs(sampled, ("ca",)) == set()  # no words tables for a language that is not sampled


# ---------------------------------------------------------------------------------------- labellers and the store


@pytest.mark.parametrize("user", ["lhi", "LH", "LHIX", "L1I", "LH ", "", "Lhi", "../X"])
def test_a_labeller_code_is_three_capital_letters(sampled, user):
    with pytest.raises(ValueError, match="labeller code"):
        add_user(user)
    with pytest.raises(ValueError, match="labeller code"):
        user_dir(user)
    assert not manual_dir().exists()


def test_the_owner_makes_a_labellers_directory_once(sampled):
    where = add_user("XYZ")
    assert where == manual_dir() / "XYZ"
    assert where.is_dir()
    assert (manual_dir() / "README.md").read_text() == LABELLING_README
    with pytest.raises(FileExistsError):
        add_user("XYZ")


def test_the_readme_says_how_to_mark_no_speech_and_what_to_check():
    assert "`none`" in LABELLING_README
    assert "tab character" in LABELLING_README
    assert "empty text" in LABELLING_README
    assert "\N{EM DASH}" not in LABELLING_README


def test_assigning_hard_links_the_wav_and_adds_a_blank_textgrid_beside_it(sampled):
    names = sample_handcheck(sampled, languages=("de",), per_language=4)
    add_user(OWNER)
    assert assign_clips(OWNER, names[:3]) == names[:3]
    assert sorted(p.name for p in user_dir(OWNER).iterdir()) == sorted(
        f"{n}.{ext}" for n in names[:3] for ext in ("wav", "TextGrid")
    )
    for name in names[:3]:
        link, original = user_dir(OWNER) / f"{name}.wav", clips_dir() / f"{name}.wav"
        assert link.samefile(original)
        assert os.stat(link).st_nlink == 2
        tiers = parse_textgrid((user_dir(OWNER) / f"{name}.TextGrid").read_text())
        assert list(tiers) == ["speech"]
        assert [t for _, _, t in tiers["speech"] if t] == []  # nothing is labelled
        assert read_index()[name]["clip_id"] not in (user_dir(OWNER) / f"{name}.TextGrid").read_text()


def test_assigning_again_never_touches_a_label_or_a_link(sampled):
    names = sample_handcheck(sampled, languages=("de",), per_language=3)
    hand_out(names)
    (user_dir(OWNER) / f"{names[0]}.TextGrid").write_text("the owner's work")
    assign_clips(OWNER, names)
    assert (user_dir(OWNER) / f"{names[0]}.TextGrid").read_text() == "the owner's work"
    assert os.stat(user_dir(OWNER) / f"{names[0]}.wav").st_nlink == 2


def test_assigning_needs_the_directory_the_owner_made_and_clips_in_the_index(sampled):
    names = sample_handcheck(sampled, languages=("de",), per_language=3)
    with pytest.raises(FileNotFoundError, match="add_user"):
        assign_clips("XYZ", names)
    add_user("XYZ")
    with pytest.raises(ValueError, match="h0099"):
        assign_clips("XYZ", [names[0], "h0099"])
    assert list(user_dir("XYZ").iterdir()) == []  # nothing was done


def test_a_wav_in_the_labellers_directory_that_is_not_the_link_is_an_error(sampled):
    names = sample_handcheck(sampled, languages=("de",), per_language=2)
    add_user(OWNER)
    (user_dir(OWNER) / f"{names[0]}.wav").write_bytes(b"a copy")
    with pytest.raises(FileExistsError, match="not a link"):
        assign_clips(OWNER, names)


def test_clip_names_come_from_names_ranges_and_lists():
    assert parse_names("h0226") == ["h0226"]
    assert parse_names("h0226-h0228") == ["h0226", "h0227", "h0228"]
    assert parse_names("h0001, h0005-h0006") == ["h0001", "h0005", "h0006"]
    for bad in ("h226", "h0226-", "0226", "h0228-h0226", "h0001,,h0002", "H0001"):
        with pytest.raises(ValueError, match=r"clip name|backwards"):
            parse_names(bad)


def test_a_directory_in_the_store_that_is_no_labeller_code_is_an_error_when_scoring(sampled):
    sample_handcheck(sampled, languages=("de",), per_language=3)
    (manual_dir() / "lhi").mkdir()
    with pytest.raises(ValueError, match="lhi"):
        score_handcheck(sampled)


# ---------------------------------------------------------------------------------------------------- scoring


def label(
    cfg,
    intervals_by_name: dict[str, list[tuple[tuple[float, float], str]]] | None = None,
    *,
    shift_s: float = 0.0,
    user: str = OWNER,
    names: list[str] | None = None,
) -> None:
    """Write the TextGrids of `user` for the clips of the build `cfg` (or `names`): by default the MFA words after the
    gap rule, `shift_s` later.
    """
    key = _key(cfg)
    for name, f in key["files"].items():
        if names is not None and name not in names:
            continue
        end = f["n_samples"] / 16000
        speech = [(a / 1000 + shift_s, b / 1000 + shift_s, "speech") for a, b in apply_gap_rule(WORDS, key["gap_ms"])]
        if intervals_by_name and name in intervals_by_name:
            speech = [(a, b, t) for (a, b), t in intervals_by_name[name]]
        cells, at = [], 0.0
        for a, b, t in speech:
            if a > at:
                cells.append((at, a, ""))
            cells.append((a, b, t))
            at = b
        if at < end:
            cells.append((at, end, ""))
        lines = [
            'File type = "ooTextFile"',
            'Object class = "TextGrid"',
            "",
            f"xmin = 0\nxmax = {end}\ntiers? <exists>\nsize = 1\nitem []:",
            '    item [1]:\n        class = "IntervalTier"\n        name = "speech"',
            f"        xmin = 0\n        xmax = {end}\n        intervals: size = {len(cells)}",
        ]
        for i, (a, b, t) in enumerate(cells, 1):
            lines.append(
                f'        intervals [{i}]:\n            xmin = {a}\n            xmax = {b}\n            text = "{t}"'
            )
        (user_dir(user) / f"{name}.TextGrid").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def drawn(sampled):
    """`sampled` with 4 German and 4 English clips drawn, h0001 to h0008, all handed to the owner and unlabelled."""
    hand_out(sample_handcheck(sampled, languages=("de", "en"), per_language=4))
    return sampled


def _language_of(cfg, name: str) -> str:
    return _files(cfg)[name]["language"]


def test_exact_agreement_is_perfect(drawn):
    label(drawn)
    report = score_handcheck(drawn)
    assert report["frame_agreement"] == 1.0
    for kind in ("onsets", "offsets"):
        assert report[kind] == {
            "paired": 16,  # two runs in each of 8 clips: the 100 ms gap is merged at G = 200, the 400 ms one is not
            "within_20_ms": 1.0,
            "within_50_ms": 1.0,
            "unpaired_owner": 0,
            "unpaired_mfa": 0,
            "boundaries": 32,  # 16 of the owner and 16 of MFA
            "missed_50_ms": 0,
        }
    assert report["misses"] == []
    assert report["owner_review"] == []
    assert set(report["per_language"]) == {"de", "en"}
    assert report["per_language"]["de"]["frame_agreement"] == 1.0
    assert set(report["per_user"]) == {OWNER}
    assert report["inter_annotator"] == {"clips": 0, "pairs": 0, "frames": 0, "frame_agreement": None}
    assert json.loads((handcheck_dir(drawn) / "report.json").read_text()) == report


def test_the_owner_gets_the_same_gap_rule_so_a_pause_under_g_costs_nothing(drawn):
    # The owner marks the words and a 150 ms pause between the first two (G = 200 ms): training merges them.
    paused = {name: [((0.2, 0.5), "speech"), ((0.65, 0.9), "speech"), ((1.3, 1.5), "speech")] for name in _files(drawn)}
    label(drawn, paused)
    report = score_handcheck(drawn)
    assert report["frame_agreement"] == 1.0
    for kind in ("onsets", "offsets"):
        assert report[kind]["paired"] == 16
        assert report[kind]["within_20_ms"] == 1.0
        assert (report[kind]["unpaired_owner"], report[kind]["unpaired_mfa"]) == (0, 0)


def test_a_pause_over_g_stays_a_gap_for_the_owner_as_for_training(drawn):
    split = {name: [((0.2, 0.5), "speech"), ((0.75, 0.9), "speech"), ((1.3, 1.5), "speech")] for name in _files(drawn)}
    label(drawn, split)  # the owner's 250 ms pause is over G and stays open; training bridged its 100 ms one
    report = score_handcheck(drawn)
    assert report["onsets"]["unpaired_owner"] == 8  # one extra run per clip
    assert report["frame_agreement"] == pytest.approx(1 - 25 / 160)  # 500 to 750 ms
    # the 8 extra boundaries of the owner have no partner: they are misses and lower the share (16 pairs of 40)
    assert report["onsets"]["within_20_ms"] == pytest.approx(32 / 40)
    assert report["onsets"]["missed_50_ms"] == 8


def test_boundaries_are_scored_within_20_and_50_ms(drawn):
    label(drawn, shift_s=0.03)
    report = score_handcheck(drawn)
    assert report["onsets"]["within_20_ms"] == 0.0
    assert report["onsets"]["within_50_ms"] == 1.0
    assert report["frame_agreement"] < 1.0


def test_any_label_but_a_blank_one_is_speech(drawn):
    label(drawn, {"h0001": [((0.2, 0.9), " "), ((1.3, 1.5), "noise")]})
    report = score_handcheck(drawn)
    # the whitespace-only interval is no speech, so h0001 has one run where MFA has two, and "noise" is speech
    assert report["onsets"]["unpaired_owner"] == 0
    assert report["onsets"]["unpaired_mfa"] == 1
    assert report["onsets"]["paired"] == 15


def _retime(cfg, name: str, speech=WORDS, mask=()) -> None:
    """Give the clip `name` of the key other MFA intervals, in its language's words table and in the key."""
    f = _files(cfg)[name]
    language = f["language"]
    items = [
        Timing(c, "word", *((speech, mask) if c == f["clip_id"] else (WORDS, [])), {"loglik": -1.0 - i}, "provenance")
        for i, c in enumerate(f"fake/{language}{i:02d}" for i in range({"de": 40, "en": 30}[language]))
    ]
    asyncio.run(write_parquet({work_dir(cfg) / "words/fake" / language / "00000.parquet": align._table(items)}))
    key = _key(cfg)
    key["files"][name] |= {"speech_ms": [list(w) for w in speech], "mask_ms": [list(w) for w in mask]}
    _write_key(cfg, key)


def test_masked_frames_are_left_out_of_agreement(drawn):
    _retime(drawn, "h0001", mask=[(0, 1000)])
    label(drawn, {"h0001": [((1.3, 1.5), "speech")]})  # the owner leaves out the speech under the mask
    report = score_handcheck(drawn)
    assert report["frames"] == 7 * 160 + 60  # h0001 keeps 60 unmasked frames
    assert report["frame_agreement"] == 1.0


def test_a_clip_nobody_labelled_is_not_labelled_and_leaves_every_total(drawn):
    label(drawn, {"h0001": []})  # a TextGrid with no text
    report = score_handcheck(drawn)
    assert report["empty_textgrids"] == 1
    assert report["clips"] == 7
    assert report["frames"] == 7 * 160
    assert report["onsets"]["paired"] == 14
    languages = {lang: r["empty_textgrids"] for lang, r in report["per_language"].items()}
    assert sorted(languages.values()) == [0, 1]


def test_a_clip_that_was_not_handed_to_anybody_is_not_labelled_either(sampled):
    names = sample_handcheck(sampled, languages=("de", "en"), per_language=4)
    hand_out(names[:6])
    label(sampled, names=names[:6])
    report = score_handcheck(sampled)
    assert (report["clips"], report["empty_textgrids"]) == (6, 2)


def test_a_boundary_without_a_partner_within_50_ms_is_a_miss_and_is_listed(drawn):
    label(drawn, shift_s=0.06)  # every owner boundary is 60 ms from its MFA one
    report = score_handcheck(drawn)
    for kind in ("onsets", "offsets"):
        assert report[kind]["paired"] == 16  # still paired by distance, but beyond the window
        assert report[kind]["within_50_ms"] == 0.0
        assert report[kind]["missed_50_ms"] == 32
    assert len(report["misses"]) == 64
    first = [m for m in report["misses"] if m["file"] == "h0001"]
    assert sorted((m["kind"], m["side"], m["ms"]) for m in first) == [
        ("offset", "mfa", 900),
        ("offset", "mfa", 1500),
        ("offset", "owner", 960),
        ("offset", "owner", 1560),
        ("onset", "mfa", 200),
        ("onset", "mfa", 1300),
        ("onset", "owner", 260),
        ("onset", "owner", 1360),
    ]
    assert {m["language"] for m in first} == {_language_of(drawn, "h0001")}


def test_a_boundary_exactly_50_ms_away_is_a_hit(drawn):
    label(drawn, shift_s=0.05)
    report = score_handcheck(drawn)
    assert report["onsets"]["within_50_ms"] == 1.0
    assert report["misses"] == []


def test_the_misses_are_printed_for_review(drawn, capsys):
    label(drawn, {"h0001": [((0.2, 0.9), "speech")]})  # the owner leaves out the second run of h0001
    main_score(["--config", drawn.name])
    printed = capsys.readouterr().out
    language = _language_of(drawn, "h0001")
    assert f"miss h0001 {language} onset mfa 1300 ms" in printed
    assert f"miss h0001 {language} offset mfa 1500 ms" in printed
    assert "miss h0002" not in printed


def test_a_none_clip_scores_as_labelled_silence(drawn):
    label(drawn, {"h0001": [((0.0, TOTAL_S), "none")]})
    report = score_handcheck(drawn)
    assert report["empty_textgrids"] == 0
    assert report["clips"] == 8
    assert report["none_clips"] == 1
    # MFA has speech over 200 to 900 and 1300 to 1500 ms (90 frames of 160) where the owner has none
    assert report["frames"] == 8 * 160
    assert report["frame_agreement"] == pytest.approx((7 * 160 + 70) / (8 * 160))
    # the two MFA runs of h0001 have no partner: four misses, and they lower the shares
    assert report["onsets"]["unpaired_mfa"] == 2
    assert report["onsets"]["unpaired_owner"] == 0
    assert report["onsets"]["within_50_ms"] == pytest.approx(28 / 30)
    assert sorted((m["kind"], m["side"], m["ms"]) for m in report["misses"] if m["file"] == "h0001") == [
        ("offset", "mfa", 900),
        ("offset", "mfa", 1500),
        ("onset", "mfa", 200),
        ("onset", "mfa", 1300),
    ]


def test_a_none_marker_is_not_case_or_space_sensitive_but_speech_text_is_speech(drawn):
    label(drawn, {"h0001": [((0.0, TOTAL_S), " None ")], "h0002": [((0.0, TOTAL_S), "nonexistent")]})
    report = score_handcheck(drawn)
    assert report["none_clips"] == 1  # h0001; h0002 is a whole clip of speech
    assert report["frame_agreement"] == pytest.approx((6 * 160 + 70 + 90) / (8 * 160))  # h0002: speech all through


def test_a_clip_with_none_and_speech_is_an_error_naming_the_labeller_and_the_clip(drawn):
    label(drawn, {"h0003": [((0.0, 0.5), "none"), ((0.6, 0.9), "speech")]})
    with pytest.raises(ValueError, match="LHI/h0003"):
        score_handcheck(drawn)
    assert not (handcheck_dir(drawn) / "report.json").exists()


def test_a_none_clip_where_mfa_has_no_speech_agrees_in_full(drawn):
    _retime(drawn, "h0001", speech=[])
    label(drawn, {"h0001": [((0.0, TOTAL_S), "none")]})
    report = score_handcheck(drawn)
    assert report["frame_agreement"] == 1.0
    assert report["onsets"]["unpaired_mfa"] == 0


def test_a_language_passes_at_exactly_90_percent_and_below_goes_to_the_owner():
    assert language_verdict(576, 640) == "pass"  # 0.9
    assert language_verdict(575, 640) == "owner"
    assert language_verdict(640, 640) == "pass"
    assert language_verdict(0, 0) == "unscored"


def _none_for(cfg, language: str) -> dict:
    return {n: [((0.0, TOTAL_S), "none")] for n, f in _files(cfg).items() if f["language"] == language}


def test_every_language_is_judged_alone_and_one_below_90_percent_is_flagged(drawn):
    label(drawn, _none_for(drawn, "en"))
    report = score_handcheck(drawn)
    assert report["per_language"]["de"]["verdict"] == "pass"
    assert report["per_language"]["en"]["verdict"] == "owner"
    assert report["per_language"]["en"]["frame_agreement"] == pytest.approx(70 / 160)
    assert report["owner_review"] == ["en"]
    assert report["unscored"] == []
    assert report["pass_frame_agreement"] == 0.9
    assert "verdict" not in {k for k in report if k != "per_language"}  # the pooled figure has no threshold
    assert report["frame_agreement"] == pytest.approx((4 * 160 + 4 * 70) / (8 * 160))


def test_a_language_with_nothing_labelled_is_unscored_not_failed(drawn):
    label(drawn, {n: [] for n, f in _files(drawn).items() if f["language"] == "en"})  # no text is not yet labelled
    report = score_handcheck(drawn)
    assert report["unscored"] == ["en"]
    assert report["per_language"]["en"]["verdict"] == "unscored"
    assert report["owner_review"] == []


def test_the_printed_report_names_the_languages_for_the_owner(drawn, capsys):
    label(drawn, _none_for(drawn, "en"))
    main_score(["--config", drawn.name])
    assert "below 90% frame agreement, for the owner: en" in capsys.readouterr().out


# -------------------------------------------------------------------------------------------- several labellers


@pytest.fixture
def two_labellers(drawn):
    """`drawn` handed to a second labeller too: the owner and `ABC` label the same 8 clips."""
    hand_out([f"h{n:04d}" for n in range(1, 9)], "ABC")
    return drawn


def test_a_clip_with_one_labeller_is_scored_on_that_labellers_label(two_labellers):
    label(two_labellers, shift_s=0.0, names=["h0001"])  # ABC has nothing in their TextGrid: not a labeller of it
    report = score_handcheck(two_labellers)
    assert report["clips"] == 1
    assert report["empty_textgrids"] == 7
    assert set(report["per_user"]) == {OWNER}
    assert report["inter_annotator"]["clips"] == 0


def test_the_label_scored_is_the_framewise_majority_and_a_tie_is_speech(two_labellers):
    label(two_labellers, user=OWNER)
    label(two_labellers, shift_s=0.05, user="ABC")  # 50 ms later: 5 frames apart at each of the four edges
    report = score_handcheck(two_labellers)
    # two labellers: a frame is speech if either marked it, so the label is the union (200 to 950 and 1300 to 1550 ms)
    # and MFA (200 to 900 and 1300 to 1500 ms) differs from it by 5 frames at the two ends
    assert report["frame_agreement"] == pytest.approx(150 / 160)
    assert report["onsets"]["within_20_ms"] == 1.0
    assert report["offsets"]["within_20_ms"] == 0.0
    assert report["offsets"]["within_50_ms"] == 1.0  # the consensus ends 50 ms after MFA
    assert report["clips"] == 8
    # each labeller alone, reported only
    assert report["per_user"][OWNER]["frame_agreement"] == 1.0
    assert report["per_user"]["ABC"]["frame_agreement"] == pytest.approx(140 / 160)
    assert report["per_user"]["ABC"]["clips"] == 8
    # the two disagree on 20 of the 160 frames of every clip
    assert report["inter_annotator"] == {"clips": 8, "pairs": 8, "frames": 8 * 160, "frame_agreement": 140 / 160}
    assert report["per_language"]["de"]["inter_annotator"]["clips"] == 4


def _label_two_gapped(cfg, a: list[tuple[float, float]], b: list[tuple[float, float]]) -> dict:
    """The owner marks the runs `a` and `ABC` the runs `b` in h0001 alone, in seconds; the report scored."""
    label(cfg, {"h0001": [(run, "speech") for run in a]}, names=["h0001"], user=OWNER)
    label(cfg, {"h0001": [(run, "speech") for run in b]}, names=["h0001"], user="ABC")
    return score_handcheck(cfg)


def _owner_side(report: dict, kind: str) -> list[int]:
    return [m["ms"] for m in report["misses"] if m["side"] == "owner" and m["kind"] == kind]


def test_the_gap_rule_closes_a_gap_the_majority_has_and_neither_labeller_had(two_labellers):
    # each labeller keeps their own gap (300 and 200 ms, G is 200), but the union has only 100 ms (1200 to 1300 ms)
    report = _label_two_gapped(two_labellers, [(0.0, 1.0), (1.3, 1.6)], [(0.0, 1.2), (1.4, 1.6)])
    assert report["per_user"][OWNER]["frame_agreement"] == pytest.approx(120 / 160)  # their own mask keeps the gap
    # the consensus is one run: 0 to 1600 ms is speech, so MFA (200 to 900 and 1300 to 1500 ms) agrees on 90 frames
    assert report["frame_agreement"] == pytest.approx(90 / 160)
    assert _owner_side(report, "onset") == [0]
    assert _owner_side(report, "offset") == [1600]
    assert report["inter_annotator"]["frame_agreement"] == pytest.approx(130 / 160)  # still the two masks as they are


def test_a_majority_gap_of_exactly_the_gap_rule_stays_open(two_labellers):
    report = _label_two_gapped(two_labellers, [(0.0, 1.0), (1.3, 1.6)], [(0.0, 1.1), (1.4, 1.6)])  # union gap 200 ms
    assert report["frame_agreement"] == pytest.approx(110 / 160)
    assert _owner_side(report, "onset") == [0]  # the 1300 ms onset is MFA's too, so it is no miss
    assert _owner_side(report, "offset") == [1100, 1600]


def test_three_labellers_are_decided_by_two_of_them(two_labellers):
    hand_out([f"h{n:04d}" for n in range(1, 9)], "XYZ")
    label(two_labellers, user=OWNER)
    label(two_labellers, user="ABC")
    label(two_labellers, {n: [((0.0, TOTAL_S), "none")] for n in _files(two_labellers)}, user="XYZ")
    report = score_handcheck(two_labellers)
    assert report["frame_agreement"] == 1.0  # the two that agree with MFA outvote the one who heard no speech
    assert report["none_clips"] == 0  # not every labeller marked none
    assert report["per_user"]["XYZ"]["frame_agreement"] == pytest.approx(70 / 160)
    assert report["inter_annotator"]["pairs"] == 3 * 8
    assert report["inter_annotator"]["frame_agreement"] == pytest.approx((160 + 70 + 70) / (3 * 160))


def test_the_majority_can_say_there_is_no_speech(two_labellers):
    hand_out([f"h{n:04d}" for n in range(1, 9)], "XYZ")
    label(two_labellers, user=OWNER)
    label(two_labellers, {n: [((0.0, TOTAL_S), "none")] for n in _files(two_labellers)}, user="ABC")
    label(two_labellers, {n: [((0.0, TOTAL_S), "none")] for n in _files(two_labellers)}, user="XYZ")
    report = score_handcheck(two_labellers)
    assert report["frame_agreement"] == pytest.approx(70 / 160)  # two of three marked silence everywhere
    assert report["onsets"]["unpaired_owner"] == 0


def test_a_labeller_with_a_blank_textgrid_is_not_counted(two_labellers):
    label(two_labellers, user=OWNER)
    label(two_labellers, {n: [] for n in _files(two_labellers)}, user="ABC")
    report = score_handcheck(two_labellers)
    assert report["frame_agreement"] == 1.0
    assert set(report["per_user"]) == {OWNER}
    assert report["inter_annotator"]["clips"] == 0


def test_the_labellers_are_found_in_the_store_not_in_the_build(two_labellers):
    assert sorted(p.name for p in manual_dir().iterdir() if p.is_dir()) == ["ABC", "LHI", "clips"]
    label(two_labellers, user="ABC")  # only ABC labelled
    report = score_handcheck(two_labellers)
    assert set(report["per_user"]) == {"ABC"}
    assert report["clips"] == 8


def test_pairing_is_one_to_one_by_nearest_distance():
    assert pair_boundaries([100, 105], [103]) == [(1, 0)]  # 105 is 2 away from 103, 100 is 3 away
    assert pair_boundaries([100], [90, 110, 400]) == [(0, 0)]  # a tie goes to the lower index
    assert pair_boundaries([0, 50], [40, 1000]) == [(1, 0), (0, 1)]  # nearest first, then what is left
    assert pair_boundaries([], [1, 2]) == []


# ------------------------------------------------------------ every clip of the store is scored against the build


def _shifted_copy(cfg, name: str, shift_ms: int, drop: tuple[str, ...] = ()):
    """A second configuration, with no sample of its own, whose German words are those of `cfg` `shift_ms` later and
    which has no table for the languages in `drop`: a build whose MFA output differs from the one the clips were drawn
    from.
    """
    other = _copy_build(cfg, name)
    for language in drop:
        shutil.rmtree(work_dir(other) / "words" / "fake" / language)
    shifted = [(a + shift_ms, b + shift_ms) for a, b in WORDS]
    timings = [Timing(f"fake/de{i:02d}", "word", shifted, [], {"loglik": -1.0 - i}, "provenance") for i in range(40)]
    asyncio.run(write_parquet({work_dir(other) / "words" / "fake" / "de" / "00000.parquet": align._table(timings)}))
    return other


@pytest.fixture
def other_build(drawn):
    """`drawn` (4 German and 4 English clips, h0001 to h0008, labelled as the MFA output of `drawn`) and a build with
    no key that has the German clips 100 ms later and no English table.
    """
    label(drawn)
    return drawn, _shifted_copy(drawn, "handcheck-other", 100, drop=("en",))


def test_the_clips_of_the_store_are_scored_against_the_tables_of_the_build_with_no_key_of_its_own(other_build):
    drawn, other = other_build
    report = score_handcheck(other)
    assert report["clips"] == 4  # the German clips
    assert report["left_out"] == {"en": 4}  # the clips the tables do not hold are left out, as Italian is
    assert report["drift"] == {"checked": 0, "drifted": 0, "dropped": []}  # no key: nothing to compare with
    assert set(report["per_language"]) == {"de"}
    # the owner marked German at 200 to 900 and 1300 to 1500 ms, the MFA of the build 100 ms later: 40 of the 160
    # frames of each clip differ
    assert report["per_language"]["de"]["frames"] == 4 * 160
    assert report["frame_agreement"] == pytest.approx(120 / 160)
    assert report["per_language"]["de"]["verdict"] == "owner"
    assert report["owner_review"] == ["de"]
    assert json.loads((handcheck_dir(other) / "report.json").read_text()) == report
    assert not (handcheck_dir(drawn) / "report.json").exists()  # the other build's directory is never written


def test_each_language_table_is_read_once_and_keeps_only_the_wanted_clips(other_build, monkeypatch):
    _, other = other_build
    real = handcheck._words_rows
    reads = []

    def spy(*args, **kwargs):
        rows = real(*args, **kwargs)
        if not kwargs.get("scored", True):  # the reads of the table intervals
            reads.append((args[1], len(rows)))
        return rows

    monkeypatch.setattr(handcheck, "_words_rows", spy)
    score_handcheck(other)
    # one read per language, not one per clip: the German table holds 40 clips, of which the 4 of the store are wanted,
    # and there is no English table
    assert sorted(reads) == [("de", 4), ("en", 0)]


def test_a_language_with_no_words_directory_is_unscored_and_is_no_crash(drawn):
    label(drawn)
    shutil.rmtree(work_dir(drawn) / "words" / "fake")
    report = score_handcheck(drawn)
    assert (report["clips"], report["left_out"]) == (0, {"de": 4, "en": 4})
    assert report["per_language"] == {}
    assert report["frame_agreement"] is None
    assert "not scored, no row in the words tables: 8 clips" in "\n".join(handcheck._report_lines(report))


@pytest.mark.parametrize(
    ("retime", "owner"),
    [({"speech": [(400, 600)]}, [((0.4, 0.6), "speech")]), ({"mask": [(0, 100)]}, None)],
    ids=["intervals", "mask"],
)
def test_a_clip_aligned_again_since_the_draw_is_scored_against_the_tables_as_they_are_now(drawn, retime, owner):
    name = next(n for n, f in _files(drawn).items() if f["language"] == "de")
    drawn_key = _key(drawn)
    _retime(drawn, name, **retime)  # the tables are aligned again; the key still has the draw
    _write_key(drawn, drawn_key)
    label(drawn, {name: owner} if owner else None)  # the owner agrees with the tables as they are now, not the key
    report = score_handcheck(drawn)
    assert report["frame_agreement"] == 1.0
    assert report["clips"] == 8
    assert report["drift"] == {"checked": 8, "drifted": 1, "dropped": []}
    assert "drifted since the draw: 1 of 8 clips" in str(drift_line(report["drift"]))


def test_a_clip_of_the_key_that_the_words_tables_lost_is_left_out_and_listed(drawn):
    label(drawn)
    gone = sorted(n for n, f in _files(drawn).items() if f["language"] == "en")
    shutil.rmtree(work_dir(drawn) / "words/fake/en")
    report = score_handcheck(drawn)
    assert report["clips"] == 4
    assert set(report["per_language"]) == {"de"}
    assert report["left_out"] == {"en": 4}
    assert report["drift"] == {"checked": 8, "drifted": 0, "dropped": gone}
    assert f"dropped, no longer in the tables: {', '.join(gone)}" in str(drift_line(report["drift"]))


def test_the_key_is_only_for_the_group_and_the_drift_and_scoring_runs_without_it(drawn):
    label(drawn)
    with_key = score_handcheck(drawn)
    (handcheck_dir(drawn) / "key.json").unlink()
    without = score_handcheck(drawn)
    assert without["drift"] == {"checked": 0, "drifted": 0, "dropped": []}
    assert without | {"drift": with_key["drift"]} == with_key
    assert drift_line(with_key["drift"]) is None  # a key that matches the tables has no drift line


def test_a_keyed_clip_with_a_group_is_scored_with_its_language_and_reported_as_the_group(drawn):
    label(drawn)
    key = _key(drawn)
    for name in sorted(key["files"])[:2]:
        key["files"][name]["group"] = "grp"
    _write_key(drawn, key)
    report = score_handcheck(drawn)
    assert report["clips"] == 8
    assert {group: g["clips"] for group, g in report["groups"].items()} == {"grp": 2}
    (handcheck_dir(drawn) / "key.json").unlink()  # the group is the one thing only the key knows
    assert score_handcheck(drawn)["groups"] == {}


def test_an_index_entry_with_the_legacy_build_and_old_id_is_scored_like_any_other(drawn):
    label(drawn)
    before = score_handcheck(drawn)
    handcheck._write_index(
        {n: e | {"build": "openvad-pilot", "old_id": f"h{i:03d}"} for i, (n, e) in enumerate(read_index().items(), 1)}
    )
    assert score_handcheck(drawn) == before


@pytest.mark.parametrize(
    ("held", "left_out", "clips"),
    [
        ({"held_out": {"en": "owner hold"}}, {"en": 4}, 4),
        ({"held_out_pairs": {"fake/en": "failure rate over the bar"}}, {"en": 4}, 4),
        ({"held_out_pairs": {"other/en": "a pair of another source"}}, {}, 8),
    ],
)
def test_a_clip_of_a_held_language_or_pair_is_left_out_though_its_tables_are_on_disk(drawn, held, left_out, clips):
    label(drawn)
    report = score_handcheck(dataclasses.replace(drawn, **held))  # the English table is still there
    assert (work_dir(drawn) / "words/fake/en").is_dir()
    assert (report["clips"], report["left_out"]) == (clips, left_out)
    assert set(report["per_language"]) == ({"de", "en"} if not left_out else {"de"})


def test_the_stage_scores_the_store_against_the_build_and_prints_what_it_left_out(other_build, monkeypatch, capsys):
    _, other = other_build
    monkeypatch.setitem(CONFIGS, other.name, other)
    main_score(["--config", other.name])
    printed = capsys.readouterr().out
    assert "below 90% frame agreement, for the owner: de" in printed
    assert 'not scored, no row in the words tables: 4 clips, {"en": 4}' in printed


# ---------------------------------------------------------------------------------- newly aligned languages (Q40)


@pytest.fixture
def newlang(sampled):
    """`sampled` plus 30 aligned clips each of the newly aligned Czech, Bulgarian and Ukrainian."""
    for language in ("cs", "bg", "uk"):
        ids = [f"{language}{i:02d}" for i in range(30)]
        _write_source(sampled, f"src-{language}", ids, [-1.0 - i for i in range(30)], language)
    return sampled


def _picked(cfg, language: str) -> list[str]:
    return sorted(f["clip_id"] for f in _files(cfg).values() if f["language"] == language)


def test_each_newly_aligned_language_gets_ten_clips_numbered_from_h0226(newlang):
    names = sample_new_languages(newlang, ("cs", "bg"))
    assert names == [f"h{n:04d}" for n in range(226, 246)]
    assert sorted(_files(newlang)) == names
    assert Counter(f["language"] for f in _files(newlang).values()) == {"cs": 10, "bg": 10}
    assert len(list(clips_dir().glob("*.wav"))) == 20


def test_a_later_draw_continues_the_numbering_and_leaves_the_earlier_clips_alone(newlang):
    first = sample_new_languages(newlang, ("cs",))
    hand_out(first)
    (user_dir(OWNER) / "h0226.TextGrid").write_text("the owner's work")
    before = {p.name: p.read_bytes() for p in manual_dir().rglob("*") if p.is_file() and p.name != "index.json"}
    again = sample_new_languages(newlang, ("bg",))
    assert again == [f"h{n:04d}" for n in range(236, 246)]
    assert sorted(_files(newlang)) == [f"h{n:04d}" for n in range(226, 246)]
    assert Counter(f["language"] for f in _files(newlang).values()) == {"cs": 10, "bg": 10}
    after = {p.name: p.read_bytes() for p in manual_dir().rglob("*") if p.is_file() and p.name != "index.json"}
    assert {k: v for k, v in after.items() if k in before} == before
    assert sorted(set(after) - set(before)) == [f"{n}.wav" for n in again]


def test_files_that_no_index_names_are_never_written_over(newlang):
    first = sample_new_languages(newlang, ("cs",))
    assert len(first) == 10
    (clips_dir() / "h0236.wav").write_bytes(b"left by a run that stopped half way")
    with pytest.raises(FileExistsError, match="h0236"):
        sample_new_languages(newlang, ("bg",))
    assert (clips_dir() / "h0236.wav").read_bytes() == b"left by a run that stopped half way"
    assert sorted(_files(newlang)) == [f"h{n:04d}" for n in range(226, 236)]


def test_a_language_is_drawn_once(newlang):
    sample_new_languages(newlang, ("cs",))
    with pytest.raises(ValueError, match=r"cs.*already"):
        sample_new_languages(newlang, ("cs", "bg"))
    assert sorted(_files(newlang)) == [f"h{n:04d}" for n in range(226, 236)]


def test_a_language_that_is_no_row_of_the_model_table_has_no_sample(newlang):
    with pytest.raises(ValueError, match="zz"):
        sample_new_languages(newlang, ("zz", "cs"))
    assert not handcheck_dir(newlang).exists()
    assert not manual_dir().exists()


def test_the_draw_of_a_language_is_the_same_whatever_is_drawn_with_it(newlang):
    sample_new_languages(newlang, ("cs",))
    alone = _picked(newlang, "cs")
    _reset(newlang)
    sample_new_languages(newlang, ("uk", "cs", "bg"))
    together = _picked(newlang, "cs")
    _reset(newlang)
    sample_new_languages(newlang, ("cs",))
    assert together == alone == _picked(newlang, "cs")
    assert len(alone) == 10


def test_a_clip_that_is_in_the_store_is_not_drawn_again(newlang):
    sample_new_languages(newlang, ("cs",))
    drawn = {e["clip_id"] for e in read_index().values()}
    other = _copy_build(newlang)
    sample_new_languages(other, ("cs",))  # the same tables, another build
    assert not drawn & {f["clip_id"] for f in _files(other).values()}
    assert len(read_index()) == 20


def test_no_languages_is_an_error_and_so_is_a_stage_run_that_names_none(newlang):
    with pytest.raises(ValueError, match="no language to draw"):
        sample_new_languages(newlang, ())
    with pytest.raises(SystemExit):
        handcheck.main_sample(["--config", newlang.name, "--new-languages"])  # the languages are named, not detected
    assert not manual_dir().exists()


def test_a_language_the_store_has_clips_of_can_be_drawn_again_when_named(newlang):
    other = _copy_build(newlang)
    sample_handcheck(other, languages=("cs",), per_language=3)  # another build, another model
    names = sample_new_languages(newlang, ("cs",))
    assert len(names) == 10
    assert not {f["clip_id"] for f in _files(other).values()} & {f["clip_id"] for f in _files(newlang).values()}


def test_a_language_with_too_few_clips_for_its_sample_is_an_error_naming_it(newlang):
    with pytest.raises(ValueError, match=r"fewer than 31.*cs \(30\)"):
        sample_new_languages(newlang, ("cs",), per_language=31)
    assert not handcheck_dir(newlang).exists()


def test_the_stage_draws_the_named_languages_and_says_how_to_hand_them_over(newlang, capsys):
    handcheck.main_sample(["--config", newlang.name, "--new-languages", "--languages", "cs"])
    printed = capsys.readouterr().out
    assert "h0226-h0235" in printed
    assert "handcheck-assign <USER> h0226-h0235" in printed
    assert {f["language"] for f in _files(newlang).values()} == {"cs"}


# --------------------------------------------------------------------------------- VoxPopuli clips at 0 ms (ADR 0025)

ZERO_WORDS = [(0, 300), (600, 900), (1300, 1500)]


@pytest.fixture
def vox(sampled):
    """`sampled` plus the source `voxpopuli`: 12 clips in each of de, en and fr, of which every other one (6 each) has
    its first word at 0 ms and the rest at 200 ms. The log-likelihoods of the languages do not overlap: fr is the
    lowest, de the highest.
    """
    clips, timings = [], {}
    for k, language in enumerate(("de", "en", "fr")):
        for i in range(12):
            cid = f"vox/{language}{i:02d}"
            clip = dataclasses.replace(
                make_clip(data_dir(), cid, f"vox{i}", language=language, total=TOTAL_S), source="voxpopuli"
            )
            clips.append(clip)
            words = ZERO_WORDS if i % 2 == 0 else WORDS
            timings.setdefault(language, []).append(
                Timing(cid, "word", words, [], {"loglik": -1.0 - i - 100 * k}, "provenance")
            )
    base = work_dir(sampled)
    asyncio.run(write_parquet({base / "index" / "voxpopuli.parquet": index._frame(clips, set())}))
    for language, items in timings.items():
        (base / "words" / "voxpopuli" / language).mkdir(parents=True)
        asyncio.run(write_parquet({base / "words" / "voxpopuli" / language / "00000.parquet": align._table(items)}))
    return sampled


def test_the_voxpopuli_draw_takes_only_clips_whose_first_word_starts_at_0_ms(vox):
    names = sample_voxpopuli_zero_start(vox, count=6)
    assert names == [f"h{n:04d}" for n in range(201, 207)]
    files = _files(vox)
    assert sorted(files) == names
    for f in files.values():
        assert f["source"] == "voxpopuli"
        assert f["speech_ms"][0][0] == 0
        assert f["group"] == "voxpopuli-0ms"
    # six clips out of the 18 that start at 0 ms, spread over the scores, not 6 of one language
    assert len({f["language"] for f in files.values()}) > 1
    assert len(list(clips_dir().glob("*.wav"))) == 6
    assert "voxpopuli-0ms" not in (manual_dir() / "index.json").read_text()  # a labeller learns nothing of the draw


def test_the_voxpopuli_clips_come_in_addition_to_those_already_drawn_and_labelled(vox):
    first = sample_handcheck(vox, languages=("de", "en"), per_language=4)
    hand_out(first)
    (user_dir(OWNER) / "h0001.TextGrid").write_text("the owner's work")
    names = sample_voxpopuli_zero_start(vox, count=6)
    files = _files(vox)
    assert names == [f"h{n:04d}" for n in range(201, 207)]  # the numbers of ADR 0025, free after the draw before
    assert sorted(files) == sorted(first + names)
    assert (user_dir(OWNER) / "h0001.TextGrid").read_text() == "the owner's work"
    assert len({f["clip_id"] for f in files.values()}) == 14  # no clip twice
    assert {n for n, f in files.items() if f.get("group")} == set(names)


def test_the_voxpopuli_clips_are_drawn_once(vox):
    sample_voxpopuli_zero_start(vox, count=6)
    with pytest.raises(FileExistsError, match="voxpopuli-0ms"):
        sample_voxpopuli_zero_start(vox, count=6)
    assert sorted(_files(vox)) == [f"h{n:04d}" for n in range(201, 207)]


def test_the_voxpopuli_numbers_are_free_even_after_the_new_languages_were_drawn(vox):
    sample_new_languages(vox, ("fr",), per_language=5)
    assert sorted(_files(vox)) == [f"h{n:04d}" for n in range(226, 231)]
    assert sample_voxpopuli_zero_start(vox, count=6) == [f"h{n:04d}" for n in range(201, 207)]


def test_the_voxpopuli_clips_of_a_language_are_no_sample_of_its_own(vox):
    sample_voxpopuli_zero_start(vox, count=6)
    assert "fr" in {f["language"] for f in _files(vox).values()}  # the group has French clips
    names = sample_new_languages(vox, ("fr",), per_language=5)
    assert names == [f"h{n:04d}" for n in range(226, 231)]


def test_a_dropped_language_leaves_the_pool_before_the_strata_are_cut(vox):
    # de and en are dropped by the plan: with the strata cut over all 18 clips, four of the six would hold only their
    # clips; cut over the 6 of fr, every stratum has one
    sample_voxpopuli_zero_start(vox, count=6, exclude={("voxpopuli", "de"), ("voxpopuli", "en")})
    files = _files(vox)
    assert {f["language"] for f in files.values()} == {"fr"}
    assert len(files) == 6


def test_too_few_voxpopuli_clips_at_0_ms_is_an_error_naming_the_source(vox):
    with pytest.raises(ValueError, match=r"voxpopuli \(18\)"):
        sample_voxpopuli_zero_start(vox, count=19)
    assert not handcheck_dir(vox).exists()


def test_the_voxpopuli_clips_count_towards_their_language_and_are_reported_apart(vox):
    names = sample_voxpopuli_zero_start(vox, count=6)
    hand_out(names)
    files = _files(vox)
    label(
        vox,
        {
            n: [((a / 1000, b / 1000), "speech") for a, b in apply_gap_rule(f["speech_ms"], 200)]
            for n, f in files.items()
        },
    )
    report = score_handcheck(vox)
    assert report["clips"] == 6
    assert report["groups"]["voxpopuli-0ms"]["clips"] == 6
    assert report["groups"]["voxpopuli-0ms"]["frame_agreement"] == 1.0
    assert report["groups"]["voxpopuli-0ms"]["onsets"]["within_50_ms"] == 1.0
    assert sum(r["clips"] for r in report["per_language"].values()) == 6
    assert set(report["per_language"]) == {f["language"] for f in files.values()}


def _refuse_chmod(monkeypatch) -> None:
    """The share: NFSv4 with inherited ACLs refuses every chmod (`copystat` of `shutil.copy2` included)."""

    def refuse(*args, **kwargs):
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "chmod", refuse)
    monkeypatch.setattr(handcheck, "_WARNED", set())


def test_a_share_that_refuses_chmod_still_takes_a_draw_and_an_assign_says_so_once_and_guards_by_sha256(
    sampled, monkeypatch, caplog
):
    _refuse_chmod(monkeypatch)
    with caplog.at_level("WARNING"):
        names = sample_handcheck(sampled, languages=("de",), per_language=3)
    for name in names:
        entry = read_index()[name]
        assert entry["sha256"] == file_hash(clips_dir() / f"{name}.wav", "sha256")  # the sha256 stays the protection
    assert caplog.text.count("cannot make the wavs of the store read-only") == 1  # not once per wav
    add_user(OWNER)
    assign_clips(OWNER, names[:2])
    wav = clips_dir() / f"{names[2]}.wav"
    wav.write_bytes(b"rewritten")  # nothing made it read-only here: the hash says it is not the clip drawn
    with pytest.raises(ValueError, match="sha256"):
        assign_clips(OWNER, names)


def test_the_stages_make_a_labeller_and_hand_clips_over(drawn, capsys):
    main_add_user(["XYZ"])
    main_assign(["XYZ", "h0003-h0004"])
    printed = capsys.readouterr().out
    assert "created" in printed
    assert "handed 2 clips" in printed
    assert sorted(p.name for p in user_dir("XYZ").iterdir()) == [
        f"h000{n}.{e}" for n in (3, 4) for e in ("TextGrid", "wav")
    ]


# ----------------------------------------------------------------------------- what a run must not do to the store


def _held_lock():
    cache_dir().mkdir(parents=True, exist_ok=True)
    return take_share_lock("handcheck-store")


def test_every_draw_and_assign_stops_while_another_run_holds_the_store(sampled):
    add_user(OWNER)
    lock = _held_lock()
    try:
        for call in (
            lambda: sample_handcheck(sampled, languages=("de",), per_language=2),
            lambda: sample_new_languages(sampled, ("de",)),
            lambda: sample_voxpopuli_zero_start(sampled, count=2),
            lambda: assign_clips(OWNER, ["h0001"]),
        ):
            with pytest.raises(SystemExit, match="handcheck-store"):
                call()
    finally:
        lock.unlink()
    assert not manual_dir().joinpath("index.json").exists()


def test_the_lock_is_released_when_a_run_fails_and_when_it_succeeds(sampled):
    with pytest.raises(ValueError, match="fewer than"):
        sample_handcheck(sampled, languages=("de",), per_language=99)
    names = sample_handcheck(sampled, languages=("de",), per_language=2)  # takes the lock again: it was released
    hand_out(names)  # and so does assign
    _held_lock().unlink()  # nothing holds it now


def test_a_wav_is_created_new_and_never_over_one_that_is_there(sampled):
    clip = align._read_index(work_dir(sampled), "fake")[0]
    (clips_dir()).mkdir(parents=True)
    n_samples, sha256 = handcheck._write_clip(clips_dir(), "h0001", clip)
    assert (n_samples, sha256) == (round(TOTAL_S * 16000), file_hash(clips_dir() / "h0001.wav", "sha256"))
    with pytest.raises(FileExistsError):
        handcheck._write_clip(clips_dir(), "h0001", clip)
    assert file_hash(clips_dir() / "h0001.wav", "sha256") == sha256


def test_a_draw_that_fails_half_way_leaves_no_wav_and_no_index(sampled, monkeypatch):
    real, calls = handcheck.decode_16k, []

    def fails_on_the_third(*args, **kwargs):
        calls.append(args)
        if len(calls) == 3:
            raise RuntimeError("cannot decode")
        return real(*args, **kwargs)

    monkeypatch.setattr(handcheck, "decode_16k", fails_on_the_third)
    with pytest.raises(RuntimeError, match="cannot decode"):
        sample_handcheck(sampled, languages=("de",), per_language=5)
    assert list(clips_dir().glob("*.wav")) == []
    assert not (manual_dir() / "index.json").exists()
    assert not handcheck_dir(sampled).exists()
    monkeypatch.setattr(handcheck, "decode_16k", real)
    assert len(sample_handcheck(sampled, languages=("de",), per_language=5)) == 5  # and the next run is not refused


def test_a_failed_draw_removes_only_the_wavs_it_made(sampled, monkeypatch):
    real, calls = handcheck._write_clip, []

    def another_run_gets_there_first(directory, name, clip):
        calls.append(name)
        if len(calls) == 3:
            (directory / f"{name}.wav").write_bytes(b"made by another run")  # the name this run is about to create
        return real(directory, name, clip)

    monkeypatch.setattr(handcheck, "_write_clip", another_run_gets_there_first)
    with pytest.raises(FileExistsError):
        sample_handcheck(sampled, languages=("de",), per_language=5)
    assert [p.name for p in clips_dir().glob("*.wav")] == [f"{calls[2]}.wav"]  # its two are gone, the other run's stays
    assert (clips_dir() / f"{calls[2]}.wav").read_bytes() == b"made by another run"
    assert not (manual_dir() / "index.json").exists()


def test_a_wav_that_fails_while_it_is_written_is_removed(sampled, monkeypatch):
    clip = align._read_index(work_dir(sampled), "fake")[0]
    clips_dir().mkdir(parents=True)

    def breaks_half_way(f, audio, rate, **kwargs):
        f.write(b"RIFF half a file")
        raise OSError("disk full")

    monkeypatch.setattr(handcheck.sf, "write", breaks_half_way)
    with pytest.raises(OSError, match="disk full"):
        handcheck._write_clip(clips_dir(), "h0001", clip)
    assert list(clips_dir().iterdir()) == []


def test_a_draw_that_fails_after_the_key_was_written_puts_the_key_back(sampled, monkeypatch):
    def index_fails(index_):
        raise OSError("share gone")

    names = sample_handcheck(sampled, languages=("de",), per_language=3)
    before = _key(sampled)
    monkeypatch.setattr(handcheck, "_write_index", index_fails)
    with pytest.raises(OSError, match="share gone"):
        sample_new_languages(sampled, ("en",), per_language=3)  # appends to the key of the build, then fails
    assert _key(sampled) == before
    assert sorted(p.name for p in clips_dir().glob("*.wav")) == [f"{n}.wav" for n in names]
    assert sorted(read_index()) == names


def test_a_first_draw_that_fails_after_the_key_was_written_leaves_no_key(sampled, monkeypatch):
    monkeypatch.setattr(handcheck, "_write_index", lambda index_: (_ for _ in ()).throw(OSError("share gone")))
    with pytest.raises(OSError, match="share gone"):
        sample_handcheck(sampled, languages=("de",), per_language=3)
    assert not (handcheck_dir(sampled) / "key.json").exists()
    assert list(clips_dir().glob("*.wav")) == []


def test_assigning_refuses_a_wav_that_is_not_the_one_the_index_recorded(sampled):
    names = sample_handcheck(sampled, languages=("de",), per_language=2)
    add_user(OWNER)
    wav = clips_dir() / f"{names[0]}.wav"
    wav.chmod(0o644)
    wav.write_bytes(b"rewritten")
    with pytest.raises(ValueError, match=rf"{names[0]}.*sha256"):
        assign_clips(OWNER, names)
    assert list(user_dir(OWNER).iterdir()) == []


def test_a_labellers_editor_cannot_rewrite_the_audio_through_its_link(sampled):
    names = sample_handcheck(sampled, languages=("de",), per_language=2)
    hand_out(names)
    link = user_dir(OWNER) / f"{names[0]}.wav"
    assert link.stat().st_mode & 0o222 == 0
    with pytest.raises(PermissionError), link.open("r+b"):
        pass


def test_a_filesystem_that_cannot_link_gives_a_clear_error_and_no_copy(sampled, monkeypatch):
    names = sample_handcheck(sampled, languages=("de",), per_language=2)
    add_user(OWNER)

    def cross_device(source, link):
        raise OSError(errno.EXDEV, os.strerror(errno.EXDEV))

    monkeypatch.setattr(os, "link", cross_device)
    with pytest.raises(OSError, match=r"cannot hard-link .*one filesystem"):
        assign_clips(OWNER, names)
    assert list(user_dir(OWNER).glob("*.wav")) == []


# ---------------------------------------------------------------------------- what scoring must not do to a report


def test_scoring_before_the_store_exists_is_refused_and_leaves_the_old_report(sampled):
    old = handcheck_dir(sampled) / "report.json"
    old.parent.mkdir(parents=True)  # an old report and no store
    old.write_text('{"cited": "by the ADR"}')
    with pytest.raises(FileNotFoundError, match=r"index\.json.*not in the store"):
        score_handcheck(sampled)
    assert old.read_text() == '{"cited": "by the ADR"}'


def test_a_key_that_lists_a_clip_the_index_lacks_is_an_error_naming_it(drawn):
    label(drawn)
    index_ = read_index()
    del index_["h0003"]
    handcheck._write_index(index_)
    with pytest.raises(ValueError, match=r"does not have: .*h0003"):
        score_handcheck(drawn)
    assert not (handcheck_dir(drawn) / "report.json").exists()


def test_a_report_that_differs_is_kept_as_report_dated_before_it_is_replaced(drawn):
    old = handcheck_dir(drawn) / "report.json"
    old.write_text('{"scored": "2026-11-18"}')
    written = datetime.datetime(2026, 11, 18, 12).timestamp()
    os.utime(old, (written, written))
    label(drawn)
    first = score_handcheck(drawn)
    assert (handcheck_dir(drawn) / "report.2026-11-18.json").read_text() == '{"scored": "2026-11-18"}'
    assert json.loads(old.read_text()) == first
    # the same labels again: the report is the same, so nothing new is kept
    score_handcheck(drawn)
    names = sorted(p.name for p in handcheck_dir(drawn).glob("report*.json"))
    assert names == ["report.2026-11-18.json", "report.json"]
    # other labels, and the report just written has the date of the old one: it is kept under a number, and the older
    # copy is never replaced
    os.utime(old, (written, written))
    label(drawn, shift_s=0.03)
    score_handcheck(drawn)
    names = sorted(p.name for p in handcheck_dir(drawn).glob("report*.json"))
    assert names == ["report.2026-11-18.1.json", "report.2026-11-18.json", "report.json"]
    assert (handcheck_dir(drawn) / "report.2026-11-18.json").read_text() == '{"scored": "2026-11-18"}'
    assert json.loads((handcheck_dir(drawn) / "report.2026-11-18.1.json").read_text()) == first


# ---------------------------------------------------------------------------------------------------- the bar


def test_bar_figures_of_a_calibrated_language():
    stats = {"kept": 80, "dropped": {"no_alignment": 10, "low_coverage": 9, "no_transcript": 5}, "calibration": None}
    f = bar_figures(stats)
    # 5 clips without a transcript never reached MFA: 99 sent, 89 aligned, 9 of them dropped by a fixed rule.
    assert (f.calibrated, f.sent, f.aligned) == (True, 99, 89)
    assert (f.failure_rate, f.drop_share) == (pytest.approx(10 / 99), pytest.approx(9 / 89))


def test_a_numeral_clip_never_reached_mfa_so_the_bar_judges_the_rest():
    rest = {"no_alignment": 5, "low_coverage": 9}
    plain = bar_figures({"kept": 86, "dropped": rest, "calibration": None})
    with_numerals = bar_figures({"kept": 86, "dropped": rest | {"numeral": 40}, "calibration": None})
    assert with_numerals == plain
    assert (plain.sent, plain.aligned) == (100, 95)
    assert (plain.failure_rate, plain.drop_share) == (pytest.approx(5 / 100), pytest.approx(9 / 95))


def test_the_calibration_run_counts_the_clips_it_sent_to_mfa_only():
    calibration = {
        "outcome": "too_few_to_calibrate",
        "clips": 30,  # 10 numerals, 2 without a transcript and 1 that did not decode never reached MFA
        "sent": 17,
        "numeral": 10,
        "aligned": 12,
        "fixed_rule_drops": {"low_coverage": 3},
    }
    f = bar_figures({"kept": 0, "dropped": {}, "calibration": calibration})
    assert (f.sent, f.aligned) == (17, 12)
    assert (f.failure_rate, f.drop_share) == (pytest.approx(5 / 17), pytest.approx(3 / 12))


@pytest.mark.parametrize(
    "counts",
    [
        pytest.param({"clips": 20}, id="sent-is-the-clips"),
        pytest.param({"clips": 30, "numeral": 10}, id="written-before-sent-was-recorded-leaves-out-its-numerals"),
    ],
)
def test_bar_figures_of_a_language_that_did_not_calibrate_are_the_calibration_runs(counts):
    calibration = {"outcome": "too_few_to_calibrate", "aligned": 15, "fixed_rule_drops": {"low_coverage": 3}, **counts}
    f = bar_figures({"kept": 0, "dropped": {}, "calibration": calibration})
    assert (f.calibrated, f.sent, f.aligned, f.failure_rate, f.drop_share) == (False, 20, 15, 0.25, 0.2)


@pytest.mark.parametrize(
    "language",
    [
        pytest.param({"kept": 0, "dropped": {}, "calibration": None}, id="calibrated"),
        pytest.param(
            {"kept": 0, "dropped": {"numeral": 4, "no_transcript": 2}, "calibration": None}, id="all-before-mfa"
        ),
        pytest.param(
            {"kept": 0, "dropped": {}, "calibration": {"outcome": "too_few_to_calibrate", "clips": 3, "numeral": 3}},
            id="too-few-to-calibrate",
        ),
    ],
)
def test_a_language_with_nothing_sent_to_mfa_fails_the_bar_for_want_of_evidence(language):
    f = bar_figures(language)
    assert (f.sent, f.aligned, f.failure_rate, f.drop_share) == (0, 0, 1.0, 0.0)
    assert not QualityBar(max_failure_rate=0.05).passes(f.failure_rate)


def test_the_pool_is_the_train_hours_without_reserved_speakers():
    index = pl.DataFrame(
        {
            "language": ["en", "en", "en", "de"],
            "split": ["train", "train", "test", "train"],
            "reserved": [False, True, False, False],
            "duration_s": [3600.0, 7200.0, 3600.0, 1800.0],
        }
    )
    assert pool_hours(index) == {"en": 1.0, "de": 0.5}


def test_a_clip_number_is_named_from_1_to_9999_and_refused_outside_it():
    assert (handcheck.clip_name(1), handcheck.clip_name(9999)) == ("h0001", "h9999")
    for number in (0, 10000):
        with pytest.raises(ValueError, match=rf"clip number {number} is outside 1 to 9999"):
            handcheck.clip_name(number)


@pytest.mark.parametrize(
    "action",
    [lambda cfg: sample_new_languages(cfg, ("en",), per_language=3), score_handcheck],
    ids=["adding-clips", "scoring"],
)
def test_a_sample_drawn_with_another_gap_is_refused(sampled, action):
    names = sample_handcheck(sampled, languages=("de",), per_language=3)
    _write_key(sampled, _key(sampled) | {"gap_ms": 300})
    with pytest.raises(ValueError, match="drawn with a gap of 300 ms, not 200 ms"):
        action(sampled)
    assert sorted(read_index()) == names
    assert sorted(p.name for p in clips_dir().glob("*.wav")) == [f"{n}.wav" for n in names]
    assert not (handcheck_dir(sampled) / "report.json").exists()
