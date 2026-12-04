# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import gzip
from collections import defaultdict

import pytest

from mfa_source_support import add_vp_table, make_vp_tree
from openvad_train.sources.voxpopuli import adapter as voxpopuli


@pytest.fixture
def vp_tree(tmp_path):
    return make_vp_tree(tmp_path)


def test_vp_invalid_rows_are_dropped_and_none_is_train_only(vp_tree):
    clips = list(voxpopuli.clips(vp_tree))
    assert not any(c.clip_id == "invalid_row" for c in clips)
    assert {c.split for c in clips if c.speaker is None} == {"train"}
    assert sum(c.speaker is None for c in clips) == 3  # also the one the release calls dev


def test_vp_split_by_speaker(vp_tree):
    by = defaultdict(set)
    for c in voxpopuli.clips(vp_tree):
        if c.speaker:
            by[c.speaker].add(c.split)
    assert all(len(s) == 1 for s in by.values())
    assert {next(iter(s)) for s in by.values()} == {"train", "validation", "test"}


def test_a_slice_and_the_full_build_give_every_speaker_the_same_split(vp_tree):
    full = {c.clip_id: c.split for c in voxpopuli.clips(vp_tree) if c.language == "de"}
    assert {c.clip_id: c.split for c in voxpopuli.clips(vp_tree, {"de"})} == full


def test_vp_clip_fields(vp_tree):
    c = next(c for c in voxpopuli.clips(vp_tree) if c.clip_id == "de_s3_2")
    assert (c.source, c.language, c.speaker, c.licence, c.offset_s, c.duration_s) == (
        "voxpopuli",
        "de",
        "3",
        "CC0-1.0",
        200.0,
        60.0,
    )
    assert c.transcript == "normed six"
    assert c.path == "datasets/raw/voxpopuli/raw_audios/original/2014/20140224-0900-PLENARY-3_original.ogg"


def test_vp_reads_only_the_asked_languages(vp_tree):
    assert {c.language for c in voxpopuli.clips(vp_tree)} == {"de", "fi"}
    assert {c.language for c in voxpopuli.clips(vp_tree, {"fi"})} == {"fi"}
    assert list(voxpopuli.clips(vp_tree, {"fr"})) == []


def test_a_table_whose_language_has_no_row_is_skipped_and_reported(vp_tree, monkeypatch):
    monkeypatch.setattr(voxpopuli, "VOXPOPULI_LANGS", (*voxpopuli.VOXPOPULI_LANGS, "xx"))
    add_vp_table(vp_tree, "xx", [("xx_1", "1", 0.0, 5.0, "train"), ("xx_2", "2", 0.0, 5.0, "train")])
    report = {}
    assert not any(c.language == "xx" for c in voxpopuli.clips(vp_tree, None, report))
    assert report["skipped"] == {"xx": {"reason": "no row in mfa_models.tsv", "clips": 2}}


def test_a_repeated_id_gives_one_clip_the_one_in_the_part_file_and_it_is_counted(vp_tree):
    report = {}
    clips = [c for c in voxpopuli.clips(vp_tree, None, report) if c.clip_id == "de_dup"]
    assert [(c.offset_s, c.path.rsplit("/", 1)[1]) for c in clips] == [(50.0, "20140224-0900-PLENARY-3_original.ogg")]
    assert report["duplicate_ids_removed"] == 1


def test_ids_are_unique(vp_tree):
    ids = [c.clip_id for c in voxpopuli.clips(vp_tree)]
    assert len(ids) == len(set(ids))


def _speaker_splits(raw, none_rows=()):
    rows = [(f"de_s{s}_{i}", str(s), 100.0 * i, 100.0 * i + 60.0, "train") for s in range(1, 31) for i in range(s)]
    add_vp_table(raw, "de", [*rows, *none_rows])
    return {c.speaker: c.split for c in voxpopuli.clips(raw) if c.speaker is not None}


def test_rows_without_a_speaker_take_no_share_of_the_split_hours(tmp_path):
    plain = _speaker_splits(tmp_path / "plain")
    assert set(plain.values()) == {"train", "validation", "test"}
    assert _speaker_splits(tmp_path / "with_none", [("de_none", "None", 0.0, 360000.0, "train")]) == plain


@pytest.mark.parametrize(
    ("later", "first"),
    [
        pytest.param("20140224-0900-PLENARY-9", "20140224-0900-PLENARY-1", id="by-session-id-and-by-path-alike"),
        # `-` sorts below `_`, so by path the longer session id would win; the key is the session id.
        pytest.param("20140224-0900-PLENARY-3-2", "20140224-0900-PLENARY-3", id="a-session-id-that-is-a-prefix"),
    ],
)
def test_a_repeated_id_with_the_same_start_in_two_sessions_gives_the_clip_of_the_first_session(tmp_path, later, first):
    # The later session comes first in the table, so only the tie-break (not the order of the rows) can pick the other.
    add_vp_table(tmp_path, "de", [("dup", "1", 10.0, 20.0, "train", later), ("dup", "1", 10.0, 20.0, "train", first)])
    (clip,) = voxpopuli.clips(tmp_path)
    assert clip.path.endswith(f"{first}_original.ogg")


def test_a_duration_is_rounded_to_the_millisecond(tmp_path):
    add_vp_table(tmp_path, "de", [("r", "1", 0.1, 0.4, "train")])
    (clip,) = voxpopuli.clips(tmp_path)
    assert clip.duration_s == 0.3  # 0.4 - 0.1 is 0.30000000000000004


def test_a_transcript_that_starts_with_a_double_quote_is_read_back_unchanged(tmp_path):
    add_vp_table(tmp_path, "de", [("q", "1", 0.0, 5.0, "train")])
    table = tmp_path / "annotations/asr_de.tsv.gz"
    with gzip.open(table, "rt", newline="") as f:
        text = f.read()
    with gzip.open(table, "wt", newline="") as f:
        f.write(text.replace("normed six", '"quoted" six'))
    (clip,) = voxpopuli.clips(tmp_path)
    assert clip.transcript == '"quoted" six'
