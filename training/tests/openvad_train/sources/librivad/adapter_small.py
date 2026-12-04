# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import dataclasses
import json

import polars as pl
import pytest

from as_is_support import LIBRIVAD_SAMPLES, make_librivad_small_tree
from openvad_train.dataset.config import SLICE
from openvad_train.dataset.index import SOURCES, guard_path, run_index
from openvad_train.dataset.labels import rasterise
from openvad_train.dataset.plan import clip_rows
from openvad_train.raw import raw_dir, write_manifest
from openvad_train.sources.librivad import adapter as librivad
from openvad_train.sources.librivad import adapter_small as librivad_small


@pytest.fixture
def small_tree(tmp_path):
    return make_librivad_small_tree(tmp_path / "datasets/raw/librivad-small")


def test_it_is_a_source_of_the_index_with_the_contract_of_librivad():
    assert SOURCES["librivad-small"] is librivad_small
    assert (librivad_small.SOURCE, librivad_small.LANGUAGE) == ("librivad-small", "en")
    for name in ("MFA_ALIGNED", "REPORTS", "RESERVES_SPEAKERS", "CUTTING"):
        assert getattr(librivad_small, name) == getattr(librivad, name), name


def test_clips_are_the_train_and_test_mixtures_whose_ids_and_paths_follow_librivad(small_tree):
    clips = list(librivad_small.clips(small_tree))
    # 3 LibriSpeech and 2 concatenated utterances, in 2 noises at 2 SNRs, in 2 splits.
    assert len(clips) == 5 * 4 * 2 == len({c.clip_id for c in clips})
    assert {c.split for c in clips if "train-clean-100" in c.path} == {"train"}
    assert {c.split for c in clips if "test-clean" in c.path} == {"test"}
    assert {c.source for c in clips} == {"librivad-small"}
    c = next(c for c in clips if c.clip_id == "LibriSpeech/train-clean-100/Babble_noise/5/1089-134686-0001")
    assert (
        c.path
        == "datasets/raw/librivad-small/generated/LibriSpeech/train-clean-100/Babble_noise/5/1089-134686-0001.wav"
    )
    assert (c.language, c.speaker, c.licence, c.offset_s, c.transcript) == ("en", "1089", "CC BY-NC-SA 4.0", 0.0, None)
    assert c.duration_s == LIBRIVAD_SAMPLES["1089-134686-0001"] / 16000
    for c in clips:
        guard_path(c.path, c.split)


def test_librivad_val_is_never_read_even_when_it_sits_beside_the_tree(small_tree):
    assert (small_tree.with_name("librivad-val") / "generated/LibriSpeech/dev-clean").is_dir()
    clips = list(librivad_small.clips(small_tree))
    assert not [c for c in clips if c.split == "validation" or "librivad-val" in c.path or "dev-clean" in c.clip_id]


def test_a_pair_whose_label_is_too_short_is_dropped_and_counted_by_split_as_in_librivad(small_tree):
    report: dict = {}
    clips = list(librivad_small.clips(small_tree, None, report))
    assert report == {"label_length_mismatch": {"test": 4, "train": 4}, "label_one_sample_short": {}}
    assert not any("1089-134686-0001_+_1188-133604-0016" in c.clip_id for c in clips)
    assert any("1188-133604-0016_+_1089-134686-0001" in c.clip_id for c in clips)  # its label has the wav's length


def test_a_slice_of_other_languages_is_empty_and_the_full_build_gives_every_clip_the_same_split(small_tree):
    full = {c.clip_id: c.split for c in librivad_small.clips(small_tree)}
    assert {c.clip_id: c.split for c in librivad_small.clips(small_tree, {"en"})} == full
    assert list(librivad_small.clips(small_tree, {"de"})) == []


def test_timings_read_the_labels_the_manifest_names(small_tree):
    clips = [c for c in librivad_small.clips(small_tree) if "1089-134686-0001" in c.clip_id]
    timings = list(librivad_small.timings(small_tree, clips))
    assert {t.kind for t in timings} == {"frame"}
    # Samples 4800 to 11200 are speech: frames 30 to 70, that is 300 to 700 ms.
    assert {tuple(t.speech_ms) for t in timings} == {((300, 700),)}
    n = LIBRIVAD_SAMPLES["1089-134686-0001"]
    assert rasterise(timings[0].speech_ms, [], n).sum() == 40
    # A pair of two chapters finds its label in the folder of the source tree, as in `librivad`.
    pair = [c for c in librivad_small.clips(small_tree) if "1188-133604-0016_+_1089-134686-0001" in c.clip_id]
    assert [t.speech_ms for t in librivad_small.timings(small_tree, pair[:1])] == [[(300, 700)]]


def test_a_sample_id_carries_the_source_so_equal_clip_ids_of_medium_and_small_do_not_collide(small_tree):
    medium_raw = small_tree.with_name("librivad")
    clip_id = "LibriSpeech/test-clean/SSN_noise/10/1089-134686-0001"
    [medium] = [c for c in librivad.clips(medium_raw) if c.clip_id == clip_id]
    [small] = [c for c in librivad_small.clips(small_tree) if c.clip_id == clip_id]
    [m_timing] = librivad.timings(medium_raw, [medium])
    [s_timing] = librivad_small.timings(small_tree, [small])
    ids = [clip_rows(medium, m_timing, SLICE)[0]["sample_id"], clip_rows(small, s_timing, SLICE)[0]["sample_id"]]
    assert ids == [f"librivad/{clip_id}", f"librivad-small/{clip_id}"]


@pytest.mark.parametrize("manifest", [None, {"dataset": "librivad-small"}, {"labels_dir": ""}])
def test_a_missing_manifest_or_labels_dir_is_an_error_naming_the_fix(small_tree, manifest):
    (small_tree / "manifest.json").unlink()
    if manifest is not None:
        write_manifest(small_tree, manifest)
    with pytest.raises(FileNotFoundError, match=r"no manifest with a labels_dir.*just fetch librivad-small"):
        list(librivad_small.clips(small_tree))
    with pytest.raises(FileNotFoundError, match="no manifest with a labels_dir"):
        librivad_small.timings(small_tree, [])


def test_an_unlisted_language_is_not_an_error_without_a_manifest(small_tree):
    (small_tree / "manifest.json").unlink()
    assert list(librivad_small.clips(small_tree, {"de"})) == []


def test_index_writes_both_librivad_sources_with_the_same_report_keys_and_no_reserved_speaker(small_tree, monkeypatch):
    data = small_tree.parents[2]
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(data))
    assert raw_dir("librivad-small") == small_tree
    write_manifest(small_tree.with_name("librivad"), {"dataset": "librivad", "labels_dir": "repo/Files/Labels"})
    cfg = dataclasses.replace(
        SLICE, name="librivad-small-test", sources=("librivad", "librivad-small"), languages=None, max_samples=None
    )
    run_index(cfg)
    out = data / "datasets/processed/work/librivad-small-test/index"
    small = pl.read_parquet(out / "librivad-small.parquet")
    assert small.height == 5 * 4 * 2
    assert set(small["source"]) == {"librivad-small"}
    assert set(small["split"]) == {"train", "test"}
    assert not small["reserved"].any()
    manifest = json.loads((out / "librivad-small.manifest.json").read_text())
    assert manifest["adapter"] == {"label_length_mismatch": {"test": 4, "train": 4}, "label_one_sample_short": {}}
    assert manifest["dropped"] == {"no_aligned_word": 0, "over_cap": 0}
    assert pl.read_parquet(out / "librivad.parquet").height == 5 * 4 * 3
