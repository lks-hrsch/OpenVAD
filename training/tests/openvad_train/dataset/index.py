# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import asyncio
import dataclasses
import json
from types import ModuleType, SimpleNamespace
from typing import cast

import polars as pl
import pytest

from as_is_support import make_callhome_tree, make_librivad_tree
from openvad_train.dataset import index
from openvad_train.dataset.config import SLICE, SPEAKER_CAP_HOURS, config_hash, work_dir
from openvad_train.dataset.index import ForbiddenSource, apply_cap_rank, guard_path, reserve_speakers, run_index
from openvad_train.dataset.parquet_io import read_parquet
from openvad_train.dataset.schema import Clip, Split, Timing, rank
from openvad_train.raw import take_share_lock
from swc_support import add_article, make_swc_tree


def clip(id="c", speaker: str | None = "s", language="en", split: Split = "train", source="x", duration_s=1.0) -> Clip:
    return Clip(id, source, language, speaker, split, f"datasets/raw/{source}/{id}.flac", 0.0, duration_s, "CC0", None)


@pytest.mark.parametrize(
    "path",
    [
        "raw/ava-speech/a.flac",
        "raw/simsamu/a.m4a",
        "raw/fearless-steps/a.wav",
        "raw/librispeech/LibriSpeech/test-clean/a.flac",
        "raw/librispeech/LibriSpeech/train-clean-100/a.flac",
        "raw/picovoice/a.wav",
        "raw/voices/LibriSpeech/test-clean/a.wav",  # an evaluation folder outside LibriVAD
    ],
)
def test_guard_rejects_benchmark_paths(path):
    with pytest.raises(ForbiddenSource):
        guard_path(path, "test")


@pytest.mark.parametrize(
    "path",
    [
        "datasets/swc/a.ogg",
        "swc/a.ogg",
        "/mnt/a.ogg",
        "datasets/raw",
        "datasets\\raw\\ava-speech\\a.wav",
        "datasets/raw/swc/raw/librispeech/a.flac",  # a second raw segment
    ],
)
def test_guard_refuses_a_path_it_cannot_place_under_raw(path):
    with pytest.raises(ForbiddenSource, match="raw/<source>"):
        guard_path(path, "train")


@pytest.mark.parametrize(
    "path",
    [
        "datasets/raw/swc/../librispeech/a.flac",
        "datasets/raw/swc/../../raw/ava-speech/a.wav",
        "datasets/raw/librivad/../librivad/generated/LibriSpeech/test-clean/a.wav",
    ],
)
def test_guard_refuses_a_dotdot_segment_whatever_it_resolves_to(path):
    with pytest.raises(ForbiddenSource, match=r"\.\."):
        guard_path(path, "train")


@pytest.mark.parametrize(
    ("path", "split"),
    [
        ("datasets/RAW/AVA-Speech/a.wav", "test"),
        ("datasets/raw/LibriSpeech/LibriSpeech/test-clean/a.flac", "test"),
        ("datasets/raw/librivad/generated/LibriSpeech/Test-Clean/a.wav", "train"),
        ("datasets/raw/LibriVAD-Val/generated/LibriSpeech/dev-clean/a.wav", "test"),
        ("datasets/raw/voices/LibriSpeech/DEV-CLEAN/a.wav", "validation"),
    ],
)
def test_guard_compares_names_without_regard_to_case(path, split):
    with pytest.raises(ForbiddenSource):
        guard_path(path, split)


LIBRIVAD_SMALL = "datasets/raw/librivad-small/generated/LibriSpeech/{}/a.wav"


@pytest.mark.parametrize(
    ("path", "split"),
    [
        ("datasets/raw/swc/german/A/audio.ogg", "train"),
        ("datasets/raw/librivad/generated/LibriSpeech/train-clean-100/a.wav", "train"),
        ("datasets/raw/librivad/generated/LibriSpeech/test-clean/a.wav", "test"),
        ("datasets/raw/librivad-val/generated/LibriSpeech/dev-clean/a.wav", "validation"),
        (LIBRIVAD_SMALL.format("train-clean-100"), "train"),
        (LIBRIVAD_SMALL.format("test-clean"), "test"),
    ],
)
def test_guard_accepts_ordinary_paths_and_each_librivad_folder_in_its_own_split(path, split):
    guard_path(path, split)


@pytest.mark.parametrize(
    ("path", "split", "message"),
    [
        ("datasets/raw/librivad/generated/LibriSpeech/test-clean/a.wav", "train", "belongs to test"),
        ("datasets/raw/librivad/generated/LibriSpeech/test-clean/a.wav", "validation", "belongs to test"),
        ("datasets/raw/librivad/generated/LibriSpeech/train-clean-100/a.wav", "validation", "belongs to train"),
        ("datasets/raw/librivad/generated/LibriSpeech/train-clean-100/a.wav", "test", "belongs to train"),
        ("datasets/raw/librivad-val/generated/LibriSpeech/dev-clean/a.wav", "train", "validation only"),
        ("datasets/raw/librivad-val/generated/LibriSpeech/dev-clean/a.wav", "test", "validation only"),
        (LIBRIVAD_SMALL.format("train-clean-100"), "test", "belongs to train"),
        (LIBRIVAD_SMALL.format("test-clean"), "train", "belongs to test"),
        # LibriVAD small has no validation split, so even its train folder is refused there
        (LIBRIVAD_SMALL.format("train-clean-100"), "validation", "no validation split"),
        (LIBRIVAD_SMALL.format("dev-clean"), "validation", "no validation split"),
    ],
)
def test_guard_keeps_each_librivad_folder_out_of_the_other_splits(path, split, message):
    with pytest.raises(ForbiddenSource, match=message):
        guard_path(path, split)


@pytest.mark.parametrize(
    ("path", "split"),
    [
        ("datasets/raw/librivadx/LibriSpeech/test-clean/a.wav", "test"),
        ("datasets/raw/librivad-valid/generated/LibriSpeech/dev-clean/a.wav", "validation"),
        ("datasets/raw/librivad-extra/generated/LibriSpeech/test-clean/a.wav", "test"),
        ("datasets/raw/voices/train-clean-100/a.wav", "train"),  # the train folder stays out of other sources
    ],
)
def test_guard_judges_a_librivad_lookalike_as_another_source(path, split):
    with pytest.raises(ForbiddenSource, match="through LibriVAD only"):
        guard_path(path, split)


def test_reserve_at_least_one_per_language():
    clips = [clip(speaker=f"s{i}", language="kk") for i in range(6)]
    assert len(reserve_speakers(clips)) == 1


def test_reserve_five_percent_per_split_and_language():
    clips = [clip(speaker=f"s{i}", language="en") for i in range(100)]
    clips += [clip(speaker=f"t{i}", language="de") for i in range(40)]
    clips += [clip(speaker=f"v{i}", split="test") for i in range(3)]
    reserved = reserve_speakers(clips)
    assert len([r for r in reserved if r[:2] == ("train", "en")]) == 5
    assert len([r for r in reserved if r[:2] == ("train", "de")]) == 2
    assert len([r for r in reserved if r[:2] == ("test", "en")]) == 1


def test_reserve_nothing_from_a_group_with_a_single_speaker():
    assert reserve_speakers([clip(speaker="only"), clip(id="d", speaker="only")]) == set()
    assert len(reserve_speakers([clip(speaker="a"), clip(speaker="b")])) == 1


def test_reserve_ignores_clips_without_a_speaker():
    assert reserve_speakers([clip(speaker=None) for _ in range(5)]) == set()


def test_reserve_is_stable_across_clip_order():
    clips = [clip(id=f"c{i}", speaker=f"s{i}") for i in range(60)]
    assert reserve_speakers(clips) == reserve_speakers(reversed(clips))


def test_cap_keeps_rank_prefix_under_the_speaker_cap():
    n = int(SPEAKER_CAP_HOURS)
    clips = [clip(id=f"c{i}", speaker="s", duration_s=3600.0) for i in range(5 * n)]
    kept = list(apply_cap_rank(clips))
    assert sum(c.duration_s for c in kept) <= SPEAKER_CAP_HOURS * 3600
    assert {c.clip_id for c in kept} == {c.clip_id for c in sorted(clips, key=lambda c: rank(c.clip_id))[:n]}


# rank order of these ids: c2, c4, c1, c3, c0
def test_cap_stops_at_the_first_clip_that_would_exceed_it_even_if_a_smaller_one_follows():
    durations = {"c2": 2.0, "c4": 2.0, "c1": 0.5, "c3": 0.5, "c0": 0.5}
    clips = [clip(id=i, duration_s=d) for i, d in durations.items()]
    assert {c.clip_id for c in apply_cap_rank(clips, hours=3.0 / 3600)} == {"c2"}


def test_cap_counts_speech_seconds_when_given():
    clips = [clip(id=f"c{i}", duration_s=3600.0) for i in range(5)]
    speech = {"c2": 1.0, "c4": 2.0, "c1": 1.5, "c3": 0.5, "c0": 0.5}
    # c2 and c4 make 3.0 s; c1 would make 4.5 s, so it and everything after it in rank order go.
    assert {c.clip_id for c in apply_cap_rank(clips, hours=3.0 / 3600, speech_s=speech)} == {"c2", "c4"}


def test_cap_counts_each_speaker_and_source_on_its_own():
    clips = [clip(id=f"a{i}", speaker="s", source="x", duration_s=3600.0) for i in range(3)]
    clips += [clip(id=f"b{i}", speaker="s", source="y", duration_s=3600.0) for i in range(3)]
    clips += [clip(id=f"c{i}", speaker="t", source="x", duration_s=3600.0) for i in range(3)]
    assert len(list(apply_cap_rank(clips, hours=2.0))) == 6


def test_cap_leaves_clips_without_a_speaker_alone():
    clips = [clip(id=f"c{i}", speaker=None, duration_s=3600.0) for i in range(5 * int(SPEAKER_CAP_HOURS))]
    assert list(apply_cap_rank(clips)) == clips


@pytest.fixture
def data_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path))
    make_swc_tree(tmp_path / "datasets/raw/swc")
    for other in ("mfa", "other"):
        (tmp_path / "datasets/raw" / other).mkdir()
        (tmp_path / "datasets/raw" / other / "manifest.json").write_text(json.dumps({"tree_sha256": "f" * 64}))
    return tmp_path


def _read(data_dir, source="swc") -> pl.DataFrame:
    return asyncio.run(read_parquet(data_dir / "datasets/processed/work/openvad-slice/index" / f"{source}.parquet"))


def _manifest(data_dir, source="swc") -> dict:
    return json.loads((data_dir / f"datasets/processed/work/openvad-slice/index/{source}.manifest.json").read_text())


def test_run_index_writes_one_parquet_per_source(data_dir):
    run_index(dataclasses.replace(SLICE, languages=None))
    df = _read(data_dir)
    assert df.height == 5
    assert df.schema["clip_rank"] == pl.UInt64
    assert df.schema["speaker"] == pl.String
    row = df.filter(pl.col("clip_id") == "english/Aaa").row(0, named=True)
    assert row["clip_rank"] == rank("english/Aaa")
    assert row["path"] == "datasets/raw/swc/english/Aaa/audio.ogg"
    assert not (data_dir / "datasets/processed/work/openvad-slice/index/swc.parquet.tmp").exists()


def test_run_index_reserves_nothing_for_single_speaker_groups(data_dir):
    run_index(dataclasses.replace(SLICE, languages=None))
    assert not _read(data_dir)["reserved"].any()


def test_run_index_rejects_a_forbidden_path(data_dir, monkeypatch):
    bad = SimpleNamespace(
        MFA_ALIGNED=True,
        clips=lambda _raw, _languages: iter([dataclasses.replace(clip(language="de"), path="raw/ava-speech/a.flac")]),
    )
    monkeypatch.setitem(index.SOURCES, "swc", bad)
    with pytest.raises(ForbiddenSource):
        run_index(SLICE)


def test_run_index_caps_only_sources_without_mfa(data_dir, monkeypatch):
    many = [
        clip(id=f"c{i}", speaker="s", language="de", duration_s=3600.0, source=n)
        for n in ("swc", "mfa")
        for i in range(40)
    ]
    swc_like = SimpleNamespace(
        MFA_ALIGNED=False,
        clips=lambda _raw, _languages: iter(many[:40]),
        timings=lambda _raw, clips: (Timing(c.clip_id, "word", [(0, 3_600_000)], [], None, "t") for c in clips),
    )
    mfa_like = SimpleNamespace(MFA_ALIGNED=True, clips=lambda _raw, _languages: iter(many[40:]))
    monkeypatch.setitem(index.SOURCES, "swc", swc_like)
    monkeypatch.setitem(index.SOURCES, "mfa", mfa_like)
    run_index(dataclasses.replace(SLICE, sources=("swc", "mfa"), languages=None))
    assert _read(data_dir, "swc").height == int(SPEAKER_CAP_HOURS)
    assert _read(data_dir, "mfa").height == 40
    # The manifest names the cap of a source that was capped here, and none for one that `plan` caps.
    assert _manifest(data_dir)["speaker_cap_hours"] == SPEAKER_CAP_HOURS
    assert _manifest(data_dir, "mfa")["speaker_cap_hours"] is None


def test_run_index_names_a_source_without_adapter(data_dir):
    with pytest.raises(ValueError, match="no index adapter for source 'simsamu'"):
        run_index(dataclasses.replace(SLICE, sources=("simsamu",)))


def test_run_index_asks_the_adapter_for_the_configured_languages_only(data_dir, monkeypatch):
    asked = []
    monkeypatch.setitem(
        index.SOURCES,
        "swc",
        SimpleNamespace(MFA_ALIGNED=True, clips=lambda _raw, languages: asked.append(languages) or iter(())),
    )
    run_index(SLICE)
    run_index(dataclasses.replace(SLICE, languages=None))
    assert asked == [{"de"}, None]


def test_run_index_counts_speech_seconds_and_drops_clips_without_any(caplog):
    hour_ms = 3_600_000
    clips = [clip(id=f"c{i}", speaker="s", language="de", duration_s=1.0) for i in range(5)]
    # Rank order c2, c4, c1, c3, c0: 3 h, 6 h, none (dropped), then 9 h passes the 8 h cap.
    assert SPEAKER_CAP_HOURS == 8.0
    speech = {
        "c2": [(0, 3 * hour_ms)],
        "c4": [(0, 3 * hour_ms)],
        "c1": [],
        "c3": [(0, 3 * hour_ms)],
        "c0": [(0, hour_ms)],
    }
    fake = SimpleNamespace(
        MFA_ALIGNED=False,
        clips=lambda _raw, _languages: iter(clips),
        timings=lambda _raw, cs: (Timing(c.clip_id, "word", speech[c.clip_id], [], None, "t") for c in cs),
    )
    with caplog.at_level("INFO", logger=index.log.name):
        kept, speech_s, dropped, _ = index._index_source("swc", cast(ModuleType, fake), None)
    assert {c.clip_id for c in kept} == {"c2", "c4"}
    assert dropped == {"no_aligned_word": 1, "over_cap": 2}
    assert speech_s is not None
    assert speech_s["c2"] == 3 * 3600
    assert "dropped {'no_aligned_word': 1, 'over_cap': 2}" in caplog.text


def test_run_index_reserves_per_source_and_for_all_languages_of_a_split(data_dir, monkeypatch):
    def source(name):
        clips = [
            clip(id=f"{lang}{i}", speaker=f"s{i}", language=lang, source=name)
            for lang in ("en", "de")
            for i in range(20)
        ]
        return SimpleNamespace(MFA_ALIGNED=True, clips=lambda _raw, _languages: iter(clips))

    monkeypatch.setitem(index.SOURCES, "swc", source("swc"))
    monkeypatch.setitem(index.SOURCES, "other", source("other"))
    run_index(dataclasses.replace(SLICE, sources=("swc", "other"), languages=None))
    for name in ("swc", "other"):
        df = _read(data_dir, name)
        picked = reserve_speakers(
            [clip(speaker=r["speaker"], language=r["language"]) for r in df.iter_rows(named=True)]
        )
        speakers = {speaker for _, _, speaker in picked}
        assert 1 <= len(speakers) <= 2
        # Both languages of a reserved speaker are reserved, and nobody else is.
        assert set(df.filter(pl.col("reserved"))["speaker"]) == speakers
        assert df.filter(pl.col("speaker").is_in(speakers))["reserved"].all()


def test_run_index_writes_a_stage_manifest(data_dir):
    run_index(dataclasses.replace(SLICE, languages=None))
    swc_m = _manifest(data_dir)
    assert (swc_m["stage"], swc_m["config"], swc_m["source"], swc_m["languages"]) == (
        "index",
        "openvad-slice",
        "swc",
        None,
    )
    assert swc_m["config_sha256"] == config_hash(dataclasses.replace(SLICE, languages=None))
    assert swc_m["clips"] == 5
    assert sum(v["clips"] for v in swc_m["by_split"].values()) == 5
    assert set(swc_m["by_language"]) == {"en", "de", "nl"}
    assert swc_m["dropped"] == {"no_aligned_word": 0, "over_cap": 0}
    assert swc_m["speaker_cap_hours"] == SPEAKER_CAP_HOURS
    # Five articles of 2.0 s with 600 ms of aligned words each.
    assert swc_m["hours"] == pytest.approx(5 * 2.0 / 3600, abs=1e-3)
    assert swc_m["speech_hours"] == pytest.approx(5 * 0.6 / 3600, abs=1e-3)
    assert (
        swc_m["raw_tree_sha256"] == json.loads((data_dir / "datasets/raw/swc/manifest.json").read_text())["tree_sha256"]
    )


def test_run_index_lists_the_8_khz_swc_parts_it_leaves_out_in_the_manifest(data_dir):
    add_article(data_dir / "datasets/raw/swc", "english", "Low", "Alice", rate=8000)
    run_index(dataclasses.replace(SLICE, languages=None))
    assert "english/Low" not in set(_read(data_dir)["clip_id"])
    swc_m = _manifest(data_dir)
    assert swc_m["adapter"] == {"eight_khz": ["english/Low"], "readerless": {"articles": 0, "hours": 0.0}}
    assert swc_m["clips"] == 5


def test_run_index_leaves_out_the_swc_articles_without_a_reader_and_counts_them_in_the_manifest(data_dir):
    # Two articles of 0.001 h and 0.002 h of aligned speech (words of 3.6 s), in two languages.
    add_article(data_dir / "datasets/raw/swc", "english", "Anon", None, words=[(0, 3600)])
    add_article(data_dir / "datasets/raw/swc", "german", "Anon2", "", words=[(0, 3600), (5000, 8600)])
    run_index(dataclasses.replace(SLICE, languages=None))
    assert {"english/Anon", "german/Anon2"}.isdisjoint(_read(data_dir)["clip_id"])
    swc_m = _manifest(data_dir)
    assert swc_m["adapter"]["readerless"] == {"articles": 2, "hours": pytest.approx(0.003)}
    assert swc_m["clips"] == 5


def test_the_stage_runs_a_named_configuration_and_requires_one(data_dir):
    index.main(["--config", "slice"])
    assert set(_read(data_dir)["language"]) == {"de"}
    with pytest.raises(SystemExit):
        index.main([])


def test_every_adapter_is_registered_under_its_raw_folder_and_says_whether_mfa_labels_it():
    assert set(index.SOURCES) == {
        "swc",
        "common-voice",
        "mls",
        "fleurs",
        "voxpopuli",
        "speech-commands",
        "ami",
        "callhome",
        "voices",
        "librivad",
        "librivad-small",
    }
    for name, module in index.SOURCES.items():
        assert name == module.SOURCE
        assert isinstance(module.MFA_ALIGNED, bool)
        assert module.CUTTING in (None, "cut_long", "split_over")
        assert callable(module.clips)
        assert hasattr(module, "timings") == (not module.MFA_ALIGNED or name == "speech-commands")
    assert {n: m.CUTTING for n, m in index.SOURCES.items() if m.CUTTING} == {
        "swc": "cut_long",
        "mls": "cut_long",
        "voxpopuli": "split_over",
        "ami": "split_over",
        "callhome": "split_over",
    }


@pytest.mark.parametrize("name", ["ami", "voxpopuli", "callhome", "speech-commands", "voices", "librivad"])
def test_a_source_that_is_not_augmented_reserves_no_speaker(name):
    assert index.SOURCES[name].RESERVES_SPEAKERS is False


def test_a_raw_tree_without_a_digest_stops_index_before_any_source_is_indexed(data_dir, monkeypatch):
    # Every requested source's raw digest is read before the first source is indexed.
    (data_dir / "datasets/raw/mls").mkdir()
    (data_dir / "datasets/raw/mls/manifest.json").write_text(json.dumps({"files": 0, "bytes": 0}))
    monkeypatch.setattr(index, "_index_source", lambda *a: pytest.fail("indexed before every digest was read"))
    with pytest.raises(ValueError, match=r"mls/manifest\.json has no tree_sha256"):
        run_index(dataclasses.replace(SLICE, sources=("swc", "mls")))
    assert not list((data_dir / "datasets/processed/work/openvad-slice/index").glob("*"))


def test_a_source_without_a_raw_manifest_yet_is_indexed_with_a_null_digest_and_a_warning(data_dir, caplog):
    (data_dir / "datasets/raw/swc/manifest.json").unlink()
    with caplog.at_level("WARNING", logger=index.log.name):
        run_index(SLICE)
    assert _manifest(data_dir)["raw_tree_sha256"] is None
    assert "no manifest.json yet" in caplog.text
    assert _read(data_dir).height > 0


def test_a_failing_manifest_leaves_no_index_file_behind(data_dir, monkeypatch):
    monkeypatch.setattr(index, "_source_manifest", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        run_index(SLICE)
    assert not list((data_dir / "datasets/processed/work").glob("**/*.parquet"))


def test_what_a_reporting_adapter_left_out_is_in_the_manifest(data_dir, monkeypatch):
    def clips(_raw, _languages, report):
        report["duplicates_removed"] = 3
        return iter([clip(id="a", language="de", source="swc")])

    monkeypatch.setitem(index.SOURCES, "swc", SimpleNamespace(MFA_ALIGNED=True, REPORTS=True, clips=clips))
    run_index(SLICE)
    assert _manifest(data_dir)["adapter"] == {"duplicates_removed": 3}


def _two_fake_sources(monkeypatch):
    for name in ("swc", "other"):
        clips = [clip(id=f"{name}{i}", speaker=f"s{i}", language="de", source=name) for i in range(3)]
        monkeypatch.setitem(
            index.SOURCES, name, SimpleNamespace(MFA_ALIGNED=True, clips=lambda _raw, _languages, c=clips: iter(c))
        )
    return dataclasses.replace(SLICE, sources=("swc", "other"))


def test_index_of_one_source_writes_only_its_table_and_manifest(data_dir, monkeypatch):
    cfg = _two_fake_sources(monkeypatch)
    run_index(cfg, ["other"])
    index_dir = data_dir / "datasets/processed/work/openvad-slice/index"
    assert sorted(p.name for p in index_dir.iterdir()) == ["other.manifest.json", "other.parquet"]
    assert _manifest(data_dir, "other")["source"] == "other"


def test_indexing_a_second_source_leaves_the_first_byte_equal(data_dir, monkeypatch):
    cfg = _two_fake_sources(monkeypatch)
    index_dir = data_dir / "datasets/processed/work/openvad-slice/index"
    run_index(cfg, ["swc"])
    before = [(index_dir / f"swc{ext}").read_bytes() for ext in (".parquet", ".manifest.json")]
    run_index(cfg, ["other"])
    assert [(index_dir / f"swc{ext}").read_bytes() for ext in (".parquet", ".manifest.json")] == before


def test_indexing_no_source_names_indexes_every_source_of_the_config(data_dir, monkeypatch):
    run_index(_two_fake_sources(monkeypatch))
    index_dir = data_dir / "datasets/processed/work/openvad-slice/index"
    assert sorted(p.name for p in index_dir.iterdir()) == [
        "other.manifest.json",
        "other.parquet",
        "swc.manifest.json",
        "swc.parquet",
    ]


def test_a_source_the_config_does_not_have_is_refused_before_anything_is_written(data_dir, monkeypatch):
    cfg = _two_fake_sources(monkeypatch)
    with pytest.raises(ValueError, match="no source 'ami'"):
        run_index(cfg, ["swc", "ami"])
    assert not (data_dir / "datasets/processed/work/openvad-slice/index").exists()


def test_the_stage_takes_a_repeatable_source_flag(data_dir, monkeypatch):
    _two_fake_sources(monkeypatch)
    monkeypatch.setitem(index.CONFIGS, "slice", dataclasses.replace(SLICE, sources=("swc", "other")))
    index.main(["--config", "slice", "--source", "other", "--source", "swc"])
    assert sorted(p.name for p in (data_dir / "datasets/processed/work/openvad-slice/index").iterdir()) == [
        "other.manifest.json",
        "other.parquet",
        "swc.manifest.json",
        "swc.parquet",
    ]


def test_a_second_run_of_a_source_is_refused_while_another_source_still_indexes(data_dir, monkeypatch):
    cfg = _two_fake_sources(monkeypatch)
    (data_dir / "cache").mkdir()
    held = take_share_lock("index-openvad-slice-swc")
    with pytest.raises(SystemExit, match="held by host"):
        run_index(cfg, ["swc"])
    run_index(cfg, ["other"])
    assert (data_dir / "datasets/processed/work/openvad-slice/index/other.parquet").is_file()
    assert held.is_file()  # the refused run did not release the other run's lock


def test_a_source_lock_is_released_after_a_run_and_after_a_failure(data_dir, monkeypatch):
    cfg = _two_fake_sources(monkeypatch)
    lock = data_dir / "cache/index-openvad-slice-swc.fetching"
    run_index(cfg, ["swc"])
    assert not lock.exists()
    monkeypatch.setattr(index, "_source_manifest", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        run_index(cfg, ["swc"])
    assert not lock.exists()


@pytest.fixture
def as_is_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path))
    make_callhome_tree(tmp_path / "datasets/raw/callhome")
    make_librivad_tree(tmp_path / "datasets/raw/librivad")
    return tmp_path


AS_IS_CONFIG = dataclasses.replace(SLICE, name="as-is-test", languages=None, max_samples=None)


def test_a_slice_of_languages_gives_every_callhome_clip_the_same_split_in_the_index(as_is_dir):
    full = dataclasses.replace(AS_IS_CONFIG, sources=("callhome",))
    run_index(full)
    first = asyncio.run(read_parquet(work_dir(full) / "index/callhome.parquet"))
    run_index(dataclasses.replace(full, languages=("de",)))
    german = asyncio.run(read_parquet(work_dir(full) / "index/callhome.parquet"))
    assert set(german["language"]) == {"de"}
    splits = dict(zip(first["clip_id"], first["split"], strict=True))
    assert all(splits[c] == s for c, s in zip(german["clip_id"], german["split"], strict=True))


def test_the_index_manifest_records_what_the_as_is_adapters_dropped(as_is_dir):
    cfg = dataclasses.replace(AS_IS_CONFIG, sources=("librivad",))
    run_index(cfg)
    manifest = json.loads((work_dir(cfg) / "index/librivad.manifest.json").read_text())
    assert manifest["adapter"] == {
        "label_length_mismatch": {"test": 4, "train": 4, "validation": 4},
        "label_one_sample_short": {},
    }
