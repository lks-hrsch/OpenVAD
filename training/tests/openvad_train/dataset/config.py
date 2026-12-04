# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import argparse
import dataclasses

import pytest

from openvad_train.dataset import config
from openvad_train.dataset.config import (
    ALIGN_SPEAKER_CAP_HOURS,
    CONFIGS,
    FULL,
    HELD_OUT,
    HELD_OUT_PAIRS,
    OWNER_BAR,
    SLICE,
    SPEAKER_CAP_HOURS,
    TIER_SOURCES,
    TIERS,
    TIERS_ORDER,
    QualityBar,
    add_source_argument,
    config_hash,
    dataset_root,
    resolve_sources,
    work_dir,
)


def test_full_condition_shares_sum_to_one():
    assert sum(FULL.condition_shares.values()) == pytest.approx(1.0)


def test_full_codec_shares_sum_to_one():
    assert sum(FULL.codec_shares.values()) == pytest.approx(1.0)
    assert set(FULL.codec_bitrate_kbps) == set(FULL.codec_shares) - {"none"}


def test_the_full_build_is_35_percent_narrowband():
    # `p_narrow` is the one spec scalar the config hash leaves out, so the golden hash cannot pin it.
    assert FULL.p_narrow == 0.35


def test_slice_is_swc_german_demand_with_every_codec():
    assert (SLICE.sources, SLICE.noise, SLICE.languages) == (("swc",), ("demand",), ("de",))
    assert (SLICE.max_samples, FULL.max_samples) == (500, None)
    assert SLICE.codec_shares == FULL.codec_shares
    assert SLICE.codec_bitrate_kbps == FULL.codec_bitrate_kbps
    assert sum(SLICE.condition_shares.values()) == pytest.approx(1.0)


def test_slice_has_the_full_chain_and_the_transients():
    chain = ("room_p", "handset_p", "agc_p", "clip_p", "suppression_p", "transient_p")
    assert [getattr(SLICE, p) for p in chain] == [getattr(FULL, p) for p in chain]
    assert SLICE.transient_p == 0.3


def test_dataset_root_follows_data_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path))
    assert dataset_root(FULL) == tmp_path / "datasets/processed/openvad-v1"


def test_work_dir_is_per_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path))
    assert work_dir(FULL) == tmp_path / "datasets/processed/work/openvad-v1"
    assert work_dir(SLICE) == tmp_path / "datasets/processed/work/openvad-slice"


def test_the_configurations_are_the_slice_and_the_full_build():
    assert CONFIGS == {"slice": SLICE, "full": FULL}


def test_no_source_means_every_source_in_config_order():
    assert resolve_sources(FULL, None) == FULL.sources


def test_named_sources_keep_the_config_order():
    assert resolve_sources(FULL, ["ami", "common-voice"]) == ("common-voice", "ami")


@pytest.mark.parametrize(
    ("names", "message"), [(["nope"], "has no source 'nope'"), (["ami", "ami"], "repeated source")]
)
def test_an_unknown_or_repeated_source_is_refused(names, message):
    with pytest.raises(ValueError, match=message):
        resolve_sources(FULL, names)


# FULL without its owner holds, so the hash tests below start from a build with nothing held.
OPEN = dataclasses.replace(FULL, held_out={}, held_out_pairs={})


# Published manifests persist this hash, so a change must be deliberate: the owner decides it, and the pin moves with
# the commit that changes a hashed field.
GOLDEN_FULL_HASH = "ddb76c7e9e5ea68ad76ce2cf58a3db04b4b6445314ee0b04755905c6c69bec69"


def test_the_config_hash_of_the_full_build_is_pinned():
    assert config_hash(FULL) == GOLDEN_FULL_HASH


def test_the_speaker_cap_moves_the_config_hash(monkeypatch):
    monkeypatch.setattr(config, "SPEAKER_CAP_HOURS", 30.0)
    assert config_hash(FULL) != GOLDEN_FULL_HASH


def test_the_spare_talker_count_moves_the_config_hash(monkeypatch):
    # It decides which reads a silent talker falls back to, so a plan or a shard of another count must not pass.
    monkeypatch.setattr(config, "TALKER_SPARES", 0)
    assert config_hash(FULL) != GOLDEN_FULL_HASH


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("RESPLIT_SHARES", {"train": 0.7, "validation": 0.15, "test": 0.15}),
        ("TIERS", ("small",)),
        ("TIER_TRAIN_SAMPLE_HOURS", {"small": 2.0, "medium": 20.0}),
        ("TIER_EVAL_DIVISOR", 4),
        ("TIER_MIN_KEPT_HOURS", 5.0),
        ("TIER_SOURCES", {"en": ("librivad", "callhome")}),
    ],
)
def test_every_tier_constant_moves_the_config_hash(monkeypatch, name, value):
    monkeypatch.setattr(config, name, value)
    assert config_hash(FULL) != GOLDEN_FULL_HASH


def test_the_tiers_are_small_and_medium_and_big_has_every_row():
    # The other tier constants move the config hash, so the golden hash pins their values; the order is not hashed.
    assert (TIERS, TIERS_ORDER) == (("small", "medium"), ("small", "medium", "big"))


def test_english_tiers_take_librivad_medium_only_and_librivad_small_is_no_source_of_a_build():
    assert TIER_SOURCES == {"en": ("librivad",)}
    assert "librivad" in FULL.sources
    assert all("librivad-small" not in cfg.sources for cfg in CONFIGS.values())


def test_align_sends_at_least_what_the_speaker_cap_keeps():
    # The full align ran at 30 h and `plan` keeps the first cap hours of what survives, so the tables stay a superset.
    assert ALIGN_SPEAKER_CAP_HOURS >= SPEAKER_CAP_HOURS


def test_the_quality_bar_moves_the_config_hash_by_its_threshold():
    bar = QualityBar(max_failure_rate=0.05)
    hashes = {config_hash(dataclasses.replace(FULL, quality_bar=b)) for b in (None, bar, QualityBar(0.06))}
    assert len(hashes) == 3
    assert config_hash(dataclasses.replace(FULL, quality_bar=QualityBar(0.05))) == config_hash(
        dataclasses.replace(FULL, quality_bar=bar)
    )


def test_a_bar_with_an_unset_threshold_is_refused():
    with pytest.raises(ValueError, match="max_failure_rate is unset"):
        QualityBar(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_failure_rate is unset"):
        QualityBar(max_failure_rate=None)  # type: ignore[arg-type]
    assert QualityBar(0.0).max_failure_rate == 0.0  # zero is a threshold, not an unset one


def test_the_bar_has_no_drop_share_threshold():
    # Owner ruling 2026-11-21: only the failure rate judges a language; no drop-share bar exists.
    with pytest.raises(TypeError):
        QualityBar(0.05, 0.25)  # type: ignore[call-arg]
    assert not hasattr(OWNER_BAR, "max_drop_share")
    assert set(OWNER_BAR.thresholds()) == {"max_failure_rate"}


def test_the_full_configuration_carries_the_owners_bar_and_the_slice_none():
    # The 1% bar (owner, 2026-11-27).
    assert OWNER_BAR.max_failure_rate == 0.01
    assert FULL.quality_bar is not None
    assert FULL.quality_bar.thresholds() == {"max_failure_rate": 0.01}
    assert FULL.quality_bar.passes(0.01)  # inclusive
    assert not FULL.quality_bar.passes(0.0101)
    assert SLICE.quality_bar is None
    # The bar counts in the hash: without it the full build would hash as before the owner's decision.
    assert config_hash(FULL) != config_hash(dataclasses.replace(FULL, quality_bar=None))


def test_only_the_full_build_holds_anything_out():
    # Owner, 2026-11-21: Abkhaz leaves every source, and six pairs leave their source only (a failure rate over the
    # bar).
    assert set(HELD_OUT) == {"ab"}
    assert set(HELD_OUT_PAIRS) == {
        "voxpopuli/it",
        "fleurs/bg",
        "fleurs/bn",
        "fleurs/cy",
        "fleurs/hu",
        "fleurs/yue",
    }
    assert (FULL.held_out, FULL.held_out_pairs) == (HELD_OUT, HELD_OUT_PAIRS)
    assert (SLICE.held_out, SLICE.held_out_pairs) == ({}, {})


def test_every_hold_names_its_reason_and_a_pair_its_figure():
    assert all(reason for reason in [*HELD_OUT.values(), *HELD_OUT_PAIRS.values()])
    # Abkhaz is a pure owner ruling: its failure rate passes the bar, and no drop share is cited.
    assert "owner ruling of 2026-11-21" in HELD_OUT["ab"]
    assert "drop share" not in HELD_OUT["ab"]
    assert all("over the 1% bar on a calibration sample (2026-11-21)" in r for r in HELD_OUT_PAIRS.values())
    figures = {"voxpopuli/it": "10.64%", "fleurs/bg": "5.19%", "fleurs/bn": "6.69%"}
    figures |= {"fleurs/cy": "11.97%", "fleurs/hu": "17.32%", "fleurs/yue": "5.67%"}
    assert {pair: figure in HELD_OUT_PAIRS[pair] for pair, figure in figures.items()} == dict.fromkeys(figures, True)


def test_every_held_pair_names_a_source_of_the_full_build():
    # A misspelt source would hold nothing, and the config accepts it: the list is checked here.
    assert {pair.partition("/")[0] for pair in HELD_OUT_PAIRS} <= set(FULL.sources)


def test_a_pair_is_held_for_its_source_only_and_a_language_hold_for_every_source():
    cfg = dataclasses.replace(
        FULL, held_out={"ab": "all sources"}, held_out_pairs={"fleurs/bg": "pair", "common-voice/zh-TW": "dash"}
    )
    assert cfg.held_for("fleurs") == {"ab": "all sources", "bg": "pair"}
    assert cfg.held_for("common-voice") == {"ab": "all sources", "zh-TW": "dash"}
    assert cfg.held_for("mls") == {"ab": "all sources"}
    assert dataclasses.replace(cfg, held_out={"bg": "language"}).held_for("fleurs")["bg"] == "language"


def test_a_pair_hold_is_keyed_by_source_and_language():
    for key in ("bg", "/bg", "fleurs/"):
        with pytest.raises(ValueError, match="source/language"):
            dataclasses.replace(FULL, held_out_pairs={key: "reason"})


def test_the_hash_names_the_held_out_languages_and_ignores_the_wording_of_their_reasons():
    held = dataclasses.replace(OPEN, held_out={"ca": "owner hold"})
    assert config_hash(dataclasses.replace(OPEN, held_out={"ca": "reworded"})) == config_hash(held)
    assert config_hash(dataclasses.replace(OPEN, held_out={"it": "owner hold"})) != config_hash(held)
    assert config_hash(held) != config_hash(OPEN)
    assert config_hash(OPEN) == config_hash(dataclasses.replace(OPEN, held_out={}))


def test_the_hash_names_the_held_out_pairs_and_ignores_the_wording_of_their_reasons():
    held = dataclasses.replace(OPEN, held_out_pairs={"fleurs/bg": "over the bar"})
    assert config_hash(dataclasses.replace(OPEN, held_out_pairs={"fleurs/bg": "reworded"})) == config_hash(held)
    assert config_hash(dataclasses.replace(OPEN, held_out_pairs={"mls/bg": "over the bar"})) != config_hash(held)
    assert config_hash(held) != config_hash(OPEN)
    assert config_hash(OPEN) == config_hash(dataclasses.replace(OPEN, held_out_pairs={}))
    # A pair is not a language hold: the same code held for one source moves the hash differently from all of them.
    assert config_hash(held) != config_hash(dataclasses.replace(OPEN, held_out={"bg": "over the bar"}))


def test_the_release_hash_moves_the_config_hash_and_an_absent_one_leaves_it_as_it_was():
    assert SLICE.alignment_release is None
    pinned = dataclasses.replace(FULL, alignment_release="a" * 64)
    assert config_hash(pinned) != config_hash(FULL)
    assert config_hash(dataclasses.replace(FULL, alignment_release="b" * 64)) != config_hash(pinned)
    assert config_hash(dataclasses.replace(pinned, alignment_release=None)) == GOLDEN_FULL_HASH


def test_the_source_argument_repeats_and_defaults_to_none():
    parser = argparse.ArgumentParser()
    add_source_argument(parser)
    assert parser.parse_args([]).source is None
    assert parser.parse_args(["--source", "ami", "--source", "swc"]).source == ["ami", "swc"]


def test_a_bare_string_is_not_a_list_of_sources():
    with pytest.raises(TypeError, match="not the string"):
        resolve_sources(FULL, "ami")


def _changed(value):
    if value is None:
        return ("x",)
    if isinstance(value, tuple):
        return (*value, value[-1])
    if isinstance(value, dict):
        return {**value, "x": 0}
    return value + "x" if isinstance(value, str) else value + 1


def test_the_config_hash_moves_with_every_field_but_the_excluded_ones():
    excluded = {"name", "sources", "max_samples", "p_narrow", "flac_mb_per_hour"}
    for f in dataclasses.fields(FULL):
        value = QualityBar(0.06) if f.name == "quality_bar" else _changed(getattr(FULL, f.name))
        if f.name == "held_out_pairs":
            value = {**FULL.held_out_pairs, "x/y": "reason"}  # a pair is keyed by source and language
        moved = config_hash(dataclasses.replace(FULL, **{f.name: value})) != config_hash(FULL)
        assert moved == (f.name not in excluded), f.name
