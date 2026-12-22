# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import asyncio
import dataclasses
import hashlib
import json
import os
import re
import shutil
from collections import Counter
from itertools import chain, pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from as_is_support import (
    make_ami_tree,
    make_callhome_tree,
    make_librivad_tree,
    make_voices_tree,
)
from demand_support import make_demand_tree
from index_support import make_resplit_build, patch_adapters, shared_speaker, speaker_clip, write_index
from mfa_source_support import make_sc_tree
from noise_support import make_musan_tree, make_wham_tree, talker
from openvad_train.dataset import align, index, provenance, release, verify
from openvad_train.dataset import plan as plan_module
from openvad_train.dataset import tiers as tiers_module
from openvad_train.dataset.channel import RirPool
from openvad_train.dataset.config import (
    DEMAND_CATEGORIES,
    FULL,
    SLICE,
    SPEAKER_CAP_HOURS,
    BuildConfig,
    QualityBar,
    config_hash,
    work_dir,
)
from openvad_train.dataset.cutting import Chunk
from openvad_train.dataset.index import run_index
from openvad_train.dataset.labels import rasterise
from openvad_train.dataset.noise import (
    DEMAND_SCENE_SPLIT,
    NoisePool,
    TalkerPool,
    demand_scenes,
    musan_noise_categories,
)
from openvad_train.dataset.parquet_io import read_parquet, write_parquet
from openvad_train.dataset.plan import assign_shards, clip_rows, draw_sample, run_plan
from openvad_train.dataset.provenance import ProvenanceError
from openvad_train.dataset.resplit import moves_digest
from openvad_train.dataset.schema import Clip, Split, Timing, rank, sample_seed
from openvad_train.raw import data_dir, file_hash, take_share_lock
from rir_support import make_rir_tree, room_of
from swc_support import add_article, make_swc_tree
from synthetic_support import words


SPEC_COLUMNS = [
    "sample_id",
    "audio_filepath",
    "audio_format",
    "byte_offset",
    "byte_length",
    "offset",
    "duration",
    "row_in_file",
    "labels",
    "band",
    "in_small",
    "in_medium",
    "rank",
    "source",
    "language",
    "speaker",
    "licence",
    "treatment",
    "speech_ratio",
    "condition",
    "noise_source_ids",
    "noise_offsets",
    "snr_db",
    "tir_db",
    "baseline_snr_db",
    "rir_id",
    "handset",
    "agc",
    "clip_drive_db",
    "suppression",
    "codec",
    "bitrate",
    "codec_delay_ms",
    "transients",
    "gap_ms",
    "dither_dbfs",
    "segments",
    "aligner",
    "seed",
]


def read_plan(cfg) -> pl.DataFrame:
    """The per-source plan files of `cfg` as one frame in rank order."""
    paths = sorted((work_dir(cfg) / "plan").glob("*.parquet"))
    return pl.concat([asyncio.run(read_parquet(p)) for p in paths]).sort("rank")


def clip(id="c", source="common-voice", split: Split = "train", duration_s=2.0, offset_s=0.0, reserved=False) -> Clip:
    path = f"datasets/raw/{source}/{id}.ogg"
    return Clip(id, source, "de", "s", split, path, offset_s, duration_s, "CC0", None, reserved)


def timing(id="c", speech=((100, 1750),), mask=()) -> Timing:
    return Timing(id, "word", list(speech), list(mask), None, "t")


def rows_of(cfg, n=2000, **clip_args):
    return [draw_sample(clip(f"c{i}", **clip_args), timing(f"c{i}"), cfg) for i in range(n)]


def share(rows, column, value) -> float:
    return sum(r[column] == value for r in rows) / len(rows)


def share_set(rows, column) -> float:
    return sum(r[column] is not None for r in rows) / len(rows)


def test_plan_is_independent_of_other_clips():
    a = draw_sample(clip("x"), timing("x"), SLICE)
    [draw_sample(clip(f"y{i}"), timing(f"y{i}"), SLICE) for i in range(10)]
    assert draw_sample(clip("x"), timing("x"), SLICE) == a


def test_condition_shares_converge():
    rows = rows_of(FULL, 20000)
    assert share(rows, "condition", "clean") == pytest.approx(0.15, abs=0.01)
    assert share(rows, "condition", "competing") == pytest.approx(0.15, abs=0.01)
    assert share(rows, "condition", "office") == pytest.approx(0.7 / 9, abs=0.01)


def test_snr_only_from_grid():
    rows = rows_of(FULL)
    assert {r["snr_db"] for r in rows if r["snr_db"] is not None} == {-5, 0, 5, 10, 15, 20}


def test_clean_padding_is_dither_in_range():
    clean = [r for r in rows_of(FULL) if r["condition"] == "clean"]
    assert clean
    assert all(-90 <= r["dither_dbfs"] <= -70 and r["snr_db"] is None for r in clean)


def test_noisy_rows_have_an_snr_and_no_dither():
    noisy = [r for r in rows_of(SLICE) if r["condition"] != "clean"]
    assert noisy
    assert all(r["snr_db"] is not None and r["dither_dbfs"] is None for r in noisy)


def test_row_has_every_spec_column_and_the_plan_columns():
    row = draw_sample(clip(), timing(), SLICE)
    assert set(row) >= {*SPEC_COLUMNS, "split", "speech_offset_n", "total_n", "speech_ms", "mask_ms", "shard"}


def test_ids_and_seed_come_from_the_sample_id():
    row = draw_sample(clip("x"), timing("x"), SLICE)
    assert row["sample_id"] == "common-voice/x"
    assert row["rank"] == rank("common-voice/x")
    assert row["seed"] == sample_seed(SLICE.global_seed, SLICE.plan_version, "common-voice/x")


def test_another_plan_version_changes_the_draws():
    rows = rows_of(SLICE, 50)
    moved = rows_of(dataclasses.replace(SLICE, plan_version="v3"), 50)
    assert [r["speech_offset_n"] for r in rows] != [r["speech_offset_n"] for r in moved]


def test_clean_foreground_is_a_constructed_row_with_null_pointers():
    row = draw_sample(clip(split="test"), timing(), SLICE)
    assert row["treatment"] == "augmented"
    assert row["audio_format"] == "flac_tar"
    assert row["audio_filepath"] is None
    assert row["byte_offset"] is None
    assert row["byte_length"] is None
    assert row["offset"] == 0.0
    assert row["duration"] == row["total_n"] / 16000
    assert row["source_path"] == "datasets/raw/common-voice/c.ogg"
    assert row["split"] == "test"
    assert row["gap_ms"] == SLICE.gap_ms
    assert row["aligner"] == "t"


def test_padding_reaches_a_third_speech_and_the_speech_fits_at_a_whole_millisecond():
    rows = rows_of(SLICE, 300)
    assert all(r["total_n"] == 5 * 16000 and r["source_n"] == 2 * 16000 for r in rows)
    assert all(0 <= r["speech_offset_n"] <= 3 * 16000 and r["speech_offset_n"] % 16 == 0 for r in rows)
    assert max(r["speech_offset_n"] for r in rows) > 2 * 16000
    assert rows[0]["speech_ratio"] == pytest.approx(0.33)
    assert rows[0]["speech_ms"] == [(100, 1750)]


def test_natural_clip_edges_count_towards_the_padding_and_a_long_clip_is_not_shortened():
    row = draw_sample(clip(duration_s=8.0), timing(), SLICE)
    assert row["total_n"] == row["source_n"] == 8 * 16000
    assert row["speech_offset_n"] == 0


def test_intervals_past_the_clip_end_are_clipped():
    row = draw_sample(clip(duration_s=1.0), timing(speech=[(500, 1200), (1500, 1600)], mask=[(900, 1100)]), SLICE)
    assert row["speech_ms"] == [(500, 1000)]
    assert row["mask_ms"] == [(900, 1000)]


def test_a_chunk_is_padded_to_10_to_20_seconds_and_rebased():
    c = clip("a", "swc", duration_s=100.0, offset_s=1.0)
    t = timing("a", speech=[(50_000, 51_000)], mask=[(49_950, 50_000), (60_000, 61_000)])
    row = draw_sample(c, t, SLICE, chunk=Chunk(49_900, 51_100))
    assert row["sample_id"] == "swc/a@49900"
    assert row["rank"] == rank("swc/a@49900")
    assert row["speech_ms"] == [(100, 1100)]
    assert row["mask_ms"] == [(50, 100)]
    assert row["source_offset_n"] == 16000 + 49_900 * 16
    assert row["source_n"] == 1200 * 16
    assert row["total_n"] == 10 * 16000


def test_a_chunk_total_follows_its_speech_up_to_20_seconds():
    c = clip("a", "swc", duration_s=100.0)
    middle = draw_sample(c, timing("a", speech=[(0, 4950)]), SLICE, chunk=Chunk(0, 5000))
    full = draw_sample(c, timing("a", speech=[(0, 9000)]), SLICE, chunk=Chunk(0, 9000))
    assert middle["total_n"] == 15 * 16000
    assert full["total_n"] == 20 * 16000


def test_a_chunk_total_never_drops_below_its_span():
    c = clip("a", "swc", duration_s=100.0)
    row = draw_sample(c, timing("a", speech=[(0, 30_000)]), SLICE, chunk=Chunk(0, 30_000))
    assert row["total_n"] == row["source_n"] == 30 * 16000
    assert row["speech_offset_n"] == 0


def test_clip_rows_cuts_only_the_sources_that_cut():
    long = timing("a", speech=words(30))
    swc = clip_rows(clip("a", "swc", duration_s=40.0), long, SLICE)
    assert [r["sample_id"] for r in swc] == ["swc/a@900", "swc/a@11300", "swc/a@21700"]
    voice = clip_rows(clip("a", duration_s=40.0), long, SLICE)
    assert [r["sample_id"] for r in voice] == ["common-voice/a"]


def test_chunks_of_one_clip_draw_independently():
    rows = clip_rows(clip("a", "swc", duration_s=40.0), timing("a", speech=words(30)), SLICE)
    assert len({r["seed"] for r in rows}) == 3


def test_last_chunk_stops_at_the_clip_end():
    row = clip_rows(clip("a", "swc", duration_s=2.05), timing("a", speech=[(1000, 2000)]), SLICE)[0]
    assert row["source_offset_n"] == 900 * 16
    assert row["source_n"] == (2050 - 900) * 16


def test_reserved_clips_never_give_rows():
    assert clip_rows(clip(reserved=True), timing(), SLICE) == []
    assert clip_rows(clip("a", "voxpopuli", reserved=True), timing("a"), SLICE) == []


def test_a_fully_masked_or_speechless_sample_gives_no_row():
    assert clip_rows(clip("a", "swc"), timing("a", speech=[]), SLICE) == []
    assert clip_rows(clip("a"), timing("a", speech=[]), SLICE) == []
    masked = timing("a", speech=[(500, 1500)], mask=[(0, 2000)])
    assert clip_rows(clip("a", "swc"), masked, SLICE) == []
    assert clip_rows(clip("a"), masked, SLICE) == []


def test_a_chunk_under_200_ms_of_speech_gives_no_row_and_is_counted():
    # A long pause cuts both words off into chunks of their own.
    short = timing("a", speech=[(1000, 1199), (30_000, 30_200)])
    counts: Counter = Counter()
    rows = clip_rows(clip("a", "swc", duration_s=40.0), short, SLICE, counts=counts)
    assert [r["sample_id"] for r in rows] == ["swc/a@29900"]
    assert counts == {"short_chunks": 1}


def test_a_short_clip_of_a_source_that_does_not_cut_stays():
    assert len(clip_rows(clip("a"), timing("a", speech=[(500, 600)]), SLICE)) == 1


def test_a_fully_masked_chunk_is_counted_apart():
    masked = timing("a", speech=[(1000, 2000), (30_000, 31_000)], mask=[(0, 3000)])
    counts: Counter = Counter()
    rows = clip_rows(clip("a", "swc", duration_s=40.0), masked, SLICE, counts=counts)
    assert len(rows) == 1
    assert counts == {"masked_chunks": 1}


def test_a_masked_chunk_goes_and_its_neighbour_stays():
    t = timing("a", speech=[(1000, 8000), (10_000, 17_000)], mask=[(9000, 18_000)])
    assert [r["sample_id"] for r in clip_rows(clip("a", "swc", duration_s=30.0), t, SLICE)] == ["swc/a@900"]


def random_clip(
    rng: np.random.Generator, source: str, reserved: bool = False, short: bool = False
) -> tuple[Clip, Timing]:
    """A clip of `source` of random length with random words, long pauses and masks, some past the clip end. A `short`
    one is under 100 ms: the edges of `MIN_CLIP_N` samples, one under and exactly, or a random few.
    """
    if short:
        edge = plan_module.MIN_CLIP_N
        duration_s = [edge - 1, edge, int(rng.integers(16, 1500))][int(rng.integers(3))] / 16000
    else:
        duration_s = float(rng.uniform(0.3, 160.0))
    n = int(rng.integers(0, 120))
    starts = np.cumsum(rng.choice([60, 200, 450, 1500, 25_000], size=n, p=[0.3, 0.3, 0.25, 0.1, 0.05]))
    speech = [(int(a), int(a + rng.integers(40, 900))) for a in starts]
    if short:
        speech = [(int(rng.integers(0, 10)), int(rng.integers(20, 90)))] * int(rng.integers(0, 2))
    mask = [(int(a), int(a + rng.integers(50, 6000))) for a in rng.integers(0, 160_000, rng.integers(0, 4))]
    c = Clip("r", source, "de", "s", "train", "datasets/raw/x/r.wav", 0.0, duration_s, "CC0", None, reserved)
    return c, timing("r", speech, sorted(mask))


def sized(row: dict) -> tuple[str, int, float]:
    return row["sample_id"], row["source_n"], row["duration"]


SIZED_SOURCES = ["common-voice", "swc", "mls", "voices", "voxpopuli", "ami", "callhome"]


@pytest.mark.parametrize("source", SIZED_SOURCES)
def test_the_sizes_pre_pass_measures_what_clip_rows_draws(source):
    rng = np.random.default_rng(rank(source))
    n_rows = n_short = 0
    for i in range(200):
        c, t = random_clip(rng, source, reserved=i % 19 == 0, short=i % 4 == 0)
        rows = [] if plan_module._is_short(c) else clip_rows(c, t, SLICE)
        # As the sizes pre-pass calls it: with the timing only of a clip that is cut or padded by it.
        given = t if plan_module._needs_timing(c) else None
        assert plan_module._clip_samples(c, given, SLICE) == [sized(r) for r in rows]
        n_rows += len(rows)
        n_short += plan_module._is_short(c) and not c.reserved
    assert n_rows > 0
    assert n_short > 10  # the clips under MIN_CLIP_N are left out, and the test meets them


@pytest.mark.parametrize("source", ["common-voice", "voices", "ami"])
def test_a_clip_of_511_samples_has_no_size_and_one_of_512_has_its_own(source):
    speech = timing("r", speech=[(0, 30)])
    under = clip("r", source, duration_s=511 / 16000)
    edge = clip("r", source, duration_s=512 / 16000)
    assert plan_module._is_short(under)
    assert not plan_module._is_short(edge)
    assert plan_module._clip_samples(under, speech, SLICE) == []
    [row] = clip_rows(edge, speech, SLICE)
    assert plan_module._clip_samples(edge, speech, SLICE) == [sized(row)]


@pytest.mark.parametrize(("source", "duration_s"), [("swc", 2.0), ("voxpopuli", 70.0)])
def test_the_sizes_of_a_clip_that_is_padded_or_cut_need_its_timing(source, duration_s):
    with pytest.raises(ValueError, match="need the clip's timing"):
        plan_module._clip_samples(clip("a", source, duration_s=duration_s), None, SLICE)


def test_ablating_g_changes_only_the_gap_column():
    t = timing("a", speech=words(30, gap=150))
    base = clip_rows(clip("a", "swc", duration_s=40.0), t, SLICE)
    other = clip_rows(clip("a", "swc", duration_s=40.0), t, dataclasses.replace(SLICE, gap_ms=100))
    assert len(base) == 3  # no gap is over G, so these are budget splits of one stretch
    assert [r | {"gap_ms": 0} for r in base] == [r | {"gap_ms": 0} for r in other]
    assert other[0]["gap_ms"] == 100


@pytest.fixture
def pool(tmp_path, monkeypatch) -> NoisePool:
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path))
    return NoisePool(make_demand_tree(tmp_path / "datasets/raw/demand"))


@pytest.mark.parametrize("split", ["train", "validation", "test"])
def test_noise_comes_from_a_scene_of_the_split_as_a_relative_path(pool, split):
    rows = [draw_sample(clip(f"c{i}", split=split), timing(f"c{i}"), SLICE, pool) for i in range(200)]
    noisy = [r for r in rows if r["condition"] in DEMAND_CATEGORIES]
    assert noisy
    for r in noisy:
        [path], [offset] = r["noise_source_ids"], r["noise_offsets"]
        assert path.startswith("datasets/raw/demand/")
        assert 0 <= offset < 1600
        assert path.split("/")[-2] in demand_scenes(split)
    assert all(r["noise_source_ids"] == [] for r in rows if r["condition"] == "clean")


def rir_root() -> Path:
    return data_dir() / "datasets/raw/rirs"


@pytest.fixture
def rirs(tmp_path, monkeypatch) -> RirPool:
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path))
    return RirPool(make_rir_tree(tmp_path / "datasets/raw/rirs"))


@pytest.mark.parametrize("split", ["train", "validation", "test"])
def test_a_room_row_carries_a_rir_of_its_split_as_a_relative_path(rirs, split):
    rows = [draw_sample(clip(f"c{i}", split=split), timing(f"c{i}"), FULL, rirs=rirs) for i in range(300)]
    assert {r["rir_id"] is not None for r in rows if r["room"]} == {True}
    assert all(r["rir_id"] is None for r in rows if not r["room"])
    for r in rows:
        if r["room"]:
            assert r["rir_id"].startswith("datasets/raw/rirs/")
            assert room_of(rir_root(), data_dir() / r["rir_id"]) in rirs.rooms(split)


def test_every_slice_row_names_a_rir_that_exists(rirs):
    # Drawn with a RIR pool, as `run_plan` does: a room row without a `rir_id` would be refused by construct_sample.
    rows = []
    for i in range(500):
        row = draw_sample(clip(f"c{i}", "swc", duration_s=10.0), timing(f"c{i}", speech=[(100, 900)]), SLICE, rirs=rirs)
        assert row["room"] == (row["rir_id"] is not None)
        assert row["rir_id"] is None or (data_dir() / row["rir_id"]).is_file()
        rows.append(row)
    assert any(r["room"] for r in rows)


def test_rooms_are_disjoint_between_splits_in_the_plan(rirs):
    rooms = {
        split: {
            room_of(rir_root(), data_dir() / r["rir_id"])
            for i in range(300)
            if (r := draw_sample(clip(f"c{i}", split=split), timing(f"c{i}"), FULL, rirs=rirs))["room"]
        }
        for split in ("train", "validation", "test")
    }
    assert rooms["train"].isdisjoint(rooms["test"])
    assert rooms["train"].isdisjoint(rooms["validation"])
    assert rooms["validation"].isdisjoint(rooms["test"])
    assert all(rooms.values())


def test_the_rir_draw_does_not_move_the_other_draws(rirs):
    with_rirs = draw_sample(clip(), timing(), FULL, rirs=rirs)
    without = draw_sample(clip(), timing(), FULL)
    assert with_rirs | {"rir_id": None} == without


def test_a_row_without_a_room_draws_no_rir(rirs):
    cfg = dataclasses.replace(FULL, room_p=0.0)
    assert {draw_sample(clip(f"c{i}"), timing(f"c{i}"), cfg, rirs=rirs)["rir_id"] for i in range(100)} == {None}


def test_as_is_rows_skip_the_rooms(rirs):
    row = draw_sample(clip("a", "voxpopuli"), timing("a"), FULL, rirs=rirs)
    assert (row["room"], row["rir_id"], row["codec"]) == (False, None, "none")


def test_a_row_with_the_pool_repeats_itself(pool):
    assert draw_sample(clip(), timing(), SLICE, pool) == draw_sample(clip(), timing(), SLICE, pool)


def test_the_pool_does_not_move_the_other_draws(pool):
    with_pool = draw_sample(clip(), timing(), SLICE, pool)
    without = draw_sample(clip(), timing(), SLICE)
    assert with_pool | {"noise_source_ids": [], "noise_offsets": []} == without


def test_chain_probabilities_and_ranges():
    rows = rows_of(FULL, 5000)
    assert share(rows, "room", True) == pytest.approx(0.5, abs=0.03)
    assert share_set(rows, "handset") == pytest.approx(0.7, abs=0.03)
    assert share_set(rows, "agc") == pytest.approx(0.5, abs=0.03)
    assert share_set(rows, "clip_drive_db") == pytest.approx(0.15, abs=0.03)
    assert share_set(rows, "suppression") == pytest.approx(0.3, abs=0.03)
    assert all(r["rir_id"] is None for r in rows)
    for r in rows:
        if h := r["handset"]:
            assert 100 <= h["highpass_hz"] <= 300
            assert 3400 <= h["lowpass_hz"] <= 7000
            assert len(h["peaks"]) == 2
            assert all(
                -6 <= p["gain_db"] <= 6 and h["highpass_hz"] <= p["freq_hz"] <= h["lowpass_hz"] for p in h["peaks"]
            )
        if a := r["agc"]:
            assert -26 <= a["target_dbfs"] <= -16
            assert 5 <= a["attack_ms"] <= 20
            assert 100 <= a["release_ms"] <= 500
        if r["clip_drive_db"] is not None:
            assert 3 <= r["clip_drive_db"] <= 12
    assert {r["suppression"] for r in rows} == {None, "wiener", "spectral_subtraction"}


def test_codec_shares_bitrates_and_bands():
    rows = rows_of(FULL, 5000)
    for codec, expected in FULL.codec_shares.items():
        assert share(rows, "codec", codec) == pytest.approx(expected, abs=0.03)
    assert {r["band"] for r in rows if r["codec"] == "amr_nb"} == {"narrow_leg"}
    assert {r["band"] for r in rows if r["codec"] != "amr_nb"} == {"wide"}
    assert {r["bitrate"] for r in rows if r["codec"] == "none"} == {None}
    assert {r["bitrate"] for r in rows if r["codec"] == "g722"} == {64.0}
    wideband_modes = {6.6, 8.85, 12.65, 14.25, 15.85, 18.25, 19.85, 23.05, 23.85}
    assert {r["bitrate"] for r in rows if r["codec"] == "amr_wb"} == wideband_modes
    assert {r["bitrate"] for r in rows if r["codec"] == "amr_nb"} == {4.75, 5.15, 5.9, 6.7, 7.4, 7.95, 10.2, 12.2}
    assert all(12 <= r["bitrate"] <= 32 for r in rows if r["codec"] == "opus")


def test_an_amr_range_without_a_mode_is_an_error_not_a_uniform_draw():
    cfg = dataclasses.replace(FULL, codec_bitrate_kbps={"amr_nb": (13.0, 14.0)})
    with pytest.raises(ValueError, match="no mode"):
        plan_module._draw_bitrate("amr_nb", cfg, np.random.default_rng(0))


def test_slice_draws_every_codec_the_chain_and_the_transients_but_only_its_conditions():
    rows = rows_of(SLICE, 500)
    assert {r["codec"] for r in rows} == set(FULL.codec_shares)
    assert {r["condition"] for r in rows} == {"clean", *DEMAND_CATEGORIES}
    assert share(rows, "room", True) == pytest.approx(0.5, abs=0.06)
    assert share_set(rows, "handset") == pytest.approx(0.7, abs=0.06)
    assert sum(bool(r["transients"]) for r in rows) / len(rows) == pytest.approx(0.3, abs=0.06)


def test_transients_share_and_ranges():
    rows = rows_of(FULL, 5000)
    assert sum(bool(r["transients"]) for r in rows) / len(rows) == pytest.approx(0.3, abs=0.03)
    events = [e for r in rows for e in r["transients"]]
    assert {e["kind"] for e in events} == {"click", "dtmf"}
    assert all(-18 <= e["peak_db"] <= 0 and 0 <= e["offset_n"] < 5 * 16000 for e in events)


def test_as_is_row_points_into_raw_and_skips_every_draw():
    c = clip("a", "voxpopuli", duration_s=12.5, offset_s=3.0)
    row = draw_sample(c, timing("a", speech=[(0, 1000)]), SLICE)
    assert row["treatment"] == "as_is"
    assert row["audio_format"] == "file"
    assert row["audio_filepath"] == "datasets/raw/voxpopuli/a.ogg"
    assert row["offset"] == 3.0
    assert row["duration"] == 12.5
    assert row["speech_offset_n"] == 0
    assert row["total_n"] == row["source_n"] == 12.5 * 16000
    assert row["speech_ratio"] == pytest.approx(0.08)
    assert row["condition"] == "as_is"
    assert row["codec"] == "none"
    assert row["band"] == "wide"
    assert row["snr_db"] is None
    assert row["dither_dbfs"] is None
    assert row["noise_source_ids"] == []
    assert row["handset"] is None
    assert row["agc"] is None
    assert row["room"] is False
    assert row["transients"] == []


def test_frame_and_turn_labels_are_used_as_they_are_so_their_gap_is_zero():
    frames = Timing("a", "frame", [(300, 1000), (1100, 2700)], [], None, "t")
    turns = Timing("b", "turn", [(300, 1000), (1100, 2700)], [], None, "callhome:turns")
    assert draw_sample(clip("a", "librivad"), frames, SLICE)["gap_ms"] == 0
    assert draw_sample(clip("b", "callhome"), turns, SLICE)["gap_ms"] == 0
    assert draw_sample(clip("a", "ami"), timing("a"), SLICE)["gap_ms"] == SLICE.gap_ms


def test_as_is_row_without_speech_stays():
    assert len(clip_rows(clip("a", "speech-commands"), timing("a", speech=[]), SLICE)) == 1


def test_a_voxpopuli_clip_over_30_s_is_cut_at_gaps_into_samples_of_at_most_30_s():
    c = clip("vp", "voxpopuli", duration_s=70.0, offset_s=100.0)
    t = timing("vp", speech=words(80, length=500, gap=300, first=1000))  # words to 65 s, then 5 s of silence
    rows = clip_rows(c, t, SLICE)
    assert len(rows) >= 3
    assert all(r["treatment"] == "as_is" and r["duration"] <= 30.0 for r in rows)
    spans = sorted((r["offset"], r["offset"] + r["duration"]) for r in rows)
    assert spans[0][0] == 100.0
    assert spans[-1][1] == pytest.approx(170.0)
    assert all(a[1] == pytest.approx(b[0]) for a, b in pairwise(spans))
    # Every cut is in a gap: no word crosses a sample's edge.
    for r in rows:
        assert all(s >= 0 and e <= round(r["duration"] * 1000) for s, e in r["speech_ms"])
    assert sum(len(r["speech_ms"]) for r in rows) == 80
    assert len({r["sample_id"] for r in rows}) == len(rows)
    assert all(r["source_offset_n"] == round(r["offset"] * 16000) for r in rows)
    assert all(r["source_n"] == round(r["duration"] * 16000) for r in rows)


def test_a_long_silence_in_a_cut_clip_is_cut_too_so_no_sample_passes_30_s():
    c = clip("m", "voxpopuli", duration_s=400.0)
    rows = clip_rows(c, timing("m", speech=[(100_000, 101_000), (250_000, 251_000)]), SLICE)
    assert all(r["duration"] <= 30.0 for r in rows)
    assert sum(r["duration"] for r in rows) == pytest.approx(400.0)
    assert sum(len(r["speech_ms"]) for r in rows) == 2


def test_a_voxpopuli_clip_of_30_s_or_less_stays_one_sample():
    rows = clip_rows(clip("vp", "voxpopuli", duration_s=29.0), timing("vp", speech=words(40)), SLICE)
    assert [(r["offset"], r["duration"]) for r in rows] == [(0.0, 29.0)]


def plan_frame(sources: list[str], n: int = 300) -> pl.DataFrame:
    splits: tuple[Split, ...] = ("train", "validation", "test")
    rows = [
        draw_sample(clip(f"c{i}", source, splits[i % 3]), timing(f"c{i}"), SLICE)
        for source in sources
        for i in range(n)
    ]
    return pl.DataFrame(rows, schema=plan_module.PLAN_SCHEMA)


def test_only_augmented_rows_get_shards_in_rank_order():
    planned = assign_shards(plan_frame(sources=["swc", "voxpopuli"]), bytes_per_hour=63e6)
    assert (planned["shard"].is_null() == (planned["treatment"] == "as_is")).all()
    built = planned.filter(pl.col("shard").is_not_null() & (pl.col("split") == "train"))
    assert built.height > 0
    assert built["rank"].to_list() == sorted(built["rank"].to_list())


def test_shards_are_numbered_per_split_and_rise_with_rank():
    # 5 s samples at 3600 MB per hour are 5 MB each: 4 fit in 20 MB.
    planned = assign_shards(plan_frame(sources=["swc"]), bytes_per_hour=3600e6, target_bytes=20_000_000)
    for split in ("train", "validation", "test"):
        shards = planned.filter(pl.col("split") == split)["shard"].to_list()
        assert shards[:5] == [f"swc/{split}/big/00000"] * 4 + [f"swc/{split}/big/00001"]
        assert shards == sorted(shards)
        assert max(Counter(shards).values()) == 4


def test_a_sample_over_the_target_has_its_own_shard_and_numbers_stay_dense():
    planned = assign_shards(plan_frame(sources=["swc"], n=9), bytes_per_hour=3600e6, target_bytes=1)
    for split in ("train", "validation", "test"):
        shards = planned.filter(pl.col("split") == split)["shard"].to_list()
        assert shards == [f"swc/{split}/big/00000", f"swc/{split}/big/00001", f"swc/{split}/big/00002"]


def test_as_is_rows_do_not_fill_a_shard():
    mixed = plan_frame(sources=["swc", "voxpopuli"])
    planned = assign_shards(mixed, bytes_per_hour=3600e6, target_bytes=20_000_000)
    assert max(Counter(planned["shard"].drop_nulls().to_list()).values()) == 4


def test_assign_shards_gives_a_frame_with_the_same_columns():
    frame = plan_frame(sources=["swc"], n=3)
    assert assign_shards(frame, bytes_per_hour=63e6).schema == frame.schema


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path))
    make_swc_tree(tmp_path / "datasets/raw/swc")
    make_demand_tree(tmp_path / "datasets/raw/demand")
    make_rir_tree(tmp_path / "datasets/raw/rirs")
    return tmp_path


CONFIG = dataclasses.replace(SLICE, languages=None)


def plan_of() -> pl.DataFrame:
    return read_plan(CONFIG)


def manifest_of(cfg, source: str) -> dict:
    return json.loads((work_dir(cfg) / f"plan/{source}.manifest.json").read_text())


def test_run_plan_writes_one_row_per_clip_in_rank_order_with_a_manifest(data, capsys):
    run_index(CONFIG)
    run_plan(CONFIG)
    df = plan_of()
    assert df.height == 5
    assert df["sample_id"].to_list() == [s for _, s in sorted((rank(s), s) for s in df["sample_id"].to_list())]
    assert df.schema["rank"] == pl.UInt64
    assert df.schema["seed"] == pl.UInt64
    assert df["shard"].null_count() == 0
    assert df["audio_filepath"].null_count() == 5
    assert (df["source_path"].str.starts_with("datasets/raw/swc/")).all()
    manifest = manifest_of(CONFIG, "swc")
    assert manifest["samples"] == 5
    assert manifest["plan_version"] == "v2"
    assert manifest["speaker_cap_hours"] == SPEAKER_CAP_HOURS
    assert manifest["plan_sha256"] == file_hash(work_dir(CONFIG) / "plan/swc.parquet", "sha256")
    assert (manifest["stage"], manifest["source"], manifest["config_sha256"]) == ("plan", "swc", config_hash(CONFIG))
    assert {k: manifest[k] for k in ("clips", "reserved", "without_sample", "short_chunks", "masked_chunks")} == {
        "clips": 5,
        "reserved": 0,
        "without_sample": 0,
        "short_chunks": 0,
        "masked_chunks": 0,
    }
    first = df.row(0, named=True)
    assert f"swc {first['split']} " in capsys.readouterr().out


def test_the_plan_manifest_records_the_commit_and_the_full_build_needs_a_clean_tree(data, monkeypatch):
    # Review finding 5 and owner Q12: the commit beside the plan; the full build plans only from a clean tree.
    run_index(CONFIG)
    monkeypatch.setattr(provenance, "git_state", lambda _repo: ("abc", True))
    run_plan(CONFIG)
    assert (manifest_of(CONFIG, "swc")["commit"], manifest_of(CONFIG, "swc")["commit_dirty"]) == ("abc", True)
    full = dataclasses.replace(CONFIG, name=FULL.name)
    with pytest.raises(ProvenanceError, match="uncommitted changes"):
        run_plan(full)
    assert not (work_dir(full) / "plan").exists()


def test_the_parquet_schema_names_exactly_the_row_columns():
    assert set(plan_module.PLAN_SCHEMA) == set(draw_sample(clip(), timing(), SLICE))


def test_a_row_read_back_feeds_the_labels(data):
    run_index(CONFIG)
    run_plan(CONFIG)
    row = plan_of().row(0, named=True)
    assert row["speech_ms"][0] == [100, 300]
    labels = rasterise(row["speech_ms"], row["mask_ms"], row["total_n"], row["speech_offset_n"] // 16)
    assert labels.sum() > 0


def test_batching_does_not_change_the_plan(data, monkeypatch):
    run_index(CONFIG)
    run_plan(CONFIG)
    first = plan_of()
    monkeypatch.setattr(plan_module, "_ROWS_PER_FRAME", 2)
    monkeypatch.setattr(plan_module, "_CLIPS_PER_BATCH", 2)
    run_plan(CONFIG)
    assert plan_of().equals(first)


def test_timings_out_of_clip_order_are_refused(data, monkeypatch):
    run_index(CONFIG)
    real = plan_module.SOURCES["swc"]
    backwards = SimpleNamespace(MFA_ALIGNED=False, timings=lambda raw, clips: reversed(list(real.timings(raw, clips))))
    monkeypatch.setitem(plan_module.SOURCES, "swc", backwards)
    with pytest.raises(ValueError, match="clip order"):
        run_plan(CONFIG)


def test_a_rerun_gives_the_same_plan(data):
    run_index(CONFIG)
    run_plan(CONFIG)
    first = plan_of()
    run_plan(CONFIG)
    assert plan_of().equals(first)


def test_noise_rows_on_real_files_name_a_file_in_the_tree(data):
    run_index(CONFIG)
    run_plan(CONFIG)
    for row in plan_of().iter_rows(named=True):
        if row["condition"] == "clean":
            assert row["noise_source_ids"] == []
            continue
        [path] = row["noise_source_ids"]
        assert (data / path).is_file()


def test_run_plan_leaves_reserved_clips_out(data):
    run_index(CONFIG)
    path = data / "datasets/processed/work/openvad-slice/index/swc.parquet"
    frame = asyncio.run(read_parquet(path)).with_columns(reserved=pl.col("clip_id") == "english/Aaa")
    asyncio.run(write_parquet({path: frame.lazy()}))
    run_plan(CONFIG)
    assert plan_of().height == 4
    assert "swc/english/Aaa@0" not in plan_of()["sample_id"].to_list()


def test_max_samples_keeps_the_lowest_ranks_and_redraws_nothing(data):
    run_index(CONFIG)
    run_plan(CONFIG)
    everything = plan_of()
    run_plan(dataclasses.replace(CONFIG, max_samples=2))
    capped = plan_of()
    assert capped.height == 2
    # Shards are assigned after the cap, so compare the drawn columns only.
    assert capped.drop("shard").equals(everything.head(2).drop("shard"))
    manifest = manifest_of(CONFIG, "swc")
    assert (manifest["samples"], manifest["max_samples"]) == (2, 2)
    assert manifest["clips"] == 5  # the clips before the cap


def test_a_condition_whose_noise_set_the_config_lacks_is_refused_before_any_work(data):
    with pytest.raises(ValueError, match="'city' needs 'wham'"):
        run_plan(dataclasses.replace(FULL, noise=("demand", "musan")))
    with pytest.raises(ValueError, match="'office' needs 'demand'"):
        run_plan(dataclasses.replace(SLICE, noise=("wham",), condition_shares={"clean": 0.5, "office": 0.5}))


def test_a_condition_nobody_draws_is_refused_before_any_work(data):
    with pytest.raises(ValueError, match="no draw for condition 'music'"):
        run_plan(dataclasses.replace(SLICE, condition_shares={"clean": 0.5, "music": 0.5}))


@pytest.mark.parametrize("recorded", [30.0, None, "absent", "no manifest"])
def test_a_non_mfa_index_capped_at_another_speaker_cap_is_refused_before_any_work(data, recorded):
    # `index` applies the cap to a non-MFA source and `plan` cannot redo it: an index built at the earlier 30 h cap,
    # one that recorded no cap and one without a manifest must each be built again, not planned as the new cap's.
    run_index(CONFIG)
    manifest = work_dir(CONFIG) / "index/swc.manifest.json"
    if recorded == "no manifest":
        manifest.unlink()
    else:
        content = json.loads(manifest.read_text())
        if recorded == "absent":
            del content["speaker_cap_hours"]
        else:
            content["speaker_cap_hours"] = recorded
        manifest.write_text(json.dumps(content))
    with pytest.raises(ValueError, match=r"index of swc was capped at .* build caps at 8\.0 h: run `dataset index`"):
        run_plan(CONFIG)
    assert not (work_dir(CONFIG) / "plan").exists()


def test_clips_under_512_samples_are_left_out_of_every_source_and_counted_as_their_own_reason(data, monkeypatch):
    # Counted at 16 kHz whatever the clip's rate, as `source_n` is: 511 samples go, 512 stay. An augmented source
    # (mls) and an as-is one (ami) alike, and a reserved clip stays a reserved one.
    cfg = dataclasses.replace(CONFIG, name="short", sources=("mls", "ami"), max_samples=None)
    for name in cfg.sources:
        lengths = {"short": 511 / 16000, "edge": 512 / 16000, "long": 2.0}
        clips = [clip(i, name, "train", duration_s=d) for i, d in lengths.items()]
        clips += [dataclasses.replace(clip("reserved", name, "train", duration_s=100 / 16000), speaker="r")]
        timings = {c.clip_id: timing(c.clip_id, ((0, 32),) if c.duration_s < 1 else ((100, 1750),)) for c in clips}
        monkeypatch.setitem(
            plan_module.SOURCES,
            name,
            SimpleNamespace(MFA_ALIGNED=False, timings=lambda raw, cs, t=timings: [t[c.clip_id] for c in cs]),
        )
        write_index(cfg, name, clips, {"reserved"})
    run_plan(cfg)
    df = read_plan(cfg)
    assert sorted(df["clip_id"].unique()) == ["edge", "long"]
    assert (df["source_n"] >= plan_module.MIN_CLIP_N).all()
    for name in cfg.sources:
        per = manifest_of(cfg, name)
        assert (per["clips"], per["short_clips"], per["reserved"], per["without_sample"]) == (4, 1, 1, 0)
        assert per["samples"] == 2


def test_talker_conditions_need_reserved_clips_in_the_index(data):
    cfg = dataclasses.replace(CONFIG, condition_shares={"clean": 0.5, "babble": 0.5})
    run_index(cfg)
    index = data / "datasets/processed/work/openvad-slice/index/swc.parquet"
    asyncio.run(write_parquet({index: asyncio.run(read_parquet(index)).with_columns(reserved=pl.lit(False)).lazy()}))
    with pytest.raises(ValueError, match="no reserved clip"):
        run_plan(cfg)


def test_an_mfa_source_without_word_tables_names_them(data, monkeypatch):
    run_index(CONFIG)
    monkeypatch.setitem(plan_module.SOURCES, "swc", SimpleNamespace(MFA_ALIGNED=True))
    with pytest.raises(FileNotFoundError, match="words/swc"):
        run_plan(CONFIG)


def test_a_source_without_adapter_is_named(data):
    with pytest.raises(ValueError, match="no index adapter for source 'simsamu'"):
        run_plan(dataclasses.replace(SLICE, sources=("simsamu",)))


def test_a_repeated_sample_id_is_refused(data, monkeypatch):
    run_index(CONFIG)
    draw = plan_module.clip_rows
    # Each row twice, of the lengths its size has: one size line for two drawn rows.
    monkeypatch.setattr(plan_module, "clip_rows", lambda *args: draw(*args) * 2)
    with pytest.raises(ValueError, match="repeated"):
        run_plan(CONFIG)


def test_cli_passes_config_and_sources(monkeypatch):
    seen = []
    monkeypatch.setattr(plan_module, "run_plan", lambda cfg, sources: seen.append((cfg.name, sources)))
    plan_module.main(["--config", "slice"])
    plan_module.main(["--config", "full", "--source", "mls", "--source", "swc"])
    assert seen == [("openvad-slice", None), ("openvad-v1", ["mls", "swc"])]


# ---------------------------------------------------------------------------------------------------- per source


def make_two_sources(cfg, monkeypatch, n=20):
    """An index for two augmented sources, with fixed timings, under the work dir of `cfg`."""
    splits: tuple[Split, ...] = ("train", "validation", "test")
    for name in cfg.sources:
        adapter = SimpleNamespace(MFA_ALIGNED=False, timings=lambda raw, clips: [timing(c.clip_id) for c in clips])
        monkeypatch.setitem(plan_module.SOURCES, name, adapter)
        write_index(cfg, name, [clip(f"{name}{i}", name, splits[i % 3]) for i in range(n)], set())


@pytest.fixture
def two(data, monkeypatch):
    cfg = dataclasses.replace(CONFIG, name="two", sources=("common-voice", "mls"), max_samples=None)
    make_two_sources(cfg, monkeypatch)
    return cfg


def test_per_source_plans_equal_the_global_plan_except_the_shard(two, monkeypatch):
    run_plan(two)
    together = read_plan(two).sort("sample_id")
    apart_cfg = dataclasses.replace(two, name="two-apart")
    make_two_sources(apart_cfg, monkeypatch)
    run_plan(apart_cfg, ["common-voice"])
    run_plan(apart_cfg, ["mls"])
    assert together.height == 40
    assert together.drop("shard").equals(read_plan(apart_cfg).sort("sample_id").drop("shard"))


def test_one_source_writes_only_its_plan_and_manifest(two):
    run_plan(two, ["mls"])
    assert sorted(p.name for p in (work_dir(two) / "plan").iterdir()) == [
        "mls.manifest.json",
        "mls.parquet",
        "resplit.json",
        "tiers.json",
    ]
    assert manifest_of(two, "mls")["source"] == "mls"


def test_shards_are_numbered_per_source_and_split():
    df = assign_shards(plan_frame(sources=["swc", "mls"]), bytes_per_hour=3600e6, target_bytes=20_000_000)
    assert set(df["shard"].drop_nulls().str.extract(r"^([^/]+)/", 1)) == {"swc", "mls"}
    assert df.filter(pl.col("source") == "mls")["shard"].drop_nulls().min() == "mls/test/big/00000"
    assert df.filter(pl.col("source") == "mls").filter(pl.col("split") == "train")["shard"][0] == "mls/train/big/00000"


def test_a_cap_over_two_sources_keeps_the_lowest_ranks_of_both_together(two):
    run_plan(two)
    all_ranks = read_plan(two)["rank"]
    run_plan(dataclasses.replace(two, max_samples=10))
    ranks = read_plan(two)["rank"]
    assert ranks.len() == 10
    assert ranks.max() < all_ranks.sort()[10]
    assert manifest_of(two, "mls")["samples"] + manifest_of(two, "common-voice")["samples"] == 10


def test_a_source_being_planned_refuses_a_second_run_while_another_source_still_plans(two):
    (data_dir() / "cache").mkdir(parents=True, exist_ok=True)
    held = take_share_lock(f"plan-{two.name}-common-voice")
    with pytest.raises(SystemExit, match="held by host"):
        run_plan(two, ["common-voice"])
    run_plan(two, ["mls"])
    assert (work_dir(two) / "plan/mls.parquet").is_file()
    assert held.is_file()  # the refused run did not release the other run's lock


def test_a_run_over_several_sources_takes_every_lock_before_planning_and_releases_them(two):
    cache = data_dir() / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    held = take_share_lock(f"plan-{two.name}-mls")
    with pytest.raises(SystemExit):
        run_plan(two)
    assert not (work_dir(two) / "plan").exists()  # nothing was planned
    assert not (cache / f"plan-{two.name}-common-voice.fetching").exists()  # the lock taken first was given back
    held.unlink()
    run_plan(two)
    assert not list(cache.glob("plan-*.fetching"))


def test_a_source_that_construct_or_publish_holds_refuses_a_plan(two):
    # Review finding 9: a re-plan under a running construct or publish would change the plan they are reading.
    cache = data_dir() / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    held = take_share_lock(f"construct-{two.name}-mls")
    with pytest.raises(SystemExit, match="held by host"):
        run_plan(two)
    assert not (work_dir(two) / "plan").exists()
    assert held.is_file()
    held.unlink()
    run_plan(two)
    assert not list(cache.glob("*.fetching"))


def test_the_plan_locks_are_released_after_a_failure(two, monkeypatch):
    monkeypatch.setattr(plan_module, "assign_shards", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        run_plan(two)
    assert not list((data_dir() / "cache").glob("plan-*.fetching"))


# ---------------------------------------------------------------------------------------------------- re-split


@pytest.fixture
def resplit_cfg(data, monkeypatch):
    """Two sources of 40 train speakers each whose validation and test are one speaker, so the re-split moves many."""
    cfg = dataclasses.replace(CONFIG, name="resplit", sources=("common-voice", "mls"), max_samples=None)
    make_resplit_build(cfg, monkeypatch)
    return cfg


def moves_of(cfg) -> list[tuple[str, str, str]]:
    """(source, speaker, split) of every speaker whose plan split is not its index split."""
    plan = read_plan(cfg).select("source", "clip_id", "speaker", "split")
    indexed = pl.concat([asyncio.run(read_parquet(work_dir(cfg) / f"index/{s}.parquet")) for s in cfg.sources])
    differing = plan.join(indexed, on=["source", "clip_id"], suffix="_index").filter(
        pl.col("split") != pl.col("split_index")
    )
    return sorted(set(differing.select("source", "speaker", "split").iter_rows()))


def splits_of_speakers(df: pl.DataFrame) -> pl.DataFrame:
    return df.group_by("source", "speaker").agg(splits=pl.col("split").n_unique(), n=pl.len())


def test_the_plan_moves_whole_speakers_to_bring_each_language_to_80_10_10(resplit_cfg):
    run_plan(resplit_cfg)
    df = read_plan(resplit_cfg)
    # No speaker is in two splits, in either language.
    assert splits_of_speakers(df)["splits"].max() == 1
    for language, n in (("de", 85), ("fr", 43)):  # the rows of both sources, all of the same length
        rows = df.filter(pl.col("language") == language)
        assert rows.height == n
        by_split = dict(rows.group_by("split").len().iter_rows())
        for split, share in (("train", 0.8), ("validation", 0.1), ("test", 0.1)):
            assert abs(by_split[split] - share * n) <= 1, (language, by_split)
    report = json.loads((work_dir(resplit_cfg) / "plan/resplit.json").read_text())
    assert report["languages"]["de"]["moved_h"] > 0
    assert report["config_sha256"] == config_hash(resplit_cfg)
    # Every plan says which re-split it was made under, so `publish` can tell a source planned under an older one.
    assert report["resplit_sha256"] == moves_digest({(s, u): sp for s, u, sp in moves_of(resplit_cfg)})
    assert {manifest_of(resplit_cfg, s)["resplit_sha256"] for s in resplit_cfg.sources} == {report["resplit_sha256"]}
    manifest = manifest_of(resplit_cfg, "common-voice")["resplit"]
    assert manifest["units_moved"] > 0
    assert manifest["clips_moved"] >= manifest["units_moved"]  # the shared speaker has a clip in each language
    assert manifest["hours_moved"] > 0
    # The index is not touched: it still has the official splits.
    index_rows = asyncio.run(read_parquet(work_dir(resplit_cfg) / "index/common-voice.parquet"))
    assert index_rows.filter(pl.col("language") == "de")["split"].value_counts().sort("split").rows() == [
        ("test", 1),
        ("train", 41),
        ("validation", 1),
    ]


def test_a_unit_in_two_languages_has_one_split_in_both(resplit_cfg):
    run_plan(resplit_cfg)
    df = read_plan(resplit_cfg).filter(pl.col("speaker") == shared_speaker("common-voice"))
    assert set(df["language"]) == {"de", "fr"}
    assert df["split"].n_unique() == 1
    assert set(df["split"]) != {"train"}  # it is the first the re-split tries


def test_a_source_planned_alone_has_the_rows_it_has_with_all_the_others(resplit_cfg, monkeypatch):
    def report_of(cfg) -> dict:
        report = json.loads((work_dir(cfg) / "plan/resplit.json").read_text())
        return {k: v for k, v in report.items() if k not in ("config", "config_sha256")}

    run_plan(resplit_cfg)
    together = read_plan(resplit_cfg).sort("sample_id")
    apart_cfg = dataclasses.replace(resplit_cfg, name="resplit-apart")
    make_resplit_build(apart_cfg, monkeypatch)
    run_plan(apart_cfg, ["common-voice"])
    run_plan(apart_cfg, ["mls"])
    assert together.height == 128
    assert together.drop("shard").equals(read_plan(apart_cfg).sort("sample_id").drop("shard"))
    # Whichever source a run plans, the re-split is the one of the whole build.
    assert report_of(apart_cfg) == report_of(resplit_cfg)
    assert report_of(resplit_cfg)["units"]["moved"] > 0


def test_the_plan_of_one_source_needs_the_index_of_every_source_of_the_build(resplit_cfg):
    (work_dir(resplit_cfg) / "index/mls.parquet").unlink()
    with pytest.raises(FileNotFoundError, match=r"re-split needs the index of every source of the build.*for mls"):
        run_plan(resplit_cfg, ["common-voice"])
    assert not (work_dir(resplit_cfg) / "plan").exists()


@pytest.fixture(params=["swc", "resplit", "as_is"])
def indexed_build(request) -> BuildConfig:
    """A build with its index: augmented and cut (SWC), one whose speakers the re-split moves, and the as-is sources."""
    if request.param == "resplit":
        return request.getfixturevalue("resplit_cfg")
    request.getfixturevalue("data" if request.param == "swc" else "as_is_data")
    cfg = CONFIG if request.param == "swc" else AS_IS_CONFIG
    run_index(cfg)
    return cfg


def test_sample_sizes_match_the_draw(indexed_build):
    samples = plan_module.sample_sizes(indexed_build)
    assert dict(samples.schema) == plan_module.SAMPLE_SIZE_SCHEMA
    assert samples["sample_id"].n_unique() == samples.height
    run_plan(indexed_build)
    df = read_plan(indexed_build)
    measured = ["sample_id", "source_n", "duration", "rank"]
    assert samples.select(measured).sort("sample_id").equals(df.select(measured).sort("sample_id"))
    described = ["sample_id", "source", "language", "speaker", "clip_id", "treatment"]
    text = pl.col("source", "language", "treatment").cast(pl.String)
    assert samples.with_columns(text).select(described).sort("sample_id").equals(df.select(described).sort("sample_id"))
    # The split is the index's: the re-split moves of the plan are not applied here.
    tables = [work_dir(indexed_build) / f"index/{name}.parquet" for name in indexed_build.sources]
    indexed = pl.concat([asyncio.run(read_parquet(t, ["source", "clip_id", "split"])) for t in tables])
    both = samples.cast({"source": pl.String, "split": pl.String}).join(
        indexed, on=["source", "clip_id"], suffix="_index"
    )
    assert both.height == samples.height
    assert both["split"].to_list() == both["split_index"].to_list()


def long_as_is_build(monkeypatch) -> tuple[BuildConfig, list[Clip], dict[str, Timing], list[list[str]]]:
    """A VoxPopuli index of a clip of 70 s with words to 65 s, one of 30 s and one of 2 s, behind an adapter that
    notes the clips of each call of its `timings`.
    """
    cfg = dataclasses.replace(CONFIG, name="long", sources=("voxpopuli",), max_samples=None)
    clips = [clip(name, "voxpopuli", duration_s=s) for name, s in (("long", 70.0), ("limit", 30.0), ("short", 2.0))]
    times = {c.clip_id: timing(c.clip_id) for c in clips}
    times["long"] = timing("long", speech=words(80, length=500, gap=300, first=1000))
    asked: list[list[str]] = []

    def timings(raw, wanted):
        asked.append([c.clip_id for c in wanted])
        for c in wanted:
            yield times[c.clip_id]

    adapter = SimpleNamespace(MFA_ALIGNED=False, CUTTING="split_over", RESPLIT_UNIT="speaker", timings=timings)
    monkeypatch.setitem(plan_module.SOURCES, "voxpopuli", adapter)
    write_index(cfg, "voxpopuli", clips, set())
    return cfg, clips, times, asked


def test_sample_sizes_cut_long_as_is_clips(data, monkeypatch):
    cfg, clips, times, asked = long_as_is_build(monkeypatch)
    monkeypatch.setattr(plan_module, "_CLIPS_PER_BATCH", 1)
    samples = plan_module.sample_sizes(cfg)
    # The adapter is not even called for a batch without a long clip: its `timings` may read tables before any clip.
    assert asked == [["long"]]
    drawn = [sized(r) for c in clips for r in clip_rows(c, times[c.clip_id], cfg)]
    assert samples.select("sample_id", "source_n", "duration").rows() == drawn
    assert samples.filter(pl.col("clip_id") == "long").height >= 3


def test_clip_sizes_aggregate(data, monkeypatch):
    cfg = long_as_is_build(monkeypatch)[0]
    samples = plan_module.sample_sizes(cfg)
    sizes = plan_module.clip_sizes(samples)
    assert dict(sizes.schema) == plan_module.SIZE_SCHEMA
    assert sizes["clip_id"].to_list() == ["long", "limit", "short"]  # one row for each clip, in the samples' order
    for row in sizes.iter_rows(named=True):
        mine = samples.filter(pl.col("clip_id") == row["clip_id"])
        assert row["samples"] == mine.height
        assert row["kept_h"] == mine["source_n"].sum() / 16000 / 3600
        assert row["sample_h"] == pytest.approx(mine["duration"].sum() / 3600, rel=1e-12)
        assert row["clip_rank"] == rank(row["clip_id"])
        described = (row["source"], row["language"], row["speaker"], row["split"], row["treatment"], row["unit"])
        assert described == ("voxpopuli", "de", "s", "train", "as_is", "s")


def test_sample_sizes_refuse_a_repeated_sample_id(data, monkeypatch):
    cfg = dataclasses.replace(CONFIG, name="twice", sources=("common-voice",), max_samples=None)
    patch_adapters(cfg, monkeypatch)
    write_index(cfg, "common-voice", [clip("a"), clip("b"), clip("a")], set())
    with pytest.raises(ValueError, match=r"'common-voice/a' is repeated"):
        plan_module.sample_sizes(cfg)


def test_the_sizes_of_every_source_agree_with_the_plan(resplit_cfg):
    sizes = plan_module.clip_sizes(plan_module.sample_sizes(resplit_cfg))
    assert dict(sizes.schema) == plan_module.SIZE_SCHEMA
    run_plan(resplit_cfg)
    df = read_plan(resplit_cfg)
    planned = df.group_by("source", "language").agg(
        samples=pl.len(), kept_h=pl.col("source_n").sum() / 16000 / 3600, sample_h=pl.col("duration").sum() / 3600
    )
    measured = sizes.group_by("source", "language").agg(pl.col("samples", "kept_h", "sample_h").sum())
    both = planned.cast({"source": pl.String, "language": pl.String}).join(
        measured.cast({"source": pl.String, "language": pl.String}), on=["source", "language"], suffix="_sized"
    )
    assert both.height == 3  # German of both sources and the French
    assert both["samples"].to_list() == both["samples_sized"].to_list()
    assert both["kept_h"].to_list() == pytest.approx(both["kept_h_sized"].to_list())
    assert both["sample_h"].to_list() == pytest.approx(both["sample_h_sized"].to_list())
    assert sizes["clip_rank"].to_list() == [rank(c) for c in sizes["clip_id"]]


def test_the_sizes_of_as_is_sources_equal_the_hours_of_their_plan(as_is_data):
    run_index(AS_IS_CONFIG)
    sizes = plan_module.clip_sizes(plan_module.sample_sizes(AS_IS_CONFIG))
    run_plan(AS_IS_CONFIG)
    df = read_plan(AS_IS_CONFIG)
    assert set(sizes["treatment"]) == {"as_is"}
    by_source = sizes.group_by("source").agg(pl.col("sample_h").sum()).cast({"source": pl.String}).sort("source")
    planned = df.group_by("source").agg(pl.col("duration").sum() / 3600).sort("source")
    assert by_source["source"].to_list() == planned["source"].to_list() == sorted(AS_IS_CONFIG.sources)
    for sized_h, drawn_h in zip(by_source["sample_h"], planned["duration"], strict=True):
        assert sized_h == pytest.approx(drawn_h, abs=1e-6)
    # An AMI session is its meeting's first six characters, and a CallHome call is its clip.
    assert set(sizes.filter(pl.col("source") == "ami")["unit"]) <= {c[:6] for c in sizes["clip_id"]}
    assert set(sizes.filter(pl.col("source") == "callhome")["unit"]) == set(
        sizes.filter(pl.col("source") == "callhome")["clip_id"]
    )
    assert (
        sizes.filter(pl.col("source").is_in(["voices", "librivad"]))["unit"].null_count()
        == sizes.filter(pl.col("source").is_in(["voices", "librivad"])).height
    )


def test_every_adapter_names_what_the_resplit_moves():
    kinds = {name: module.RESPLIT_UNIT for name, module in index.SOURCES.items()}
    assert kinds == {
        **dict.fromkeys(["swc", "common-voice", "mls", "voxpopuli", "speech-commands"], "speaker"),
        "ami": "session",
        "callhome": "call",
        **dict.fromkeys(["fleurs", "voices", "librivad", "librivad-small"]),
    }


def test_a_moved_row_draws_its_noise_rooms_and_talkers_from_the_pools_of_its_new_split(resplit_cfg):
    cfg = dataclasses.replace(
        resplit_cfg,
        name="resplit-pools",
        condition_shares={"clean": 0.1, "babble": 0.2, "ssn": 0.1, "competing": 0.2, "office": 0.2, "street": 0.2},
    )
    reserved_paths: dict[tuple[str, str], set[str]] = {}
    for name in cfg.sources:
        clips = [speaker_clip(name, "de", f"d{j}", "train") for j in range(40)]
        talkers = [
            talker(f"{s[:2]}{j}", "de", s, source=name) for s in ("train", "validation", "test") for j in range(3)
        ]
        for c in talkers:
            reserved_paths.setdefault((name, c.split), set()).add(c.path)
        write_index(
            cfg, name, clips + [dataclasses.replace(c, reserved=False) for c in talkers], {c.clip_id for c in talkers}
        )
    run_plan(cfg)
    plan = read_plan(cfg)
    indexed = pl.concat([asyncio.run(read_parquet(work_dir(cfg) / f"index/{s}.parquet")) for s in cfg.sources])
    moved = plan.join(indexed, on=["source", "clip_id"], suffix="_index").filter(
        pl.col("split") != pl.col("split_index")
    )
    assert set(moved["split"]) == {"validation", "test"}
    rooms = RirPool(rir_root())
    seen = Counter()
    for row in moved.iter_rows(named=True):
        split, source = row["split"], row["source"]
        if row["condition"] in ("office", "street"):
            scene = row["noise_source_ids"][0].split("/")[3]
            assert DEMAND_SCENE_SPLIT[scene] == split
            seen["scene"] += 1
        if row["rir_id"]:
            assert room_of(rir_root(), data_dir() / row["rir_id"]) in rooms.rooms(split)
            seen["room"] += 1
        if row["condition"] in ("babble", "ssn"):
            assert set(row["noise_source_ids"]) <= reserved_paths[source, split]
            seen["talker"] += 1
        for segment in row["segments"]:
            assert segment["source_path"] in reserved_paths[source, split]
            assert room_of(rir_root(), data_dir() / segment["rir_id"]) in rooms.rooms(split)
            seen["segment"] += 1
    assert min(seen[k] for k in ("scene", "room", "talker", "segment")) > 0, seen
    # The same holds of every row, which is what `verify` checks of the published ones.
    problems = verify._Problems()
    verify._check_pools_by_split(plan, verify._rooms(plan["rir_id"].drop_nulls().to_list()), problems)
    assert problems.texts == []


def test_the_resplit_does_not_move_a_speaker_to_a_split_without_reserved_talkers(resplit_cfg):
    cfg = dataclasses.replace(resplit_cfg, name="resplit-talkers", condition_shares=BABBLE_HALF)
    for name in cfg.sources:
        clips = [speaker_clip(name, "de", f"d{j}", "train") for j in range(40)]
        clips += [dataclasses.replace(talker(f"r{j}", "de", "train", source=name), reserved=False) for j in range(8)]
        write_index(cfg, name, clips, {f"r{j}" for j in range(8)})
    run_plan(cfg)  # moving into validation would leave it with rows and no talker to draw
    assert set(read_plan(cfg)["split"]) == {"train"}
    refusals = json.loads((work_dir(cfg) / "plan/resplit.json").read_text())["refusals"]
    assert refusals["no_talker_donor"] > 0
    # With reserved talkers in every split, speakers move.
    for name in cfg.sources:
        clips = [speaker_clip(name, "de", f"d{j}", "train") for j in range(40)]
        reserved = [
            talker(f"{s[:2]}{j}", "de", s, source=name) for s in ("train", "validation", "test") for j in range(3)
        ]
        write_index(
            cfg, name, clips + [dataclasses.replace(c, reserved=False) for c in reserved], {c.clip_id for c in reserved}
        )
    run_plan(cfg)
    assert set(read_plan(cfg)["split"]) == {"train", "validation", "test"}


# ---------------------------------------------------------------------------------------------------- tiers


@pytest.fixture
def tiered(resplit_cfg, monkeypatch):
    """`resplit_cfg` with tiers it can fill: a bar of 108 s of kept audio, which German (about 170 s over every split)
    passes and French (about 85 s) does not, and train targets of 72 s (Small) and 180 s (Medium) of samples.
    """
    monkeypatch.setattr(tiers_module, "TIER_MIN_KEPT_HOURS", 0.03)
    monkeypatch.setattr(tiers_module, "TIER_TRAIN_SAMPLE_HOURS", {"small": 0.02, "medium": 0.05})
    return resplit_cfg


FLAGS = ["sample_id", "in_small", "in_medium"]


def flags_of(df: pl.DataFrame) -> pl.DataFrame:
    return df.select(FLAGS).sort("sample_id")


def test_plan_rows_carry_tier_flags(tiered):
    run_plan(tiered)
    df = read_plan(tiered)
    assert df["in_small"].null_count() == df["in_medium"].null_count() == 0
    assert df.filter(pl.col("in_small") & ~pl.col("in_medium")).is_empty()
    german = df.filter(pl.col("language") == "de")
    assert 0 < german["in_small"].sum() < german["in_medium"].sum() < german.height
    assert not df.filter(pl.col("language") == "fr").select(pl.any_horizontal("in_small", "in_medium").any()).item()
    # The selection of the sizes with the splits the plan has, which is what a stats replay calls.
    sizes = plan_module.sample_sizes(tiered).drop("split").join(df.select("sample_id", "split"), on="sample_id")
    flags, report = tiers_module.select_tiers(sizes.select(*tiers_module.SIZES_COLUMNS))
    assert flags.equals(flags_of(df))
    written = json.loads((work_dir(tiered) / "plan/tiers.json").read_text())
    assert (written["stage"], written["config"], written["config_sha256"]) == ("plan", tiered.name, config_hash(tiered))
    assert report == {k: v for k, v in written.items() if k not in ("stage", "config", "config_sha256")}
    assert report["languages"] == ["de"]


def test_plan_source_flags_match_full_plan(tiered, monkeypatch):
    run_plan(tiered)
    whole = flags_of(read_plan(tiered).filter(pl.col("source") == "mls"))
    apart_cfg = dataclasses.replace(tiered, name="tiers-apart")
    make_resplit_build(apart_cfg, monkeypatch)
    run_plan(apart_cfg, ["mls"])
    alone = read_plan(apart_cfg)
    assert set(alone["source"]) == {"mls"}
    assert flags_of(alone).equals(whole)
    assert 0 < whole["in_small"].sum() < whole["in_medium"].sum() < whole.height
    # The report names the config and its hash, which differ with the name; nothing else does.
    reports = [json.loads((work_dir(c) / "plan/tiers.json").read_text()) for c in (tiered, apart_cfg)]
    assert [r["rows"] for r in reports[1:]] == [reports[0]["rows"]]


def test_a_cap_keeps_whole_build_flags(tiered, monkeypatch):
    run_plan(tiered)
    full = read_plan(tiered)
    capped_cfg = dataclasses.replace(tiered, name="tiers-capped", max_samples=10)
    make_resplit_build(capped_cfg, monkeypatch)
    run_plan(capped_cfg)
    capped = read_plan(capped_cfg)
    assert capped.height == 10
    assert flags_of(capped).equals(flags_of(full.filter(pl.col("sample_id").is_in(capped["sample_id"].implode()))))
    assert capped["in_medium"].sum() > 0
    # The manifest counts the rows the cap keeps.
    counted = {flag: sum(manifest_of(capped_cfg, s)["tiers"][flag] for s in capped_cfg.sources) for flag in FLAGS[1:]}
    assert counted == {flag: capped[flag].sum() for flag in FLAGS[1:]}


def test_shards_grouped_by_tier(tiered):
    run_plan(tiered)
    df = read_plan(tiered)
    tier = pl.when("in_small").then(pl.lit("small")).when("in_medium").then(pl.lit("medium")).otherwise(pl.lit("big"))
    expected = pl.format("{}/{}/{}/00000", "source", "split", tier)  # 1 GB shards: one per (source, split, tier)
    augmented = df.filter(pl.col("treatment") == "augmented")
    assert augmented.height == df.height > 0
    assert (augmented["shard"] == augmented.select(expected).to_series()).all()
    assert set(augmented["shard"].map_elements(plan_module.shard_tier, return_dtype=pl.String)) == {
        "small",
        "medium",
        "big",
    }


def test_shards_of_a_tier_are_numbered_from_zero_in_rank_order_without_holes():
    # 5 s samples at 3600 MB per hour are 5 MB each: 4 fit in 20 MB. A third of the rows each in Small and Medium.
    frame = plan_frame(sources=["swc"], n=90).with_columns(
        in_small=pl.col("rank") % 3 == 0, in_medium=pl.col("rank") % 3 != 2
    )
    planned = assign_shards(frame, bytes_per_hour=3600e6, target_bytes=20_000_000)
    tier = pl.when("in_small").then(pl.lit("small")).when("in_medium").then(pl.lit("medium")).otherwise(pl.lit("big"))
    for (split, name), rows in planned.group_by(pl.col("split"), tier.alias("tier")):
        shards = rows.sort("rank")["shard"].to_list()
        numbers = sorted({int(shard.rsplit("/", 1)[1]) for shard in shards})
        assert numbers == list(range(len(numbers))), (split, name)
        assert shards == sorted(shards)
        assert {shard.rsplit("/", 1)[0] for shard in shards} == {f"swc/{split}/{name}"}
        assert {plan_module.shard_tier(shard) for shard in shards} == {name}
        assert max(Counter(shards).values()) <= 4


def test_shard_tier_is_the_third_segment():
    assert plan_module.shard_tier("common-voice/validation/medium/00012") == "medium"


def sized_flags(rows: pl.DataFrame) -> pl.DataFrame:
    """Flags of `rows` as `run_plan` passes them to `_with_tiers`: beside the lengths the sizes gave each sample."""
    sized = rows.select("sample_id", sized_source_n="source_n", sized_duration="duration")
    return sized.with_columns(in_small=False, in_medium=True)


def test_unflagged_row_stops_plan():
    rows = plan_frame(sources=["swc"], n=4)
    ids = rows["sample_id"].to_list()
    flags = sized_flags(rows)
    joined = plan_module._with_tiers(rows, flags)
    assert joined.columns == list(plan_module.PLAN_SCHEMA)
    assert joined["in_medium"].all()
    with pytest.raises(ValueError, match=re.escape(ids[2])):
        plan_module._with_tiers(rows, flags.filter(pl.col("sample_id") != ids[2]))
    with pytest.raises(ValueError, match=re.escape(ids[1])):
        plan_module._with_tiers(rows, pl.concat([flags, flags.filter(pl.col("sample_id") == ids[1])]))


@pytest.mark.parametrize("column", ["sized_duration", "sized_source_n"])
def test_a_row_of_another_length_than_its_size_stops_plan(column):
    rows = plan_frame(sources=["swc"], n=4)
    ids = rows["sample_id"].to_list()
    off = pl.when(pl.col("sample_id") == ids[3]).then(pl.col(column) + 1).otherwise(pl.col(column))
    with pytest.raises(ValueError, match=f"first {re.escape(repr(ids[3]))}: the sizes and the draw disagree"):
        plan_module._with_tiers(rows, sized_flags(rows).with_columns(off.alias(column)))


def test_a_sized_sample_the_draw_drops_stops_plan(tiered, monkeypatch):
    draw = plan_module._plan_source
    dropped = []

    def drop_one(cfg, name, *args):
        frames, counts = draw(cfg, name, *args)
        if name == "mls":
            dropped.append(frames[0]["sample_id"][1])
            frames[0] = frames[0].filter(pl.col("sample_id") != dropped[0])
        return frames, counts

    monkeypatch.setattr(plan_module, "_plan_source", drop_one)
    with pytest.raises(ValueError, match=r"mls: the draw has (\d+) samples and the sizes (\d+)") as stopped:
        run_plan(tiered)
    counts = re.search(r"has (\d+) samples and the sizes (\d+)", str(stopped.value))
    assert counts is not None
    assert int(counts[2]) == int(counts[1]) + 1
    assert f"first not drawn {dropped[0]!r}" in str(stopped.value)


def test_tiers_json_written(tiered):
    run_plan(tiered)
    df = read_plan(tiered)
    digest = json.loads((work_dir(tiered) / "plan/tiers.json").read_text())["tiers_sha256"]
    assert {manifest_of(tiered, s)["tiers_sha256"] for s in tiered.sources} == {digest}
    assert tiers_module.tiers_digest(df.select(FLAGS)) == digest
    for source in tiered.sources:
        mine = df.filter(pl.col("source") == source)
        manifest = manifest_of(tiered, source)
        assert manifest["tiers"] == {"in_small": mine["in_small"].sum(), "in_medium": mine["in_medium"].sum()}
        assert not [key for key in manifest if key.startswith("small_")]  # the keys of the earlier Small
    assert not (work_dir(tiered) / "plan/small.json").exists()


def test_the_flags_of_a_plan_cut_into_small_frames_are_those_of_one_frame(tiered, monkeypatch):
    run_plan(tiered)
    whole = read_plan(tiered).sort("sample_id").drop("shard")
    apart_cfg = dataclasses.replace(tiered, name="tiers-frames")
    make_resplit_build(apart_cfg, monkeypatch)
    monkeypatch.setattr(plan_module, "_ROWS_PER_FRAME", 7)
    run_plan(apart_cfg)
    assert whole.equals(read_plan(apart_cfg).sort("sample_id").drop("shard"))
    assert 0 < whole["in_small"].sum() < whole["in_medium"].sum() < whole.height


def test_a_source_planned_alone_after_another_source_changed_keeps_the_old_tiers_digest(tiered, monkeypatch):
    run_plan(tiered)
    first = manifest_of(tiered, "common-voice")["tiers_sha256"]
    make_resplit_build(dataclasses.replace(tiered, sources=("mls",)), monkeypatch, n=30)  # fewer German speakers
    run_plan(tiered, ["mls"])
    second = json.loads((work_dir(tiered) / "plan/tiers.json").read_text())["tiers_sha256"]
    assert second != first
    assert manifest_of(tiered, "mls")["tiers_sha256"] == second
    assert manifest_of(tiered, "common-voice")["tiers_sha256"] == first  # what `publish` and `verify` compare


# ---------------------------------------------------------------------------------------------------- MFA sources


@pytest.fixture
def mfa_data(data, monkeypatch):
    monkeypatch.setitem(index.SOURCES, "fake", SimpleNamespace(MFA_ALIGNED=True, SOURCE="fake"))
    return data


MFA_CONFIG = dataclasses.replace(SLICE, name="mfa-test", sources=("fake",), languages=None)


def fake_clip(clip_id, speaker="x", language="de", hours=1.0, **kw) -> Clip:
    return Clip(
        clip_id, "fake", language, speaker, "train", f"datasets/raw/fake/{clip_id}.wav", 0.0, hours * 3600, "CC0",
        "a b", **kw,
    )  # fmt: skip


def hour_of_speech(clip_id, speech_ms=3_600_000) -> Timing:
    return Timing(clip_id, "word", [(0, speech_ms)], [], {"n_words": 1}, "mfa")


def write_mfa_tables(cfg, source, clips, kept, dropped=(), reserved=(), speech_ms=3_600_000):
    """The index of `clips` and, per language, one words table of the clip IDs in `kept` and one drop table."""
    out = work_dir(cfg) / "index"
    out.mkdir(parents=True, exist_ok=True)
    asyncio.run(write_parquet({out / f"{source}.parquet": index._frame(clips, set(reserved))}))
    words = work_dir(cfg) / "words" / source
    for language in sorted({c.language for c in clips}):
        folder = words / language
        (folder / "dropped").mkdir(parents=True, exist_ok=True)
        mine = [hour_of_speech(c.clip_id, speech_ms) for c in clips if c.language == language and c.clip_id in kept]
        drops = [
            align.Drop(c.clip_id, align.DropReason.LOW_LOGLIK, None)
            for c in clips
            if c.clip_id in dropped and c.language == language
        ]
        asyncio.run(
            write_parquet(
                {
                    folder / "00000.parquet": align._table(mine),
                    folder / "dropped" / "00000.parquet": align._drop_table(source, language, "00000", drops),
                }
            )
        )


def test_a_speaker_with_25_h_in_each_of_two_languages_keeps_the_cap_in_plan(mfa_data):
    cap = int(SPEAKER_CAP_HOURS)
    clips = [fake_clip(f"{lang}{i}", language=lang) for lang in ("de", "en") for i in range(25)]
    clips += [fake_clip(f"other{i}", speaker="y") for i in range(2)]
    write_mfa_tables(MFA_CONFIG, "fake", clips, kept={c.clip_id for c in clips})
    run_plan(MFA_CONFIG)
    df = read_plan(MFA_CONFIG)
    mine = df.filter(pl.col("speaker") == "x")
    assert mine.height == cap
    ranked = sorted((c.clip_id for c in clips if c.speaker == "x"), key=lambda i: (rank(i), i))
    assert set(mine["clip_id"]) == set(ranked[:cap])
    assert set(mine["language"]) == {"de", "en"}  # the cap walks both languages together
    assert df.filter(pl.col("speaker") == "y").height == 2
    assert manifest_of(MFA_CONFIG, "fake")["over_cap"] == 50 - cap


def test_the_cap_counts_audio_seconds_as_align_does_not_speech_seconds(mfa_data):
    # Each 1 h clip holds 30 min of speech: a cap that counted speech would keep twice as many clips as the cap has
    # hours, and plan must keep as many as it has hours of audio.
    clips = [fake_clip(f"{lang}{i}", language=lang) for lang in ("de", "en") for i in range(25)]
    write_mfa_tables(MFA_CONFIG, "fake", clips, kept={c.clip_id for c in clips}, speech_ms=1_800_000)
    run_plan(MFA_CONFIG)
    df = read_plan(MFA_CONFIG)
    assert df.height == int(SPEAKER_CAP_HOURS)
    assert df["speech_ms"].list.first().list.get(1).unique().to_list() == [1_800_000]


def test_a_speaker_with_failing_clips_inside_the_first_cap_hours_is_filled_up_from_later_clips(mfa_data):
    # The cap counts the clips that survive: align refills the room a failed clip leaves from the rank order, and plan
    # takes the first cap hours of what kept a timing, so a speaker keeps the full cap whenever the clips are there.
    cap = int(SPEAKER_CAP_HOURS)
    clips = [fake_clip(f"c{i}") for i in range(3 * cap)]
    ranked = sorted((c.clip_id for c in clips), key=lambda i: (rank(i), i))
    failing = set(ranked[0:cap:2])  # every other clip of the first cap hours
    write_mfa_tables(MFA_CONFIG, "fake", clips, kept={c.clip_id for c in clips} - failing, dropped=failing)
    run_plan(MFA_CONFIG)
    df = read_plan(MFA_CONFIG)
    survivors = [i for i in ranked if i not in failing]
    assert df.height == cap
    assert set(df["clip_id"]) == set(survivors[:cap])
    assert set(df["clip_id"]) & set(ranked[cap:])  # room that failures left is filled from later clips
    per = manifest_of(MFA_CONFIG, "fake")
    assert (per["dropped_by_align"], per["over_cap"]) == (len(failing), 3 * cap - len(failing) - cap)


def test_a_short_kept_clip_uses_none_of_the_cap_and_is_counted_once(mfa_data):
    # Left out after the cap, a clip of 511 samples would use 32 ms of the allowance and cost the speaker a whole clip.
    cap = int(SPEAKER_CAP_HOURS)
    clips = [fake_clip(f"c{i}") for i in range(2 * cap)]
    ranked = sorted((c.clip_id for c in clips), key=lambda i: (rank(i), i))
    short_id = next(i for i in (f"tiny{n}" for n in range(1000)) if sum(rank(r) < rank(i) for r in ranked) < cap)
    clips.append(fake_clip(short_id, hours=511 / 16000 / 3600))
    write_mfa_tables(MFA_CONFIG, "fake", clips, kept={c.clip_id for c in clips})
    run_plan(MFA_CONFIG)
    df = read_plan(MFA_CONFIG)
    assert df.height == cap
    assert set(df["clip_id"]) == set(ranked[:cap])  # the speaker is filled to the cap from the full-length clips
    per = manifest_of(MFA_CONFIG, "fake")
    assert (per["short_clips"], per["over_cap"], per["without_sample"]) == (1, cap, 0)


def test_clips_without_a_surviving_timing_are_skipped_and_counted_by_reason(mfa_data):
    clips = [
        fake_clip("kept", speaker="a"),
        fake_clip("dropped", speaker="b"),
        fake_clip("over_align_cap", speaker="c"),
        fake_clip("unaligned_language", speaker="d", language="fr"),
        fake_clip("reserved", speaker="r"),
    ]
    write_mfa_tables(MFA_CONFIG, "fake", clips, kept={"kept"}, dropped={"dropped"}, reserved={("train", "de", "r")})
    (work_dir(MFA_CONFIG) / "words/fake/fr").rename(work_dir(MFA_CONFIG) / "words/fake-fr-removed")
    run_plan(MFA_CONFIG)
    df = read_plan(MFA_CONFIG)
    assert df["clip_id"].to_list() == ["kept"]
    per = manifest_of(MFA_CONFIG, "fake")
    assert (per["clips"], per["samples"], per["reserved"], per["dropped_by_align"], per["not_aligned"]) == (
        5,
        1,
        1,
        1,
        2,
    )
    assert (per["over_cap"], per["without_sample"]) == (0, 0)


def test_a_drop_table_of_an_unfinished_batch_is_not_counted_as_a_drop(mfa_data):
    clips = [fake_clip("kept", speaker="a"), fake_clip("cut_short", speaker="b")]
    write_mfa_tables(MFA_CONFIG, "fake", clips, kept={"kept"})
    unfinished = [
        align.Drop("cut_short", align.DropReason.LOW_LOGLIK, None)
    ]  # batch 00001 has a drop table and no words table
    table = {
        work_dir(MFA_CONFIG) / "words/fake/de/dropped/00001.parquet": align._drop_table(
            "fake", "de", "00001", unfinished
        )
    }
    asyncio.run(write_parquet(table))
    run_plan(MFA_CONFIG)
    per = manifest_of(MFA_CONFIG, "fake")
    assert (per["dropped_by_align"], per["not_aligned"]) == (0, 1)


def test_a_row_carries_the_timing_of_its_own_clip_whatever_the_language_order(mfa_data):
    clips = [
        fake_clip(f"{lang}{i}", speaker=f"{lang}{i}", language=lang) for i in range(3) for lang in ("en", "de", "en")
    ]
    clips = list({c.clip_id: c for c in clips}.values())
    write_mfa_tables(MFA_CONFIG, "fake", clips, kept={c.clip_id for c in clips})
    run_plan(MFA_CONFIG)
    df = read_plan(MFA_CONFIG)
    assert df.height == len(clips)
    assert df["speech_ms"].to_list() == [[[0, 3_600_000]]] * len(clips)
    assert (df["aligner"] == "mfa").all()


def test_background_noise_comes_out_of_plan_as_non_speech_and_has_no_words_row(data):
    make_sc_tree(data / "datasets/raw/speech-commands")
    (data / "datasets/raw/speech-commands/manifest.json").write_text(
        json.dumps({"dataset": "speech-commands", "tree_sha256": "f" * 64})
    )
    cfg = dataclasses.replace(SLICE, name="sc-test", sources=("speech-commands",), languages=None)
    run_index(cfg)
    fields = [f.name for f in dataclasses.fields(Clip)]
    clips = [
        Clip(**r)
        for r in asyncio.run(read_parquet(work_dir(cfg) / "index/speech-commands.parquet", fields)).iter_rows(
            named=True
        )
    ]
    spoken = [c for c in clips if c.transcript is not None]
    folder = work_dir(cfg) / "words/speech-commands/en"
    folder.mkdir(parents=True)
    timings = [Timing(c.clip_id, "word", [(100, 900)], [], {"n_words": 1}, "mfa") for c in spoken]
    asyncio.run(write_parquet({folder / "00000.parquet": align._table(timings)}))
    run_plan(cfg)
    df = read_plan(cfg)
    noise = df.filter(pl.col("clip_id").str.contains("_background_noise_"))
    assert noise.height == 1
    assert noise["speech_ms"].to_list() == [[]]
    assert noise["speech_ratio"].to_list() == [0.0]
    assert noise["aligner"].to_list() == ["speech-commands:background-noise"]
    assert not any(c.reserved for c in clips if c.transcript is None)  # it feeds no babble
    assert df.height == sum(not c.reserved for c in clips)
    assert df.filter(pl.col("clip_id") != noise["clip_id"][0])["speech_ms"].list.len().min() == 1


def write_align_manifest(cfg, source, languages: dict[str, dict]) -> None:
    """The per-language figures of `words/<source>/manifest.json` that the quality bar reads."""
    path = work_dir(cfg) / "words" / source / "manifest.json"
    path.write_text(json.dumps({"stage": "align", "languages": languages}))


UNCALIBRATED = {"outcome": "too_few_to_calibrate", "clips": 10, "aligned": 10, "fixed_rule_drops": {}}


def language_stats(kept: int, failed: int = 0, fixed_rule_drops: int = 0, calibration: dict | None = None) -> dict:
    drops = {"no_alignment": failed, "low_coverage": fixed_rule_drops}
    return {"kept": kept, "dropped": {k: v for k, v in drops.items() if v}, "calibration": calibration}


def test_a_failing_language_is_dropped_and_recorded_when_a_bar_is_set(mfa_data):
    clips = [fake_clip(f"en{i}", speaker=f"e{i}", language="en") for i in range(4)]
    clips += [fake_clip(f"de{i}", speaker=f"d{i}", language="de") for i in range(4)]
    write_mfa_tables(MFA_CONFIG, "fake", clips, kept={c.clip_id for c in clips})
    write_align_manifest(MFA_CONFIG, "fake", {"en": language_stats(4, failed=4), "de": language_stats(4)})
    bar = QualityBar(max_failure_rate=0.05)
    run_plan(dataclasses.replace(MFA_CONFIG, quality_bar=bar), ["fake"])
    manifest = manifest_of(MFA_CONFIG, "fake")
    assert manifest["failed_languages"] == ["en"]
    assert (manifest["failure_rule"], manifest["failed_language"]) == ("applied", 4)
    assert "owner_languages" not in manifest
    assert set(read_plan(MFA_CONFIG)["language"]) == {"de"}


def test_a_bar_refuses_a_language_with_words_that_the_align_manifest_does_not_judge(mfa_data):
    # `en` has tables that no finished align run judges (another host may still be aligning it): it would be unjudged.
    clips = [fake_clip("en0", speaker="e", language="en"), fake_clip("de0", speaker="d", language="de")]
    write_mfa_tables(MFA_CONFIG, "fake", clips, kept={"en0", "de0"})
    write_align_manifest(MFA_CONFIG, "fake", {"de": language_stats(1)})
    cfg = dataclasses.replace(MFA_CONFIG, quality_bar=QualityBar(0.05))
    with pytest.raises(ValueError, match=r"fake.*\ben\b.*does not judge: let the align run that holds them finish"):
        run_plan(cfg, ["fake"])
    assert not (work_dir(MFA_CONFIG) / "plan").exists()
    write_align_manifest(MFA_CONFIG, "fake", {"en": language_stats(1), "de": language_stats(1)})
    run_plan(cfg, ["fake"])
    assert set(read_plan(MFA_CONFIG)["language"]) == {"en", "de"}


def test_a_bar_refuses_a_language_another_host_has_begun_but_not_finished(mfa_data):
    # A calibrating language has a `state.json` and no batch table yet, and no manifest entry until its run ends.
    clips = [fake_clip("de0", speaker="d", language="de")]
    write_mfa_tables(MFA_CONFIG, "fake", clips, kept={"de0"})
    write_align_manifest(MFA_CONFIG, "fake", {"de": language_stats(1)})
    begun = work_dir(MFA_CONFIG) / "words/fake/en"
    begun.mkdir()
    (begun / "state.json").write_text("{}")
    cfg = dataclasses.replace(MFA_CONFIG, quality_bar=QualityBar(0.05))
    with pytest.raises(ValueError, match=r"fake.*\ben\b.*does not judge"):
        run_plan(cfg, ["fake"])


def test_plan_refuses_a_language_no_align_run_judged(mfa_data):
    # Review finding 3: `en` is in the index but has no tables, no `state.json` and no manifest entry (its lane never
    # began, or died before writing anything). It must stop the plan, not leave as `not_aligned`.
    clips = [fake_clip("en0", speaker="e", language="en"), fake_clip("de0", speaker="d", language="de")]
    write_mfa_tables(MFA_CONFIG, "fake", clips, kept={"de0"})
    shutil.rmtree(work_dir(MFA_CONFIG) / "words/fake/en")
    write_align_manifest(MFA_CONFIG, "fake", {"de": language_stats(1)})
    cfg = dataclasses.replace(MFA_CONFIG, quality_bar=QualityBar(0.05))
    with pytest.raises(ValueError, match=r"fake: the index has \['en'\], neither judged by the align manifest"):
        run_plan(cfg, ["fake"])
    assert not (work_dir(MFA_CONFIG) / "plan").exists()
    # The `skipped_languages` of an older manifest judges nothing any more.
    path = work_dir(MFA_CONFIG) / "words/fake/manifest.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"skipped_languages": {"en": "open row"}}))
    with pytest.raises(ValueError, match=r"fake: the index has \['en'\], neither judged by the align manifest"):
        run_plan(cfg, ["fake"])
    # Held out: judged, and the plan goes on without its clips.
    write_align_manifest(MFA_CONFIG, "fake", {"de": language_stats(1)})
    run_plan(dataclasses.replace(cfg, held_out={"en": "held"}), ["fake"])


def test_plan_refuses_a_judged_language_whose_batches_are_not_all_written(mfa_data):
    # A re-align that was stopped part-way leaves its old manifest entry (a passing bar) beside partial tables.
    clips = [fake_clip("de0", speaker="d", language="de")]
    write_mfa_tables(MFA_CONFIG, "fake", clips, kept={"de0"})
    write_align_manifest(MFA_CONFIG, "fake", {"de": language_stats(1)})
    folder = work_dir(MFA_CONFIG) / "words/fake/de"
    (folder / "rules.json").write_text("{}")
    (folder / "state.json").write_text(json.dumps({"batches": ["a", "b"]}))
    cfg = dataclasses.replace(MFA_CONFIG, quality_bar=QualityBar(0.05))
    with pytest.raises(ValueError, match=r"align is not finished.*fake/de: 1 of 2 batches, first 00001"):
        run_plan(cfg, ["fake"])
    assert not (work_dir(MFA_CONFIG) / "plan").exists()
    shutil.copy(folder / "00000.parquet", folder / "00001.parquet")  # the batches are all there: a finished language
    run_plan(cfg, ["fake"])
    assert set(read_plan(MFA_CONFIG)["language"]) == {"de"}


def test_a_held_out_language_with_leftover_words_tables_does_not_stop_the_bar(mfa_data):
    # A language held out after it was aligned keeps its tables; no align run can judge it, and the plan drops it.
    clips = [fake_clip("en0", speaker="e", language="en"), fake_clip("de0", speaker="d", language="de")]
    write_mfa_tables(MFA_CONFIG, "fake", clips, kept={"en0", "de0"})
    write_align_manifest(MFA_CONFIG, "fake", {"de": language_stats(1)})
    run_plan(dataclasses.replace(MFA_CONFIG, quality_bar=QualityBar(0.05), held_out={"en": "held"}), ["fake"])
    assert set(read_plan(MFA_CONFIG)["language"]) == {"de"}


def test_a_language_with_many_fixed_rule_drops_keeps_passing_the_bar(mfa_data):
    # Owner ruling 2026-11-21: only the failure rate judges a language; the fixed rules still drop their clips.
    clips = [fake_clip(f"en{i}", speaker=f"e{i}", language="en") for i in range(4)]
    write_mfa_tables(MFA_CONFIG, "fake", clips, kept={c.clip_id for c in clips})
    write_align_manifest(MFA_CONFIG, "fake", {"en": language_stats(2, fixed_rule_drops=2)})  # 2 of 4 aligned
    run_plan(dataclasses.replace(MFA_CONFIG, quality_bar=QualityBar(0.05)), ["fake"])
    manifest = manifest_of(MFA_CONFIG, "fake")
    assert manifest["failed_languages"] == []


def test_without_a_bar_the_rule_is_recorded_as_not_applied(mfa_data):
    clips = [fake_clip(f"en{i}", speaker=f"e{i}", language="en") for i in range(2)]
    write_mfa_tables(MFA_CONFIG, "fake", clips, kept={c.clip_id for c in clips})
    write_align_manifest(MFA_CONFIG, "fake", {"en": language_stats(2, failed=2)})
    run_plan(MFA_CONFIG, ["fake"])
    manifest = manifest_of(MFA_CONFIG, "fake")
    assert manifest["failure_rule"] == "not applied: no quality bar set"
    assert "failed_languages" not in manifest
    assert read_plan(MFA_CONFIG).height == 2


def test_a_source_that_needs_no_alignment_records_no_failed_language_under_a_bar(two):
    run_plan(dataclasses.replace(two, quality_bar=QualityBar(0.05)), ["mls"])
    manifest = manifest_of(two, "mls")
    assert (manifest["failure_rule"], manifest["failed_languages"]) == ("applied", [])


def test_a_failing_language_is_dropped_whatever_its_pool_hours(data):
    # Owner ruling 2026-11-21: no pool-size exception; a language over the bar is dropped, a big pool included.
    cfg = dataclasses.replace(MFA_CONFIG, quality_bar=QualityBar(0.05))
    (work_dir(cfg) / "words/fake").mkdir(parents=True)
    write_align_manifest(cfg, "fake", {"en": language_stats(1, failed=1), "de": language_stats(1, failed=1)})
    pool = pl.DataFrame(
        {
            "language": ["en", "de", "de"],
            "split": ["train", "train", "train"],
            "reserved": [False, False, True],
            "duration_s": [500.0 * 3600, 500.0 * 3600 + 1, 10.0**9],
        }
    )
    assert plan_module._failing_languages(cfg, "fake", pool) == (["de", "en"], [])


def test_a_bar_without_an_align_manifest_is_refused(data):
    pool = pl.DataFrame(
        schema={"language": pl.String, "split": pl.String, "reserved": pl.Boolean, "duration_s": pl.Float64}
    )
    with pytest.raises(FileNotFoundError, match="words/fake"):
        plan_module._failing_languages(dataclasses.replace(MFA_CONFIG, quality_bar=QualityBar(0.05)), "fake", pool)


@pytest.mark.parametrize(
    ("field", "key", "reason"),
    [
        pytest.param("held_out", "it", "owner hold: waits for a new model", id="language"),
        pytest.param(
            "held_out_pairs", "fake/it", "failure rate over the 1% bar on a calibration sample (2026-11-21)", id="pair"
        ),
    ],
)
def test_a_hold_is_never_planned_and_the_manifest_says_why(mfa_data, field, key, reason):
    clips = [fake_clip("it0", speaker="i", language="it"), fake_clip("de0", speaker="d", language="de")]
    write_mfa_tables(MFA_CONFIG, "fake", clips, kept={"it0", "de0"})
    run_plan(dataclasses.replace(MFA_CONFIG, **{field: {key: reason}}), ["fake"])
    manifest = manifest_of(MFA_CONFIG, "fake")
    assert (manifest["clips"], manifest["held_out_language"]) == (2, 1)
    assert manifest["held_out_languages"] == {"it": reason}
    assert manifest["held_out_note"] == plan_module.HELD_OUT_TALKER_NOTE == "held-out languages still donate talkers"
    assert set(read_plan(MFA_CONFIG)["language"]) == {"de"}


def test_a_pair_held_for_another_source_holds_nothing_here(mfa_data):
    clips = [fake_clip("it0", speaker="i", language="it"), fake_clip("de0", speaker="d", language="de")]
    write_mfa_tables(MFA_CONFIG, "fake", clips, kept={"it0", "de0"})
    run_plan(dataclasses.replace(MFA_CONFIG, held_out_pairs={"other/it": "over the bar"}), ["fake"])
    manifest = manifest_of(MFA_CONFIG, "fake")
    assert (manifest["held_out_language"], manifest["held_out_languages"]) == (0, {})
    assert "held_out_note" not in manifest
    assert set(read_plan(MFA_CONFIG)["language"]) == {"it", "de"}


def test_a_held_out_pair_needs_no_align_judgement_under_a_bar_but_only_for_its_source(mfa_data):
    clips = [fake_clip("en0", speaker="e", language="en"), fake_clip("de0", speaker="d", language="de")]
    write_mfa_tables(MFA_CONFIG, "fake", clips, kept={"de0"})
    shutil.rmtree(work_dir(MFA_CONFIG) / "words/fake/en")  # no lane ever aligned it
    write_align_manifest(MFA_CONFIG, "fake", {"de": language_stats(1)})
    cfg = dataclasses.replace(MFA_CONFIG, quality_bar=QualityBar(0.05))
    with pytest.raises(ValueError, match=r"fake: the index has \['en'\], neither judged"):
        run_plan(dataclasses.replace(cfg, held_out_pairs={"other/en": "over the bar"}), ["fake"])
    run_plan(dataclasses.replace(cfg, held_out_pairs={"fake/en": "over the bar"}), ["fake"])
    assert set(read_plan(MFA_CONFIG)["language"]) == {"de"}


def test_a_build_without_a_hold_records_no_note(mfa_data):
    write_mfa_tables(MFA_CONFIG, "fake", [fake_clip("de0", language="de")], kept={"de0"})
    run_plan(MFA_CONFIG, ["fake"])
    assert "held_out_note" not in manifest_of(MFA_CONFIG, "fake")


def test_an_uncalibrated_language_is_dropped_and_named_under_a_set_bar(mfa_data):
    clips = [fake_clip("ca0", speaker="c", language="ca"), fake_clip("de0", speaker="d", language="de")]
    write_mfa_tables(MFA_CONFIG, "fake", clips, kept={"ca0", "de0"})
    write_align_manifest(
        MFA_CONFIG, "fake", {"ca": language_stats(0, calibration=UNCALIBRATED), "de": language_stats(1)}
    )
    run_plan(dataclasses.replace(MFA_CONFIG, quality_bar=QualityBar(0.05)), ["fake"])
    manifest = manifest_of(MFA_CONFIG, "fake")
    assert (manifest["failed_languages"], manifest["uncalibrated_languages"]) == (["ca"], ["ca"])
    assert set(read_plan(MFA_CONFIG)["language"]) == {"de"}


def test_the_manifest_records_the_thresholds_of_the_bar_or_none(mfa_data):
    clips = [fake_clip("de0", language="de")]
    write_mfa_tables(MFA_CONFIG, "fake", clips, kept={"de0"})
    write_align_manifest(MFA_CONFIG, "fake", {"de": language_stats(1)})
    run_plan(MFA_CONFIG, ["fake"])
    assert manifest_of(MFA_CONFIG, "fake")["quality_bar"] is None
    run_plan(dataclasses.replace(MFA_CONFIG, quality_bar=QualityBar(0.05)), ["fake"])
    assert manifest_of(MFA_CONFIG, "fake")["quality_bar"] == {"max_failure_rate": 0.05}


# ---------------------------------------------------------------------------------------------------- as-is sources


def test_ami_and_callhome_clips_over_30_s_are_cut_at_gaps_like_voxpopuli():
    for source in ("ami", "callhome"):
        c = clip("m", source, duration_s=70.0)
        rows = clip_rows(c, timing("m", speech=words(80, length=500, gap=300, first=1000)), SLICE)
        assert len(rows) >= 3
        assert all(r["treatment"] == "as_is" and r["duration"] <= 30.0 for r in rows)
        assert sum(len(r["speech_ms"]) for r in rows) == 80


def test_a_callhome_sample_points_at_the_row_of_its_call_and_is_narrow_native():
    c = dataclasses.replace(clip("call", "callhome", duration_s=70.0, offset_s=0.0), row_in_file=7)
    rows = clip_rows(c, timing("call", speech=words(80)), SLICE)
    assert len(rows) >= 3
    assert {(r["audio_format"], r["row_in_file"], r["band"], r["treatment"]) for r in rows} == {
        ("callhome_parquet", 7, "narrow_native", "as_is")
    }
    assert [r["offset"] for r in rows] == sorted(r["offset"] for r in rows)
    assert rows[0]["offset"] == 0.0


def test_every_other_as_is_source_is_read_as_a_file_at_the_wide_band():
    for source in ("ami", "voices", "librivad", "voxpopuli", "speech-commands"):
        (row,) = clip_rows(clip("a", source), timing("a"), SLICE)
        assert (row["audio_format"], row["row_in_file"], row["band"]) == ("file", None, "wide")


@pytest.fixture
def as_is_data(data):
    raw = data / "datasets/raw"
    make_ami_tree(raw / "ami")
    make_callhome_tree(raw / "callhome")
    make_voices_tree(raw / "voices")
    make_librivad_tree(raw / "librivad")
    return data


AS_IS_CONFIG = dataclasses.replace(
    SLICE, name="as-is-test", sources=("ami", "callhome", "voices", "librivad"), languages=None, max_samples=None
)


def test_the_four_sources_used_as_they_are_go_through_index_and_plan(as_is_data):
    run_index(AS_IS_CONFIG)
    run_plan(AS_IS_CONFIG)
    df = read_plan(AS_IS_CONFIG)
    assert set(df["treatment"]) == {"as_is"}
    assert df["shard"].null_count() == df.height
    by_source = {s: df.filter(pl.col("source") == s) for s in AS_IS_CONFIG.sources}
    assert set(by_source["callhome"]["audio_format"]) == {"callhome_parquet"}
    assert by_source["callhome"]["row_in_file"].null_count() == 0
    assert set(by_source["callhome"]["band"]) == {"narrow_native"}
    for source in ("ami", "voices", "librivad"):
        assert set(by_source[source]["audio_format"]) == {"file"}
        assert by_source[source]["row_in_file"].null_count() == by_source[source].height
        assert set(by_source[source]["band"]) == {"wide"}
    # LibriVAD labels are used as they are, without the gap rule.
    assert set(by_source["librivad"]["gap_ms"]) == {0}
    assert set(by_source["ami"]["gap_ms"]) == {AS_IS_CONFIG.gap_ms}
    assert (by_source["callhome"]["speech_ms"].list.len() > 0).all()


def test_a_source_without_speakers_keeps_its_index_whatever_cap_it_records(as_is_data):
    # CallHome has no speaker ID, so `index` capped nothing and its old index is as good as a new one; AMI has speakers.
    cfg = dataclasses.replace(AS_IS_CONFIG, sources=("ami", "callhome"))
    run_index(cfg)
    for source in cfg.sources:
        path = work_dir(cfg) / f"index/{source}.manifest.json"
        manifest = json.loads(path.read_text())
        del manifest["speaker_cap_hours"]  # an index of before the cap was recorded
        path.write_text(json.dumps(manifest))
    assert json.loads((work_dir(cfg) / "index/callhome.manifest.json").read_text())["speakers"] == 0
    with pytest.raises(ValueError, match="index of ami was capped"):
        run_plan(cfg)
    # The re-split reads every source of the build, so the stale index of AMI stops a plan of CallHome alone too.
    with pytest.raises(ValueError, match="index of ami was capped"):
        run_plan(cfg, ["callhome"])
    callhome_only = dataclasses.replace(cfg, sources=("callhome",))
    run_plan(callhome_only)
    assert set(read_plan(callhome_only)["source"]) == {"callhome"}


def test_librivad_and_voices_reserve_no_speaker_and_plan_keeps_every_clip(as_is_data):
    cfg = dataclasses.replace(AS_IS_CONFIG, sources=("voices", "librivad"))
    run_index(cfg)
    run_plan(cfg)
    for source in cfg.sources:
        indexed = asyncio.run(read_parquet(work_dir(cfg) / f"index/{source}.parquet"))
        assert indexed.height > 0
        assert not indexed["reserved"].any()
        assert indexed["speaker"].null_count() == 0
    df = read_plan(cfg)
    assert df.filter(pl.col("source") == "voices").height == 34  # the 36 recordings but the 2 of dev-clean
    assert df.filter(pl.col("source") == "librivad").height == 5 * 4 * 3


@pytest.fixture
def noise_trees(tmp_path, monkeypatch) -> dict[str, Path]:
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path))
    raw = tmp_path / "datasets/raw"
    return {
        "demand": make_demand_tree(raw / "demand"),
        "wham": make_wham_tree(raw / "wham"),
        "musan": make_musan_tree(raw / "musan"),
    }


@pytest.fixture
def full_pool(noise_trees) -> NoisePool:
    return NoisePool(noise_trees["demand"], noise_trees["wham"], noise_trees["musan"])


def reserved_talkers(split_sizes: dict[str, dict[str, int]]) -> TalkerPool:
    """Reserved clips: `split_sizes[split][language]` speakers each, one clip per speaker."""
    clips = [
        talker(f"{split}-{lang}-{i}", lang, split, source="common-voice")
        for split, languages in split_sizes.items()
        for lang, n in languages.items()
        for i in range(n)
    ]
    return TalkerPool(clips, {("common-voice", lang): n for lang, n in SPEAKERS.items()}, FULL.babble_min_speakers)


# Speakers of each language in the source index, reserved or not: kk is under the 50 of `babble_min_speakers`.
SPEAKERS = {"de": 1000, "ja": 1000, "kk": 10, "fr": 1000}
ALL_SPLITS = {s: {"de": 60, "ja": 60, "kk": 3, "fr": 60} for s in ("train", "validation", "test")}
ONLY = {"clean": 0.0, "competing": 0.0, "babble": 0.0, "ssn": 0.0, "city": 0.0} | dict.fromkeys(DEMAND_CATEGORIES, 0.0)


def only(condition: str):
    """`FULL` with every row of one `condition`."""
    return dataclasses.replace(FULL, condition_shares=ONLY | {condition: 1.0})


def rows_with(cfg, n=200, split: Split = "train", language="de", **kwargs):
    return [
        draw_sample(dataclasses.replace(clip(f"c{i}", split=split), language=language), timing(f"c{i}"), cfg, **kwargs)
        for i in range(n)
    ]


def donors(row, pool_clips: dict[str, Clip]) -> list[Clip]:
    return [pool_clips[p] for p in row["noise_source_ids"]]


@pytest.fixture
def talkers() -> TalkerPool:
    return reserved_talkers(ALL_SPLITS)


def by_path(split_sizes: dict) -> dict[str, Clip]:
    return {
        c.path: c
        for split, languages in split_sizes.items()
        for lang, n in languages.items()
        for c in (talker(f"{split}-{lang}-{i}", lang, split, source="common-voice") for i in range(n))
    }


@pytest.mark.parametrize(("split", "folder"), [("train", "tr"), ("validation", "cv"), ("test", "tt")])
def test_city_noise_is_a_wham_file_of_the_rows_split_with_its_channel(full_pool, split, folder):
    rows = rows_with(only("city"), 60, split, pool=full_pool)
    for r in rows:
        [path], [offset] = r["noise_source_ids"], r["noise_offsets"]
        file, _, channel = path.partition("#")
        assert file.startswith(f"datasets/raw/wham/wham_noise/{folder}/")
        assert channel in ("0", "1")
        assert 0 <= offset < 1600


def test_tt_never_reaches_train(full_pool):
    for split in ("train", "validation"):
        rows = rows_with(only("city"), 100, split, pool=full_pool)
        assert not any("/tt/" in p for r in rows for p in r["noise_source_ids"])


def test_musan_files_reach_the_demand_categories_of_their_table_row(full_pool):
    categories = musan_noise_categories()
    seen = set()
    for category in ("nature", "street"):
        for r in rows_with(only(category), 400, pool=full_pool):
            [path] = r["noise_source_ids"]
            if "/musan/" in path:
                seen.add(category)
                assert categories[path.rpartition("/")[2].removesuffix(".wav")] == category
    assert seen == {"nature", "street"}


def test_babble_has_six_different_reserved_talkers_of_the_rows_language_and_split(talkers):
    clips = by_path(ALL_SPLITS)
    for split in ("train", "validation", "test"):
        rows = rows_with(only("babble"), 60, split, talkers=talkers)
        assert {len(r["noise_source_ids"]) for r in rows} == {6}
        for r in rows:
            picked = donors(r, clips)
            assert {c.split for c in picked} == {split}
            assert {c.language for c in picked} == {"de"}
            assert len({c.speaker for c in picked}) == 6
            assert all(c.reserved for c in picked)
            assert len(r["noise_offsets"]) == 6
            assert all(o == 0 for o in r["noise_offsets"])


def test_babble_offsets_start_inside_a_donor_longer_than_the_sample():
    long = TalkerPool(
        [dataclasses.replace(talker(f"l{i}", source="common-voice"), duration_s=60.0) for i in range(10)],
        {("common-voice", "de"): 1000},
        1,
    )
    rows = rows_with(only("babble"), 50, talkers=long)
    offsets = [o for r in rows for o in r["noise_offsets"]]
    assert all(0 <= o <= (60 * 16000 - r["total_n"]) for r in rows for o in r["noise_offsets"])
    assert max(offsets) > 16000


def test_babble_japanese_takes_any_language_half_the_time(talkers):
    clips = by_path(ALL_SPLITS)
    rows = rows_with(only("babble"), 600, language="ja", talkers=talkers)
    same = [all(c.language == "ja" for c in donors(r, clips)) for r in rows]
    assert sum(same) / len(same) == pytest.approx(0.5, abs=0.05)


def test_a_small_language_borrows_its_babble_from_every_language(talkers):
    clips = by_path(ALL_SPLITS)
    picked = [c for r in rows_with(only("babble"), 60, language="kk", talkers=talkers) for c in donors(r, clips)]
    assert {c.language for c in picked} == {"de", "ja", "kk", "fr"}


def test_ssn_is_fitted_to_one_reserved_talker(talkers):
    clips = by_path(ALL_SPLITS)
    for split in ("train", "test"):
        for r in rows_with(only("ssn"), 30, split, talkers=talkers):
            [c] = donors(r, clips)
            assert (c.split, c.language, c.reserved) == (split, "de", True)


def test_competing_rules(talkers, rirs):
    clips = by_path(ALL_SPLITS)
    rows = rows_with(only("competing"), 300, talkers=talkers, rirs=rirs)
    for r in rows:
        segments = r["segments"]
        assert 1 <= len(segments) <= 3
        covered = np.zeros(r["total_n"], bool)
        for s in segments:
            assert 0 <= s["start_n"] < s["end_n"] <= r["total_n"]
            assert not covered[s["start_n"] : s["end_n"]].any()
            covered[s["start_n"] : s["end_n"]] = True
            assert 1000 <= s["lowpass_hz"] <= 4000
            assert s["rir_id"]
            donor = clips[s["source_path"]]
            assert donor.reserved
            assert (donor.split, donor.language) == ("train", "de")
            assert 0 <= s["source_offset_n"] <= max(0, round(donor.duration_s * 16000) - (s["end_n"] - s["start_n"]))
        assert 0.10 <= covered.mean() <= 0.50
        assert 0 <= r["tir_db"] <= 15
        assert r["snr_db"] is None
        assert -90 <= r["dither_dbfs"] <= -70
        assert r["noise_source_ids"] == []


def test_competing_coverage_and_tir_spread_over_their_ranges(talkers, rirs):
    rows = rows_with(only("competing"), 400, talkers=talkers, rirs=rirs)
    coverage = [sum(s["end_n"] - s["start_n"] for s in r["segments"]) / r["total_n"] for r in rows]
    assert min(coverage) < 0.15
    assert max(coverage) > 0.45
    assert {len(r["segments"]) for r in rows} == {1, 2, 3}
    tir = [r["tir_db"] for r in rows]
    assert min(tir) < 1.5
    assert max(tir) > 13.5


@pytest.mark.parametrize("split", ["train", "validation", "test"])
def test_every_competing_segment_has_a_rir_of_its_own_split_and_rooms_stay_disjoint(talkers, rirs, split):
    rooms = {
        s: {
            room_of(rir_root(), data_dir() / seg["rir_id"])
            for r in rows_with(only("competing"), 150, s, talkers=talkers, rirs=rirs)
            for seg in r["segments"]
        }
        for s in ("train", "validation", "test")
    }
    assert rooms[split]
    assert rooms[split] <= set(rirs.rooms(split))
    assert all(rooms[a].isdisjoint(rooms[b]) for a in rooms for b in rooms if a < b)


def test_reserved_talkers_do_not_move_any_other_draw(talkers, rirs, full_pool):
    for cfg in (only("babble"), only("competing"), FULL):
        a = rows_with(cfg, 20, pool=full_pool, rirs=rirs)
        b = rows_with(cfg, 20, pool=full_pool, rirs=rirs, talkers=talkers)
        for x, y in zip(a, b, strict=True):
            talker_columns = {"noise_source_ids", "noise_offsets", "segments", "tir_db", "talker_spares"}
            moved = {k for k in x if x[k] != y[k]}
            assert moved <= talker_columns
            if x["condition"] not in ("babble", "ssn", "competing"):
                assert not moved


def test_a_missing_rir_tree_moves_nothing_in_the_talker_draws(talkers, rirs):
    with_rirs = rows_with(only("competing"), 30, talkers=talkers, rirs=rirs)
    without = rows_with(only("competing"), 30, talkers=talkers)
    for x, y in zip(with_rirs, without, strict=True):
        assert [s | {"rir_id": None} for s in x["segments"]] == y["segments"]
        assert {k: v for k, v in x.items() if k not in ("segments", "rir_id")} == {
            k: v for k, v in y.items() if k not in ("segments", "rir_id")
        }


def test_a_talker_row_drawn_without_a_pool_has_no_donors():
    for condition in ("babble", "ssn", "competing"):
        for r in rows_with(only(condition), 5):
            assert r["noise_source_ids"] == []
            assert r["segments"] == []
            assert r["tir_db"] is None


GOLDEN_SOURCES = ("common-voice", "mls", "fleurs", "swc", "voxpopuli")


def golden_clips() -> list[tuple[Clip, Timing]]:
    """200 clips over five sources (four augmented, the cut ones included, and one as-is that is cut), the three splits
    and four languages, as every combination comes up. Every eighth clip of a cutting source is 45 s long and so gives
    several rows.
    """
    clips = []
    for i in range(200):
        source, split, language = (
            GOLDEN_SOURCES[i % 5],
            ("train", "validation", "test")[i % 3],
            ("de", "ja", "kk", "fr")[i % 4],
        )
        long = i % 8 == 0 and source in ("mls", "swc", "voxpopuli")
        duration_s = 45.0 if long else 2.0 + 0.5 * (i % 7)
        speech = (
            [(k * 2000 + 100, k * 2000 + 1300) for k in range(22)]
            if long
            else [(100 + 10 * (i % 5), 700 + 100 * (i % 4))]
        )
        mask = [(1500, 1600)] if i % 11 == 0 and not long else []
        path = f"datasets/raw/{source}/g{i}.ogg"
        speaker = f"s{i % 17}"
        clips.append(
            (
                Clip(f"g{i}", source, language, speaker, split, path, 0.5 * (i % 3), duration_s, "CC0", None),  # pyright: ignore[reportArgumentType]
                Timing(f"g{i}", "word", speech, mask, None, "t"),
            )
        )
    return clips


def canonical(value):
    """`value` as JSON data: floats rounded to 6 decimals (a draw of NumPy's `Generator` is exact, but the last digits
    of a derived float are not worth pinning), keys sorted.
    """
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in sorted(value.items())}
    if isinstance(value, list | tuple):
        return [canonical(v) for v in value]
    return round(value, 6) if isinstance(value, float) else value


def test_the_rows_of_two_hundred_clips_are_byte_for_byte_those_of_the_plan_at_this_commit(rirs, full_pool):
    # A plan row must not change whatever the code under it is simplified to, so this pins a digest of 200+ drawn rows,
    # every column, from the real draw over every condition of FULL. The digest holds for the NumPy of `uv.lock` (the
    # bit generator is stable across versions, the draw methods are not promised to be) and for the synthetic trees of
    # `noise_support`, `demand_support` and `rir_support`; a bump of NumPy or a change of a tree regenerates it, on
    # purpose and after a look at what moved. A draw that moves in a refactor changes it too: that is what it is for.
    donors = [
        talker(f"{source}-{split}-{lang}-{i}", lang, split, source=source)
        for source in ("common-voice", "mls", "swc")  # FLEURS takes the talkers of Common Voice
        for split, languages in ALL_SPLITS.items()
        for lang, n in languages.items()
        for i in range(n)
    ]
    pool = TalkerPool(
        donors, {(s, lang): n for s in ("common-voice", "mls", "swc") for lang, n in SPEAKERS.items()}, 50
    )
    rows = [
        r
        for clip_, timing_ in golden_clips()
        for r in plan_module.clip_rows(clip_, timing_, FULL, full_pool, rirs=rirs, talkers=pool)
    ]
    frame = pl.DataFrame(rows, schema=plan_module.PLAN_SCHEMA).with_columns(
        in_small=pl.col("rank") % 4 == 0, in_medium=pl.col("rank") % 2 == 0
    )
    sharded = assign_shards(frame, FULL.flac_mb_per_hour * 1e6, target_bytes=1_000_000).sort("sample_id").to_dicts()
    assert len(sharded) >= 200
    assert {r["condition"] for r in sharded} == {"as_is", *FULL.condition_shares}
    assert {r["split"] for r in sharded} == {"train", "validation", "test"}
    assert {r["language"] for r in sharded} == {"de", "ja", "kk", "fr"}
    assert len({r["shard"] for r in sharded}) > 10
    assert any(r["segments"] and r["talker_spares"] and r["rir_id"] for r in sharded)
    assert (
        hashlib.sha256(json.dumps(canonical(sharded)).encode()).hexdigest()
        == "34e2e1b2c3b6c74cb5d63dc9150324a0ee79c0fe9e5d94983bfa52d7345d25b8"
    )


def talker_reads(row) -> list[tuple[str, int, int]]:
    """(path, offset, span) of each primary talker read of `row`, in the order of `talker_spares`."""
    if row["condition"] == "competing":
        return [(s["source_path"], s["source_offset_n"], s["end_n"] - s["start_n"]) for s in row["segments"]]
    return [(p, o, row["total_n"]) for p, o in zip(row["noise_source_ids"], row["noise_offsets"], strict=True)]


def long_talkers(speakers: int, seconds: float = 60.0) -> dict[str, Clip]:
    clips = [dataclasses.replace(talker(f"l{i}", source="common-voice"), duration_s=seconds) for i in range(speakers)]
    return {c.path: c for c in clips}


@pytest.mark.parametrize(("condition", "n_reads"), [("babble", {6}), ("ssn", {1}), ("competing", {1, 2, 3})])
def test_every_talker_read_has_three_spare_reads_of_other_talkers(condition, n_reads, rirs):
    clips = long_talkers(60)
    pool = TalkerPool(clips.values(), {("common-voice", "de"): 1000}, 1)
    rows = rows_with(only(condition), 100, talkers=pool, rirs=rirs)
    assert {len(r["talker_spares"]) for r in rows} == n_reads
    offsets = []
    for r in rows:
        used = [clips[path] for path, _, _ in talker_reads(r)]
        for (_, _, span_n), spares in zip(talker_reads(r), r["talker_spares"], strict=True):
            assert len(spares) == 3
            for spare in spares:
                donor = clips[spare["source_path"]]
                assert 0 <= spare["source_offset_n"] <= round(donor.duration_s * 16000) - span_n
                offsets.append(spare["source_offset_n"])
                used.append(donor)
        assert len({c.path for c in used}) == len(used)
        assert len({c.speaker for c in used}) == len(used)
        assert r["talker_used"] == []
    assert len(set(offsets)) > len(offsets) / 2  # each spare has an offset of its own


@pytest.mark.parametrize("condition", ["babble", "ssn", "competing"])
def test_every_talker_offset_is_drawn_over_the_span_of_its_read(condition, rirs, monkeypatch):
    # An offset drawn over a longer span still lies inside the clip, so the span the draw gets is checked itself.
    drawn, offset_of = [], plan_module.talker_offset

    def recording(donor, span_n, rng):
        drawn.append((donor.path, span_n))
        return offset_of(donor, span_n, rng)

    monkeypatch.setattr(plan_module, "talker_offset", recording)
    pool = TalkerPool(long_talkers(60).values(), {("common-voice", "de"): 1000}, 1)
    expected = []
    for r in rows_with(only(condition), 50, talkers=pool, rirs=rirs):
        reads = talker_reads(r)
        expected += [(path, span_n) for path, _, span_n in reads]
        for (_, _, span_n), spares in zip(reads, r["talker_spares"], strict=True):
            expected += [(spare["source_path"], span_n) for spare in spares]
    assert drawn == expected


@pytest.mark.parametrize("split", ["train", "validation", "test"])
def test_spare_talkers_follow_the_language_and_split_rules(talkers, split):
    clips = by_path(ALL_SPLITS)
    for r in rows_with(only("babble"), 40, split, talkers=talkers):
        spares = [clips[s["source_path"]] for read in r["talker_spares"] for s in read]
        assert {(c.split, c.language, c.reserved) for c in spares} == {(split, "de", True)}


@pytest.mark.parametrize("condition", ["babble", "competing"])
def test_spare_japanese_talkers_follow_the_any_language_coin_of_their_sample(condition, rirs, monkeypatch):
    # So few of the pool are `ja` that the spares show the coin of their sample: all `ja` for an own coin, not for a
    # borrowed one. The coin is the `borrow` of the call that draws the primaries (the spare calls have `taken`).
    clips = by_path({"train": {"ja": 100, "de": 4000}})
    pool = TalkerPool(clips.values(), {("common-voice", "ja"): 1000}, 50)
    coins, draw = [], pool.draw

    def recording(*args, taken=(), borrow=None):
        if not taken:
            coins.append(borrow)
        return draw(*args, taken=taken, borrow=borrow)

    monkeypatch.setattr(pool, "draw", recording)
    rows = [r for r in rows_with(only(condition), 600, language="ja", talkers=pool, rirs=rirs) if r["talker_spares"]]
    assert len(coins) == len(rows)
    for r, borrowed in zip(rows, coins, strict=True):
        spares = [clips[s["source_path"]].language for read in r["talker_spares"] for s in read]
        if borrowed:
            assert spares.count("ja") < len(spares)
        else:
            assert set(spares) == {"ja"}
    assert coins.count(False) / len(coins) == pytest.approx(0.5, abs=0.07)


@pytest.mark.parametrize(("clips_in_pool", "spares"), [(1, 0), (2, 1), (4, 3), (6, 3)])
def test_a_small_pool_gives_fewer_spares_and_never_a_talker_of_the_sample_again(clips_in_pool, spares):
    pool = TalkerPool(long_talkers(clips_in_pool).values(), {("common-voice", "de"): 1000}, 1)
    for r in rows_with(only("ssn"), 20, talkers=pool):
        [read] = r["talker_spares"]
        paths = r["noise_source_ids"] + [s["source_path"] for s in read]
        assert len(read) == spares
        assert len(set(paths)) == len(paths)


def test_babble_over_a_pool_with_no_talker_left_has_empty_spare_lists():
    pool = TalkerPool(long_talkers(4).values(), {("common-voice", "de"): 1000}, 1)
    [r] = rows_with(only("babble"), 1, talkers=pool)
    assert r["talker_spares"] == [[]] * 6


def test_the_spare_draw_moves_no_other_column(talkers, rirs, full_pool, monkeypatch):
    configs = [only("babble"), only("ssn"), only("competing"), FULL]
    kwargs = {"pool": full_pool, "rirs": rirs, "talkers": talkers}
    with_spares = [rows_with(cfg, 40, language=lang, **kwargs) for cfg in configs for lang in ("de", "ja", "kk")]
    monkeypatch.setattr(plan_module, "TALKER_SPARES", 0)
    without = [rows_with(cfg, 40, language=lang, **kwargs) for cfg in configs for lang in ("de", "ja", "kk")]
    for x, y in zip(chain(*with_spares), chain(*without), strict=True):
        assert {k: v for k, v in x.items() if k != "talker_spares"} == {
            k: v for k, v in y.items() if k != "talker_spares"
        }
        assert y["talker_spares"] == [[]] * len(x["talker_spares"])


@pytest.mark.parametrize("condition", ["babble", "ssn", "competing"])
def test_the_same_sample_has_the_same_primary_reads_with_spares_and_without(condition, rirs, monkeypatch):
    # The spares are drawn after the primaries, from a stream of their own, so how many there are moves no read, no
    # offset and no other column of the sample.
    pool = TalkerPool(long_talkers(60).values(), {("common-voice", "de"): 1000}, 1)
    with_spares = rows_with(only(condition), 30, talkers=pool, rirs=rirs)
    monkeypatch.setattr(plan_module, "TALKER_SPARES", 0)
    without = rows_with(only(condition), 30, talkers=pool, rirs=rirs)
    for x, y in zip(with_spares, without, strict=True):
        assert all(len(read) == 3 for read in x["talker_spares"])
        assert not any(y["talker_spares"])
        assert talker_reads(x) == talker_reads(y)
        assert {k: v for k, v in x.items() if k != "talker_spares"} == {
            k: v for k, v in y.items() if k != "talker_spares"
        }


@pytest.mark.parametrize("condition", ["babble", "ssn", "competing"])
def test_the_spare_reads_are_drawn_from_the_spare_stream_of_the_sample_and_not_the_one_the_primaries_used(
    condition, rirs, monkeypatch
):
    # Streams of their own keep an absent pool, RIR tree or spare count from moving another draw (owner, 2026-12-01).
    # A spare draw that goes on from the primaries' generator moves no primary, since it comes last, so the state it
    # starts from is what tells the streams apart: a fresh `default_rng([seed, 11])`.
    started, spares = [], plan_module._draw_spares

    def recording(*args):
        started.append(args[-1].bit_generator.state)
        return spares(*args)

    monkeypatch.setattr(plan_module, "_draw_spares", recording)
    pool = TalkerPool(long_talkers(60).values(), {("common-voice", "de"): 1000}, 1)
    rows = rows_with(only(condition), 10, talkers=pool, rirs=rirs)
    assert all(row["talker_spares"] for row in rows)
    assert started == [np.random.default_rng([row["seed"], 11]).bit_generator.state for row in rows]


def test_rows_without_a_talker_read_have_empty_spare_columns(talkers):
    no_pool = rows_with(only("babble"), 3)
    clean = rows_with(only("clean"), 3, talkers=talkers)
    as_is = [draw_sample(clip(source="librivad"), timing(), FULL, talkers=talkers)]
    for r in no_pool + clean + as_is:
        assert (r["talker_spares"], r["talker_used"]) == ([], [])


def test_the_spare_columns_survive_the_plan_parquet(tmp_path, talkers, rirs):
    rows = rows_with(only("competing"), 5, talkers=talkers, rirs=rirs) + rows_with(only("clean"), 2)
    schema = {k: plan_module.PLAN_SCHEMA[k] for k in ("talker_spares", "talker_used")}
    frame = pl.DataFrame([{k: r[k] for k in schema} for r in rows], schema=schema)
    pl.concat([frame.head(5), frame.tail(2)]).write_parquet(tmp_path / "spares.parquet")
    assert pl.read_parquet(tmp_path / "spares.parquet").to_dicts() == [{k: r[k] for k in schema} for r in rows]


def test_the_talker_conditions_have_no_snr_unless_they_are_noise():
    competing = rows_with(only("competing"), 5)
    assert all(r["snr_db"] is None for r in competing)
    assert all(r["snr_db"] in FULL.snr_grid_db for r in rows_with(only("babble"), 20))


def test_slice_rows_carry_transients_and_still_plan_and_repeat(pool):
    rows = [draw_sample(clip(f"c{i}"), timing(f"c{i}"), SLICE, pool) for i in range(300)]
    with_transients = [r for r in rows if r["transients"]]
    assert 0.2 < len(with_transients) / len(rows) < 0.4
    assert rows[0] == draw_sample(clip("c0"), timing("c0"), SLICE, pool)


@pytest.fixture
def all_conditions_data(tmp_path, monkeypatch):
    """A SWC tree of many articles by many readers, with DEMAND, WHAM!, MUSAN and RIR trees beside it."""
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path))
    raw = tmp_path / "datasets/raw"
    raw.mkdir(parents=True)
    (raw / "swc").mkdir()
    (raw / "swc/manifest.json").write_text(json.dumps({"dataset": "swc", "tree_sha256": "f" * 64}))
    for i in range(90):
        add_article(raw / "swc", "german", f"Art{i:02d}", f"Reader{i % 30:02d}")
    make_demand_tree(raw / "demand")
    make_wham_tree(raw / "wham")
    make_musan_tree(raw / "musan")
    make_rir_tree(raw / "rirs")
    return tmp_path


FULL_CONDITIONS = dataclasses.replace(
    FULL,
    name="openvad-slice",  # the work directory the helpers above read
    sources=("swc",),
    languages=("de",),
    babble_min_speakers=3,
)


def test_run_plan_builds_every_condition_from_reserved_clips_of_the_index(all_conditions_data):
    cfg = FULL_CONDITIONS
    run_index(cfg)
    run_plan(cfg)
    plan = plan_of()
    index = asyncio.run(read_parquet(all_conditions_data / "datasets/processed/work/openvad-slice/index/swc.parquet"))
    reserved = index.filter(pl.col("reserved"))
    assert reserved.height >= 3
    assert set(plan["condition"]) == {"clean", "competing", "babble", "ssn", "city", *DEMAND_CATEGORIES}
    # Reserved speakers are never foreground, and are the only talkers.
    assert not set(plan["speaker"]) & set(reserved["speaker"])
    reserved_paths = set(reserved["path"])
    for r in plan.filter(pl.col("condition").is_in(["babble", "ssn"])).iter_rows(named=True):
        assert set(r["noise_source_ids"]) <= reserved_paths
        assert len(r["noise_source_ids"]) == (6 if r["condition"] == "babble" else 1)
    for r in plan.filter(pl.col("condition") == "competing").iter_rows(named=True):
        assert {s["source_path"] for s in r["segments"]} <= reserved_paths
    for r in plan.filter(pl.col("condition").is_in(["city", *DEMAND_CATEGORIES])).iter_rows(named=True):
        assert (all_conditions_data / r["noise_source_ids"][0].partition("#")[0]).is_file()
    assert plan.filter(pl.col("transients").list.len() > 0).height > 0


def test_a_rerun_of_the_full_condition_plan_is_identical(all_conditions_data):
    run_index(FULL_CONDITIONS)
    run_plan(FULL_CONDITIONS)
    first = plan_of()
    run_plan(FULL_CONDITIONS)
    assert plan_of().equals(first)


def test_only_reserved_clips_of_the_augmented_sources_become_talkers(as_is_data):
    cfg = dataclasses.replace(
        AS_IS_CONFIG,
        name="openvad-slice",
        sources=("swc", "ami", "librivad"),
        condition_shares={"babble": 0.5, "competing": 0.5},
    )
    run_index(cfg)
    index_dir = as_is_data / "datasets/processed/work/openvad-slice/index"
    # Even a LibriVAD or AMI clip that is flagged reserved is not a talker: the first is not reserved by design, the
    # second is a span of a recording with other speakers in it.
    for name, flagged in (
        ("swc", pl.col("clip_id") == "english/Aaa"),
        ("ami", pl.lit(True)),
        ("librivad", pl.lit(True)),
    ):
        frame = asyncio.run(read_parquet(index_dir / f"{name}.parquet")).with_columns(reserved=flagged)
        asyncio.run(write_parquet({index_dir / f"{name}.parquet": frame.lazy()}))
    run_plan(cfg)
    rows = plan_of().filter(pl.col("source") == "swc")
    donors = {p for ids in rows["noise_source_ids"] for p in ids} | {
        s["source_path"] for ss in rows["segments"] for s in ss
    }
    assert donors
    assert all(p.startswith("datasets/raw/swc/") and p.endswith("english/Aaa/audio.ogg") for p in donors)


def competing_segments_of(total_n: int, seeds: range, talkers, cfg=FULL) -> list[list[dict]]:
    return [
        plan_module._draw_segments(clip("fg"), total_n, cfg, talkers, None, np.random.default_rng([s, 10]))[0]
        for s in seeds
    ]


def test_no_competing_segment_is_under_the_floor_in_20000_full_draws(talkers):
    floor_n = FULL.competing_min_segment_ms * 16
    shortest = min(
        s["end_n"] - s["start_n"] for segs in competing_segments_of(160000, range(20000), talkers) for s in segs
    )
    assert shortest >= floor_n == 3200


def test_the_floor_holds_at_the_shortest_sample_that_fits_a_segment_and_coverage_stays_in_range(talkers):
    # 0.4 s: the 50% cap holds exactly one segment of the 200 ms floor. A shorter sample has no competing talker.
    total_n = 6400
    assert plan_module._holds_a_segment(total_n, FULL)
    assert not plan_module._holds_a_segment(total_n - 2, FULL)
    for total in (total_n, 6401, 9000, 16000, 48000):
        for segs in competing_segments_of(total, range(1500), talkers):
            lengths = [s["end_n"] - s["start_n"] for s in segs]
            assert min(lengths) >= 3200
            assert 1 <= len(segs) <= 3
            assert 0.10 * total - 1 <= sum(lengths) <= 0.50 * total
            ordered = sorted((s["start_n"], s["end_n"]) for s in segs)
            assert ordered[0][0] >= 0
            assert ordered[-1][1] <= total
            assert all(a[1] <= b[0] for a, b in pairwise(ordered))


def test_a_sample_too_short_for_a_segment_is_planned_clean_with_its_dither(talkers):
    short = dataclasses.replace(clip("short", duration_s=0.1), language="de")
    row = draw_sample(short, timing("short", speech=((0, 100),)), only("competing"), talkers=talkers)
    assert row["total_n"] < 6400
    assert (row["condition"], row["segments"], row["tir_db"], row["snr_db"]) == ("clean", [], None, None)
    assert -90 <= row["dither_dbfs"] <= -70


def source_clips(source: str, n: int = 80, language: str = "de") -> list[Clip]:
    return [talker(f"{source}-{i}", language, "train", source=source) for i in range(n)]


def test_adding_a_source_leaves_the_talker_rows_of_another_source_unchanged():
    x, y = source_clips("swc"), source_clips("common-voice")
    counts = {("swc", "de"): 1000, ("common-voice", "de"): 1000}
    alone, together = TalkerPool(x, counts, 50), TalkerPool(x + y, counts, 50)
    for condition in ("babble", "ssn", "competing"):
        cfg = only(condition)
        for i in range(100):
            fg = dataclasses.replace(clip(f"s{i}", source="swc"), language="de")
            a = draw_sample(fg, timing(f"s{i}"), cfg, talkers=alone)
            b = draw_sample(fg, timing(f"s{i}"), cfg, talkers=together)
            assert a == b
            assert a["condition"] == condition


def test_a_row_of_the_added_source_draws_from_its_own_reserved_speakers():
    x, y = source_clips("swc"), source_clips("common-voice")
    pool = TalkerPool(x + y, {("swc", "de"): 1000, ("common-voice", "de"): 1000}, 50)
    for i in range(30):
        row = draw_sample(clip(f"cv{i}", source="common-voice"), timing(f"cv{i}"), only("babble"), talkers=pool)
        assert all(p.startswith("datasets/raw/common-voice/") for p in row["noise_source_ids"])


@pytest.mark.parametrize("condition", ["babble", "ssn", "competing"])
def test_fleurs_takes_its_talkers_and_their_spares_from_the_declared_donor_source(condition):
    pool = TalkerPool(source_clips("common-voice"), {("common-voice", "de"): 1000}, 50)
    assert FULL.talker_donors == {"fleurs": "common-voice"}
    for i in range(20):
        row = draw_sample(clip(f"f{i}", source="fleurs"), timing(f"f{i}"), only(condition), talkers=pool)
        reads = [path for path, _, _ in talker_reads(row)]
        spares = [spare["source_path"] for read in row["talker_spares"] for spare in read]
        assert reads
        assert len(spares) == 3 * len(row["talker_spares"]) > 0
        assert all(path.startswith("datasets/raw/common-voice/") for path in reads + spares)


def test_a_config_with_fleurs_talkers_and_no_donor_source_is_refused_before_any_source_is_planned(data):
    cfg = dataclasses.replace(FULL, name="no-donor", sources=("fleurs", "mls"), languages=None)
    with pytest.raises(ValueError, match="talkers of fleurs come from common-voice"):
        run_plan(cfg)
    clean = dataclasses.replace(cfg, condition_shares={"clean": 1.0})
    assert plan_module._needs_talkers(clean) == []  # no talker condition, no donor needed


BABBLE_HALF = {"clean": 0.5, "babble": 0.5}


def test_the_talker_pool_counts_the_speakers_of_a_language_in_the_index_reserved_or_not(data):
    cfg = dataclasses.replace(
        CONFIG, name="speakers-test", sources=("mls",), babble_min_speakers=50, condition_shares=BABBLE_HALF
    )
    clips = [talker(f"kk{i}", "kk", "train") for i in range(10)] + [talker(f"de{i}", "de", "train") for i in range(60)]
    clips = [dataclasses.replace(c, reserved=False) for c in clips]
    write_index(cfg, "mls", clips, {"kk0", "de0", "de1", "de2"})
    pool = plan_module._talker_pool(cfg)
    # kk: 10 speakers in the source, under 50: borrows from every language. de: 60, over 50: stays, then fills.
    kk = Counter(c.language for i in range(100) for c in pool.draw("mls", "kk", "train", 4, np.random.default_rng(i)))
    assert kk["de"] > 0
    de = [pool.draw("mls", "de", "train", 3, np.random.default_rng(i)) for i in range(100)]
    assert all({c.language for c in picked} == {"de"} and len(picked) == 3 for picked in de)


def test_a_split_with_rows_and_no_reserved_clip_to_draw_from_is_refused_before_planning(data, monkeypatch):
    cfg = dataclasses.replace(CONFIG, name="split-test", sources=("mls",), condition_shares=BABBLE_HALF)
    patch_adapters(cfg, monkeypatch)
    clips = [talker(f"t{i}", "de", "train") for i in range(6)] + [talker(f"v{i}", "de", "validation") for i in range(6)]
    write_index(cfg, "mls", [dataclasses.replace(c, reserved=False) for c in clips], {"t0", "t1"})
    with pytest.raises(ValueError, match="rows in validation, where mls has no reserved clip"):
        run_plan(cfg)
    assert not (work_dir(cfg) / "plan").exists()


def test_a_competing_share_without_rooms_is_refused_before_any_work(data):
    with pytest.raises(ValueError, match="needs room_p above 0"):
        run_plan(dataclasses.replace(FULL, name="no-rooms", room_p=0.0))
    no_competing = dataclasses.replace(CONFIG, room_p=0.0, condition_shares={"clean": 0.5, "office": 0.5})
    run_index(no_competing)
    run_plan(no_competing)  # the other conditions need no RIR


# ---------------------------------------------------------------------------------------------------- release


def released(mfa_data):
    """`MFA_CONFIG` with three aligned clips whose tables are frozen, and the configuration that names that release."""
    clips = [fake_clip(f"de{i}", speaker=f"d{i}", language="de") for i in range(3)]
    write_mfa_tables(MFA_CONFIG, "fake", clips, kept={c.clip_id for c in clips})
    write_align_manifest(MFA_CONFIG, "fake", {"de": language_stats(3)})
    return dataclasses.replace(MFA_CONFIG, alignment_release=release.write_release(MFA_CONFIG))


def test_a_plan_over_the_released_tables_records_the_release_hash(mfa_data):
    cfg = released(mfa_data)
    run_plan(cfg, ["fake"])
    manifest = manifest_of(cfg, "fake")
    assert manifest["alignment_release"] == {
        "enforced": True,
        "release_sha256": cfg.alignment_release,
        "read_sha256": cfg.alignment_release,
        "sources": ["fake"],
        "files": 3,  # one words table, one drop table and the align manifest
    }
    assert manifest["config_sha256"] == config_hash(cfg) != config_hash(MFA_CONFIG)
    assert read_plan(cfg).height == 3


def test_a_plan_over_tables_that_are_not_the_released_ones_is_refused_and_writes_nothing(mfa_data):
    cfg = released(mfa_data)
    table = work_dir(cfg) / "words/fake/de/00000.parquet"
    table.write_bytes(table.read_bytes() + b"\0")
    with pytest.raises(release.ReleaseError, match=r"changed since the release.*fake/de/00000\.parquet"):
        run_plan(cfg, ["fake"])
    assert not (work_dir(cfg) / "plan").exists()
    assert not list((data_dir() / "cache").glob("plan-*"))  # the locks are released


def test_a_plan_over_a_table_that_the_release_does_not_list_is_refused(mfa_data):
    cfg = released(mfa_data)
    folder = work_dir(cfg) / "words/fake/de"
    (folder / "00001.parquet").write_bytes((folder / "00000.parquet").read_bytes())
    with pytest.raises(release.ReleaseError, match=r"not in the release.*fake/de/00001\.parquet"):
        run_plan(cfg, ["fake"])
    assert not (work_dir(cfg) / "plan").exists()


def test_a_plan_without_a_release_says_so_and_records_what_it_read(mfa_data):
    cfg = released(mfa_data)
    run_plan(MFA_CONFIG, ["fake"])
    record = manifest_of(MFA_CONFIG, "fake")["alignment_release"]
    assert (record["enforced"], record["release_sha256"], record["files"]) == (False, None, 3)
    assert record["read_sha256"] == cfg.alignment_release  # the same tables: the digest is the release's


def test_a_source_without_mfa_tables_reads_no_release_and_records_none(two):
    run_plan(dataclasses.replace(two, alignment_release="f" * 64), ["mls"])  # no release.json is needed
    assert manifest_of(two, "mls")["alignment_release"] is None


def test_the_command_line_turns_a_release_refusal_into_an_exit_with_the_message(monkeypatch):
    def refuse(cfg, sources):
        raise release.ReleaseError("fake: 1 file changed since the release: fake/de/00000.parquet")

    monkeypatch.setattr(plan_module, "run_plan", refuse)
    with pytest.raises(SystemExit, match="changed since the release"):
        plan_module.main(["--config", "full"])


def change_after_planning(monkeypatch, cfg, change):
    """Run `change(words dir of fake/de)` once the first source is planned, as a lane that writes meanwhile would."""
    real = plan_module._plan_source

    def planned(*args, **kwargs):
        result = real(*args, **kwargs)
        change(work_dir(cfg) / "words/fake/de")
        return result

    monkeypatch.setattr(plan_module, "_plan_source", planned)


def a_new_batch(folder):
    (folder / "00001.parquet").write_bytes(b"a batch that was not there")


def a_rewritten_table(folder):
    (folder / "00000.parquet").write_bytes((folder / "00000.parquet").read_bytes() + b"0")


def a_touched_table(folder):
    stat = (folder / "00000.parquet").stat()
    os.utime(folder / "00000.parquet", ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))


def a_removed_drop_table(folder):
    (folder / "dropped/00000.parquet").unlink()


CHANGES = [a_new_batch, a_rewritten_table, a_touched_table, a_removed_drop_table]


@pytest.mark.parametrize("change", CHANGES)
def test_tables_that_change_while_plan_runs_stop_it_before_it_writes(mfa_data, monkeypatch, change):
    cfg = released(mfa_data)
    change_after_planning(monkeypatch, cfg, change)
    with pytest.raises(release.ReleaseError, match="changed while"):
        run_plan(cfg, ["fake"])
    assert not (work_dir(cfg) / "plan").exists()
    assert not list((data_dir() / "cache").glob("plan-*"))


def test_without_a_release_the_digest_it_records_must_still_be_the_tables_it_read(mfa_data, monkeypatch):
    released(mfa_data)
    change_after_planning(monkeypatch, MFA_CONFIG, a_new_batch)
    with pytest.raises(release.ReleaseError, match="changed while"):
        run_plan(MFA_CONFIG, ["fake"])
    assert not (work_dir(MFA_CONFIG) / "plan").exists()


def test_a_language_exactly_at_the_failure_bar_stays_and_one_failure_more_in_nineteen_clips_is_dropped(data):
    cfg = dataclasses.replace(MFA_CONFIG, quality_bar=QualityBar(0.05))
    (work_dir(cfg) / "words/fake").mkdir(parents=True)
    # `en`: 1 failure of 20 sent is exactly 5%, inclusive. `de`: 1 failure of 19 sent is 5.26%.
    write_align_manifest(cfg, "fake", {"en": language_stats(19, failed=1), "de": language_stats(18, failed=1)})
    pool = pl.DataFrame(
        {
            "language": ["en", "de"],
            "split": ["train", "train"],
            "reserved": [False, False],
            "duration_s": [1.0, 1.0],
        }
    )
    assert plan_module._failing_languages(cfg, "fake", pool) == (["de"], [])
