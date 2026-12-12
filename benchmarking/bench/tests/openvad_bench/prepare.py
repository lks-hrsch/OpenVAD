# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import hashlib
import json
import logging
import os
import re
import shutil
import sys
import types
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import soundfile as sf

import openvad_bench.prepare as prep
from as_is_support import make_librivad_small_tree
from openvad_bench import datasets
from openvad_bench.datasets import Dataset
from openvad_bench.paths import cache_dir, prepared_dir
from openvad_bench.prepare import (
    cache_relpath,
    competing_frames,
    librivad_strata,
    missing_cache,
    prepare,
    unit_of,
    work_items,
)
from openvad_bench_driver import samples_sha256
from openvad_bench_driver.digest import file_sha256
from openvad_train.dataset.labels import frame_count
from openvad_train.dataset.schema import Clip, Split
from openvad_train.raw import MANIFEST, raw_dir


def test_cache_path_is_16_hex_of_the_file_id_hash():
    # sha256 of these ids, first 16 hex characters
    assert (
        cache_relpath("librivad-medium", "librivad/LibriSpeech/test-clean/Babble_noise/-5/8555-284449-0014")
        == "librivad-medium/1552643dbd1eb1d9.wav"
    )
    assert (
        cache_relpath("librivad-small", "LibriSpeech/test-clean/Babble_noise/-5/1089-134686-0000")
        == "librivad-small/0a3f89c99d7b8bea.wav"
    )
    assert (
        cache_relpath("openvad-medium", "callhome/spa/data-00003-of-00005/7@0") == "openvad-medium/e2f5342f53204384.wav"
    )


@pytest.mark.parametrize(
    ("sample_id", "expected"),
    [
        # the published six-part id of a plain and of a concatenated mixture
        (
            "librivad/LibriSpeech/test-clean/Babble_noise/-5/8555-284449-0014",
            {"noise": "Babble", "snr_db": -5, "concat": False},
        ),
        (
            "librivad/LibriSpeechConcat/test-clean/Office_noise/0/121-127105-0006_+_0007",
            {"noise": "Office", "snr_db": 0, "concat": True},
        ),
        (
            "librivad/LibriSpeech/test-clean/Transport_noise/5/672-122797-0065",
            {"noise": "Transport", "snr_db": 5, "concat": False},
        ),
        (
            "librivad/LibriSpeechConcat/test-clean/Babble_noise/15/4507-16021-0039_+_0040",
            {"noise": "Babble", "snr_db": 15, "concat": True},
        ),
        (
            "librivad/LibriSpeech/test-clean/SSN_noise/20/1089-134686-0000",
            {"noise": "SSN", "snr_db": 20, "concat": False},
        ),
        (
            "librivad/LibriSpeech/test-clean/Nature_noise/10/1580-141083-0036",
            {"noise": "Nature", "snr_db": 10, "concat": False},
        ),
        # the clip id of LibriVAD small has no `librivad/` prefix
        (
            "LibriSpeechConcat/test-clean/Babble_noise/-5/1089-134686-0000_+_0001",
            {"noise": "Babble", "snr_db": -5, "concat": True},
        ),
    ],
)
def test_librivad_strata_from_sample_id(sample_id, expected):
    assert librivad_strata(sample_id) == expected


@pytest.mark.parametrize(
    "sample_id",
    [
        "common-voice/common_voice_ca_31011348",
        "librivad/LibriSpeech/test-clean/Babble_noise/-5",
        "librivad/LibriSpeech/test-clean/Babble/-5/8555-284449-0014",
        "librivad/LibriSpeech/test-clean/Babble_noise/loud/8555-284449-0014",
        "librivad/LibriSpeechOther/test-clean/Babble_noise/-5/8555-284449-0014",
    ],
)
def test_librivad_strata_rejects_other_ids(sample_id):
    with pytest.raises(ValueError, match="not a LibriVAD sample id"):
        librivad_strata(sample_id)


@pytest.mark.parametrize(
    ("row", "unit"),
    [
        # LibriVAD: the clean utterance, though the row has a speaker. A concatenated pair is its own unit `A_+_B`.
        (
            {
                "file_id": "librivad/LibriSpeechConcat/test-clean/Office_noise/0/121-127105-0006_+_0007",
                "source": "librivad",
                "speaker": "121",
            },
            "librivad:121-127105-0006_+_0007",
        ),
        (
            {
                "file_id": "librivad/LibriSpeech/test-clean/Transport_noise/5/672-122797-0065",
                "source": "librivad",
                "speaker": "672",
            },
            "librivad:672-122797-0065",
        ),
        (
            {
                "file_id": "LibriSpeech/test-clean/Babble_noise/-5/1089-134686-0000",
                "source": "librivad-small",
                "speaker": "1089",
            },
            "librivad-small:1089-134686-0000",
        ),
        # CallHome: the call is the sample id without its `@<offset ms>` suffix; two rows of one call share a unit
        (
            {"file_id": "callhome/spa/data-00003-of-00005/7@0", "source": "callhome", "speaker": None},
            "callhome:callhome/spa/data-00003-of-00005/7",
        ),
        (
            {"file_id": "callhome/spa/data-00002-of-00005/13@19545", "source": "callhome", "speaker": None},
            "callhome:callhome/spa/data-00002-of-00005/13",
        ),
        # FLEURS has no speaker: the clip, which is the whole sample id
        (
            {"file_id": "fleurs/vi_vn/13923303699486756878", "source": "fleurs", "speaker": None},
            "fleurs:fleurs/vi_vn/13923303699486756878",
        ),
        # an empty speaker is no speaker
        (
            {"file_id": "fleurs/vi_vn/13923303699486756878", "source": "fleurs", "speaker": ""},
            "fleurs:fleurs/vi_vn/13923303699486756878",
        ),
        # every other source: the speaker
        (
            {"file_id": "mls/fr/6249_11031_000818@590", "source": "mls", "speaker": "6249"},
            "mls:6249",
        ),
        (
            {"file_id": "swc/german/Goldfisch@282340", "source": "swc", "speaker": "viscountsj"},
            "swc:viscountsj",
        ),
        (
            {"file_id": "voxpopuli/de_20200115-10:30:35_3", "source": "voxpopuli", "speaker": "197444"},
            "voxpopuli:197444",
        ),
        (
            {"file_id": "common-voice/common_voice_ca_31011348", "source": "common-voice", "speaker": "fa2d9efa"},
            "common-voice:fa2d9efa",
        ),
    ],
)
def test_units(row, unit):
    assert unit_of(row) == unit


@pytest.mark.parametrize("speaker", [None, ""])
def test_a_speakerless_row_of_another_source_has_no_unit(speaker):
    with pytest.raises(ValueError, match="no bootstrap unit"):
        unit_of({"file_id": "ami/ES2004a@0", "source": "ami", "speaker": speaker})


def segs(*pairs):
    return [{"start_n": s, "end_n": e} for s, e in pairs]


def true_frames(mask):
    return np.flatnonzero(mask).tolist()


def test_competing_frames_follow_segments():
    # 0.10 s to 0.35 s: samples 1600 to 5600, whole frames 10 to 34; end_n is exclusive
    mask = competing_frames(segs((1600, 5600)), 50)
    assert mask.dtype == bool
    assert mask.shape == (50,)
    assert true_frames(mask) == list(range(10, 35))


def test_a_frame_is_competing_when_more_than_80_samples_are_inside():
    # frame 0 (samples 0 to 159) has 81 samples from 79 on; frame 2 (320 to 479) has 80 up to 400, a tie
    assert true_frames(competing_frames(segs((79, 400)), 4)) == [0, 1]


def test_exactly_half_a_frame_is_not_competing():
    # real: common-voice/common_voice_de_20285051, segment 43360 to 108720 of 1661 frames. 108720 = 679 * 160 + 80, so
    # frame 679 has 80 samples inside and is not competing; 43360 = 271 * 160, so frame 271 is the first.
    mask = competing_frames(segs((43360, 108720)), 1661)
    assert true_frames(mask) == list(range(271, 679))
    assert int(mask.sum()) == 408


def test_a_segment_starting_inside_a_frame_counts_the_part_after_it():
    # real: common-voice/common_voice_rw_22541068, last segment 111488 to 139600 of 1397 frames: frame 696 has only 32
    # samples inside, frames 697 to 871 are whole, frame 872 has 80 (a tie)
    assert true_frames(competing_frames(segs((111488, 139600)), 1397)) == list(range(697, 872))


def test_three_segments_of_a_real_clip():
    # real: fleurs/vi_vn/13923303699486756878, 3318 frames. Starts cover 98, 81 and 146 samples of their frames.
    mask = competing_frames(segs((163902, 193122), (216079, 246389), (408814, 467530)), 3318)
    assert true_frames(mask) == [*range(1024, 1207), *range(1350, 1540), *range(2555, 2922)]
    assert int(mask.sum()) == 740


def test_two_segments_in_one_frame_add_up():
    # 50 + 50 samples of frame 0 are 100 > 80; 40 + 40 are exactly 80 and tie
    assert true_frames(competing_frames(segs((0, 50), (60, 110)), 2)) == [0]
    assert true_frames(competing_frames(segs((0, 40), (60, 100)), 2)) == []


def test_a_codec_delay_moves_the_mask_with_the_audio():
    # 9 ms = 144 samples: 1600 to 5600 becomes 1744 to 5744, so frame 10 keeps 16 samples (out) and frame 35 gains 144
    assert true_frames(competing_frames(segs((1600, 5600)), 50, delay_ms=9)) == list(range(11, 36))
    assert true_frames(competing_frames(segs((1600, 5600)), 50, delay_ms=0)) == list(range(10, 35))


def test_a_segment_shifted_past_the_end_of_the_file_is_clipped():
    # 10100 to 10200 is frame 63 of 64 (10240 samples); 9 ms later it starts after the last sample
    assert true_frames(competing_frames(segs((10100, 10200)), 64)) == [63]
    assert true_frames(competing_frames(segs((10100, 10200)), 64, delay_ms=9)) == []


def test_segments_may_come_unsorted():
    assert true_frames(competing_frames(segs((1600, 1760), (0, 160)), 12)) == [0, 10]


def test_frames_past_the_last_label_are_ignored():
    mask = competing_frames(segs((300, 1000)), 3)
    assert mask.tolist() == [False, False, True]


def test_the_short_last_frame_counts_against_160_samples():
    # 420 samples give round(420 / 160) = 3 frames; the last holds 100 samples of audio, as rasterise counts them
    assert competing_frames(segs((320, 420)), 3).tolist() == [False, False, True]
    assert competing_frames(segs((320, 390)), 3).tolist() == [False, False, False]


@pytest.mark.parametrize("segments", [None, []])
def test_no_segments_no_competing_frames(segments):
    mask = competing_frames(segments, 7)
    assert mask.dtype == bool
    assert mask.tolist() == [False] * 7


@pytest.mark.parametrize("segments", [segs((100, 100)), segs((200, 100)), segs((-5, 100)), segs((0, 200), (150, 400))])
def test_empty_negative_or_overlapping_segments_fail(segments):
    with pytest.raises(ValueError, match="empty, negative or overlaps"):
        competing_frames(segments, 10)


def row(file_id, audio_filepath, *, row_in_file=None, byte_offset=None, offset=0.0):
    return {
        "file_id": file_id,
        "audio_filepath": audio_filepath,
        "row_in_file": row_in_file,
        "byte_offset": byte_offset,
        "offset": offset,
    }


OGG_2020 = "datasets/raw/voxpopuli/raw_audios/original/2020/20200115-0900-PLENARY_original.ogg"
OGG_2016 = "datasets/raw/voxpopuli/raw_audios/original/2016/20160915-0900-PLENARY-3_original.ogg"
TAR = "datasets/processed/openvad-v1/data/common-voice/test/small/00000.tar"


def test_rows_of_one_source_file_go_to_one_work_item():
    rows = [
        row("voxpopuli/de_20200115-10:46:37_4", OGG_2020, offset=5942.831),
        row("voxpopuli/et_20160915-08:33:21_3", OGG_2016, offset=1937.8422),
        row("voxpopuli/de_20200115-10:30:35_3", OGG_2020, offset=4978.5302),
        row("voxpopuli/et_20160915-08:33:21_2", OGG_2016, offset=1930.962989),
        row("voxpopuli/hu_20200115-17:31:09_1", OGG_2020, offset=30204.451),
    ]
    items = work_items(rows)
    assert [[r["file_id"] for r in item] for item in items] == [
        [
            "voxpopuli/et_20160915-08:33:21_2",
            "voxpopuli/et_20160915-08:33:21_3",
        ],
        [
            "voxpopuli/de_20200115-10:30:35_3",
            "voxpopuli/de_20200115-10:46:37_4",
            "voxpopuli/hu_20200115-17:31:09_1",
        ],
    ]


def test_work_items_do_not_depend_on_the_input_order():
    rows = [row(f"x{i}", OGG_2020 if i % 2 else OGG_2016, offset=float(i)) for i in range(10)]
    assert work_items(rows) == work_items(rows[::-1])


def test_callhome_rows_of_one_shard_go_together_in_row_order():
    shard = "datasets/raw/callhome/spa/data-00003-of-00005.parquet"
    rows = [
        row("callhome/spa/data-00003-of-00005/7@19545", shard, row_in_file=7, offset=19.545),
        row("callhome/spa/data-00003-of-00005/2@0", shard, row_in_file=2),
        row("callhome/spa/data-00003-of-00005/7@0", shard, row_in_file=7),
    ]
    (item,) = work_items(rows)
    assert [r["file_id"] for r in item] == [
        "callhome/spa/data-00003-of-00005/2@0",
        "callhome/spa/data-00003-of-00005/7@0",
        "callhome/spa/data-00003-of-00005/7@19545",
    ]


def test_a_tar_of_thousands_of_rows_is_split_into_bounded_items():
    # the real test tars hold 392 to 5,565 rows each; a tar must not become one work item
    rows = [row(f"common-voice/clip_{i:04d}", TAR, byte_offset=512 + 1000 * i) for i in range(600)]
    items = work_items(rows)
    assert [len(item) for item in items] == [256, 256, 88]
    assert [r["file_id"] for item in items for r in item] == [f"common-voice/clip_{i:04d}" for i in range(600)]
    assert [len(item) for item in work_items(rows, max_rows=100)] == [100] * 6


def test_an_item_never_mixes_two_files():
    rows = [row(f"a{i}", OGG_2016, offset=float(i)) for i in range(3)] + [row("b0", OGG_2020)]
    assert [len(item) for item in work_items(rows, max_rows=256)] == [3, 1]


PROCESSED = "datasets/processed/openvad-v1"
SCHEMA = {
    "sample_id": pl.String,
    "source": pl.String,
    "speaker": pl.String,
    "condition": pl.String,
    "snr_db": pl.Float64,
    "in_medium": pl.Boolean,
    "audio_format": pl.String,
    "audio_filepath": pl.String,
    "offset": pl.Float64,
    "duration": pl.Float64,
    "row_in_file": pl.Int64,
    "byte_offset": pl.Int64,
    "byte_length": pl.Int64,
    "labels": pl.List(pl.UInt8),
    "segments": pl.List(pl.Struct({"start_n": pl.Int64, "end_n": pl.Int64})),
    "codec_delay_ms": pl.Int64,
}
OGG_2020 = "datasets/raw/voxpopuli/raw_audios/original/2020/20200115-0900-PLENARY_original.ogg"
OGG_2016 = "datasets/raw/voxpopuli/raw_audios/original/2016/20160915-0900-PLENARY-3_original.ogg"
SHARD = "datasets/raw/callhome/spa/data-00003-of-00005.parquet"
FLEURS_TAR = "datasets/processed/openvad-v1/data/fleurs/test/small/00000.tar"
CALL_A = "callhome/spa/data-00003-of-00005/7@0"
CALL_B = "callhome/spa/data-00003-of-00005/7@19545"
CLIP = "fleurs/vi_vn/13923303699486756878"
VOX_A = "voxpopuli/de_20200115-10:30:35_3"
VOX_B = "voxpopuli/de_20200115-10:46:37_4"
VOX_C = "voxpopuli/et_20160915-08:33:21_2"
LV_PLAIN = "librivad/LibriSpeech/test-clean/Transport_noise/5/672-122797-0065"
LV_CONCAT = "librivad/LibriSpeechConcat/test-clean/Office_noise/0/121-127105-0006_+_0007"
LV_BABBLE = "librivad/LibriSpeech/test-clean/Babble_noise/-5/8555-284449-0014"
SMALL_PLAIN = "LibriSpeech/test-clean/Babble_noise/-5/1089-134686-0000"
SMALL_CONCAT = "LibriSpeechConcat/test-clean/Babble_noise/-5/1089-134686-0000_+_0001"


def published_row(file_id, source, *, duration=0.64, in_medium=True, **fields):
    """A row as the published split files hold it. Its labels are 10 frames of 0, frames of 1, and 2 frames of 2."""
    n_frames = frame_count(round(duration * 16000))
    row = {
        "sample_id": file_id,
        "source": source,
        "speaker": None,
        "condition": "as_is",
        "snr_db": None,
        "in_medium": in_medium,
        "audio_format": "file",
        "audio_filepath": f"datasets/raw/{source}/{file_id}.wav",
        "offset": 0.0,
        "duration": duration,
        "row_in_file": None,
        "byte_offset": None,
        "byte_length": None,
        "labels": [0] * 10 + [1] * (n_frames - 12) + [2] * 2,
        "segments": [],
        "codec_delay_ms": None,
    }
    return row | fields


def write_published(data: Path, source: str, rows: list[dict]) -> None:
    path = data / PROCESSED / f"{source}-test.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema=SCHEMA).write_parquet(path)


@pytest.fixture
def share(tmp_path) -> Path:
    """The share the conftest of this tree points every test at, checked, so a test that asks for it cannot reach the
    real one."""
    data = Path(os.environ["OPENVAD_DATA_DIR"])
    assert data == tmp_path / "data"
    assert cache_dir() == tmp_path / "cache"
    return data


@pytest.fixture
def published(share) -> Path:
    """Four sources of the test split with real ids: 7 rows in the Medium tier, 4 outside it, and an empty source."""
    write_published(
        share,
        "callhome",
        [
            published_row(CALL_A, "callhome", audio_format="callhome_parquet", audio_filepath=SHARD, row_in_file=7),
            published_row(
                CALL_B, "callhome", audio_format="callhome_parquet", audio_filepath=SHARD, row_in_file=7, offset=19.545
            ),
            published_row(
                "callhome/jpn/data-00001-of-00005/3@306310",
                "callhome",
                in_medium=False,
                audio_format="callhome_parquet",
                audio_filepath="datasets/raw/callhome/jpn/data-00001-of-00005.parquet",
                row_in_file=3,
            ),
        ],
    )
    write_published(
        share,
        "fleurs",
        [
            published_row(
                CLIP,
                "fleurs",
                duration=2.0,
                condition="competing",
                snr_db=10.0,
                audio_format="flac_tar",
                audio_filepath=FLEURS_TAR,
                byte_offset=512,
                byte_length=1000,
                # frames 10 to 34, then 50 to 55 (120 samples of frame 50, 40 of frame 56)
                segments=[{"start_n": 1600, "end_n": 5600}, {"start_n": 8040, "end_n": 9000}],
            )
        ],
    )
    write_published(
        share,
        "voxpopuli",
        [
            published_row(VOX_B, "voxpopuli", speaker="197431", audio_filepath=OGG_2020, offset=5942.831),
            published_row(VOX_C, "voxpopuli", speaker="124700", audio_filepath=OGG_2016, offset=1930.962989),
            published_row(VOX_A, "voxpopuli", speaker="197444", audio_filepath=OGG_2020, offset=4978.5302),
            published_row("voxpopuli/de_20200115-10:00:00_1", "voxpopuli", in_medium=False, audio_filepath=OGG_2020),
        ],
    )
    write_published(
        share,
        "librivad",
        [
            published_row(LV_PLAIN, "librivad", speaker="672"),
            published_row(LV_CONCAT, "librivad", speaker="121", in_medium=False),
            published_row(LV_BABBLE, "librivad", speaker="8555", in_medium=False, duration=1.6),
        ],
    )
    write_published(share, "ami", [published_row("ami/ES2004a@0", "ami", speaker="A", in_medium=False)])
    return share


def synthetic_audio(file_id: str, n_samples: int) -> np.ndarray:
    return np.random.default_rng(zlib.crc32(file_id.encode())).uniform(-0.5, 0.5, n_samples).astype(np.float32)


@pytest.fixture
def decoded(monkeypatch) -> list[str]:
    """Replaces `load_audio` with deterministic noise of the row's length; the list records the file ids decoded."""
    calls: list[str] = []

    def fake(row, data_root=None):
        calls.append(row["file_id"])
        return synthetic_audio(row["file_id"], round(row["duration"] * 16000))

    monkeypatch.setattr(prep, "load_audio", fake)
    return calls


def marker_of(dataset: str) -> Path:
    return cache_dir() / dataset / prep.MARKER


def stored_digest(dataset: str) -> str:
    return pl.read_parquet_metadata(prepared_dir(dataset) / "manifest.parquet")[prep.DIGEST_KEY]


def rebuild_labels(share: Path) -> None:
    """A rebuild of openvad-v1 with the same ids and lengths and other labels."""
    write_published(
        share,
        "callhome",
        [
            published_row(CALL_A, "callhome", audio_format="callhome_parquet", audio_filepath=SHARD, row_in_file=7),
            published_row(
                CALL_B, "callhome", audio_format="callhome_parquet", audio_filepath=SHARD, row_in_file=7, offset=19.545
            )
            | {"labels": [2] * 64},
        ],
    )


def legacy_manifest(dataset: str) -> None:
    """The manifest as it was written before the source digest: the same rows, no key-value metadata."""
    path = prepared_dir(dataset) / "manifest.parquet"
    pl.read_parquet(path).write_parquet(path)
    assert prep.DIGEST_KEY not in pl.read_parquet_metadata(path)


def write_small_manifest(**fields) -> None:
    path = raw_dir("librivad-small") / MANIFEST
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"dataset": "librivad-small", "files": 25380} | fields))


@pytest.fixture
def small_share(share, monkeypatch) -> Path:
    """The share with the fetch manifest of `librivad-small`, whose tree digest is the source digest of its prepare.
    It has no label files, so the one function that reads them answers all-silence of the right length."""
    write_small_manifest(tree_sha256="a" * 64, retrieved="2026-11-03")
    monkeypatch.setattr(
        prep, "small_label_frames", lambda raw, file_id, n_samples: np.zeros(frame_count(n_samples), np.uint8)
    )
    return share


@pytest.fixture
def small_tree(share) -> Path:
    """The share with a real `librivad-small` tree (wavs, per-sample labels, fetch manifest); nothing is stubbed."""
    return make_librivad_small_tree(raw_dir("librivad-small"))


def manifest_of(dataset: str) -> pl.DataFrame:
    return pl.read_parquet(prepared_dir(dataset) / "manifest.parquet")


MANIFEST_SCHEMA = {
    "file_id": pl.String,
    "path": pl.String,
    "n_samples": pl.Int64,
    "n_frames": pl.Int32,
    "sha256": pl.String,
    "unit": pl.String,
    "source": pl.String,
    "condition": pl.String,
    "noise": pl.String,
    "snr_db": pl.Int32,
    "concat": pl.Boolean,
}


def test_openvad_medium_takes_only_in_medium_rows(published, decoded):
    prepare("openvad-medium", 1)
    manifest = manifest_of("openvad-medium")
    assert manifest["file_id"].to_list() == sorted([CALL_A, CALL_B, CLIP, VOX_A, VOX_B, VOX_C, LV_PLAIN])
    assert sorted(decoded) == sorted(manifest["file_id"].to_list())


def test_librivad_medium_takes_every_row_of_the_published_file(published, decoded):
    prepare("librivad-medium", 1)
    assert manifest_of("librivad-medium")["file_id"].to_list() == sorted([LV_PLAIN, LV_CONCAT, LV_BABBLE])


def test_manifest_columns_and_values(published, decoded):
    prepare("openvad-medium", 1)
    manifest = manifest_of("openvad-medium")
    assert manifest.schema == MANIFEST_SCHEMA
    assert manifest["file_id"].is_sorted()
    # ids with colons (VoxPopuli) or slashes never reach a file name
    assert manifest["path"].str.contains(r"^openvad-medium/[0-9a-f]{16}\.wav$").all()
    row = manifest.filter(pl.col("file_id") == CALL_B).row(0, named=True)
    assert row == {
        "file_id": CALL_B,
        "path": f"openvad-medium/{hashlib.sha256(CALL_B.encode()).hexdigest()[:16]}.wav",
        "n_samples": 10240,
        "n_frames": 64,
        "sha256": samples_sha256(synthetic_audio(CALL_B, 10240)),
        "unit": "callhome:callhome/spa/data-00003-of-00005/7",
        "source": "callhome",
        "condition": "as_is",
        "noise": None,
        "snr_db": None,
        "concat": None,
    }
    # the published SNR of a noisy row is kept as whole dB; the speaker is the unit
    clip = manifest.filter(pl.col("file_id") == CLIP).row(0, named=True)
    assert (clip["condition"], clip["snr_db"], clip["noise"], clip["concat"]) == ("competing", 10, None, None)
    assert clip["unit"] == f"fleurs:{CLIP}"
    assert manifest.filter(pl.col("file_id") == VOX_A)["unit"].to_list() == ["voxpopuli:197444"]


def test_librivad_rows_take_their_strata_from_the_sample_id(published, decoded):
    prepare("librivad-medium", 1)
    manifest = manifest_of("librivad-medium")
    rows = {r["file_id"]: r for r in manifest.iter_rows(named=True)}
    assert (rows[LV_CONCAT]["noise"], rows[LV_CONCAT]["snr_db"], rows[LV_CONCAT]["concat"]) == ("Office", 0, True)
    assert (rows[LV_BABBLE]["noise"], rows[LV_BABBLE]["snr_db"], rows[LV_BABBLE]["concat"]) == ("Babble", -5, False)
    assert rows[LV_CONCAT]["unit"] == "librivad:121-127105-0006_+_0007"
    assert {r["condition"] for r in rows.values()} == {"as_is"}
    assert {r["source"] for r in rows.values()} == {"librivad"}


def test_n_frames_is_the_published_label_length(published, decoded):
    prepare("librivad-medium", 1)
    manifest = manifest_of("librivad-medium").sort("file_id")
    labels = pl.read_parquet(prepared_dir("librivad-medium") / "labels.parquet")
    assert dict(zip(manifest["file_id"], manifest["n_frames"], strict=True)) == {
        LV_BABBLE: 160,
        LV_CONCAT: 64,
        LV_PLAIN: 64,
    }
    counts = labels.group_by("file_id").len()
    assert dict(zip(counts["file_id"], counts["len"], strict=True)) == {LV_BABBLE: 160, LV_CONCAT: 64, LV_PLAIN: 64}


def test_labels_parquet_columns_values_and_competing(published, decoded):
    prepare("openvad-medium", 1)
    labels = pl.read_parquet(prepared_dir("openvad-medium") / "labels.parquet")
    assert labels.schema == {"file_id": pl.String, "frame": pl.Int32, "label": pl.UInt8, "competing": pl.Boolean}
    assert labels.height == manifest_of("openvad-medium")["n_frames"].sum() == 6 * 64 + 200
    assert labels.select(pl.struct("file_id", "frame").is_sorted()).item()
    clip = labels.filter(pl.col("file_id") == CLIP)
    assert clip["frame"].to_list() == list(range(200))
    assert clip["label"].to_list() == [0] * 10 + [1] * 188 + [2] * 2
    assert clip["competing"].arg_true().to_list() == [*range(10, 35), *range(50, 56)]
    assert not labels.filter(pl.col("file_id") != CLIP)["competing"].any()


LABEL_ROWS = {
    "file_id": pl.String,
    "labels": pl.List(pl.UInt8),
    "segments": pl.List(pl.Struct({"start_n": pl.Int64, "end_n": pl.Int64})),
    "codec_delay_ms": pl.Int64,
}


def label_rows(**optional) -> pl.DataFrame:
    """One file of labels 0, 1, 1, 2; `optional` maps a column name to its (dtype, per-frame values)."""
    row = {"file_id": ["f"], "labels": [[0, 1, 1, 2]], "segments": [[]], "codec_delay_ms": [0]}
    schema = LABEL_ROWS | {name: pl.List(dtype) for name, (dtype, _) in optional.items()}
    return pl.DataFrame(row | {name: [values] for name, (_, values) in optional.items()}, schema=schema)


def test_write_labels_adds_the_optional_columns_only_when_the_rows_carry_them(tmp_path):
    plain = tmp_path / "plain.parquet"
    prep._write_labels(plain, label_rows())
    assert pl.read_parquet(plain).schema == {
        "file_id": pl.String, "frame": pl.Int32, "label": pl.UInt8, "competing": pl.Boolean
    }  # fmt: skip

    path = tmp_path / "labels.parquet"
    rows = label_rows(stratum=(pl.String, ["", "a", "a", ""]), collar=(pl.Boolean, [False, False, True, True]))
    prep._write_labels(path, rows)
    labels = pl.read_parquet(path)
    assert labels.schema["stratum"] == pl.String
    assert labels.schema["collar"] == pl.Boolean
    assert labels["stratum"].to_list() == ["", "a", "a", ""]
    assert labels["collar"].to_list() == [False, False, True, True]
    assert labels["label"].to_list() == [0, 1, 1, 2]
    stratum_only = tmp_path / "stratum.parquet"
    prep._write_labels(stratum_only, label_rows(stratum=(pl.String, ["", "a", "a", ""])))
    assert pl.read_parquet(stratum_only).columns == [*pl.read_parquet(plain).columns, "stratum"]


@pytest.mark.parametrize(
    ("optional", "message"),
    [
        ({"stratum": (pl.String, ["a", "a", "a"])}, "f: stratum has 3 values for 4 frames"),
        ({"collar": (pl.Boolean, [False, None, False, False])}, "collar holds a null value"),
    ],
)
def test_write_labels_refuses_optional_columns_that_do_not_fit_the_frames(tmp_path, optional, message):
    with pytest.raises(ValueError, match=message):
        prep._write_labels(tmp_path / "labels.parquet", label_rows(**optional))


def test_librivad_small_labels_are_written_beside_the_manifest(small_tree):
    prepare("librivad-small", 1)
    out = prepared_dir("librivad-small")
    assert sorted(p.name for p in out.iterdir()) == ["labels.parquet", "manifest.parquet"]
    labels = pl.read_parquet(out / "labels.parquet")
    manifest = manifest_of("librivad-small")
    assert labels.schema == {"file_id": pl.String, "frame": pl.Int32, "label": pl.UInt8, "competing": pl.Boolean}
    frames = dict(zip(manifest["file_id"], manifest["n_frames"], strict=True))
    assert dict(labels.group_by("file_id").len().iter_rows()) == frames
    assert labels.select(pl.struct("file_id", "frame").is_sorted()).item()
    assert set(labels["label"]) == {0, 1}
    assert not labels["competing"].any()
    plain = [f for f in manifest["file_id"] if f.startswith("LibriSpeech/")]
    assert plain
    for file_id in plain:  # speech from sample 4800 to 11200: frames 30 to 69 by the majority rule
        speech = labels.filter(pl.col("file_id") == file_id)["label"] == 1
        assert speech.arg_true().to_list() == list(range(30, 70))


def test_the_manifest_of_librivad_small_is_unchanged_by_the_label_fill(small_tree):
    prepare("librivad-small", 1)
    out = prepared_dir("librivad-small")
    labels = pl.read_parquet(out / "labels.parquet")
    (out / "labels.parquet").unlink()  # the share today: a manifest and no labels
    before = (file_sha256(out / "manifest.parquet"), (out / "manifest.parquet").stat().st_mtime_ns)
    prepare("librivad-small", 1)
    assert (file_sha256(out / "manifest.parquet"), (out / "manifest.parquet").stat().st_mtime_ns) == before
    assert pl.read_parquet(out / "labels.parquet").equals(labels)


def test_an_interrupted_label_fill_is_repaired_by_the_next_prepare(small_tree):
    prepare("librivad-small", 1)
    out = prepared_dir("librivad-small")
    (out / "labels.parquet").unlink()
    (out / "labels.parquet.tmp").write_bytes(b"garbage")
    before = file_sha256(out / "manifest.parquet")
    prepare("librivad-small", 1)
    assert sorted(p.name for p in out.iterdir()) == ["labels.parquet", "manifest.parquet"]
    assert pl.read_parquet(out / "labels.parquet")["file_id"].n_unique() == manifest_of("librivad-small").height
    assert file_sha256(out / "manifest.parquet") == before
    seen = [(out / name).stat().st_mtime_ns for name in ("labels.parquet", "manifest.parquet")]
    content = (out / "labels.parquet").read_bytes()
    prepare("librivad-small", 1)  # both exist: nothing is rewritten
    assert [(out / name).stat().st_mtime_ns for name in ("labels.parquet", "manifest.parquet")] == seen
    assert (out / "labels.parquet").read_bytes() == content


@pytest.mark.parametrize("dataset", ["librivad-medium", "openvad-medium"])
def test_only_librivad_small_gets_missing_labels_from_prepare(published, decoded, monkeypatch, dataset):
    prepare(dataset, 1)
    out = prepared_dir(dataset)
    (out / "labels.parquet").unlink()
    monkeypatch.setattr(prep, "_small_labels", lambda raw, manifest: pytest.fail("labels of an accuracy dataset"))
    prepare(dataset, 1)
    assert sorted(p.name for p in out.iterdir()) == ["manifest.parquet"]  # delete both by hand, as score says


def test_a_label_of_the_wrong_length_is_an_error(small_share, decoded, monkeypatch):
    monkeypatch.setattr(prep, "small_clips", lambda raw: [small_clip(SMALL_PLAIN, 1.0)])
    monkeypatch.setattr(
        prep, "small_label_frames", lambda raw, file_id, n_samples: np.zeros(frame_count(n_samples) - 1, np.uint8)
    )
    with pytest.raises(ValueError, match=re.escape(f"{SMALL_PLAIN}: 99 label frames")):
        prepare("librivad-small", 1)
    assert sorted(prepared_dir("librivad-small").glob("*")) == []  # no labels, no manifest, no temporary file


def test_the_cache_holds_float32_wav_files_of_the_samples(published, decoded):
    prepare("openvad-medium", 1)
    for row in manifest_of("openvad-medium").iter_rows(named=True):
        audio, rate = sf.read(cache_dir() / row["path"], dtype="float32")
        assert rate == 16000
        assert sf.info(cache_dir() / row["path"]).subtype == "FLOAT"
        np.testing.assert_array_equal(audio, synthetic_audio(row["file_id"], row["n_samples"]))


def test_the_hash_is_over_the_samples_not_the_file_bytes(published, decoded):
    # libsndfile writes a timestamped PEAK chunk into a float WAV, so the bytes of a file are not reproducible
    prepare("librivad-medium", 1)
    for row in manifest_of("librivad-medium").iter_rows(named=True):
        audio = synthetic_audio(row["file_id"], row["n_samples"])
        assert row["sha256"] == hashlib.sha256(np.ascontiguousarray(audio, "<f4").tobytes()).hexdigest()
        assert row["sha256"] != hashlib.sha256((cache_dir() / row["path"]).read_bytes()).hexdigest()


def test_manifest_and_labels_are_written_once_and_reused(published, decoded):
    prepare("openvad-medium", 1)
    out = prepared_dir("openvad-medium")
    before = {name: (out / name).read_bytes() for name in ("manifest.parquet", "labels.parquet")}
    decoded.clear()
    prepare("openvad-medium", 1)
    assert {name: (out / name).read_bytes() for name in before} == before
    assert decoded == []


def test_a_manifest_that_no_longer_matches_the_published_rows_is_refused(published, decoded):
    # a manifest and a cache of before the source digest have nothing else to tell a rebuild by
    prepare("openvad-medium", 1)
    legacy_manifest("openvad-medium")
    marker_of("openvad-medium").unlink()
    out = prepared_dir("openvad-medium")
    write_published(published, "callhome", [published_row(CALL_A, "callhome", duration=0.64, row_in_file=7)])
    with pytest.raises(ValueError, match="no longer match") as error:
        prepare("openvad-medium", 1)
    assert f"delete {out} and {cache_dir() / 'openvad-medium'}" in str(error.value)


def test_a_first_run_records_the_source_digest_in_the_manifest_and_the_cache(published, decoded):
    prepare("openvad-medium", 1)
    digest = prep.source_digest("openvad-medium")
    assert stored_digest("openvad-medium") == digest
    assert marker_of("openvad-medium").read_text().strip() == digest
    assert prep.source_digest("librivad-medium") != digest


def test_the_source_digest_follows_every_file_read_and_not_where_the_share_is_mounted(published, tmp_path, monkeypatch):
    before = prep.source_digest("openvad-medium")
    moved = tmp_path / "elsewhere"
    shutil.copytree(published, moved)
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(moved))
    assert prep.source_digest("openvad-medium") == before
    # a file whose rows are all outside the Medium tier is still read, so it still counts
    write_published(moved, "ami", [published_row("ami/ES2004a@0", "ami", speaker="A", in_medium=False, duration=0.7)])
    assert prep.source_digest("openvad-medium") != before


def test_a_rerun_with_the_same_sources_proceeds(published, decoded):
    prepare("openvad-medium", 1)
    (cache_dir() / manifest_of("openvad-medium")["path"].item(0)).unlink()
    decoded.clear()
    prepare("openvad-medium", 1)
    assert len(decoded) == 1


def test_other_sources_with_a_manifest_are_refused_naming_both_directories(published, decoded):
    prepare("openvad-medium", 1)
    out = prepared_dir("openvad-medium")
    before = {
        p: p.read_bytes() for p in (out / "manifest.parquet", out / "labels.parquet", marker_of("openvad-medium"))
    }
    rebuild_labels(published)
    decoded.clear()
    with pytest.raises(ValueError, match="other source files") as error:
        prepare("openvad-medium", 1)
    assert f"delete {out} and {cache_dir() / 'openvad-medium'}" in str(error.value)
    assert decoded == []
    assert {p: p.read_bytes() for p in before} == before  # nothing is deleted or rewritten
    assert len(list(cache_dir().rglob("*.wav"))) == 7


def test_other_sources_with_only_a_stale_cache_marker_are_refused(published, decoded):
    # the manual rebuild of the spec, done halfway: the directory on the share is gone, the cache is not
    prepare("openvad-medium", 1)
    shutil.rmtree(prepared_dir("openvad-medium"))
    rebuild_labels(published)
    decoded.clear()
    with pytest.raises(ValueError, match="other source files") as error:
        prepare("openvad-medium", 1)
    assert f"delete {prepared_dir('openvad-medium')} and {cache_dir() / 'openvad-medium'}" in str(error.value)
    assert decoded == []
    assert not prepared_dir("openvad-medium").exists()
    assert len(list(cache_dir().rglob("*.wav"))) == 7


def test_a_manifest_without_a_digest_is_accepted_with_a_notice_and_left_alone(published, decoded, caplog):
    prepare("openvad-medium", 1)
    legacy_manifest("openvad-medium")
    marker_of("openvad-medium").unlink()  # a cache of before the marker, too
    path = prepared_dir("openvad-medium") / "manifest.parquet"
    before = path.read_bytes()
    decoded.clear()
    with caplog.at_level(logging.INFO, logger=prep.log.name):
        prepare("openvad-medium", 1)
    notices = [r for r in caplog.records if "no source digest" in r.getMessage()]
    assert len(notices) == 1
    assert str(path) in notices[0].getMessage()
    assert path.read_bytes() == before  # the share is not rewritten just to add the key
    assert decoded == []
    # nothing ties the files to these sources, so no marker vouches for them
    assert not marker_of("openvad-medium").exists()


def test_a_first_run_writes_the_marker_before_it_fills_an_empty_cache(published, monkeypatch):
    seen = []

    def share_went_away(row, data_root=None):
        seen.append(marker_of("openvad-medium").read_text().strip())
        raise OSError("the share went away")

    monkeypatch.setattr(prep, "load_audio", share_went_away)
    with pytest.raises(RuntimeError, match="the share went away"):
        prepare("openvad-medium", 1)
    assert seen == [prep.source_digest("openvad-medium")]  # there before the first file was decoded
    assert marker_of("openvad-medium").read_text().strip() == prep.source_digest("openvad-medium")


def test_an_interrupted_first_run_is_refused_when_the_sources_were_rebuilt_before_the_resume(published, monkeypatch):
    calls = []

    def fail_on_the_third(row, data_root=None):
        calls.append(row["file_id"])
        if len(calls) == 3:
            raise OSError("the share went away")
        return synthetic_audio(row["file_id"], round(row["duration"] * 16000))

    monkeypatch.setattr(prep, "load_audio", fail_on_the_third)
    with pytest.raises(RuntimeError, match="the share went away"):
        prepare("openvad-medium", 1)
    assert len(list(cache_dir().rglob("*.wav"))) == 2
    rebuild_labels(published)
    calls.clear()
    with pytest.raises(ValueError, match="other source files") as error:
        prepare("openvad-medium", 1)
    assert f"delete {prepared_dir('openvad-medium')} and {cache_dir() / 'openvad-medium'}" in str(error.value)
    assert calls == []


def test_an_unmarked_cache_is_accepted_when_the_manifest_carries_the_current_digest(published, decoded):
    prepare("openvad-medium", 1)
    marker_of("openvad-medium").unlink()
    decoded.clear()
    prepare("openvad-medium", 1)
    assert decoded == []
    assert marker_of("openvad-medium").read_text().strip() == prep.source_digest("openvad-medium")


def test_an_unmarked_cache_next_to_a_manifest_of_other_sources_is_refused(published, decoded):
    prepare("openvad-medium", 1)
    marker_of("openvad-medium").unlink()
    rebuild_labels(published)
    decoded.clear()
    with pytest.raises(ValueError, match="other source files"):
        prepare("openvad-medium", 1)
    assert decoded == []
    assert not marker_of("openvad-medium").exists()


def test_a_legacy_pair_stays_unmarked_so_that_a_rebuild_is_not_vouched_for(published, decoded):
    # a manifest without the digest and a cache without a marker, as the ones of before it
    prepare("openvad-medium", 1)
    legacy_manifest("openvad-medium")
    marker_of("openvad-medium").unlink()
    rebuild_labels(published)  # openvad-v1 rebuilt: the same ids and lengths, other labels
    decoded.clear()
    prepare("openvad-medium", 1)  # accepted once, with the notice
    assert not marker_of("openvad-medium").exists()
    shutil.rmtree(prepared_dir("openvad-medium"))  # the rebuild by hand, half done
    with pytest.raises(ValueError, match="no source digest file") as error:
        prepare("openvad-medium", 1)
    assert f"delete {cache_dir() / 'openvad-medium'}" in str(error.value)
    assert decoded == []
    assert not prepared_dir("openvad-medium").exists()


def test_a_legacy_manifest_beside_an_empty_cache_refills_and_checks_every_file(published, decoded, caplog):
    # the cache of /tmp gone after a reboot, the manifest on the share from before the digest
    prepare("openvad-medium", 1)
    legacy_manifest("openvad-medium")
    shutil.rmtree(cache_dir() / "openvad-medium")
    path = prepared_dir("openvad-medium") / "manifest.parquet"
    before = path.read_bytes()
    decoded.clear()
    with caplog.at_level(logging.INFO, logger=prep.log.name):
        prepare("openvad-medium", 1)
    assert len(decoded) == 7
    assert len([r for r in caplog.records if "no source digest" in r.getMessage()]) == 1
    assert path.read_bytes() == before
    assert missing_cache("openvad-medium") == []
    # every file was decoded from these sources and checked against the manifest, so the marker may vouch for them
    assert marker_of("openvad-medium").read_text().strip() == prep.source_digest("openvad-medium")


@pytest.mark.parametrize("content", [b"", b"not a digest\n", b"\xff\xfe\x00"])
def test_a_corrupt_marker_is_refused_not_a_crash(published, decoded, content):
    prepare("openvad-medium", 1)
    marker_of("openvad-medium").write_bytes(content)
    decoded.clear()
    with pytest.raises(ValueError, match="other source files") as error:
        prepare("openvad-medium", 1)
    assert f"delete {prepared_dir('openvad-medium')} and {cache_dir() / 'openvad-medium'}" in str(error.value)
    assert decoded == []


def test_an_unmarked_cache_without_a_manifest_is_refused_naming_the_cache(published, decoded):
    # an earlier cache whose prepared directory was deleted by hand: nothing tells which sources its files came from
    prepare("openvad-medium", 1)
    marker_of("openvad-medium").unlink()
    shutil.rmtree(prepared_dir("openvad-medium"))
    cached = sorted(p.name for p in (cache_dir() / "openvad-medium").iterdir())
    decoded.clear()
    with pytest.raises(ValueError, match="no source digest file") as error:
        prepare("openvad-medium", 1)
    assert f"delete {cache_dir() / 'openvad-medium'}" in str(error.value)
    assert decoded == []
    assert not prepared_dir("openvad-medium").exists()
    assert not marker_of("openvad-medium").exists()
    assert sorted(p.name for p in (cache_dir() / "openvad-medium").iterdir()) == cached


def test_librivad_small_takes_its_digest_from_the_tree_digest_of_its_fetch(small_share, decoded, monkeypatch):
    monkeypatch.setattr(prep, "small_clips", lambda raw: [small_clip(SMALL_PLAIN, 1.0)])
    prepare("librivad-small", 1)
    digest = prep.source_digest("librivad-small")
    assert digest == "a" * 64
    assert (stored_digest("librivad-small"), marker_of("librivad-small").read_text().strip()) == (digest, digest)
    # a fetch that runs again writes the manifest again, with the day's date and the same tree
    write_small_manifest(tree_sha256="a" * 64, retrieved="2026-12-10")
    decoded.clear()
    prepare("librivad-small", 1)
    assert decoded == []
    write_small_manifest(tree_sha256="b" * 64, retrieved="2026-12-10")  # other files under the same names
    with pytest.raises(ValueError, match="other source files"):
        prepare("librivad-small", 1)


def test_a_missing_source_file_is_an_error_not_an_empty_digest(share):
    with pytest.raises(FileNotFoundError, match=r"manifest\.json"):
        prepare("librivad-small", 1)
    with pytest.raises(FileNotFoundError, match=r"librivad-test\.parquet"):
        prepare("librivad-medium", 1)


def test_cache_refills_only_missing_or_changed(published, decoded):
    prepare("openvad-medium", 1)
    manifest = manifest_of("openvad-medium")
    assert missing_cache("openvad-medium") == []
    by_id = {r["file_id"]: cache_dir() / r["path"] for r in manifest.iter_rows(named=True)}
    by_id[CALL_A].unlink()  # missing
    sf.write(str(by_id[VOX_A]), synthetic_audio("other", 10240), 16000, subtype="FLOAT", format="WAV")  # changed
    by_id[VOX_B].write_bytes(b"not a wav file")  # damaged
    assert missing_cache("openvad-medium") == sorted([CALL_A, VOX_A, VOX_B])
    decoded.clear()
    prepare("openvad-medium", 1)
    assert sorted(decoded) == sorted([CALL_A, VOX_A, VOX_B])
    assert missing_cache("openvad-medium") == []


def test_missing_cache_checks_the_dataset_rate(published, decoded, monkeypatch):
    prepare("librivad-medium", 1)
    assert missing_cache("librivad-medium") == []
    manifest = manifest_of("librivad-medium")
    # the same manifest under a dataset of native 8 kHz audio: the 16 kHz files in the cache are no hit
    entry = Dataset("librivad-medium", "librivad-medium", 8_000, "8k-native", True, False)
    monkeypatch.setattr(prep, "DATASETS", prep.DATASETS | {entry.name: entry})
    assert missing_cache("librivad-medium") == manifest["file_id"].to_list()
    for relpath in manifest["path"]:
        path = cache_dir() / relpath
        prep._write_cached(path, sf.read(str(path), dtype="float32")[0], 8_000)  # the same samples at 8 kHz
    assert missing_cache("librivad-medium") == []


def test_cached_audio_is_written_at_the_dataset_rate(tmp_path):
    audio = synthetic_audio("rate", 800)
    path = tmp_path / "rate" / "a.wav"
    prep._write_cached(path, audio, 8_000)
    assert sf.info(str(path)).samplerate == 8_000
    read = prep._read_cached(path, 8_000)
    assert read is not None
    assert np.array_equal(read, audio)
    assert prep._read_cached(path, 16_000) is None  # a file of another rate is no hit


def test_a_decode_that_differs_from_the_manifest_fails(published, decoded, monkeypatch):
    prepare("openvad-medium", 1)
    manifest = manifest_of("openvad-medium")
    (cache_dir() / manifest.filter(pl.col("file_id") == CALL_A)["path"].item()).unlink()
    monkeypatch.setattr(prep, "load_audio", lambda row, data_root=None: synthetic_audio("another source", 10240))
    with pytest.raises(ValueError, match="differ from the manifest") as error:
        prepare("openvad-medium", 1)
    # a rebuild has to clear the cache as well, or it would hash the old audio again
    assert f"delete {prepared_dir('openvad-medium')} and {cache_dir() / 'openvad-medium'}" in str(error.value)
    assert missing_cache("openvad-medium") == [CALL_A]


def test_an_interrupted_first_run_resumes_from_the_cache(published, monkeypatch):
    calls: list[str] = []

    def fail_on_the_third(row, data_root=None):
        calls.append(row["file_id"])
        if len(calls) == 3:
            raise OSError("the share went away")
        return synthetic_audio(row["file_id"], round(row["duration"] * 16000))

    monkeypatch.setattr(prep, "load_audio", fail_on_the_third)
    with pytest.raises(RuntimeError, match="the share went away"):
        prepare("openvad-medium", 1)
    out = prepared_dir("openvad-medium")
    assert not (out / "manifest.parquet").exists()
    assert not (out / "labels.parquet").exists()
    assert len(list(cache_dir().rglob("*.wav"))) == 2
    done = set(calls[:2])
    calls.clear()
    monkeypatch.setattr(
        prep,
        "load_audio",
        lambda row, data_root=None: (
            calls.append(row["file_id"]),
            synthetic_audio(row["file_id"], round(row["duration"] * 16000)),
        )[1],
    )
    prepare("openvad-medium", 1)
    assert len(calls) == 5
    assert done.isdisjoint(calls)
    assert len(manifest_of("openvad-medium")) == 7
    assert missing_cache("openvad-medium") == []


def test_a_first_run_does_not_trust_a_cached_file_of_the_wrong_length(published, decoded):
    # what an earlier build of the dataset left under the same name; there is no manifest to check its hash against
    path = cache_dir() / prep.cache_relpath("librivad-medium", LV_PLAIN)
    path.parent.mkdir(parents=True)
    marker_of("librivad-medium").write_text(prep.source_digest("librivad-medium"))
    sf.write(str(path), synthetic_audio("old build", 5000), 16000, subtype="FLOAT", format="WAV")
    prepare("librivad-medium", 1)
    assert LV_PLAIN in decoded
    assert len(sf.read(path)[0]) == 10240


def test_a_first_run_reuses_a_cached_file_of_the_right_length(published, decoded):
    # what an interrupted first run of these sources left: its files and its marker
    path = cache_dir() / prep.cache_relpath("librivad-medium", LV_PLAIN)
    path.parent.mkdir(parents=True)
    marker_of("librivad-medium").write_text(prep.source_digest("librivad-medium"))
    sf.write(str(path), synthetic_audio(LV_PLAIN, 10240), 16000, subtype="FLOAT", format="WAV")
    prepare("librivad-medium", 1)
    assert LV_PLAIN not in decoded
    assert sorted(decoded) == sorted([LV_CONCAT, LV_BABBLE])


def test_an_audio_write_that_dies_leaves_no_file_under_the_final_name(published, decoded, monkeypatch):
    write = sf.write

    def dying_write(path, audio, rate, **kwargs):
        Path(path).write_bytes(b"RIFF half a file")
        raise OSError("disk full")

    monkeypatch.setattr(prep.sf, "write", dying_write)
    with pytest.raises(OSError, match="disk full"):
        prepare("librivad-medium", 1)
    assert list(cache_dir().rglob("*.wav")) == []
    monkeypatch.setattr(prep.sf, "write", write)
    prepare("librivad-medium", 1)  # the leftover .tmp file is overwritten
    assert missing_cache("librivad-medium") == []


def test_a_recording_above_the_wav_limit_is_cached_as_rf64_and_reads_back(tmp_path, monkeypatch):
    monkeypatch.setattr(prep, "WAV_LIMIT_BYTES", 1000)  # the real limit is 4 GiB
    audio = np.linspace(-1, 1, 300, dtype=np.float32)  # 1200 bytes
    prep._write_cached(tmp_path / "a" / "x.wav", audio, 16_000)
    assert sf.info(tmp_path / "a" / "x.wav").format == "RF64"
    np.testing.assert_array_equal(prep._read_cached(tmp_path / "a" / "x.wav", 16_000), audio)


def test_a_recording_within_the_wav_limit_is_cached_as_wav(tmp_path, monkeypatch):
    monkeypatch.setattr(prep, "WAV_LIMIT_BYTES", 1000)
    prep._write_cached(tmp_path / "x.wav", np.zeros(250, np.float32), 16_000)  # exactly 1000 bytes
    assert sf.info(tmp_path / "x.wav").format == "WAV"


def test_a_cache_file_that_comes_back_short_is_an_error_and_leaves_no_file(tmp_path, monkeypatch):
    write = sf.write
    monkeypatch.setattr(prep.sf, "write", lambda path, audio, *a, **k: write(path, audio[:-1], *a, **k))
    with pytest.raises(RuntimeError, match=r"x\.wav.*9.*10"):
        prep._write_cached(tmp_path / "x.wav", np.zeros(10, np.float32), 16_000)
    assert list(tmp_path.iterdir()) == []  # neither the final name nor a .tmp file


def test_labels_that_disagree_with_the_audio_by_more_than_a_frame_fail(published, decoded, monkeypatch):
    monkeypatch.setattr(prep, "load_audio", lambda row, data_root=None: synthetic_audio(row["file_id"], 10240 + 161))
    with pytest.raises(ValueError, match=r"\d+ frames for 10401 samples"):
        prepare("librivad-medium", 1)
    assert not (prepared_dir("librivad-medium") / "manifest.parquet").exists()


def test_manifest_check_accepts_80_sample_frames():
    fields = {"file_id": CALL_A, "source": "callhome", "speaker": None, "condition": "as_is", "snr_db": None}
    row = fields | {"labels": [0] * 10}
    rows = pl.DataFrame([row], schema={k: prep.ROWS_SCHEMA[k] for k in row})
    found = {CALL_A: (800, "0" * 64)}  # a row of 8 kHz audio: 10 frames of 80 samples
    assert prep._manifest("openvad-medium", rows, found, samples_per_frame=80)["n_frames"].to_list() == [10]
    with pytest.raises(ValueError, match="10 frames for 800 samples"):
        prep._manifest("openvad-medium", rows, found)


@pytest.mark.parametrize("labels", [[], [0, 1, 3, 0]])
def test_labels_must_be_values_of_0_1_or_2(share, decoded, labels):
    write_published(share, "librivad", [published_row(LV_PLAIN, "librivad") | {"labels": labels}])
    with pytest.raises(ValueError, match="labels must be 1 to n values of 0, 1 or 2"):
        prepare("librivad-medium", 1)
    assert not (prepared_dir("librivad-medium") / "manifest.parquet").exists()


@pytest.mark.parametrize(
    "audio", [np.zeros(0, np.float32), np.zeros(10240, np.float64), np.zeros((10240, 2), np.float32)]
)
def test_load_audio_must_return_non_empty_mono_float32(published, monkeypatch, audio):
    monkeypatch.setattr(prep, "load_audio", lambda row, data_root=None: audio)
    # the file id is named once
    with pytest.raises(RuntimeError, match=r"^librivad/[^:]+: load_audio returned .+ not mono float32$"):
        prepare("librivad-medium", 1)


def test_unknown_dataset_and_workers_are_refused(share):
    with pytest.raises(ValueError, match="unknown dataset"):
        prepare("librivad-large", 1)
    with pytest.raises(ValueError, match="at least 1"):
        prepare("librivad-medium", 0)


def test_prepare_dispatches_to_the_registered_preparer(monkeypatch):
    calls = []
    module = types.ModuleType("fake_preparer")
    monkeypatch.setattr(module, "prepare", lambda dataset, workers: calls.append((dataset, workers)), raising=False)
    monkeypatch.setitem(sys.modules, "fake_preparer", module)
    monkeypatch.setitem(
        datasets.DATASETS,
        "librivad-medium-8k",
        Dataset("librivad-medium-8k", "librivad-medium", 8_000, "8k", True, False),
    )
    monkeypatch.setitem(datasets.PREPARERS, "librivad-medium-8k", "fake_preparer")
    prepare("librivad-medium-8k", 3)
    assert calls == [("librivad-medium-8k", 3)]


def test_a_dataset_without_rows_is_refused_and_nothing_is_written(small_share, monkeypatch):
    monkeypatch.setattr(prep, "small_clips", lambda raw: [])
    with pytest.raises(ValueError, match="no published rows under") as error:
        prepare("librivad-small", 1)
    assert str(small_share / "datasets/raw/librivad-small") in str(error.value)
    assert not prepared_dir("librivad-small").exists()


def test_openvad_medium_without_published_files_names_the_directory(share):
    with pytest.raises(FileNotFoundError, match=r"no \*-test\.parquet under") as error:
        prepare("openvad-medium", 1)
    assert str(share / PROCESSED) in str(error.value)


def test_missing_cache_without_a_manifest_fails(share):
    with pytest.raises(FileNotFoundError, match="no manifest"):
        missing_cache("openvad-medium")


def test_sources_may_differ_in_other_columns_and_segment_fields(published, decoded):
    segment = pl.Struct({"clip_id": pl.String, "start_n": pl.Int64, "end_n": pl.Int64})
    schema = SCHEMA | {"band": pl.String, "segments": pl.List(segment)}
    file_id = "swc/german/Goldfisch@282340"
    row = published_row(file_id, "swc", speaker="viscountsj") | {
        "band": "wide",
        "segments": [{"clip_id": "x", "start_n": 1600, "end_n": 3200}],
    }
    pl.DataFrame([row], schema=schema).write_parquet(published / PROCESSED / "swc-test.parquet")
    prepare("openvad-medium", 1)
    labels = pl.read_parquet(prepared_dir("openvad-medium") / "labels.parquet")
    assert labels.filter(pl.col("file_id") == file_id)["competing"].arg_true().to_list() == list(range(10, 20))


def test_the_competing_mask_is_shifted_by_the_codec_delay_of_its_row(published, decoded):
    def competing(file_id, **fields):
        return published_row(file_id, "swc", speaker="viscountsj", condition="competing", **fields)

    rows = [
        competing("swc/german/a@0", segments=segs((1600, 5600)), codec_delay_ms=9),
        competing("swc/german/b@0", segments=segs((1600, 5600)), codec_delay_ms=None),
        competing("swc/german/c@0", segments=segs((10100, 10200)), codec_delay_ms=9),
        competing("swc/german/d@0", segments=segs((10100, 10200)), codec_delay_ms=0),
    ]
    write_published(published, "swc", rows)
    prepare("openvad-medium", 1)
    labels = pl.read_parquet(prepared_dir("openvad-medium") / "labels.parquet")

    def mask(file_id):
        return labels.filter(pl.col("file_id") == file_id)["competing"].arg_true().to_list()

    assert mask("swc/german/a@0") == list(range(11, 36))
    assert mask("swc/german/b@0") == list(range(10, 35))
    assert mask("swc/german/c@0") == []
    assert mask("swc/german/d@0") == [63]


def test_duplicate_file_ids_are_refused(share, decoded):
    write_published(share, "librivad", [published_row(LV_PLAIN, "librivad"), published_row(LV_PLAIN, "librivad")])
    with pytest.raises(ValueError, match="duplicate file_id"):
        prepare("librivad-medium", 1)


def test_a_non_integral_snr_is_refused(share, decoded):
    write_published(share, "mls", [published_row("mls/fr/6249_11031_000818@590", "mls", speaker="6249", snr_db=7.5)])
    with pytest.raises(ValueError, match="not a whole number of dB"):
        prepare("openvad-medium", 1)


# the G = 0 sidecars


def g0_labels(labels: list[int], *, first: int = 10) -> list[int]:
    """The labels at G = 0: four frames of speech from `first` on are silence."""
    return [0 if first <= i < first + 4 else v for i, v in enumerate(labels)]


def write_g0(share: Path, sources: list[str] | None = None, *, first: int = 10, **metadata: str) -> None:
    """A sidecar `processed/g0/<source>-test.parquet` for each published source file (or for `sources`)."""
    for path in sorted((share / PROCESSED).glob("*-test.parquet")):
        if sources is not None and path.name.removesuffix("-test.parquet") not in sources:
            continue
        published = pl.read_parquet(path, columns=["sample_id", "labels"])
        sidecar = pl.DataFrame(
            {
                "sample_id": published["sample_id"],
                "labels_g0": [g0_labels(x, first=first) for x in published["labels"]],
            },
            schema={"sample_id": pl.String, "labels_g0": pl.List(pl.UInt8)},
        )
        sidecar_path = path.parent / "g0" / path.name
        sidecar_path.parent.mkdir(exist_ok=True)
        sidecar.write_parquet(
            sidecar_path, metadata={"test_sha256": hashlib.sha256(path.read_bytes()).hexdigest()} | metadata
        )


def g0_path(dataset: str = "openvad-medium") -> Path:
    return prepared_dir(dataset) / "labels-g0.parquet"


def test_g0_sidecars_are_not_source_files(published):
    before = (prep.source_files("openvad-medium"), prep.source_digest("openvad-medium"))
    write_g0(published)
    assert (prep.source_files("openvad-medium"), prep.source_digest("openvad-medium")) == before
    assert [p.name for p in prep.g0_files("openvad-medium")] == [
        "ami-test.parquet", "callhome-test.parquet", "fleurs-test.parquet", "librivad-test.parquet",
        "voxpopuli-test.parquet",
    ]  # fmt: skip
    assert prep.g0_digest("openvad-medium") is not None


def test_the_g0_labels_are_written_beside_the_labels_and_the_manifest_is_untouched(published, decoded):
    prepare("openvad-medium", 1)
    out = prepared_dir("openvad-medium")
    before = {name: (out / name).read_bytes() for name in ("manifest.parquet", "labels.parquet")}
    marker = marker_of("openvad-medium").read_bytes()
    assert not g0_path().exists()
    write_g0(published)
    decoded.clear()
    prepare("openvad-medium", 1)  # the sidecars are no source files: the digest of the manifest still matches
    assert {name: (out / name).read_bytes() for name in before} == before
    assert marker_of("openvad-medium").read_bytes() == marker
    assert decoded == []
    labels, g0 = pl.read_parquet(out / "labels.parquet"), pl.read_parquet(g0_path())
    assert g0.schema == labels.schema
    assert g0.select("file_id", "frame").equals(labels.select("file_id", "frame"))
    assert g0["competing"].equals(labels["competing"])
    assert g0["label"].to_list() != labels["label"].to_list()
    clip = g0.filter(pl.col("file_id") == CLIP)["label"].to_list()
    assert clip == [0] * 14 + [1] * 184 + [2] * 2  # the sidecar's labels: frames 10 to 13 are silence
    assert pl.read_parquet_metadata(g0_path())["g0_source_digest"] == prep.g0_digest("openvad-medium")


def test_a_changed_sidecar_rewrites_only_the_g0_file(published, decoded):
    write_g0(published)
    prepare("openvad-medium", 1)
    out = prepared_dir("openvad-medium")
    before = {name: (out / name).read_bytes() for name in ("manifest.parquet", "labels.parquet", "labels-g0.parquet")}
    stamp = g0_path().stat().st_mtime_ns
    prepare("openvad-medium", 1)
    assert g0_path().stat().st_mtime_ns == stamp  # the same sidecars: the file is not written again
    write_g0(published, first=20)
    prepare("openvad-medium", 1)
    after = {name: (out / name).read_bytes() for name in before}
    assert after["labels-g0.parquet"] != before["labels-g0.parquet"]
    assert {name: after[name] for name in ("manifest.parquet", "labels.parquet")} == {
        name: before[name] for name in ("manifest.parquet", "labels.parquet")
    }
    assert pl.read_parquet(g0_path()).filter(pl.col("file_id") == CLIP)["label"].to_list() == (
        [0] * 10 + [1] * 10 + [0] * 4 + [1] * 174 + [2] * 2
    )
    assert pl.read_parquet_metadata(g0_path())["g0_source_digest"] == prep.g0_digest("openvad-medium")


def test_nothing_is_written_without_a_sidecar(published, decoded):
    prepare("openvad-medium", 1)
    assert prep.g0_files("openvad-medium") == []
    assert prep.g0_digest("openvad-medium") is None
    assert not g0_path().exists()
    g0_path().write_bytes(b"an earlier file")
    prepare("openvad-medium", 1)
    assert g0_path().read_bytes() == b"an earlier file"


def test_a_sidecar_of_another_test_parquet_is_refused(published, decoded):
    write_g0(published, sources=["callhome"], test_sha256="0" * 64)
    write_g0(published, sources=["fleurs", "voxpopuli", "librivad", "ami"])
    with pytest.raises(ValueError, match=r"callhome-test\.parquet.*test_sha256"):
        prepare("openvad-medium", 1)
    assert not g0_path().exists()


def test_g0_labels_must_have_the_length_of_the_labels(published, decoded):
    write_g0(published)
    sidecar = published / PROCESSED / "g0" / "fleurs-test.parquet"
    frame = pl.read_parquet(sidecar).with_columns(labels_g0=pl.col("labels_g0").list.head(199))
    frame.write_parquet(sidecar, metadata=pl.read_parquet_metadata(sidecar))
    with pytest.raises(ValueError, match=rf"{CLIP}.*199.*200"):
        prepare("openvad-medium", 1)
    assert not g0_path().exists()


def test_a_published_row_missing_from_the_sidecars_is_an_error(published, decoded):
    write_g0(published)
    sidecar = published / PROCESSED / "g0" / "voxpopuli-test.parquet"
    frame = pl.read_parquet(sidecar).filter(pl.col("sample_id") != VOX_A)
    frame.write_parquet(sidecar, metadata=pl.read_parquet_metadata(sidecar))
    with pytest.raises(ValueError, match=VOX_A):
        prepare("openvad-medium", 1)
    assert not g0_path().exists()


def test_librivad_medium_never_gets_g0_labels(published, decoded):
    write_g0(published)
    assert prep.g0_files("librivad-medium") == []
    assert prep.g0_digest("librivad-medium") is None
    prepare("librivad-medium", 1)
    assert not g0_path("librivad-medium").exists()


def small_clip(clip_id: str, duration_s: float, split: Split = "test") -> Clip:
    return Clip(
        clip_id=clip_id,
        source="librivad-small",
        language="en",
        speaker=clip_id.rsplit("/", 1)[-1].split("-")[0],
        split=split,
        path=f"datasets/raw/librivad-small/generated/{clip_id}.wav",
        offset_s=0.0,
        duration_s=duration_s,
        licence="CC BY-NC-SA 4.0",
        transcript=None,
    )


def test_librivad_small_manifest(small_share, decoded, monkeypatch):
    # 16080 samples are 100.5 frames and 16240 are 101.5: Python's round goes to the even frame count, as the labels do
    clips = [
        small_clip(SMALL_PLAIN, 1.005),
        small_clip(SMALL_CONCAT, 1.015),
        small_clip("LibriSpeech/train-clean-100/Babble_noise/-5/103-1240-0000", 1.0, split="train"),
    ]
    monkeypatch.setattr(prep, "small_clips", lambda raw: [c for c in clips if c.split == "test"])
    prepare("librivad-small", 1)
    manifest = manifest_of("librivad-small")
    assert manifest.schema == MANIFEST_SCHEMA
    rows = {r["file_id"]: r for r in manifest.iter_rows(named=True)}
    assert sorted(rows) == sorted([SMALL_PLAIN, SMALL_CONCAT])
    assert (rows[SMALL_PLAIN]["n_samples"], rows[SMALL_PLAIN]["n_frames"]) == (16080, 100)
    assert (rows[SMALL_CONCAT]["n_samples"], rows[SMALL_CONCAT]["n_frames"]) == (16240, 102)
    assert rows[SMALL_PLAIN]["path"] == f"librivad-small/{hashlib.sha256(SMALL_PLAIN.encode()).hexdigest()[:16]}.wav"
    assert rows[SMALL_PLAIN]["unit"] == "librivad-small:1089-134686-0000"
    assert rows[SMALL_CONCAT]["unit"] == "librivad-small:1089-134686-0000_+_0001"
    assert (rows[SMALL_CONCAT]["noise"], rows[SMALL_CONCAT]["snr_db"], rows[SMALL_CONCAT]["concat"]) == (
        "Babble",
        -5,
        True,
    )
    assert (rows[SMALL_PLAIN]["source"], rows[SMALL_PLAIN]["condition"]) == ("librivad-small", "as_is")


def test_librivad_small_refill_does_not_list_the_clips_again(small_share, decoded, monkeypatch):
    monkeypatch.setattr(prep, "small_clips", lambda raw: [small_clip(SMALL_PLAIN, 1.005)])
    prepare("librivad-small", 1)
    cached = cache_dir() / manifest_of("librivad-small")["path"].item()
    cached.unlink()

    def listing_the_share_again(raw):
        raise AssertionError("the manifest holds everything a refill needs")

    seen = []

    def fake(row, data_root=None):
        seen.append(row)
        return synthetic_audio(row["file_id"], round(row["duration"] * 16000))

    monkeypatch.setattr(prep, "small_clips", listing_the_share_again)
    monkeypatch.setattr(prep, "load_audio", fake)
    prepare("librivad-small", 1)
    assert [(r["audio_format"], r["audio_filepath"], r["offset"], r["duration"]) for r in seen] == [
        ("file", f"datasets/raw/librivad-small/generated/{SMALL_PLAIN}.wav", 0.0, 16080 / 16000)
    ]
    assert missing_cache("librivad-small") == []


def test_small_clips_keep_only_the_test_folders(share, monkeypatch):
    clips = [
        small_clip(SMALL_PLAIN, 1.0),
        small_clip("LibriSpeech/train-clean-100/Babble_noise/-5/103-1240-0000", 1.0, split="train"),
    ]
    monkeypatch.setattr(prep.adapter_small, "clips", lambda raw: iter(clips))
    assert [c.clip_id for c in prep.small_clips(Path("raw"))] == [SMALL_PLAIN]


def write_float_wav(data: Path, relative: str, file_id: str, n_samples: int) -> None:
    path = data / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), synthetic_audio(file_id, n_samples), 16000, subtype="FLOAT", format="WAV")


def test_two_workers_write_the_manifest_one_worker_writes(share):
    # the real load_audio reads real (tiny) float WAV files, in worker processes that start fresh
    rows = []
    for file_id in (LV_PLAIN, LV_CONCAT, LV_BABBLE):
        relative = f"datasets/raw/librivad/generated/{file_id.removeprefix('librivad/')}.wav"
        write_float_wav(share, relative, file_id, 10240)
        rows.append(published_row(file_id, "librivad", audio_filepath=relative))
    write_published(share, "librivad", rows)
    prepare("librivad-medium", 1)
    single = manifest_of("librivad-medium")
    for path in (prepared_dir("librivad-medium"), cache_dir()):
        for f in sorted(path.rglob("*"), reverse=True):
            f.unlink() if f.is_file() else f.rmdir()
    prepare("librivad-medium", 2)
    assert manifest_of("librivad-medium").equals(single)
    assert missing_cache("librivad-medium") == []


REAL = os.environ.get("OPENVAD_DATA_DIR") if os.environ.get("OPENVAD_BENCH_REAL") == "1" else None
needs_share = pytest.mark.skipif(REAL is None, reason="set OPENVAD_BENCH_REAL=1 and OPENVAD_DATA_DIR to the share")


@pytest.fixture
def real_share(monkeypatch):
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(REAL))


def units_by_source(rows) -> dict[str, int]:
    units = defaultdict(set)
    for row in rows.iter_rows(named=True):
        units[row["source"]].add(prep.unit_of(row))
    return {source: len(found) for source, found in sorted(units.items())}


@needs_share
def test_published_openvad_medium(real_share):
    rows = prep.published_rows("openvad-medium")
    assert rows.height == 17953
    assert rows["file_id"].n_unique() == 17953
    assert round(rows["duration"].sum() / 3600, 2) == 57.33
    assert dict(Counter(rows["source"])) == {
        "callhome": 304,
        "common-voice": 13418,
        "fleurs": 2092,
        "librivad": 372,
        "mls": 338,
        "swc": 156,
        "voxpopuli": 1273,
    }
    assert units_by_source(rows) == {
        "callhome": 50,
        "common-voice": 10922,
        "fleurs": 2092,
        "librivad": 332,
        "mls": 81,
        "swc": 83,
        "voxpopuli": 223,
    }
    n_frames = rows["labels"].list.len().to_list()
    assert n_frames == [frame_count(round(d * 16000)) for d in rows["duration"]]
    assert rows["snr_db"].drop_nulls().unique().sort().to_list() == [-5.0, 0.0, 5.0, 10.0, 15.0, 20.0]


@needs_share
def test_published_competing_frames(real_share):
    rows = prep.published_rows("openvad-medium").filter(pl.col("segments").list.len() > 0)
    assert rows.height == 2360
    frames = Counter()
    for row in rows.iter_rows(named=True):
        competing = prep.competing_frames(row["segments"], len(row["labels"]), row["codec_delay_ms"] or 0)
        frames.update(np.asarray(row["labels"])[competing].tolist())
    assert dict(frames) == {0: 481909, 1: 321178, 2: 1167}
    assert sum(frames.values()) == 804254


@needs_share
def test_published_work_items(real_share):
    rows = prep.published_rows("openvad-medium").select("file_id", *prep.POINTER).to_dicts()
    items = prep.work_items(rows)
    assert sum(len(item) for item in items) == 17953
    assert max(len(item) for item in items) == 256
    assert len(items) == 939
    vox = [item for item in items if "voxpopuli" in item[0]["audio_filepath"]]
    assert len(vox) == 480
    assert max(len(item) for item in vox) == 42


@needs_share
def test_published_librivad_medium(real_share):
    rows = prep.published_rows("librivad-medium")
    assert rows.height == 20844
    assert round(rows["duration"].sum() / 3600, 2) == 64.47
    strata = [prep.librivad_strata(f) for f in rows["file_id"]]
    assert Counter(s["noise"] for s in strata) == dict.fromkeys(
        ["Babble", "City", "Domestic", "Nature", "Office", "Public", "SSN", "Street", "Transport"], 2316
    )
    assert Counter(s["snr_db"] for s in strata) == dict.fromkeys([-5, 0, 5, 10, 15, 20], 3474)
    assert Counter(s["concat"] for s in strata) == {False: 14148, True: 6696}
    assert units_by_source(rows) == {"librivad": 386}
    assert rows["labels"].list.len().to_list() == [frame_count(round(d * 16000)) for d in rows["duration"]]


@needs_share
def test_published_librivad_small(real_share):
    rows = prep.published_rows("librivad-small")
    assert rows.height == 2160
    assert round(rows["duration"].sum() / 3600, 3) == 6.727
    strata = [prep.librivad_strata(f) for f in rows["file_id"]]
    assert Counter(s["concat"] for s in strata) == {False: 1458, True: 702}
    assert units_by_source(rows) == {"librivad-small": 40}
    for row in rows.iter_rows(named=True):
        assert row["audio_filepath"] == f"datasets/raw/librivad-small/generated/{row['file_id']}.wav"
