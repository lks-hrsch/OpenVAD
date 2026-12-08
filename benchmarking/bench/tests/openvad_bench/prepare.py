# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest

from openvad_bench.prepare import (
    ACCURACY_DATASETS,
    DATASETS,
    cache_relpath,
    competing_frames,
    librivad_strata,
    unit_of,
    work_items,
)


def test_dataset_names():
    assert DATASETS == ("librivad-medium", "openvad-medium", "librivad-small")
    assert ACCURACY_DATASETS == ("librivad-medium", "openvad-medium")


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


def test_a_speakerless_row_of_another_source_has_no_unit():
    with pytest.raises(ValueError, match="no bootstrap unit"):
        unit_of({"file_id": "ami/ES2004a@0", "source": "ami", "speaker": None})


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
