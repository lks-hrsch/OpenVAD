# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import asyncio
import io
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import soundfile as sf

from openvad_train.dataset.parquet_io import write_parquet
from openvad_train.dataset.plan import PLAN_SCHEMA
from openvad_train.notebook_clips import load_clips
from openvad_train.raw import data_dir
from synthetic_support import tone


# The seven groups in the order of the result, as (name, condition, snr_db).
GROUPS = [("clean", "clean", None)] + [(f"snr_db {s}", "office", float(s)) for s in (20, 15, 10, 5, 0, -5)]


def _row(sample_id: str, rank: int, condition: str = "clean", snr_db: float | None = None, **override) -> dict:
    return {
        "sample_id": sample_id,
        "rank": rank,
        "source": sample_id.split("/")[0],
        "language": "de",
        "condition": condition,
        "snr_db": snr_db,
        "codec": "g722",
        "band": "wide",
        "in_small": True,
        "duration": 5.0,
        "speech_ratio": 0.5,
        "labels": [0, 1, 1, 2],
    } | override


def _candidates() -> list[dict]:
    """Three rows per group in two sources, the rank order unlike the file order: `mls/<g>-<rank>` is lowest."""
    rows = []
    for g, (_, condition, snr_db) in enumerate(GROUPS):
        for source, rank in (("swc", 100 * g + 30), ("mls", 100 * g + 10), ("swc", 100 * g + 20)):
            rows.append(_row(f"{source}/{g}-{rank}", rank, condition, snr_db))
    return rows


def _expected(per_group: int) -> list[str]:
    in_rank_order = (("mls", 10), ("swc", 20), ("swc", 30))[:per_group]
    return [f"{source}/{g}-{100 * g + r}" for g in range(len(GROUPS)) for source, r in in_rank_order]


def _publish(root: Path, rows_by_split: dict[str, list[dict]]) -> dict[str, np.ndarray]:
    """A published set under the data root `root`: one Parquet file per source and split, the audio of a split as
    FLAC files end to end in one tar. Returns the audio of every row, each a tone of its own level.
    """
    folder = root / "datasets/processed/openvad-v1"
    (folder / "data").mkdir(parents=True)
    audio: dict[str, np.ndarray] = {}
    for split, rows in rows_by_split.items():
        tar, stored = folder / "data" / f"{split}.tar", b""
        pointed = []
        for row in rows:
            audio[row["sample_id"]] = tone(440, 1600, amplitude=(len(audio) + 1) / 128)
            flac = io.BytesIO()
            sf.write(flac, audio[row["sample_id"]], 16000, format="FLAC", subtype="PCM_16")
            pointed.append(
                row
                | {
                    "audio_format": "flac_tar",
                    "audio_filepath": tar.relative_to(root).as_posix(),
                    "byte_offset": len(stored),
                    "byte_length": len(flac.getvalue()),
                    "offset": 0.0,
                    "row_in_file": None,
                }
            )
            stored += flac.getvalue()
        tar.write_bytes(stored)
        for source in {row["source"] for row in pointed}:
            mine = [row for row in pointed if row["source"] == source]
            frame = pl.DataFrame(mine, schema={name: PLAN_SCHEMA[name] for name in mine[0]})
            asyncio.run(write_parquet({folder / f"{source}-{split}.parquet": frame.lazy()}))
    # A file that cannot be read as Parquet: a loader that opened a test split would fail on it.
    (folder / "swc-test.parquet").write_bytes(b"not parquet")
    return audio


def test_each_group_takes_its_lowest_ranks_clean_first_then_falling_snr():
    decoys = [
        _row("swc/not-small", 1, in_small=False),
        _row("swc/narrow", 2, band="narrow_leg"),
        _row("swc/short", 3, duration=3.99),
        _row("swc/long", 4, duration=15.01),
        _row("swc/no-speech", 5, speech_ratio=0.0),
        _row("swc/all-speech", 6, speech_ratio=1.0),
        _row("swc/competing", 7, "competing"),
        _row("swc/as-is", 8, "as_is"),
    ]
    rows = _candidates()
    # Both ends of the duration range are kept.
    rows[1]["duration"], rows[2]["duration"] = 4.0, 15.0
    audio = _publish(data_dir(), {"train": decoys + rows})

    clips = load_clips("train", 2)

    assert [c.sample_id for c in clips] == _expected(2)
    for clip in clips:
        np.testing.assert_allclose(clip.audio, audio[clip.sample_id], atol=1 / 16384)
        assert clip.audio.dtype == np.float32
        assert clip.labels.dtype == np.uint8
        assert clip.labels.tolist() == [0, 1, 1, 2]
    assert [(c.condition, c.snr_db) for c in clips[::2]] == [(condition, snr) for _, condition, snr in GROUPS]
    assert (clips[0].source, clips[0].language, clips[0].codec) == ("mls", "de", "g722")


def test_more_clips_per_group_only_extend_the_choice():
    _publish(data_dir(), {"train": _candidates()})

    one, three = ([c.sample_id for c in load_clips("train", n)] for n in (1, 3))

    assert one == three[::3] == _expected(1)
    assert three == _expected(3)


def test_each_split_reads_its_own_files():
    validation = [row | {"sample_id": row["sample_id"] + "-val"} for row in _candidates()]
    _publish(data_dir(), {"train": _candidates(), "validation": validation})

    assert [c.sample_id for c in load_clips("validation", 1)] == [f"{i}-val" for i in _expected(1)]


def test_a_given_data_root_holds_the_files_and_the_audio(tmp_path):
    audio = _publish(tmp_path / "elsewhere", {"train": _candidates()})

    clips = load_clips("train", 1, data_root=tmp_path / "elsewhere")

    assert [c.sample_id for c in clips] == _expected(1)
    np.testing.assert_allclose(clips[0].audio, audio[clips[0].sample_id], atol=1 / 16384)


def test_it_works_inside_a_running_event_loop_as_in_jupyter():
    _publish(data_dir(), {"train": _candidates()})

    async def cell():
        return load_clips("train", 1)

    assert [c.sample_id for c in asyncio.run(cell())] == _expected(1)


@pytest.mark.parametrize(("dropped", "group"), [(0, "clean"), (6, "snr_db -5")])
def test_a_group_with_too_few_rows_is_named(dropped, group):
    rows = _candidates()
    del rows[3 * dropped]
    _publish(data_dir(), {"train": rows})

    with pytest.raises(ValueError, match=f"group {group}: 2 rows, 3 wanted"):
        load_clips("train", 3)


@pytest.mark.parametrize("split", ["test", "dev", "train "])
def test_any_other_split_is_refused_before_a_file_is_touched(split, tmp_path):
    # Nothing is under this root, so reaching for a file would fail in another way.
    with pytest.raises(ValueError, match="split must be"):
        load_clips(split, 1, data_root=tmp_path / "absent")


@pytest.mark.parametrize("per_group", [0, -1])
def test_a_count_under_one_is_refused(per_group):
    _publish(data_dir(), {"train": _candidates()})

    with pytest.raises(ValueError, match="per_group"):
        load_clips("train", per_group)


def test_a_data_root_without_a_published_set_says_where_it_looked(tmp_path):
    with pytest.raises(FileNotFoundError, match="openvad-v1"):
        load_clips("train", 1, data_root=tmp_path)
