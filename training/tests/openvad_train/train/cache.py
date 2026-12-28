# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import asyncio
import io
import tarfile
import threading
import time
from collections import namedtuple
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import soundfile as sf

from openvad_train.dataset import audio as audio_module
from openvad_train.dataset.audio import load_audio
from openvad_train.dataset.labels import frame_count
from openvad_train.dataset.parquet_io import write_parquet
from openvad_train.train import cache as cache_module
from openvad_train.train.cache import build_cache, cached_tier, main, train_cache_dir


PROCESSED = Path("datasets/processed/openvad-v1")
# The columns `build_cache` reads, as the published files type them.
PUBLISHED_SCHEMA = {
    "sample_id": pl.String,
    "rank": pl.UInt64,
    "source": pl.String,
    "language": pl.String,
    "condition": pl.String,
    "snr_db": pl.Float64,
    "band": pl.String,
    "in_small": pl.Boolean,
    "in_medium": pl.Boolean,
    "audio_format": pl.String,
    "audio_filepath": pl.String,
    "byte_offset": pl.Int64,
    "byte_length": pl.Int64,
    "offset": pl.Float64,
    "duration": pl.Float64,
    "row_in_file": pl.Int64,
    "labels": pl.List(pl.UInt8),
}
CONTRACT_SCHEMA = {
    "sample_id": pl.String,
    "source": pl.String,
    "language": pl.String,
    "condition": pl.String,
    "snr_db": pl.Float64,
    "band": pl.String,
    "start": pl.Int64,
    "samples": pl.Int64,
    "labels": pl.List(pl.UInt8),
}


def noise(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(-32768, 32768, n, dtype=np.int16)


def row(sample_id: str, n: int, rank: int, **changes) -> dict:
    labels = [(rank + k) % 3 for k in range(frame_count(n))]
    base = {"sample_id": sample_id, "rank": rank, "source": "swc", "language": "de", "condition": "clean"}
    tiers = {"in_small": True, "in_medium": True}
    return base | tiers | {"band": "wide", "duration": n / 16000, "labels": labels} | changes


def write_tar(path: Path, members: dict[str, np.ndarray]) -> dict[str, dict]:
    """A tar of 16-bit FLACs at `path`, and the pointer columns of each member."""
    with tarfile.open(path, "w") as tar:
        for name, x in members.items():
            data = io.BytesIO()
            sf.write(data, x, 16000, format="FLAC", subtype="PCM_16")
            info = tarfile.TarInfo(name)
            info.size = data.getbuffer().nbytes
            data.seek(0)
            tar.addfile(info, data)
    with tarfile.open(path, "r:") as tar:
        return {
            m.name: {
                "audio_format": "flac_tar",
                "audio_filepath": path.name,
                "byte_offset": m.offset_data,
                "byte_length": m.size,
            }
            for m in tar.getmembers()
        }


def publish(root: Path, name: str, rows: list[dict]) -> None:
    path = root / PROCESSED / f"{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(write_parquet({path: pl.DataFrame(rows, schema=PUBLISHED_SCHEMA).lazy()}))


def read_pair(cache: Path, split: str) -> tuple[pl.DataFrame, np.ndarray]:
    return pl.read_parquet(cache / f"{split}.parquet"), np.fromfile(cache / f"{split}.pcm", dtype="<i2")


@pytest.fixture
def root(tmp_path):
    path = tmp_path / "root"
    path.mkdir()
    return path


@pytest.fixture
def cache(tmp_path):
    return tmp_path / "cache"


@pytest.fixture
def five(root):
    """Five Small rows of two sources whose ranks interleave, with their int16 samples in rank order."""
    audio = {f"s{k}": noise(1600 + 160 * k, k) for k in range(5)}
    where = write_tar(root / "a.tar", audio)
    ranks = {"s0": 40, "s1": 10, "s2": 50, "s3": 30, "s4": 20}
    rows = [row(name, len(x), ranks[name], **where[name]) for name, x in audio.items()]
    publish(root, "swc-train", rows[:2])
    publish(root, "mls-train", [r | {"source": "mls", "snr_db": 5.0} for r in rows[2:]])
    return [audio[name] for name in sorted(ranks, key=lambda name: ranks[name])]


def test_the_cache_directory_is_the_environment_variable_or_a_folder_in_tmp(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENVAD_TRAIN_CACHE", raising=False)
    assert train_cache_dir() == Path("/tmp/openvad-train")
    monkeypatch.setenv("OPENVAD_TRAIN_CACHE", "")
    assert train_cache_dir() == Path("/tmp/openvad-train")
    monkeypatch.setenv("OPENVAD_TRAIN_CACHE", str(tmp_path / "local"))
    assert train_cache_dir() == tmp_path / "local"


def test_the_pair_follows_the_contract(root, cache, five):
    assert build_cache("train", root, cache) == cache / "train.parquet"
    frame, pcm = read_pair(cache, "train")
    assert dict(frame.schema) == CONTRACT_SCHEMA
    assert frame["sample_id"].to_list() == ["s1", "s4", "s3", "s0", "s2"]
    assert frame["source"].to_list() == ["swc", "mls", "mls", "swc", "mls"]
    assert frame["snr_db"].to_list() == [None, 5.0, 5.0, None, 5.0]
    lengths = [1760, 2240, 2080, 1600, 1920]
    assert frame["samples"].to_list() == lengths
    assert frame["start"].to_list() == [0, 1760, 4000, 6080, 7680]
    assert frame["labels"].to_list() == [
        [(r + k) % 3 for k in range(n // 160)] for r, n in zip((10, 20, 30, 40, 50), lengths, strict=True)
    ]
    np.testing.assert_array_equal(pcm, np.concatenate(five))
    assert sorted(p.name for p in cache.iterdir()) == ["train.parquet", "train.pcm", "train.pointers.sha256"]


def test_two_builds_of_the_same_rows_give_the_same_bytes(root, tmp_path, five):
    """A training run records the hash of the Parquet file and refuses to resume on another one."""
    first, second = build_cache("train", root, tmp_path / "a"), build_cache("train", root, tmp_path / "b", workers=1)
    assert first.read_bytes() == second.read_bytes()
    assert first.with_suffix(".pcm").read_bytes() == second.with_suffix(".pcm").read_bytes()


def test_only_small_rows_of_the_split_are_cached(root, cache):
    where = write_tar(root / "a.tar", {name: noise(320, 1) for name in ("in", "out", "other")})
    publish(root, "swc-train", [row("in", 320, 1, **where["in"]), row("out", 320, 2, in_small=False, **where["out"])])
    publish(root, "swc-validation", [row("other", 320, 3, **where["other"])])
    build_cache("train", root, cache)
    assert read_pair(cache, "train")[0]["sample_id"].to_list() == ["in"]
    build_cache("validation", root, cache)
    assert read_pair(cache, "validation")[0]["sample_id"].to_list() == ["other"]


@pytest.fixture
def tiers(root):
    """One Small row, one of Medium alone and one of neither in each split."""
    names = [f"{split}-{tier}" for split in ("train", "validation") for tier in ("small", "medium", "large")]
    where = write_tar(root / "a.tar", {name: noise(320, k) for k, name in enumerate(names)})
    rows = [
        row(name, 320, k, in_small="small" in name, in_medium="large" not in name, **where[name])
        for k, name in enumerate(names)
    ]
    publish(root, "swc-train", rows[:3])
    publish(root, "swc-validation", rows[3:])


def test_the_tier_picks_the_train_rows_and_validation_stays_small(root, tmp_path, tiers):
    small, medium = tmp_path / "small", tmp_path / "medium"
    for split in ("train", "validation"):
        build_cache(split, root, small)
        build_cache(split, root, medium, tier="medium")
    assert read_pair(small, "train")[0]["sample_id"].to_list() == ["train-small"]
    assert read_pair(medium, "train")[0]["sample_id"].to_list() == ["train-small", "train-medium"]
    assert read_pair(medium, "validation")[0]["sample_id"].to_list() == ["validation-small"]
    for name in ("validation.parquet", "validation.pcm", "validation.pointers.sha256"):
        assert (small / name).read_bytes() == (medium / name).read_bytes()


def test_a_cache_tells_its_tier_and_a_small_one_has_the_columns_it_always_had(root, tmp_path, tiers):
    small, medium = (
        build_cache("train", root, tmp_path / "a"),
        build_cache("train", root, tmp_path / "b", tier="medium"),
    )
    assert (cached_tier(small), cached_tier(medium)) == ("small", "medium")
    assert dict(pl.read_parquet_schema(small)) == CONTRACT_SCHEMA


def test_a_medium_cache_is_reused(root, cache, tiers, capsys):
    build_cache("train", root, cache, tier="medium")
    capsys.readouterr()
    build_cache("train", root, cache, tier="medium")
    assert "reusing" in capsys.readouterr().out


@pytest.mark.parametrize(("there", "asked"), [("small", "medium"), ("medium", "small")])
def test_the_train_split_of_the_other_tier_is_not_deleted(root, cache, tiers, there, asked):
    build_cache("train", root, cache, tier=there)
    before = {p.name: p.read_bytes() for p in cache.iterdir()}
    with pytest.raises(RuntimeError, match=rf"{cache} holds the {there} train.*OPENVAD_TRAIN_CACHE"):
        build_cache("train", root, cache, tier=asked)
    assert {p.name: p.read_bytes() for p in cache.iterdir()} == before


def test_every_sixteen_bit_value_survives(root, cache):
    x = np.arange(-32768, 32768).astype(np.int16)
    publish(root, "swc-train", [row("a", len(x), 1, **write_tar(root / "a.tar", {"a": x})["a"])])
    build_cache("train", root, cache)
    np.testing.assert_array_equal(read_pair(cache, "train")[1], x)


def test_samples_between_and_beyond_the_sixteen_bit_values_are_rounded_and_clipped(root, cache):
    x = np.zeros(160, np.float32)
    x[:6] = np.array([100.4, 100.6, -100.6, 32767.6, 40000, -40000]) / 32768
    sf.write(root / "a.wav", x, 16000, subtype="FLOAT")
    publish(root, "ami-train", [row("a", 160, 1, audio_format="file", audio_filepath="a.wav", offset=0.0)])
    build_cache("train", root, cache)
    assert read_pair(cache, "train")[1][:7].tolist() == [100, 101, -101, 32767, 32767, -32768, 0]


def test_a_callhome_shard_leaves_the_share_once_and_each_recording_is_read_once(root, cache, monkeypatch):
    def cell(x: np.ndarray) -> dict:
        data = io.BytesIO()
        sf.write(data, x, 16000, format="WAV", subtype="PCM_16")
        return {"audio": {"bytes": data.getvalue(), "path": None}}

    calls = pl.DataFrame([cell(noise(48000, 1)), cell(noise(32080, 2))])
    asyncio.run(write_parquet({root / "c.parquet": calls.lazy()}))
    # The first one asks for 8 samples more than the recording holds, as the last row of a clip may.
    places = [(1, 1.0, 1.0055), (0, 0.5, 1.0), (1, 0.25, 0.5), (0, 2.123, 0.877)]
    rows = [
        row(
            f"c{k}",
            round(duration * 16000),
            k,
            audio_format="callhome_parquet",
            audio_filepath="c.parquet",
            row_in_file=recording,
            offset=offset,
            duration=duration,
        )
        for k, (recording, offset, duration) in enumerate(places)
    ]
    publish(root, "callhome-train", rows)
    expected = [np.rint(load_audio(r, root) * 32768).astype(np.int16) for r in rows]
    assert len(expected[0]) == 16080  # 100 labels, but the row has the 101 of 16088 samples
    expected[0] = np.pad(expected[0], (0, 8))

    copies, reads = [], []
    copy, read = cache_module.shutil.copyfile, audio_module.read_parquet_row

    def counted_copy(source, target):
        copies.append(source)
        return copy(source, target)

    async def counted_read(path, index, columns):
        assert path.is_relative_to(cache)
        reads.append(index)
        return await read(path, index, columns)

    monkeypatch.setattr(cache_module.shutil, "copyfile", counted_copy)
    monkeypatch.setattr(audio_module, "read_parquet_row", counted_read)
    build_cache("train", root, cache)
    assert copies == [root / "c.parquet"]
    assert sorted(reads) == [0, 1]
    frame, pcm = read_pair(cache, "train")
    assert frame["samples"].to_list() == [len(x) for x in expected]
    np.testing.assert_array_equal(pcm, np.concatenate(expected))


def test_labels_that_do_not_fit_the_audio_raise_and_name_the_sample(root, cache):
    where = write_tar(root / "a.tar", {"good": noise(1600, 1), "bad": noise(1600, 2)})
    publish(
        root,
        "swc-train",
        [row("good", 1600, 1, **where["good"]), row("bad", 1600, 2, labels=[0] * 9, **where["bad"])],
    )
    with pytest.raises(ValueError, match="bad"):
        build_cache("train", root, cache)
    assert list(cache.iterdir()) == []


def test_a_file_that_ends_a_few_samples_early_is_filled_up_to_its_labels(root, cache):
    n = 16 * 160 + 81  # just enough for a 17th label
    names = {"six": n - 6, "fifteen": n - 15, "sixteen": n - 16}
    for name, length in names.items():
        sf.write(root / f"{name}.wav", noise(length, 1), 16000, subtype="PCM_16")
    rows = {
        name: row(name, n, rank, audio_format="file", audio_filepath=f"{name}.wav", offset=0.0)
        for rank, name in enumerate(names)
    }
    publish(root, "ami-train", [rows["six"], rows["fifteen"]])
    build_cache("train", root, cache)
    frame, pcm = read_pair(cache, "train")
    assert frame["samples"].to_list() == [n, n]
    np.testing.assert_array_equal(pcm[:n], np.pad(noise(n - 6, 1), (0, 6)))
    np.testing.assert_array_equal(pcm[n:], np.pad(noise(n - 15, 1), (0, 15)))
    publish(root, "ami-train", [rows["sixteen"]])
    with pytest.raises(ValueError, match=r"sixteen\.wav: read"):  # by `load_audio`
        build_cache("train", root, cache)


def test_a_short_file_that_has_its_labels_already_is_kept_as_it_is(root, cache):
    x = noise(16 * 160 - 6, 1)
    sf.write(root / "a.wav", x, 16000, subtype="PCM_16")
    publish(root, "ami-train", [row("a", 16 * 160, 1, audio_format="file", audio_filepath="a.wav", offset=0.0)])
    build_cache("train", root, cache)
    np.testing.assert_array_equal(read_pair(cache, "train")[1], x)


def test_a_constructed_sample_that_is_too_short_is_not_filled_up(root, cache):
    where = write_tar(root / "a.tar", {"short": noise(16 * 160 + 75, 1)})
    publish(root, "swc-train", [row("short", 16 * 160 + 81, 1, **where["short"])])
    with pytest.raises(ValueError, match="short: 17 labels for 2635 samples"):
        build_cache("train", root, cache)


def test_the_test_split_is_refused(root, cache):
    with pytest.raises(ValueError, match="test"):
        build_cache("test", root, cache)


@pytest.mark.parametrize("workers", [0, 9])
def test_more_than_eight_workers_or_none_are_refused(root, cache, workers):
    with pytest.raises(ValueError, match="workers"):
        build_cache("train", root, cache, workers=workers)


def test_a_split_without_published_rows_is_refused(root, cache):
    with pytest.raises(FileNotFoundError, match="train"):
        build_cache("train", root, cache)


def test_a_split_without_small_rows_is_refused(root, cache):
    publish(root, "swc-train", [row("s", 1600, 1, in_small=False)])
    with pytest.raises(ValueError, match="no small row"):
        build_cache("train", root, cache)


def test_a_row_without_an_audio_format_is_refused_and_named(root, cache):
    where = write_tar(root / "a.tar", {"good": noise(1600, 1)})["good"]
    publish(root, "swc-train", [row("good", 1600, 1, **where), row("lost", 1600, 2)])
    with pytest.raises(ValueError, match="lost"):
        build_cache("train", root, cache)


def test_a_matching_cache_is_reused_without_reading_audio(root, cache, five, capsys):
    build_cache("train", root, cache)
    assert "building" in capsys.readouterr().out
    before = [p.stat().st_mtime_ns for p in sorted(cache.iterdir())]
    (root / "a.tar").unlink()
    build_cache("train", root, cache)
    out = capsys.readouterr().out
    assert "reusing" in out
    assert out.count("\n") == 1
    assert [p.stat().st_mtime_ns for p in sorted(cache.iterdir())] == before


def test_a_cache_of_other_rows_or_labels_is_rebuilt(root, cache, five, capsys):
    build_cache("train", root, cache)
    path = root / PROCESSED / "swc-train.parquet"
    rows = pl.read_parquet(path)
    for changed in (rows.head(1), rows.head(1).with_columns(labels=pl.lit([2] * 10, dtype=pl.List(pl.UInt8)))):
        changed.write_parquet(path)
        capsys.readouterr()
        build_cache("train", root, cache)
        assert "building" in capsys.readouterr().out
        frame, pcm = read_pair(cache, "train")
        assert frame["sample_id"].to_list() == ["s4", "s3", "s0", "s2"]
        assert frame["samples"].sum() == len(pcm)
        assert frame.row(2, named=True)["labels"] == changed["labels"][0].to_list()


def test_a_cache_of_republished_audio_is_rebuilt(root, cache, five, capsys):
    """Another gain or codec leaves the ids and labels as they are; only the place of the audio tells."""
    build_cache("train", root, cache)
    path = root / PROCESSED / "swc-train.parquet"
    rows = pl.read_parquet(path)
    louder = noise(rows["labels"].list.len()[0] * 160, 99)
    where = write_tar(root / "b.tar", {rows["sample_id"][0]: louder})[rows["sample_id"][0]]
    pl.concat(
        [rows.head(1).with_columns(**{k: pl.lit(v, dtype=rows.schema[k]) for k, v in where.items()}), rows.tail(1)]
    ).write_parquet(path)
    capsys.readouterr()
    build_cache("train", root, cache)
    assert "building" in capsys.readouterr().out
    frame, pcm = read_pair(cache, "train")
    start, samples = frame.filter(pl.col("sample_id") == rows["sample_id"][0]).select("start", "samples").row(0)
    np.testing.assert_array_equal(pcm[start : start + samples], louder)


def test_a_pair_without_its_pointer_hash_is_rebuilt(root, cache, five, capsys):
    """Nothing tells which audio it holds: a cleaner of `/tmp` can take the hash alone."""
    build_cache("train", root, cache)
    written = (cache / "train.pointers.sha256").read_text()
    (cache / "train.pointers.sha256").unlink()
    capsys.readouterr()
    build_cache("train", root, cache)
    assert "building" in capsys.readouterr().out
    assert (cache / "train.pointers.sha256").read_text() == written


def test_a_build_whose_samples_come_up_short_is_an_error(root, cache, five, monkeypatch):
    spill = cache_module._spill

    def cut(rows, data_root, tmp, workers, name):
        """As if a second build of the split had begun to write the same file."""
        places = spill(rows, data_root, tmp, workers, name)
        with (tmp / "spill").open("r+b") as file:
            file.truncate(1000)
        return places

    monkeypatch.setattr(cache_module, "_spill", cut)
    with pytest.raises(RuntimeError, match=r"train\.pcm"):
        build_cache("train", root, cache)
    assert not (cache / "train.parquet").exists()


def test_a_cache_whose_samples_were_cut_short_is_rebuilt(root, cache, five):
    build_cache("train", root, cache)
    with (cache / "train.pcm").open("r+b") as f:
        f.truncate(100)
    build_cache("train", root, cache)
    np.testing.assert_array_equal(read_pair(cache, "train")[1], np.concatenate(five))


def test_a_rebuild_that_stops_leaves_no_parquet_and_the_next_one_completes(root, cache, five, monkeypatch):
    build_cache("train", root, cache)
    path = root / PROCESSED / "swc-train.parquet"
    pl.read_parquet(path).head(1).write_parquet(path)

    async def killed(frames):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(cache_module, "write_parquet", killed)  # the last step: the samples are in place by now
        with pytest.raises(KeyboardInterrupt):
            build_cache("train", root, cache)
    assert not (cache / "train.parquet").exists()
    build_cache("train", root, cache)
    assert read_pair(cache, "train")[0].height == 4


def test_what_a_killed_build_left_is_cleared_away(root, cache, five):
    (cache / "train.tmp").mkdir(parents=True)
    (cache / "train.tmp/spill").write_bytes(b"\0" * 9999)
    (cache / "train.pcm").write_bytes(b"\0" * 9999)
    build_cache("train", root, cache)
    np.testing.assert_array_equal(read_pair(cache, "train")[1], np.concatenate(five))
    assert sorted(p.name for p in cache.iterdir()) == ["train.parquet", "train.pcm", "train.pointers.sha256"]


def test_a_full_disk_is_refused_before_any_audio_is_read(root, cache, five, monkeypatch):
    (root / "a.tar").unlink()
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(cache_module.shutil, "disk_usage", lambda path: usage(10**12, 10**12, 1000))
    with pytest.raises(RuntimeError, match=r"free.*OPENVAD_TRAIN_CACHE"):
        build_cache("train", root, cache)
    assert list(cache.iterdir()) == []


def test_only_a_few_dozen_samples_are_held_at_once(root, cache, monkeypatch):
    n = 8000  # above the write buffer, so the file's size says how many samples left memory
    where = write_tar(root / "a.tar", {"a": noise(n, 1)})["a"]
    publish(root, "swc-train", [row(f"s{k}", n, k, **where) for k in range(300)])
    started, held = [], []

    def counted(r, data_root):
        started.append(r)
        count = len(started)  # before the size: samples that other threads start in between are not held yet
        held.append(count - sum(p.stat().st_size for p in cache.rglob("*") if p.is_file()) // (2 * n))
        return load_audio(r, data_root)

    monkeypatch.setattr(cache_module, "load_audio", counted)
    build_cache("train", root, cache)
    assert len(started) == 300
    assert max(held) <= 48


def test_a_slow_file_does_not_hold_up_the_files_after_it(root, cache, monkeypatch):
    """The rows of a file wait for one check of it, so they must not take a worker each."""
    rows = []
    for name in ("a", "b"):
        sf.write(root / f"{name}.wav", noise(1600, 1), 16000)
        place = {"audio_format": "file", "audio_filepath": f"{name}.wav", "offset": 0.0}
        rows += [row(f"{name}{k}", 1600, len(rows) + k, **place) for k in range(4)]
    publish(root, "voxpopuli-train", rows)
    b_was_read = threading.Event()

    def slow(r, data_root):
        if r["audio_filepath"] == "b.wav":
            b_was_read.set()
        else:
            assert b_was_read.wait(10)
        return load_audio(r, data_root)

    monkeypatch.setattr(cache_module, "load_audio", slow)
    build_cache("train", root, cache, workers=2)
    assert read_pair(cache, "train")[0].height == 8


class Unwritable(np.ndarray):
    def tofile(self, fid, sep="", format=""):
        raise KeyboardInterrupt


@pytest.mark.parametrize("stopped_in", ["reading", "writing"])
def test_a_build_that_stops_starts_no_more_reads_and_waits_for_none(root, cache, monkeypatch, stopped_in):
    sf.write(root / "a.wav", noise(1600, 1), 16000)
    place = {"audio_format": "file", "audio_filepath": "a.wav", "offset": 0.0}
    publish(root, "voxpopuli-train", [row(f"s{k:02}", 1600, k, **place) for k in range(24)])  # six jobs
    to_int16, begun = cache_module._to_int16, []
    second_runs, go_on = threading.Event(), threading.Event()

    def load(r, data_root):
        if r["sample_id"] > "s03":  # not of the first job
            begun.append(r["sample_id"])
            second_runs.set()
            go_on.wait(1)
        else:
            assert second_runs.wait(10)
            if stopped_in == "reading":
                raise KeyboardInterrupt
        return load_audio(r, data_root)

    monkeypatch.setattr(cache_module, "load_audio", load)
    if stopped_in == "writing":
        monkeypatch.setattr(cache_module, "_to_int16", lambda *args: to_int16(*args).view(Unwritable))
    with pytest.raises(KeyboardInterrupt) as error:  # its traceback keeps the reader alive, as at the end of a program
        build_cache("train", root, cache, workers=2)
    readers = [thread for thread in threading.enumerate() if thread.name.startswith("ThreadPoolExecutor")]
    assert readers  # the build is over and the second job still runs
    go_on.set()
    for thread in readers:
        thread.join(5)
    assert len(begun) <= 8, error  # the second job, and the one its first reader may have taken before the stop


def test_a_long_read_still_prints_progress(root, cache, five, monkeypatch, capsys):
    monkeypatch.setattr(cache_module, "PROGRESS_S", 0.05)
    monkeypatch.setattr(cache_module, "load_audio", lambda *args: time.sleep(0.5) or load_audio(*args))
    build_cache("train", root, cache)
    assert capsys.readouterr().out.count("train: 0 of 5 samples read") >= 2


def test_the_command_builds_both_splits_and_prints_progress(root, cache, five, monkeypatch, capsys):
    where = write_tar(root / "v.tar", {"v": noise(320, 9)})["v"]
    publish(root, "swc-validation", [row("v", 320, 1, **where)])
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(root))
    monkeypatch.setenv("OPENVAD_TRAIN_CACHE", str(cache))
    monkeypatch.setattr(cache_module, "PROGRESS", 2)
    main(["validation"])
    assert [p.name for p in cache.glob("*.parquet")] == ["validation.parquet"]
    main([])
    out = capsys.readouterr().out
    assert "validation: reusing" in out
    assert "train: 2 of 5" in out
    assert "train: 4 of 5" in out
    np.testing.assert_array_equal(read_pair(cache, "train")[1], np.concatenate(five))


@pytest.mark.parametrize("arguments", [["--tier", "medium"], ["--tier", "medium", "train", "validation"]])
def test_the_command_takes_the_tier(root, cache, tiers, monkeypatch, arguments):
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(root))
    monkeypatch.setenv("OPENVAD_TRAIN_CACHE", str(cache))
    main(arguments)
    assert [read_pair(cache, split)[0].height for split in ("train", "validation")] == [2, 1]
