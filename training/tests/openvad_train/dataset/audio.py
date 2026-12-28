# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import asyncio
import io
import tarfile

import numpy as np
import polars as pl
import pytest
import soundfile as sf

from as_is_support import make_ami_tree, make_librivad_tree, make_voices_tree, write_noise
from mfa_source_support import make_sc_tree, make_vp_tree
from openvad_train.dataset.audio import load_audio
from openvad_train.dataset.config import SLICE
from openvad_train.dataset.parquet_io import write_parquet
from openvad_train.dataset.plan import clip_rows
from openvad_train.dataset.schema import Timing
from openvad_train.sources.ami import adapter as ami
from openvad_train.sources.librivad import adapter as librivad
from openvad_train.sources.speechcommands import adapter as speechcommands
from openvad_train.sources.voices import adapter as voices
from openvad_train.sources.voxpopuli import adapter as voxpopuli


def ramp(n: int) -> np.ndarray:
    return ((np.arange(n) % 2000 - 1000) / 2000).astype(np.float32)


def flac_of(x: np.ndarray, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, x, rate, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


@pytest.fixture
def wav_on_disk(tmp_path):
    path = tmp_path / "a.wav"
    sf.write(path, ramp(32000), 16000, subtype="PCM_16")
    return path


def wav_of(x: np.ndarray, rate: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, x, rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@pytest.fixture
def callhome_parquet(tmp_path):
    def row(x: np.ndarray, rate: int = 16000) -> dict:
        return {"audio": {"bytes": wav_of(x, rate), "path": None}}

    path = tmp_path / "data-00000-of-00001.parquet"
    frame = pl.DataFrame([row(ramp(16000)), row(np.ones(16000, np.float32) * 0.25), row(ramp(8000), 8000)])
    asyncio.run(write_parquet({path: frame.lazy()}))
    return path


def tar_of(tmp_path, members: dict[str, bytes]):
    path = tmp_path / "s.tar"
    with tarfile.open(path, "w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    with tarfile.open(path, "r:") as tar:
        return path, {m.name: (m.offset_data, m.size) for m in tar.getmembers()}


def test_load_audio_reads_a_tar_member_by_offset(tmp_path):
    x, other = ramp(4000), ramp(9000)[::-1]
    path, where = tar_of(tmp_path, {"a.flac": flac_of(other), "b.flac": flac_of(x)})
    row = {
        "audio_format": "flac_tar",
        "audio_filepath": path.name,
        "byte_offset": where["b.flac"][0],
        "byte_length": where["b.flac"][1],
    }
    y = load_audio(row, tmp_path)
    assert y.dtype == np.float32
    np.testing.assert_allclose(y, x, atol=1 / 16384)


def test_load_audio_refuses_a_pointer_past_the_end_of_the_tar(tmp_path):
    path, where = tar_of(tmp_path, {"a.flac": flac_of(ramp(4000))})
    row = {
        "audio_format": "flac_tar",
        "audio_filepath": path.name,
        "byte_offset": path.stat().st_size - 10,
        "byte_length": where["a.flac"][1],
    }
    with pytest.raises(ValueError, match="bytes"):
        load_audio(row, tmp_path)


def test_load_audio_refuses_a_stored_rate_other_than_16k(tmp_path):
    path, where = tar_of(tmp_path, {"a.flac": flac_of(ramp(4000), 8000)})
    row = {
        "audio_format": "flac_tar",
        "audio_filepath": path.name,
        "byte_offset": where["a.flac"][0],
        "byte_length": where["a.flac"][1],
    }
    with pytest.raises(ValueError, match="8000"):
        load_audio(row, tmp_path)


def test_load_audio_downmixes_stored_stereo_by_the_mean(tmp_path):
    left, right = ramp(4000), ramp(4000)[::-1]
    path, where = tar_of(tmp_path, {"s.flac": flac_of(np.stack([left, right], axis=1))})
    row = {
        "audio_format": "flac_tar",
        "audio_filepath": path.name,
        "byte_offset": where["s.flac"][0],
        "byte_length": where["s.flac"][1],
    }
    np.testing.assert_allclose(load_audio(row, tmp_path), (left + right) / 2, atol=1 / 16384)


def test_load_audio_reads_raw_file_with_offset(wav_on_disk):
    row = {"audio_format": "file", "audio_filepath": wav_on_disk.name, "offset": 1.0, "duration": 0.5}
    y = load_audio(row, wav_on_disk.parent)
    assert len(y) == 8000
    np.testing.assert_allclose(y, ramp(32000)[16000:24000], atol=1 / 16384)


def test_load_audio_takes_the_callhome_row_and_offset_it_names(callhome_parquet):
    row = {
        "audio_format": "callhome_parquet",
        "audio_filepath": callhome_parquet.name,
        "row_in_file": 1,
        "offset": 0.25,
        "duration": 0.5,
    }
    y = load_audio(row, callhome_parquet.parent)
    assert len(y) == 8000
    np.testing.assert_allclose(y, 0.25, atol=1e-3)
    row["row_in_file"] = 0
    np.testing.assert_allclose(load_audio(row, callhome_parquet.parent), ramp(16000)[4000:12000], atol=1 / 16384)


def test_load_audio_refuses_callhome_audio_at_another_rate(callhome_parquet):
    row = {
        "audio_format": "callhome_parquet",
        "audio_filepath": callhome_parquet.name,
        "row_in_file": 2,
        "offset": 0.0,
        "duration": 0.5,
    }
    with pytest.raises(ValueError, match="8000"):
        load_audio(row, callhome_parquet.parent)


@pytest.mark.parametrize("offset", [1.5, 2.0, 3.0])
def test_load_audio_refuses_a_raw_file_that_ends_before_the_slice_does(wav_on_disk, offset):
    # The file holds 2 s: a slice that runs over the end, or starts at or past it, must not come back short or empty.
    row = {"audio_format": "file", "audio_filepath": wav_on_disk.name, "offset": offset, "duration": 1.0}
    with pytest.raises(ValueError, match="samples"):
        load_audio(row, wav_on_disk.parent)


@pytest.mark.parametrize("offset", [0.5, 1.0, 5.0])
def test_load_audio_refuses_a_callhome_row_that_ends_before_the_slice_does(callhome_parquet, offset):
    # Row 1 holds 1 s.
    row = {
        "audio_format": "callhome_parquet",
        "audio_filepath": callhome_parquet.name,
        "row_in_file": 1,
        "offset": offset,
        "duration": 1.0,
    }
    with pytest.raises(ValueError, match="samples"):
        load_audio(row, callhome_parquet.parent)


def test_load_audio_takes_a_slice_that_ends_with_the_file(wav_on_disk, callhome_parquet):
    row = {"audio_format": "file", "audio_filepath": wav_on_disk.name, "offset": 1.0, "duration": 1.0}
    assert len(load_audio(row, wav_on_disk.parent)) == 16000
    row = {"audio_format": "callhome_parquet", "audio_filepath": callhome_parquet.name, "row_in_file": 1}
    assert len(load_audio(row | {"offset": 0.5, "duration": 0.5}, callhome_parquet.parent)) == 8000


@pytest.mark.parametrize(("short_by", "refused"), [(8, False), (15, False), (16, True), (200, True)])
def test_load_audio_takes_a_slice_under_a_millisecond_short_and_refuses_a_longer_one(tmp_path, short_by, refused):
    # `plan` rounds a long clip to whole milliseconds, so its last row can ask for up to 8 samples past the file's end.
    path = tmp_path / "a.wav"
    sf.write(path, ramp(32005), 16000, subtype="PCM_16")
    row = {"audio_format": "file", "audio_filepath": path.name, "offset": 1.0, "duration": (16005 + short_by) / 16000}
    if refused:
        with pytest.raises(ValueError, match="samples"):
            load_audio(row, tmp_path)
    else:
        assert len(load_audio(row, tmp_path)) == 16005


def test_load_audio_takes_the_last_row_of_a_clip_that_is_not_a_whole_millisecond_long(raw, as_is_row_of):
    row = as_is_row_of("ami", 70.0006)  # 1,120,010 samples, which `plan` rounds up to 70.001 s: the row asks for 6 more
    assert len(load_audio(row, raw)) == round(row["duration"] * 16000) - 6


def test_load_audio_defaults_to_the_data_directory(wav_on_disk, monkeypatch):
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(wav_on_disk.parent))
    row = {"audio_format": "file", "audio_filepath": wav_on_disk.name, "offset": 0.0, "duration": 0.5}
    assert len(load_audio(row)) == 8000


def test_load_audio_refuses_an_unknown_format():
    with pytest.raises(ValueError, match="audio_format"):
        load_audio({"audio_format": "tape", "audio_filepath": "a"})


# ---------------------------------------------------------------------------------------------------- as-is rows


@pytest.fixture
def raw(tmp_path):
    """The data root: rows point at `datasets/raw/<source>/...` relative to it."""
    return tmp_path


def _words_to(seconds: float) -> list[tuple[int, int]]:
    return [(1000 + i * 800, 1500 + i * 800) for i in range(round(seconds * 1000 / 800))]


@pytest.fixture
def as_is_row_of(raw):
    """The last plan row of an as-is source's first suitable clip, so a cut clip is read at an offset."""
    raw_dir = raw / "datasets/raw"

    def build(source: str, seconds: float = 70.0) -> dict:
        if source == "ami":
            tree = make_ami_tree(raw_dir / "ami")
            clip = next(c for c in ami.clips(tree))
            write_noise(raw / clip.path, seconds, seed=3)
            clip = next(c for c in ami.clips(tree) if c.clip_id == clip.clip_id)
            timing = Timing(clip.clip_id, "word", _words_to(65), [], None, "t")
        elif source == "voxpopuli":
            tree = make_vp_tree(raw_dir / "voxpopuli")
            clip = next(c for c in voxpopuli.clips(tree) if c.clip_id == "de_s2_1")
            (raw / clip.path).parent.mkdir(parents=True, exist_ok=True)
            noise = np.random.default_rng(4).uniform(-0.5, 0.5, 160 * 16000)
            # Block by block: libsndfile 1.2.2 puts a whole Ogg Vorbis write on the stack, 4 bytes a sample, so at
            # 16 kHz the usual 8 MB end at 131 s. The test of `codecs.py` makes its long file with ffmpeg for the
            # same reason.
            with sf.SoundFile(raw / clip.path, "w", 16000, 1, format="OGG") as file:
                for i in range(0, len(noise), 16000):
                    file.write(noise[i : i + 16000])
            timing = Timing(clip.clip_id, "word", [(500, 3000)], [], None, "t")
        elif source == "speech-commands":
            tree = make_sc_tree(raw_dir / "speech-commands")
            clip = next(c for c in speechcommands.clips(tree) if c.clip_id == "no/cccccccc_nohash_0")
            write_noise(raw / clip.path, 0.75, seed=5)
            timing = Timing(clip.clip_id, "word", [(100, 600)], [], None, "t")
        elif source == "voices":
            tree = make_voices_tree(raw_dir / "voices")
            clip = next(c for c in voices.clips(tree))
            (timing,) = voices.timings(tree, [clip])
        else:
            tree = make_librivad_tree(raw_dir / "librivad")
            clip = next(c for c in librivad.clips(tree) if "Concat" in c.path)
            (timing,) = librivad.timings(tree, [clip])
        return clip_rows(clip, timing, SLICE)[-1]

    return build


def source_slice(row: dict, raw) -> np.ndarray:
    audio, rate = sf.read(raw / row["audio_filepath"], dtype="float32", always_2d=True)
    assert rate == 16000
    start = round(row["offset"] * 16000)
    return audio.mean(axis=1)[start : start + round(row["duration"] * 16000)]


@pytest.mark.parametrize("source", ["ami", "voxpopuli", "speech-commands", "voices", "librivad"])
def test_as_is_row_reads_the_exact_source_samples(source, as_is_row_of, raw):
    row = as_is_row_of(source)
    assert row["audio_format"] == "file"
    assert row["shard"] is None
    assert row["treatment"] == "as_is"
    assert row["audio_filepath"].startswith(f"datasets/raw/{source}/")
    if source == "ami":
        assert row["offset"] > 0  # a cut row starts inside its file, so the read must honour the offset
    audio, expected = load_audio(row, raw), source_slice(row, raw)
    assert len(expected) == round(row["duration"] * 16000) > 0
    if source == "voxpopuli":
        # A long Ogg is read by seeking, which agrees with a whole decode to 2e-7 (`decode_16k`).
        assert np.allclose(audio, expected, atol=1e-5)
    else:
        assert np.array_equal(audio, expected)
