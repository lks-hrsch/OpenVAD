# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import hashlib
import shutil
import types
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import soundfile as sf

from openvad_bench import ava
from openvad_bench.ava import channels_of, decode_16k_mono, frame_labels, read_segments
from openvad_bench.datasets import ACCURACY_DATASETS, DATASETS, PREPARERS, SCORED_DATASETS
from openvad_bench.paths import cache_dir, prepared_dir
from openvad_bench.prepare import DIGEST_KEY, _read_cached
from openvad_train.dataset.labels import frame_count
from openvad_train.raw import raw_dir


CLEAN, MUSIC, NOISE, NONE = "CLEAN_SPEECH", "SPEECH_WITH_MUSIC", "SPEECH_WITH_NOISE", "NO_SPEECH"
N_SAMPLES = 3200  # 20 frames, 0.2 s
needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg and ffprobe on PATH"
)


def ms(*spans: tuple[int, int, str]) -> list[tuple[int, int, str]]:
    return list(spans)


# the labels of the three videos of the prepare tests, in label time (0.2 s of each video from 900 s on)
LABELS_CSV = (
    f"vidB,900.0,900.1,{MUSIC}\nvidB,900.1,900.15,{NONE}\n"  # the last 50 ms have no label
    f"vidA,900.0,900.1,{NONE}\nvidA,900.1,900.2,{CLEAN}\n"
    f"vidM,900.0,900.2,{NOISE}\n"  # on the mirror's missing list
    f"vidA,1799.0,1800.0,{NONE}\n"  # past the 0.2 s of audio: clipped
)


def noise_of(name: str) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big")
    return np.random.default_rng(seed).uniform(-0.5, 0.5, N_SAMPLES).astype(np.float32)


def write_raw(
    csv_text: str = LABELS_CSV, audio: tuple[str, ...] = ("vidA", "vidB"), missing: tuple[str, ...] = ("vidM",)
):
    """The layout of the AVA fetch: the label file, `audio/<video>.flac` and `missing.txt` (never the manifest)."""
    raw = raw_dir("ava-speech")
    (raw / "audio").mkdir(parents=True, exist_ok=True)
    (raw / "ava_speech_labels_v1.csv").write_text(csv_text)
    (raw / "missing.txt").write_text("".join(f"{v}\n" for v in missing))
    for video in audio:
        sf.write(str(raw / "audio" / f"{video}.flac"), noise_of(video), 16_000, format="FLAC", subtype="PCM_16")
    return raw


def fake_decode(path: Path) -> np.ndarray:
    audio, rate = sf.read(str(path), dtype="float32")
    assert rate == 16_000
    return audio


@pytest.fixture
def no_ffmpeg(monkeypatch):
    """Decode the fixture flacs with soundfile, so that prepare needs no ffmpeg (workers=1 keeps the patch)."""
    monkeypatch.setattr(ava, "decode_16k_mono", fake_decode)
    monkeypatch.setattr(ava, "ffmpeg_version", lambda: "ffmpeg version 8.1.3")
    monkeypatch.setattr(ava, "raw_digest", lambda _: "tree")


def manifest_of() -> pl.DataFrame:
    return pl.read_parquet(prepared_dir("ava") / "manifest.parquet")


def labels_of(file_id: str) -> pl.DataFrame:
    return pl.read_parquet(prepared_dir("ava") / "labels.parquet").filter(pl.col("file_id") == file_id)


# the label file


def test_segments_move_by_the_900_s_offset():
    assert read_segments(f"vid,900.0,905.5,{CLEAN}\n") == {"vid": [(0, 5500, CLEAN)]}
    assert read_segments(f"vid,1000.25,1001.0,{NONE}\nvid,900.0,900.5,{MUSIC}\nother,1799.5,1800.0,{NOISE}\n") == {
        "vid": [(100_250, 101_000, NONE), (0, 500, MUSIC)],
        "other": [(899_500, 900_000, NOISE)],
    }
    # a segment that ends before 900 s is dropped, and so is its video when nothing else is left
    assert read_segments(f"vid,800.0,850.0,{NONE}\nvid,899.0,900.0,{NONE}\nvid,900.0,901.0,{CLEAN}\n") == {
        "vid": [(0, 1000, CLEAN)]
    }
    assert read_segments(f"vid,800.0,850.0,{NONE}\n") == {}


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (f"vid,900.0,901.0,{CLEAN},extra", "line 1.*fields, expected 4"),
        ("vid,900.0,901.0", "line 1.*fields, expected 4"),
        ("vid,900.0,901.0,MUSIC", "line 1.*unknown label 'MUSIC'"),
        (f"video_id,start_s,end_s,{CLEAN}", "line 1.*not a number"),
        (f"vid,901.0,900.0,{CLEAN}", "line 1.*ends before it starts"),
    ],
)
def test_a_row_with_the_wrong_fields_label_or_times_is_refused_with_its_line(row, message):
    with pytest.raises(ValueError, match=message):
        read_segments(row + "\n")
    with pytest.raises(ValueError, match=message.replace("line 1", "line 3")):
        read_segments(f"vid,900.0,901.0,{CLEAN}\n\n{row}\n")  # a blank line counts


# the frames


def test_a_frame_is_speech_when_the_speech_classes_cover_more_than_half():
    labels, classes = frame_labels(ms((0, 3, CLEAN), (3, 8, MUSIC), (8, 10, NONE)), 160)
    assert labels.tolist() == [1]
    assert classes.tolist() == [MUSIC]  # 5 ms beat 3 ms
    assert labels.dtype == np.uint8


def test_a_class_tie_goes_to_the_first_in_the_order():
    _, classes = frame_labels(ms((0, 4, NOISE), (4, 8, CLEAN), (8, 10, NONE)), 160)
    assert classes.tolist() == [CLEAN]
    _, classes = frame_labels(ms((0, 4, NOISE), (4, 8, MUSIC), (8, 10, NONE)), 160)
    assert classes.tolist() == [MUSIC]


def test_exactly_half_speech_is_non_speech():
    labels, classes = frame_labels(ms((0, 5, CLEAN), (5, 10, NONE)), 160)
    assert labels.tolist() == [0]
    assert classes.tolist() == [""]


def test_no_speech_frames_are_label_0_with_no_class_and_uncovered_frames_are_masked():
    segments = ms((0, 10, NONE), (20, 30, CLEAN), (30, 34, NONE), (45, 50, MUSIC))
    labels, classes = frame_labels(segments, 5 * 160)
    # frame 0 is NO_SPEECH, frame 1 has no label at all, frame 2 is speech, frame 3 is non-speech with a gap of 6 ms and
    # frame 4 is 5 ms of speech and a gap (not more than half): masked
    assert labels.tolist() == [0, 2, 1, 2, 2]
    assert classes.tolist() == ["", "", CLEAN, "", ""]
    # a speech frame stays speech with a gap in it
    labels, classes = frame_labels(ms((0, 9, MUSIC)), 160)
    assert labels.tolist() == [1]
    assert classes.tolist() == [MUSIC]


@pytest.mark.parametrize("n_samples", [1000, 1045, 1100, 1600, 3120])
def test_labels_cover_exactly_the_frames_of_the_audio(n_samples):
    n_frames = frame_count(n_samples)
    labels, classes = frame_labels(ms((0, 10_000_000, CLEAN)), n_samples)  # a segment far past the end is clipped
    assert len(labels) == len(classes) == n_frames
    assert labels[:-1].tolist() == [1] * (n_frames - 1)
    # the part of the last frame that reaches past the audio needs no label, so it is not masked for the lack of one
    labels, _ = frame_labels(ms((0, 10_000_000, NONE)), n_samples)
    assert labels.tolist() == [0] * n_frames


def test_a_segment_that_ends_before_the_audio_starts_covers_nothing():
    labels, _ = frame_labels(ms((-50, -10, CLEAN)), 320)
    assert labels.tolist() == [2, 2]


# the decode


def test_the_channels_are_averaged_in_numpy(monkeypatch):
    commands = []
    buffer = {"data": np.array([0.5, 0.1, 0.3, 0.1], "<f4")}

    def run(cmd, **kwargs):
        commands.append(cmd)
        return types.SimpleNamespace(stdout=buffer["data"].tobytes())

    monkeypatch.setattr(ava.subprocess, "run", run)
    monkeypatch.setattr(ava, "channels_of", lambda path: 2)
    stereo = decode_16k_mono(Path("a.flac"))
    assert stereo.dtype == np.float32
    assert stereo.ndim == 1
    np.testing.assert_allclose(stereo, [0.3, 0.2], atol=1e-7)
    monkeypatch.setattr(ava, "channels_of", lambda path: 1)
    buffer["data"] = np.array([0.5, 0.1, 0.3], "<f4")
    mono = decode_16k_mono(Path("a.flac"))
    assert mono.dtype == np.float32
    assert mono.ndim == 1
    np.testing.assert_array_equal(mono, np.array([0.5, 0.1, 0.3], np.float32))
    for cmd in commands:
        assert cmd[cmd.index("-ar") : cmd.index("-ar") + 2] == ["-ar", "16000"]
        assert cmd[cmd.index("-f") : cmd.index("-f") + 2] == ["-f", "f32le"]
        assert "-ac" not in cmd
        assert cmd[:3] == ["ffmpeg", "-nostdin", "-loglevel"]
        assert cmd[-1] == "pipe:1"
        assert "a.flac" in cmd


def test_a_decode_that_is_not_a_whole_number_of_frames_is_refused(monkeypatch):
    monkeypatch.setattr(
        ava.subprocess, "run", lambda cmd, **kw: types.SimpleNamespace(stdout=np.zeros(5, "<f4").tobytes())
    )
    monkeypatch.setattr(ava, "channels_of", lambda path: 2)
    with pytest.raises(ValueError, match="2 channels"):
        decode_16k_mono(Path("a.flac"))


def sine(amplitude: float = 0.5, rate: int = 48_000, seconds: float = 1.0) -> np.ndarray:
    return (amplitude * np.sin(2 * np.pi * 440 * np.arange(int(rate * seconds)) / rate)).astype(np.float32)


@needs_ffmpeg
def test_stereo_decode_averages_and_opposite_phase_cancels(tmp_path):
    x = sine()
    both = tmp_path / "both.wav"
    sf.write(str(both), np.stack([x, x], axis=1), 48_000, subtype="FLOAT")
    anti = tmp_path / "anti.wav"
    sf.write(str(anti), np.stack([x, -x], axis=1), 48_000, subtype="FLOAT")
    assert channels_of(both) == 2
    mono = decode_16k_mono(both)
    assert mono.dtype == np.float32
    assert mono.ndim == 1
    assert abs(len(mono) - 16_000) <= 2  # the resampler's edge
    assert float(np.abs(mono).max()) == pytest.approx(0.5, abs=0.02)  # a sum would give 1.0
    silent = decode_16k_mono(anti)
    assert silent.dtype == np.float32
    assert float(np.abs(silent).max()) < 1e-4


@needs_ffmpeg
def test_a_mono_16k_file_decodes_to_its_own_samples(tmp_path):
    x = sine(rate=16_000)
    path = tmp_path / "mono.flac"
    sf.write(str(path), x, 16_000, format="FLAC", subtype="PCM_16")
    assert channels_of(path) == 1
    decoded = decode_16k_mono(path)
    assert decoded.dtype == np.float32
    assert decoded.ndim == 1
    np.testing.assert_allclose(decoded, sf.read(str(path), dtype="float32")[0], atol=1e-6)


# prepare


def test_prepare_writes_class_labels_and_one_unit_per_video(no_ffmpeg):
    write_raw()
    ava.prepare("ava", 1)
    manifest = manifest_of()
    assert manifest["file_id"].to_list() == ["ava/vidA", "ava/vidB"]
    assert manifest["unit"].to_list() == ["ava:vidA", "ava:vidB"]
    assert manifest["source"].to_list() == ["ava", "ava"]
    assert manifest["n_frames"].to_list() == [20, 20]
    assert manifest["n_samples"].to_list() == [N_SAMPLES, N_SAMPLES]
    for row in manifest.iter_rows(named=True):  # the cache holds what the decode returned
        audio = _read_cached(cache_dir() / row["path"], 16_000)
        assert audio is not None
        np.testing.assert_array_equal(
            audio, fake_decode(raw_dir("ava-speech") / "audio" / f"{row['file_id'][4:]}.flac")
        )
    labels = pl.read_parquet(prepared_dir("ava") / "labels.parquet")
    assert "stratum" in labels.columns
    assert "collar" not in labels.columns
    a, b = labels_of("ava/vidA"), labels_of("ava/vidB")
    assert a["label"].to_list() == [0] * 10 + [1] * 10
    assert a["stratum"].to_list() == [""] * 10 + [CLEAN] * 10
    assert b["label"].to_list() == [1] * 10 + [0] * 5 + [2] * 5
    assert b["stratum"].to_list() == [MUSIC] * 10 + [""] * 10
    assert not labels["competing"].any()


def test_videos_in_missing_txt_stay_out(no_ffmpeg):
    write_raw()
    ava.prepare("ava", 1)
    assert "ava/vidM" not in manifest_of()["file_id"].to_list()
    assert labels_of("ava/vidM").is_empty()


def test_a_labelled_video_without_audio_that_is_not_in_missing_txt_is_an_error(no_ffmpeg):
    write_raw(audio=("vidA",), missing=())
    with pytest.raises(FileNotFoundError, match="just fetch ava") as raised:
        ava.prepare("ava", 1)
    assert "vidB.flac" in str(raised.value)
    assert not prepared_dir("ava").exists()
    assert not (cache_dir() / "ava").exists()


def test_prepare_without_the_fetched_files_says_what_to_run(no_ffmpeg):
    with pytest.raises(FileNotFoundError, match="just fetch ava"):
        ava.prepare("ava", 1)
    write_raw()
    (raw_dir("ava-speech") / "missing.txt").unlink()
    with pytest.raises(FileNotFoundError, match="just fetch ava"):
        ava.prepare("ava", 1)


def test_prepare_refuses_another_dataset_name(no_ffmpeg):
    write_raw()
    with pytest.raises(ValueError, match="'ava-8k'"):
        ava.prepare("ava-8k", 1)


def test_the_manifest_records_ffmpeg_and_the_offset(no_ffmpeg):
    write_raw()
    ava.prepare("ava", 1)
    metadata = pl.read_parquet_metadata(prepared_dir("ava") / "manifest.parquet")
    assert metadata["ffmpeg_version"] == "ffmpeg version 8.1.3"
    assert metadata["offset_s"] == "900"
    assert "upsampling" not in metadata  # ffmpeg resamples, not the OpenVAD resampler (ADR 0009)
    assert metadata[DIGEST_KEY] == ava.source_digest()


def test_the_digest_covers_the_tree_the_ffmpeg_version_and_the_arguments(monkeypatch, no_ffmpeg):
    digest = ava.source_digest()
    # the formula itself: a tree, a version, the arguments and the averaging rule
    assert digest == hashlib.sha256(b"tree\nffmpeg version 8.1.3\n-ar 16000 -f f32le\nmean-of-channels").hexdigest()
    monkeypatch.setattr(ava, "raw_digest", lambda _: "another tree")
    assert ava.source_digest() != digest
    monkeypatch.setattr(ava, "raw_digest", lambda _: "tree")
    monkeypatch.setattr(ava, "ffmpeg_version", lambda: "ffmpeg version 9.0")
    assert ava.source_digest() != digest
    monkeypatch.setattr(ava, "ffmpeg_version", lambda: "ffmpeg version 8.1.3")
    monkeypatch.setattr(ava, "DECODE_ARGS", ("-ar", "8000", "-f", "f32le"))
    assert ava.source_digest() != digest


def test_ava_is_a_scored_base_dataset_with_its_own_preparer():
    entry = DATASETS["ava"]
    assert (entry.family, entry.rate, entry.condition) == ("ava", 16_000, "16k")
    assert entry.scored
    assert not entry.accuracy
    assert "ava" in SCORED_DATASETS
    assert "ava" not in ACCURACY_DATASETS
    assert PREPARERS["ava"] == "openvad_bench.ava"
