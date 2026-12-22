# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import hashlib

import numpy as np
import polars as pl
import pytest
import soundfile as sf

from openvad_bench import picovoice
from openvad_bench.datasets import ACCURACY_DATASETS, DATASETS, PREPARERS, SCORED_DATASETS
from openvad_bench.paths import cache_dir, prepared_dir
from openvad_bench.picovoice import frame_labels, read_codes
from openvad_bench.prepare import DIGEST_KEY, _read_cached
from openvad_train.dataset.labels import frame_count
from openvad_train.raw import raw_dir


N_SAMPLES = 3072  # six label frames of 512 samples, 19 frames of 10 ms
CODES = [0, 0, 1, 2, 0, 0]  # silence, silence, unknown, voice, silence, silence
EXPECTED = [0, 0, 0, 0, 0, 2, 2, 2, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0, 2]


def audio_of() -> np.ndarray:
    return np.random.default_rng(7).uniform(-0.5, 0.5, N_SAMPLES).astype(np.float32)


def write_raw(codes=CODES, *, rate: int = 16_000, channels: int = 1):
    """The two files of the fetch (never the repo checkout or the manifest)."""
    raw = raw_dir("picovoice")
    raw.mkdir(parents=True, exist_ok=True)
    audio = audio_of()
    sf.write(str(raw / "benchmark_speech.wav"), np.stack([audio] * channels, axis=1), rate, subtype="FLOAT")
    (raw / "benchmark_labels.txt").write_text("".join(f"{c}\n" for c in codes))
    return raw


@pytest.fixture
def tree(monkeypatch):
    monkeypatch.setattr(picovoice, "raw_digest", lambda _: "tree")


# the labels


def test_frames_take_the_label_of_the_nearest_label_start():
    got = frame_labels(np.array(CODES, np.uint8), N_SAMPLES)
    assert len(got) == frame_count(N_SAMPLES)
    assert got.dtype == np.uint8
    # frame 8: 8 * 160 / 512 = 2.5 rounds to 2 (even), the unknown frame; half-up would give 3, a voice frame
    # frame 18: index 6 is past the last label frame, masked
    assert got.tolist() == EXPECTED


def test_unknown_is_masked_and_codes_are_remapped():
    # frames 0, 3 and 6 are the nearest to label frames 0, 1 and 2 (indices 0, 0.9375 -> 1, 1.875 -> 2)
    got = frame_labels(np.array([0, 1, 2], np.uint8), 3 * 512)
    assert [got[0], got[3], got[6]] == [0, 2, 1]


def test_a_code_other_than_0_1_2_is_an_error():
    with pytest.raises(ValueError, match="label code"):
        frame_labels(np.array([0, 3, 1, 2, 0, 0], np.uint8), N_SAMPLES)
    with pytest.raises(ValueError, match="label code"):
        frame_labels(np.array([0, -1, 1, 2, 0, 0], np.int64), N_SAMPLES)


@pytest.mark.parametrize("n_codes", [4, 8])
def test_a_label_file_that_does_not_fit_the_wav_is_an_error(n_codes):
    with pytest.raises(ValueError, match="label frames"):
        frame_labels(np.zeros(n_codes, np.uint8), N_SAMPLES)


def test_a_label_file_one_frame_off_still_fits():
    assert len(frame_labels(np.zeros(5, np.uint8), N_SAMPLES)) == 19  # exactly 512 samples short
    assert len(frame_labels(np.zeros(7, np.uint8), N_SAMPLES)) == 19  # exactly 512 samples long


def test_read_codes_takes_one_integer_per_line():
    assert read_codes("0\n1\n\n2\n").tolist() == [0, 1, 2]
    for bad in ("0\nx\n", "0 1\n", "0.5\n"):
        with pytest.raises(ValueError, match="label code"):
            read_codes(bad)


# prepare


def test_prepare_writes_one_file_in_one_unit(tree):
    write_raw()
    picovoice.prepare("picovoice", 1)
    manifest = pl.read_parquet(prepared_dir("picovoice") / "manifest.parquet")
    assert manifest["file_id"].to_list() == ["picovoice/benchmark"]
    assert manifest["unit"].to_list() == ["picovoice:all"]
    assert manifest["source"].to_list() == ["picovoice"]
    assert manifest["n_samples"].to_list() == [N_SAMPLES]
    assert manifest["n_frames"].to_list() == [frame_count(N_SAMPLES)]
    cached = _read_cached(cache_dir() / manifest["path"][0], 16_000)
    assert cached is not None
    np.testing.assert_array_equal(cached, audio_of())
    labels = pl.read_parquet(prepared_dir("picovoice") / "labels.parquet")
    assert labels["label"].to_list() == EXPECTED
    assert "stratum" not in labels.columns
    assert "collar" not in labels.columns
    assert not labels["competing"].any()
    metadata = pl.read_parquet_metadata(prepared_dir("picovoice") / "manifest.parquet")
    assert metadata[DIGEST_KEY] == picovoice.source_digest()
    assert "upsampling" not in metadata  # the audio is read as it is


def test_prepare_without_the_fetched_files_says_what_to_run(tree):
    with pytest.raises(FileNotFoundError, match="just fetch picovoice"):
        picovoice.prepare("picovoice", 1)
    raw = write_raw()
    (raw / "benchmark_labels.txt").unlink()
    with pytest.raises(FileNotFoundError, match="just fetch picovoice"):
        picovoice.prepare("picovoice", 1)
    assert not prepared_dir("picovoice").exists()


def test_prepare_refuses_another_dataset_name(tree):
    write_raw()
    with pytest.raises(ValueError, match="'picovoice-8k'"):
        picovoice.prepare("picovoice-8k", 1)


@pytest.mark.parametrize(("rate", "channels"), [(8_000, 1), (16_000, 2)])
def test_a_wav_that_is_not_16_khz_mono_is_an_error_and_nothing_is_written(tree, rate, channels):
    write_raw(rate=rate, channels=channels)
    with pytest.raises(ValueError, match="16 kHz mono"):
        picovoice.prepare("picovoice", 1)
    assert not prepared_dir("picovoice").exists()
    assert not (cache_dir() / "picovoice").exists()


def test_a_label_file_that_does_not_fit_the_wav_stops_prepare_before_anything_is_written(tree):
    write_raw(codes=[0] * 9)
    with pytest.raises(ValueError, match="label frames"):
        picovoice.prepare("picovoice", 1)
    assert not prepared_dir("picovoice").exists()
    assert not (cache_dir() / "picovoice").exists()


def test_the_digest_covers_the_tree_and_the_rule(monkeypatch, tree):
    digest = picovoice.source_digest()
    # the formula itself: a tree, the rule and the code map
    text = "tree\nnearest-start round(i*160/512)\ncodes {0: 0, 1: 2, 2: 1}"
    assert digest == hashlib.sha256(text.encode()).hexdigest()
    monkeypatch.setattr(picovoice, "raw_digest", lambda _: "another tree")
    assert picovoice.source_digest() != digest
    monkeypatch.setattr(picovoice, "raw_digest", lambda _: "tree")
    monkeypatch.setattr(picovoice, "LABEL_FRAME", 256)
    assert picovoice.source_digest() != digest
    monkeypatch.setattr(picovoice, "LABEL_FRAME", 512)
    monkeypatch.setattr(picovoice, "CODES", {0: 0, 1: 1, 2: 1})
    assert picovoice.source_digest() != digest


def test_picovoice_is_a_scored_base_dataset_with_its_own_preparer():
    entry = DATASETS["picovoice"]
    assert (entry.family, entry.rate, entry.condition) == ("picovoice", 16_000, "16k")
    assert entry.scored
    assert not entry.accuracy
    assert "picovoice" in SCORED_DATASETS
    assert "picovoice" not in ACCURACY_DATASETS
    assert PREPARERS["picovoice"] == "openvad_bench.picovoice"
