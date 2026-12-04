# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import asyncio
import dataclasses
import hashlib
import io
import json
import os
import pickle
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import soundfile as sf
from scipy import signal

from build_support import CHAIN_OFF, CLEAN, NOISE_FILE, write_plan
from decode_support import decode_route  # noqa: F401 (decode_route is the fixture `route`)
from ffmpeg_support import fail_if_required, needs_ffmpeg, require_encoders
from openvad_train.dataset import codecs, construct, provenance
from openvad_train.dataset.audio import load_audio
from openvad_train.dataset.channel import RirPool
from openvad_train.dataset.codecs import DecodeError, MissingCodec
from openvad_train.dataset.config import FULL, SLICE, BuildConfig, dataset_root, work_dir
from openvad_train.dataset.construct import OutOfSpace, PlanMismatch, construct_sample, run_construct, write_shard
from openvad_train.dataset.cutting import Chunk
from openvad_train.dataset.labels import apply_gap_rule, rasterise
from openvad_train.dataset.mix import dither, loop_slice, place, wada_snr
from openvad_train.dataset.parquet_io import read_parquet, write_parquet
from openvad_train.dataset.plan import draw_sample
from openvad_train.dataset.provenance import ProvenanceError
from openvad_train.dataset.schema import Clip, Timing
from openvad_train.raw import cache_dir, data_dir, take_share_lock
from polars_support import record_parquet_plans, selections
from rir_support import make_rir_tree, synthetic_rir
from synthetic_support import chirp, rms, tone


GB = 1_000_000_000
NO_CODEC = {"codec": "none", "bitrate": None, "band": "wide"}
G722 = {"codec": "g722", "bitrate": 64.0, "band": "wide"}
NOISE_N = 400_000


@pytest.fixture(autouse=True)
def raw(tmp_path, monkeypatch) -> Path:
    """The data root of every test here, so no test can reach the real data directory by forgetting a fixture."""
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path))
    noise = tmp_path / NOISE_FILE
    noise.parent.mkdir(parents=True)
    x = (0.1 * np.random.default_rng(7).standard_normal(NOISE_N)).astype(np.float32)
    sf.write(noise, x, 16000, subtype="PCM_16")
    return tmp_path


def noisy(snr_db: float = 5.0, offset_n: int = 1000) -> dict:
    return {
        "condition": "office",
        "snr_db": snr_db,
        "noise_source_ids": [NOISE_FILE],
        "noise_offsets": [offset_n],
        "dither_dbfs": None,
    }


def speech_file(x: np.ndarray, name: str = "c0") -> str:
    path = data_dir() / "datasets/raw/swc" / f"{name}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, x, 16000, subtype="PCM_16")
    return path.relative_to(data_dir()).as_posix()


# These tests build rows drawn from fixed seeds, so the version is fixed here: a bump of the default `plan_version`
# moves the draws (the speech offset, the codec), and the babble SNR and the codec coverage below depend on them.
DRAWN = dataclasses.replace(SLICE, plan_version="v1")


def make_row(
    x: np.ndarray | None = None,
    speech=((500, 2500),),
    mask=(),
    name="c0",
    duration_s=None,
    **overrides,
) -> dict:
    """A plan row drawn by the plan's own code, with the chain's probabilistic legs off and `overrides` forced."""
    x = tone(440, 3 * 16000, amplitude=0.3) if x is None else x
    seconds = len(x) / 16000 if duration_s is None else duration_s
    clip = Clip(name, "swc", "de", "s", "train", speech_file(x, name), 0.0, seconds, "CC0", None)
    timing = Timing(name, "word", [tuple(s) for s in speech], [tuple(m) for m in mask], None, "test")
    return draw_sample(clip, timing, DRAWN) | CHAIN_OFF | NO_CODEC | CLEAN | overrides


def stored(flac: bytes) -> np.ndarray:
    audio, rate = sf.read(io.BytesIO(flac), dtype="float32")
    assert rate == 16000
    return audio


def db(x: float) -> float:
    return 20 * float(np.log10(x))


ROW_KINDS = {"clean": CLEAN | NO_CODEC, "clean_g722": CLEAN | G722, "noisy": NO_CODEC, "noisy_g722": G722}


@pytest.fixture(params=sorted(ROW_KINDS))
def row(request) -> dict:
    return make_row(**ROW_KINDS[request.param], **(noisy() if "noisy" in request.param else {}))


def test_same_row_same_bytes(row, raw):
    assert construct_sample(row, raw)[0] == construct_sample(row, raw)[0]


def test_stored_flac_is_16_bit_mono_and_the_labels_match_its_length(row, raw):
    flac, y = construct_sample(row, raw)
    info = sf.info(io.BytesIO(flac))
    assert (info.format, info.subtype, info.channels, info.samplerate) == ("FLAC", "PCM_16", 1, 16000)
    assert info.frames == row["total_n"]
    assert len(y) == round(info.frames / 160)
    assert y.dtype == np.uint8


def impulse_row(at_s: float = 1.5, **overrides) -> dict:
    x = np.zeros(3 * 16000, np.float32)
    x[round(at_s * 16000)] = 0.8
    return make_row(x, speech=[(round(at_s * 1000) - 100, round(at_s * 1000) + 100)], **overrides)


@pytest.mark.parametrize(
    ("codec", "bitrate"), [("none", None), ("g722", 64.0), ("opus", 32.0), ("amr_wb", 23.85)], ids=lambda v: str(v)
)
def test_an_impulse_survives_padding_and_each_wideband_codec(raw, codec, bitrate):
    if codec != "none":
        require_encoders(codecs.encoder_of(codec))
    flac, y = construct_sample(impulse_row(**codec_overrides(codec, bitrate)), raw)
    # The label block is 200 ms long around the impulse, so its middle is where the impulse must land.
    assert abs(np.argmax(np.abs(stored(flac))) // 160 - (np.argmax(y == 1) + 10)) <= 1


@pytest.mark.parametrize(("codec", "lag_n"), [(NO_CODEC, 0), (G722, 22)], ids=["none", "g722"])
def test_impulse_lands_at_padding_offset_plus_codec_delay(raw, codec, lag_n):
    row = impulse_row(**codec)
    audio = stored(construct_sample(row, raw)[0])
    assert np.argmax(np.abs(audio)) == row["speech_offset_n"] + round(1.5 * 16000) + lag_n


@pytest.mark.parametrize(("codec", "first_frame_is_speech"), [(NO_CODEC, 1), (G722, 0)], ids=["none", "g722"])
def test_labels_shift_by_padding_offset_then_codec_delay(raw, codec, first_frame_is_speech):
    # At 3004 ms a word covers 6 ms of frame 300; G.722's 1 ms moves it to 3005, a tie, which is non-speech.
    row = make_row(speech=[(1004, 2000)], total_n=6 * 16000, speech_offset_n=2 * 16000, **codec)
    y = construct_sample(row, raw)[1]
    assert y[300] == first_frame_is_speech
    assert y[299] == 0
    assert y[301:399].tolist() == [1] * 98
    assert y[401:].tolist() == [0] * (len(y) - 401)


STORED = {
    "opus": [("opus", 12.0), ("opus", 32.0)],
    "amr_wb": [("amr_wb", 6.6), ("amr_wb", 23.85)],
    "amr_nb": [("amr_nb", 4.75), ("amr_nb", 12.2)],
}
CODEC_CASES = [pytest.param(c, b, id=f"{c}-{b}") for pairs in STORED.values() for c, b in pairs] + [
    pytest.param("g722", 64.0, id="g722-64.0")
]


def codec_overrides(codec: str, bitrate: float) -> dict:
    return {"codec": codec, "bitrate": bitrate, "band": "narrow_leg" if codec == "amr_nb" else "wide"}


@pytest.mark.parametrize(
    ("codec", "ms"), [("none", 0), ("g722", 1), ("opus", 0), ("amr_wb", 6), ("amr_nb", 9)], ids=lambda v: str(v)
)
def test_the_label_shift_of_each_codec_in_whole_milliseconds(codec, ms):
    # AMR-NB: 5.0 ms for the codec and 4.125 ms for the resampler round trip, which rounds to 9.
    assert construct.codec_delay_ms({"codec": codec}) == ms


@needs_ffmpeg
@pytest.mark.parametrize(("codec", "bitrate"), CODEC_CASES)
def test_each_stored_codec_keeps_length_and_lags_by_its_delay(raw, codec, bitrate):
    require_encoders(codecs.encoder_of(codec))
    x = chirp(3 * 16000, f1=3500.0)
    plain = stored(construct_sample(make_row(x, speech=[(0, 3000)]), raw)[0])
    coded = stored(construct_sample(make_row(x, speech=[(0, 3000)], **codec_overrides(codec, bitrate)), raw)[0])
    assert len(coded) == len(plain)
    lag_ms = (np.argmax(signal.correlate(coded, plain, mode="full", method="fft")) - (len(plain) - 1)) / 16
    assert lag_ms == pytest.approx(codecs.stored_delay_ms(codec), abs=0.5)


@needs_ffmpeg
def test_the_amr_nb_leg_shifts_the_labels_by_nine_milliseconds(raw):
    require_encoders(codecs.encoder_of("amr_nb"))
    row = make_row(chirp(3 * 16000, f1=3000.0), speech=[(500, 2500)], total_n=6 * 16000, speech_offset_n=2 * 16000)
    row = row | codec_overrides("amr_nb", 12.2)
    flac, y = construct_sample(row, raw)
    expected = rasterise(apply_gap_rule(row["speech_ms"], row["gap_ms"]), row["mask_ms"], row["total_n"], 2000 + 9)
    assert y.tolist() == expected.tolist()
    audio = stored(flac)
    assert rms(audio[: 2 * 16000]) < 0.01 < rms(audio[2 * 16000 + 4000 : 2 * 16000 + 8000])


CHAIN_LEGS = {
    "handset": {"highpass_hz": 300.0, "lowpass_hz": 3400.0, "peaks": [{"freq_hz": 1000.0, "gain_db": 6.0}] * 2},
    "agc": {"target_dbfs": -20.0, "attack_ms": 10.0, "release_ms": 200.0},
    "clip_drive_db": 12.0,
    "suppression": "wiener",
}


@pytest.mark.parametrize("leg", sorted(CHAIN_LEGS))
def test_each_chain_leg_changes_the_audio_and_leaves_the_labels(raw, leg):
    plain_flac, plain_labels = construct_sample(make_row(**noisy()), raw)
    flac, labels = construct_sample(make_row(**noisy(), **{leg: CHAIN_LEGS[leg]}), raw)
    assert len(stored(flac)) == len(stored(plain_flac))
    assert not np.array_equal(stored(flac), stored(plain_flac))
    assert labels.tolist() == plain_labels.tolist()
    assert construct_sample(make_row(**noisy(), **{leg: CHAIN_LEGS[leg]}), raw)[0] == flac


def test_the_whole_chain_stays_inside_full_scale_and_builds(raw):
    row = make_row(tone(440, 3 * 16000, amplitude=0.9), **noisy(0.0), **CHAIN_LEGS)
    audio = stored(construct_sample(row, raw)[0])
    assert np.abs(audio).max() <= 1.0
    assert np.isfinite(audio).all()


def room_row(rir: np.ndarray, **overrides) -> dict:
    path = data_dir() / "datasets/raw/rirs/but/room/rir.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, rir, 16000, subtype="FLOAT")
    return impulse_row(room=True, rir_id=path.relative_to(data_dir()).as_posix(), **overrides)


def test_a_room_does_not_shift_the_onset(raw):
    plain = impulse_row()
    room = room_row(synthetic_rir(predelay_n=800))
    assert np.argmax(np.abs(stored(construct_sample(room, raw)[0]))) == np.argmax(
        np.abs(stored(construct_sample(plain, raw)[0]))
    )


def test_the_reverb_tail_is_non_speech(raw):
    row = room_row(synthetic_rir(n=12000))
    flac, labels = construct_sample(row, raw)
    audio = stored(flac)
    speech_end = row["speech_offset_n"] + round(1.6 * 16000)  # the impulse sits at 1.5 s, its word ends at 1.6 s
    assert np.abs(audio[speech_end : speech_end + 4000]).max() > 1e-3  # the tail is in the audio
    assert (labels[speech_end // 160 + 21 :] == 0).all()  # G = 200 ms closes no gap after the last word
    assert labels.tolist() == construct_sample(impulse_row(), raw)[1].tolist()


@needs_ffmpeg
def test_slice_rows_draw_the_whole_chain_and_every_codec_and_all_construct(raw):
    # A row whose encoder this ffmpeg lacks is built without its codec (a failure under OPENVAD_REQUIRE_FFMPEG=1);
    # the codec legs have their own per-codec tests.
    have = {}
    for codec in SLICE.codec_shares:
        try:
            codecs.preflight({codecs.encoder_of(codec)} if codec != "none" else set())
            have[codec] = True
        except MissingCodec as e:
            fail_if_required(f"this ffmpeg lacks the {codec} encoder: {e}")
            have[codec] = False
    rirs = RirPool(make_rir_tree(raw / "datasets/raw/rirs"))
    path = speech_file(tone(440, 3 * 16000, amplitude=0.3))
    rows = []
    drawn_codecs = set()
    for i in range(80):
        clip = Clip(f"s{i}", "swc", "de", "s", "train", path, 0.0, 3.0, "CC0", None)
        drawn = draw_sample(clip, Timing(f"s{i}", "word", [(500, 2500)], [], None, "test"), DRAWN, rirs=rirs)
        drawn_codecs.add(drawn["codec"])
        # The noise pool is not wired here: the condition is the only thing replaced, and the chain and codec are kept.
        row = drawn | (CLEAN if drawn["condition"] == "clean" else noisy())
        if not have[row["codec"]]:
            row = row | NO_CODEC
        flac, labels = construct_sample(row, raw)
        assert len(stored(flac)) == row["total_n"]
        assert len(labels) == round(row["total_n"] / 160)
        rows.append(row)
    assert {r["room"] for r in rows} == {True, False}
    for leg in ("handset", "agc", "clip_drive_db", "suppression"):
        assert {r[leg] is not None for r in rows} == {True, False}, leg
    assert drawn_codecs == set(SLICE.codec_shares)


def test_a_room_row_without_a_rir_is_refused(raw):
    with pytest.raises(ValueError, match="rir_id"):
        construct_sample(make_row(room=True, rir_id=None), raw)


@pytest.mark.parametrize(("rate", "tolerance_n"), [(16000, 0), (44100, 1)])
def test_a_chunk_takes_its_audio_from_its_offset_in_the_file(raw, route, rate, tolerance_n):
    # Nearly every real row is a chunk of a long file, so `source_offset_n` is what maps its labels to its audio.
    marker_ms = 12_345
    x = np.zeros(20 * rate, np.float32)
    x[round(marker_ms / 1000 * rate)] = 0.8
    path = data_dir() / "datasets/raw/swc/article.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, x, rate, subtype="FLOAT")
    clip = Clip("article", "swc", "de", "s", "train", path.relative_to(data_dir()).as_posix(), 0.0, 20.0, "CC0", None)
    timing = Timing("article", "word", [(12_300, 12_400)], [], None, "test")
    drawn = draw_sample(clip, timing, SLICE, chunk=Chunk(10_000, 14_000))
    row = drawn | CHAIN_OFF | NO_CODEC | CLEAN | {"speech_offset_n": 2000 * 16}
    assert row["source_offset_n"] == 10_000 * 16
    assert row["speech_ms"] == [(2300, 2400)]

    flac, labels = construct_sample(row, raw)
    # 2000 ms of padding, then the marker 2345 ms into the chunk.
    assert abs(np.argmax(np.abs(stored(flac))) - (2000 + 2345) * 16) <= tolerance_n
    assert np.flatnonzero(labels == 1).tolist() == list(range(430, 440))


def test_masks_shift_with_speech_and_win_over_it(raw):
    row = make_row(speech=[(1000, 2000)], mask=[(1200, 1300)], total_n=6 * 16000, speech_offset_n=2 * 16000)
    y = construct_sample(row, raw)[1]
    assert y[300:320].tolist() == [1] * 20
    assert y[320:330].tolist() == [2] * 10
    assert y[330:400].tolist() == [1] * 70


def test_gap_changes_labels_and_leaves_the_audio_alone(raw):
    speech = [(500, 1000), (1100, 2000)]
    row = make_row(speech=speech, speech_offset_n=0, **noisy())
    flac_g200, y_g200 = construct_sample(row | {"gap_ms": 200}, raw)
    flac_g0, y_g0 = construct_sample(row | {"gap_ms": 0}, raw)
    assert flac_g200 == flac_g0
    assert y_g200[105] == 1
    assert y_g0[105] == 0


def word_bursts(n: int, words: list[tuple[int, int]]) -> np.ndarray:
    x = np.zeros(n, np.float32)
    for start, end in words:
        x[start * 16 : end * 16] = tone(
            440, (end - start) * 16, amplitude=0.05
        )  # low enough that no peak scaling applies
    return x


@pytest.mark.parametrize("snr_db", [-5.0, 5.0, 20.0])
def test_snr_is_measured_over_the_words_at_g0(raw, snr_db):
    # The gaps are under G, so measuring over merged speech would read about 3 dB low.
    words = [(500, 600), (790, 890), (1080, 1180)]
    x = word_bursts(3 * 16000, words)
    row = make_row(x, speech=words, **noisy(snr_db))
    audio = stored(construct_sample(row, raw)[0])
    offset = row["speech_offset_n"]
    placed = np.zeros(row["total_n"], np.float32)
    placed[offset : offset + len(x)] = x
    active = np.zeros(row["total_n"], bool)
    for start, end in words:
        active[offset + start * 16 : offset + end * 16] = True
    measured = db(rms(placed[active]) / rms((audio - placed)[active]))
    assert measured == pytest.approx(snr_db, abs=0.5)


def test_loud_mix_is_scaled_down_and_keeps_its_snr(raw):
    x = tone(440, 3 * 16000, amplitude=0.99)
    row = make_row(x, speech=[(0, 3000)], total_n=3 * 16000, speech_offset_n=0, **noisy(-5.0))
    audio = stored(construct_sample(row, raw)[0])
    # Unscaled, the sum would clip at full scale on many samples.
    assert np.sum(np.abs(audio) > 0.999) <= 2
    scale = float(np.dot(audio, x) / np.dot(x, x))
    assert scale < 0.9
    assert db(rms(scale * x) / rms(audio - scale * x)) == pytest.approx(-5.0, abs=0.5)


def test_clean_padding_is_dither_at_the_drawn_level(raw):
    row = make_row(dither_dbfs=-70.0, speech=[(0, 3000)], total_n=6 * 16000, speech_offset_n=0)
    audio = stored(construct_sample(row, raw)[0])
    padding = audio[3 * 16000 + 100 :]
    assert db(rms(padding)) == pytest.approx(-70.0, abs=1.0)
    assert np.count_nonzero(padding) > 0.5 * len(padding)


def test_dither_has_its_own_stream_and_not_the_plans(raw):
    row = make_row(dither_dbfs=-70.0, speech=[(0, 3000)], total_n=6 * 16000, speech_offset_n=0)
    padding = stored(construct_sample(row, raw)[0])[3 * 16000 :]
    own = dither(row["total_n"], -70.0, np.random.default_rng([row["seed"], 1]))[3 * 16000 :]
    np.testing.assert_allclose(padding, own, atol=1 / 16384)


def test_noise_read_matches_loop_slice_inside_and_across_the_end(raw):
    whole = sf.read(raw / NOISE_FILE, dtype="float32")[0]
    for offset_n, n in ((1000, 5000), (NOISE_N - 100, 5000), (5, 3 * NOISE_N)):
        got = construct._read_noise(raw / NOISE_FILE, offset_n, n)
        np.testing.assert_array_equal(got, loop_slice(whole, offset_n, n))


def test_noise_at_another_rate_is_a_broken_setup(raw):
    path = raw / "datasets/raw/demand/OOFFICE/ch02.wav"
    sf.write(path, np.ones(100, np.float32) / 4, 48000)
    with pytest.raises(ValueError, match="48000"):
        construct._read_noise(path, 0, 10)


def test_decoded_length_within_a_frame_rasterises_from_the_real_audio(raw):
    # A Common Voice MP3 without a Xing header overstates its length by 5.6 to 7.5 ms.
    x = tone(440, 3 * 16000 - 120, amplitude=0.3)
    row = make_row(x, speech=[(2000, 3000)], duration_s=3.0, speech_offset_n=0, total_n=3 * 16000)
    flac, y = construct_sample(row, raw)
    assert len(stored(flac)) == 3 * 16000
    assert len(y) == 300
    # 7.5 ms of the last frame hold no speech, so that frame is not labelled speech.
    assert y[298] == 1
    assert y[299] == 0


@pytest.mark.parametrize("short_n", [161, 16000, 3 * 16000])
def test_decoded_length_past_a_frame_is_a_failed_clip(raw, short_n):
    x = tone(440, 3 * 16000 - short_n, amplitude=0.3)
    row = make_row(x, duration_s=3.0, speech=[(0, 100)])
    with pytest.raises(DecodeError, match="source_n"):
        construct_sample(row, raw)


def test_exactly_one_frame_short_is_built(raw):
    row = make_row(tone(440, 3 * 16000 - 160, amplitude=0.3), duration_s=3.0, speech=[(0, 100)])
    assert len(construct_sample(row, raw)[1]) == round(row["total_n"] / 160)


@pytest.mark.parametrize("extra", [CLEAN, noisy()], ids=["clean", "noisy"])
def test_a_clip_silent_under_its_words_is_a_failed_clip(raw, extra):
    row = make_row(np.zeros(3 * 16000, np.float32), **extra)
    with pytest.raises(DecodeError, match="silent"):
        construct_sample(row, raw)


@pytest.mark.parametrize(("level_db", "builds"), [(-70.0, True), (-70.1, False)])
def test_words_under_70_dbfs_are_a_failed_clip(raw, level_db, builds):
    # The nudge keeps float32 rounding from deciding the boundary case; a float file keeps 16-bit steps out of it too.
    x = tone(440, 3 * 16000, amplitude=0.3)
    x = (x * 10 ** (level_db / 20) * (1 + 1e-6) / rms(x)).astype(np.float32)
    row = make_row(x, speech=[(0, 3000)])
    sf.write(raw / row["source_path"], x, 16000, subtype="FLOAT")
    if builds:
        assert len(construct_sample(row, raw)[1]) == round(row["total_n"] / 160)
    else:
        with pytest.raises(DecodeError, match="silent"):
            construct_sample(row, raw)


def test_a_quiet_clip_is_measured_over_its_words_only(raw):
    # Loud audio outside the words must not lift a word at digital-silence level over the limit.
    x = tone(440, 3 * 16000, amplitude=0.3)
    x[1000 * 16 : 2000 * 16] = 1e-5
    with pytest.raises(DecodeError, match="silent"):
        construct_sample(make_row(x, speech=[(1000, 2000)]), raw)


def test_noise_silent_under_the_words_is_a_failed_clip(raw):
    silent = "datasets/raw/demand/OOFFICE/ch03.wav"
    sf.write(raw / silent, np.zeros(NOISE_N, np.float32), 16000, subtype="PCM_16")
    row = make_row(**noisy()) | {"noise_source_ids": [silent]}
    with pytest.raises(DecodeError, match="silent"):
        construct_sample(row, raw)


def test_a_damaged_source_is_a_decode_error(raw):
    row = make_row()
    (raw / row["source_path"]).write_bytes(b"this is not audio" * 100)
    with pytest.raises(DecodeError):
        construct_sample(row, raw)


@pytest.mark.parametrize("condition", ["as_is", "music"])
def test_a_condition_without_a_noise_source_is_refused_instead_of_being_mixed_as_clean(raw, condition):
    with pytest.raises(ValueError, match="no noise for condition"):
        construct_sample(
            make_row(condition=condition, snr_db=5.0, noise_source_ids=[NOISE_FILE], noise_offsets=[0]), raw
        )


def speech_like(n: int, seed: int = 1) -> np.ndarray:
    """Gamma(0.4) amplitudes with random signs at about -20 dBFS: the amplitude model WADA-SNR assumes."""
    g = np.random.default_rng(seed).gamma(0.4, 1, n) * np.random.default_rng(seed + 1).choice([-1, 1], n)
    return np.clip(0.1 * g / np.std(g), -0.9, 0.9).astype(np.float32)


def place_speech(row: dict) -> np.ndarray:
    """The foreground of `row` where construction puts it, before any mix."""
    speech = codecs.decode_16k(str(data_dir() / row["source_path"]), 0.0, row["source_n"] / 16000)
    return place(speech, row["total_n"], row["speech_offset_n"])


def test_a_common_voice_clip_is_mixed_against_its_wada_snr_speech_power_and_records_it(raw):
    speech = speech_like(3 * 16000)
    row = make_row(speech, **noisy(snr_db=0.0), source="common-voice")
    baseline = wada_snr(speech)
    assert -20 <= baseline <= 100
    flac, _, recorded, _ = construct._build(row, raw)
    assert recorded == baseline
    other = make_row(speech, **noisy(snr_db=0.0))
    assert construct._build(other, raw)[2] is None
    # Only the speech share of the clip counts as speech: the noise is that much quieter than for another source.
    ratio = 10 ** (baseline / 10) / (1 + 10 ** (baseline / 10))
    mixed_cv, mixed_other = stored(flac), stored(construct_sample(other, raw)[0])
    noise_cv, noise_other = mixed_cv - place_speech(row), mixed_other - place_speech(other)
    assert rms(noise_cv) / rms(noise_other) == pytest.approx(np.sqrt(ratio), rel=0.02)


def test_a_clip_drive_of_zero_is_still_applied(raw):
    plain = stored(construct_sample(make_row(), raw)[0])
    clipped = stored(construct_sample(make_row(clip_drive_db=0.0), raw)[0])
    assert not np.array_equal(plain, clipped)


def test_a_noise_row_without_exactly_one_noise_is_refused(raw):
    with pytest.raises(ValueError, match="one noise"):
        construct_sample(make_row(**noisy()) | {"noise_source_ids": [], "noise_offsets": []}, raw)


def test_an_offset_off_the_millisecond_grid_is_refused(raw):
    with pytest.raises(ValueError, match="millisecond"):
        construct_sample(make_row(speech_offset_n=17, total_n=6 * 16000), raw)


# write_shard


@pytest.fixture
def rows() -> list[dict]:
    return [
        make_row(name="c0", **CLEAN, **NO_CODEC),
        make_row(tone(440, 2 * 16000, amplitude=0.3), speech=[(100, 1800)], name="c1", **noisy(), **G722),
        make_row(tone(440, 3 * 16000, amplitude=0.1), speech=[(0, 3000)], name="c2", **CLEAN, **G722),
    ]


@pytest.fixture
def twenty_rows(rows) -> list[dict]:
    extra = [
        make_row(tone(440, 16000, amplitude=0.3), speech=[(100, 900)], name=f"c{i}", **CLEAN, **NO_CODEC)
        for i in range(3, 20)
    ]
    return rows + extra


def read_fragment(path: Path) -> list[dict]:
    return asyncio.run(read_parquet(path)).to_dicts()


def test_load_audio_reads_tar_member_by_offset(tmp_path, rows, raw):
    write_shard(rows, tmp_path / "00000.tar", tmp_path / "00000.parquet", raw)
    row = asyncio.run(read_parquet(tmp_path / "00000.parquet")).row(0, named=True)
    flac, _ = construct_sample(rows[0], raw)
    assert np.array_equal(load_audio(row, tmp_path), sf.read(io.BytesIO(flac), dtype="float32")[0])


def test_fragment_points_at_each_member_and_holds_its_labels(tmp_path, rows, raw):
    tar_path = raw / "datasets/processed/x/data/train/00000.tar"
    result = write_shard(rows, tar_path, raw / "work/fragments/train/00000.parquet", raw)
    assert (result.n_ok, result.n_failed) == (3, 0)
    with tarfile.open(tar_path, "r:") as tar:  # uncompressed, so `byte_offset` addresses the member
        assert [m.name for m in tar.getmembers()] == [f"{r['sample_id']}.flac" for r in rows]
    fragment = read_fragment(raw / "work/fragments/train/00000.parquet")
    assert [r["sample_id"] for r in fragment] == [r["sample_id"] for r in rows]
    with tar_path.open("rb") as f:
        for row, source in zip(fragment, rows, strict=True):
            assert row["audio_filepath"] == "datasets/processed/x/data/train/00000.tar"
            assert row["audio_format"] == "flac_tar"
            f.seek(row["byte_offset"])
            flac, labels = construct_sample(source, raw)
            assert f.read(row["byte_length"]) == flac
            assert row["labels"] == labels.tolist()
            assert row["seed"] == source["seed"]
    assert [r["codec_delay_ms"] for r in fragment] == [0, 1, 1]


def test_a_sample_id_with_slashes_and_umlauts_points_right(tmp_path, rows, raw):
    rows[0]["sample_id"] = "swc/german/K\u00f6ln#2@" + "1" * 150
    write_shard(rows, tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    row = read_fragment(tmp_path / "s.parquet")[0]
    assert len(load_audio(row, tmp_path)) == rows[0]["total_n"]


def test_sidecar_is_the_hash_of_the_tar(tmp_path, rows, raw):
    result = write_shard(rows, tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    assert result.sha256 == hashlib.sha256((tmp_path / "s.tar").read_bytes()).hexdigest()
    assert (tmp_path / "s.tar.sha256").read_text() == f"{result.sha256}  s.tar\n"


def test_the_same_rows_give_the_same_shard(tmp_path, rows, raw):
    first = write_shard(rows, tmp_path / "a.tar", tmp_path / "a.parquet", raw)
    second = write_shard(rows, tmp_path / "b.tar", tmp_path / "b.parquet", raw)
    assert first.sha256 == second.sha256


def test_killed_worker_leaves_no_finished_shard(tmp_path, rows, raw, monkeypatch):
    def raise_keyboard_interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(construct, "_publish_shard", raise_keyboard_interrupt)
    with pytest.raises(KeyboardInterrupt):
        write_shard(rows, tmp_path / "00000.tar", tmp_path / "00000.parquet", raw)
    assert not (tmp_path / "00000.tar").exists()
    assert not (tmp_path / "00000.parquet").exists()


def finished_looking(tmp_path: Path) -> list[str]:
    return sorted(p.name for p in tmp_path.iterdir() if p.is_file() and p.suffix in (".tar", ".parquet", ".sha256"))


def test_a_copy_dying_midway_leaves_nothing_on_the_share(tmp_path, rows, raw, monkeypatch):
    def dies_midway(src, dst):
        Path(dst).write_bytes(Path(src).read_bytes()[:1000])
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(construct.shutil, "copyfile", dies_midway)
    with pytest.raises(OSError, match="No space"):
        write_shard(rows, tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    assert finished_looking(tmp_path) == []
    assert not list(tmp_path.glob("*.tmp"))


def test_a_truncated_copy_is_not_replaced_into_place(tmp_path, rows, raw, monkeypatch):
    monkeypatch.setattr(
        construct.shutil, "copyfile", lambda src, dst: Path(dst).write_bytes(Path(src).read_bytes()[:1000])
    )
    with pytest.raises(OSError, match="copied"):
        write_shard(rows, tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    assert finished_looking(tmp_path) == []


KILLED_WORKER = """
import os, pickle, shutil, signal, sys
from pathlib import Path
from openvad_train.dataset.construct import write_shard

rows, tar, fragment, raw, when = pickle.loads(Path(sys.argv[1]).read_bytes())
die = lambda: os.kill(os.getpid(), signal.SIGKILL)
if when == "copying":
    def copyfile(src, dst):
        Path(dst).write_bytes(Path(src).read_bytes()[:1000])
        die()
    shutil.copyfile = copyfile
else:
    real_replace = os.replace
    def replace(src, dst):
        if Path(dst) == fragment:
            die()
        real_replace(src, dst)
    os.replace = replace
write_shard(rows, tar, fragment, raw)
"""


@pytest.mark.parametrize(("when", "tar_visible"), [("copying", False), ("before_the_fragment", True)])
def test_a_sigkilled_worker_leaves_no_fragment_and_a_rerun_recovers(tmp_path, rows, raw, when, tar_visible):
    share, stage = tmp_path / "share", tmp_path / "stage"
    share.mkdir()
    stage.mkdir()
    tar, fragment = share / "s.tar", share / "s.parquet"
    job = tmp_path / "job.pkl"
    job.write_bytes(pickle.dumps((rows, tar, fragment, raw, when)))
    env = os.environ | {"TMPDIR": str(stage)}
    done = subprocess.run([sys.executable, "-c", KILLED_WORKER, str(job)], env=env, capture_output=True, check=False)
    assert done.returncode == -9, done.stderr.decode()
    assert not fragment.exists()
    assert tar.exists() == tar_visible
    # Named by the killed worker's pid, so a rerun never writes into it; it stays until someone deletes it.
    orphans = sorted(share.glob("*.tmp"))
    if when == "copying":
        assert [p.stat().st_size for p in orphans] == [1000]

    result = write_shard(rows, tar, fragment, raw)
    assert result.n_ok == 3
    assert hashlib.sha256(tar.read_bytes()).hexdigest() == result.sha256
    assert sorted(share.glob("*.tmp")) == orphans


def test_the_tmp_files_of_a_shard_carry_the_pid_of_the_worker(tmp_path, rows, raw, monkeypatch):
    # An orphan worker of a killed run and a rerun write the same shard, so their tmp names must differ.
    real, names = shutil.copyfile, []

    def recording(src, dst):
        names.append(Path(dst).name)
        return real(src, dst)

    monkeypatch.setattr(construct.shutil, "copyfile", recording)
    write_shard(rows, tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    assert sorted(names) == sorted(
        f"{n}.{os.getpid()}.tmp" for n in ("s.tar", "s.tar.sha256", "s.failures.jsonl", "s.parquet")
    )


def test_the_fragment_replaces_last(tmp_path, rows, raw, monkeypatch):
    real, done = os.replace, []

    def recording(src, dst):
        done.append(Path(dst).name)
        real(src, dst)

    monkeypatch.setattr(construct.os, "replace", recording)
    write_shard(rows, tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    assert done[-1] == "s.parquet"
    assert {"s.tar", "s.tar.sha256", "s.failures.jsonl"} <= set(done)


def test_a_rebuild_removes_the_old_fragment_before_it_touches_the_tar(tmp_path, rows, raw, monkeypatch):
    write_shard(rows, tmp_path / "s.tar", tmp_path / "s.parquet", raw)

    def dies(*_args):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(construct.shutil, "copyfile", dies)
    with pytest.raises(OSError, match="Input/output"):
        write_shard(rows, tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    assert not (tmp_path / "s.parquet").exists()


def corrupt(row: dict, raw: Path) -> None:
    (raw / row["source_path"]).write_bytes(b"this is not audio" * 100)


@pytest.fixture
def rows_with_corrupt_clip(twenty_rows, raw) -> list[dict]:
    corrupt(twenty_rows[0], raw)
    return twenty_rows


# 1 failed row in 20 is within the 5% share.
def test_corrupt_clip_is_logged_and_skipped(rows_with_corrupt_clip, raw, tmp_path):
    r = write_shard(rows_with_corrupt_clip, tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    assert (r.n_ok, r.n_failed) == (19, 1)
    assert [row["clip_id"] for row in read_fragment(tmp_path / "s.parquet")] == [f"c{i}" for i in range(1, 20)]
    line = json.loads((tmp_path / "s.failures.jsonl").read_text())
    assert line["sample_id"] == "swc/c0"
    assert line["source_path"] == rows_with_corrupt_clip[0]["source_path"]
    assert "Invalid data" in line["error"]


def test_a_shard_without_failures_has_an_empty_failures_file(tmp_path, rows, raw):
    write_shard(rows, tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    assert (tmp_path / "s.failures.jsonl").read_text() == ""


@pytest.mark.parametrize("n_rows", [2, 19], ids=["no_row_built", "over_the_share"])
def test_a_shard_with_two_failed_rows_aborts_without_publishing_whatever_the_length_of_the_shard(
    rows_with_corrupt_clip, raw, tmp_path, n_rows
):
    corrupt(rows_with_corrupt_clip[1], raw)
    with pytest.raises(RuntimeError, match=f"2 of {n_rows} rows failed") as excinfo:
        write_shard(rows_with_corrupt_clip[:n_rows], tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    assert "Invalid data" in str(excinfo.value)
    assert finished_looking(tmp_path) == []


# A tail shard of `assign_shards` can be any length, and a clip that never decodes must not stop the source for good.
def test_one_failed_row_is_within_the_share_of_a_short_shard(rows_with_corrupt_clip, raw, tmp_path):
    r = write_shard(rows_with_corrupt_clip[:19], tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    assert (r.n_ok, r.n_failed) == (18, 1)


def test_a_one_row_shard_whose_row_fails_is_published_empty_and_finished(rows_with_corrupt_clip, raw, tmp_path):
    r = write_shard(rows_with_corrupt_clip[:1], tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    assert (r.n_ok, r.n_failed) == (0, 1)
    assert read_fragment(tmp_path / "s.parquet") == []
    assert construct._is_finished(tmp_path / "s.tar", tmp_path / "s.parquet")


def test_a_vanished_source_aborts_instead_of_emptying_the_shard(rows, raw, tmp_path):
    # Every file vanishes at once when the share drops, and a skip would mark the shard finished.
    (raw / rows[0]["source_path"]).unlink()
    with pytest.raises(FileNotFoundError):
        write_shard(rows, tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    assert finished_looking(tmp_path) == []


def test_a_source_that_exists_but_cannot_be_read_aborts(rows, raw, tmp_path):
    # stat works and read does not, as on a failing SMB mount.
    source = raw / rows[0]["source_path"]
    source.chmod(0)
    try:
        with pytest.raises(PermissionError):
            write_shard(rows, tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    finally:
        source.chmod(0o644)
    assert finished_looking(tmp_path) == []


@pytest.mark.parametrize("kind", ["babble", "competing"])
def test_an_unreadable_talker_aborts_instead_of_counting_as_a_failed_clip(kind, raw, tmp_path):
    # A talker is read through ffmpeg, which reports a share that drops like a damaged file.
    row = babble_row(3) if kind == "babble" else competing_row()
    talker = raw / (row["noise_source_ids"][1] if kind == "babble" else row["segments"][1]["source_path"])
    talker.chmod(0)
    try:
        with pytest.raises(PermissionError):
            write_shard([row], tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    finally:
        talker.chmod(0o644)
    assert finished_looking(tmp_path) == []


def test_a_transient_decode_failure_is_retried_and_keeps_the_row(rows, raw, tmp_path, monkeypatch):
    real, calls = construct._build, []

    def fails_once(row, root):
        calls.append(row["sample_id"])
        if len(calls) == 1:
            raise DecodeError("a transient failure")
        return real(row, root)

    monkeypatch.setattr(construct, "_build", fails_once)
    result = write_shard(rows, tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    assert (result.n_ok, result.n_failed) == (3, 0)
    assert calls[:2] == [rows[0]["sample_id"]] * 2
    assert (tmp_path / "s.failures.jsonl").read_text() == ""


def test_a_row_is_tried_twice_before_it_is_logged(rows_with_corrupt_clip, raw, tmp_path, monkeypatch):
    real, calls = construct._build, []

    def counting(row, root):
        calls.append(row["sample_id"])
        return real(row, root)

    monkeypatch.setattr(construct, "_build", counting)
    write_shard(rows_with_corrupt_clip, tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    assert calls.count(rows_with_corrupt_clip[0]["sample_id"]) == 2
    assert calls.count(rows_with_corrupt_clip[1]["sample_id"]) == 1


@pytest.mark.parametrize(
    "error",
    [MissingCodec("no ffmpeg"), ValueError("bad row"), NotImplementedError("room")],
    ids=lambda e: type(e).__name__,
)
def test_a_broken_setup_aborts_the_shard(rows, raw, tmp_path, monkeypatch, error):
    def broken(*_args):
        raise error

    monkeypatch.setattr(construct, "_build", broken)
    with pytest.raises(type(error)):
        write_shard(rows, tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    assert finished_looking(tmp_path) == []


def test_verification_refuses_labels_that_do_not_match_the_audio(rows, raw, tmp_path, monkeypatch):
    real = construct._build

    def one_frame_short(row, root):
        flac, labels, baseline, used = real(row, root)
        return flac, labels[:-1], baseline, used

    monkeypatch.setattr(construct, "_build", one_frame_short)
    with pytest.raises(RuntimeError, match="labels"):
        write_shard(rows, tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    assert finished_looking(tmp_path) == []


def test_the_local_stage_is_removed(rows, raw, tmp_path, monkeypatch):
    stage = tmp_path / "stage"
    stage.mkdir()
    monkeypatch.setattr(construct.tempfile, "tempdir", str(stage))
    write_shard(rows, tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    assert list(stage.iterdir()) == []


# run_construct


@pytest.fixture(autouse=True)
def free_space(monkeypatch) -> list[int]:
    """Bytes free on the share, one per check, the last repeating; the test machine's real disk must not matter."""
    free = [10_000 * GB]
    monkeypatch.setattr(
        shutil, "disk_usage", lambda _path: SimpleNamespace(free=free[0] if len(free) == 1 else free.pop(0))
    )
    return free


@pytest.fixture
def planned_rows(rows) -> list[dict]:
    as_is = make_row(name="as_is") | {"treatment": "as_is", "shard": None, "condition": "as_is"}
    shards = ["swc/train/small/00000", "swc/train/small/00000", "swc/validation/medium/00000"]
    return [row | {"shard": shard} for row, shard in zip(rows, shards, strict=True)] + [as_is]


@pytest.fixture
def cfg(planned_rows) -> BuildConfig:
    built = dataclasses.replace(SLICE, name="test-build")
    write_plan(built, planned_rows)
    return built


def shard_files(cfg: BuildConfig) -> list[Path]:
    return sorted((dataset_root(cfg) / "data").rglob("*.tar*")) + sorted(
        (work_dir(cfg) / "fragments").rglob("*.parquet")
    )


def shard_mtimes(cfg: BuildConfig) -> dict[Path, int]:
    return {p: p.stat().st_mtime_ns for p in shard_files(cfg)}


def test_run_builds_every_augmented_shard_and_load_audio_reads_them(cfg, raw):
    run_construct(cfg, workers=1)
    names = [p.relative_to(raw).as_posix() for p in shard_files(cfg)]
    assert names == [
        "datasets/processed/test-build/data/swc/train/small/00000.tar",
        "datasets/processed/test-build/data/swc/train/small/00000.tar.sha256",
        "datasets/processed/test-build/data/swc/validation/medium/00000.tar",
        "datasets/processed/test-build/data/swc/validation/medium/00000.tar.sha256",
        "datasets/processed/work/test-build/fragments/swc/train/small/00000.parquet",
        "datasets/processed/work/test-build/fragments/swc/validation/medium/00000.parquet",
    ]
    fragment = read_fragment(work_dir(cfg) / "fragments/swc/train/small/00000.parquet")
    assert [r["clip_id"] for r in fragment] == ["c0", "c1"]
    for row in fragment:
        assert len(load_audio(row)) == row["total_n"]
        assert len(row["labels"]) == round(row["total_n"] / 160)


def test_a_run_gives_the_bytes_of_construct_sample_after_the_plan_round_trip(cfg, rows, raw):
    run_construct(cfg, workers=1)
    row = read_fragment(work_dir(cfg) / "fragments/swc/validation/medium/00000.parquet")[0]
    flac, labels = construct_sample(rows[2], raw)
    with (raw / row["audio_filepath"]).open("rb") as f:
        f.seek(row["byte_offset"])
        assert f.read(row["byte_length"]) == flac
    assert row["labels"] == labels.tolist()


def test_rerun_skips_finished_shards(cfg):
    run_construct(cfg, workers=1)
    before = shard_mtimes(cfg)
    run_construct(cfg, workers=1)
    assert shard_mtimes(cfg) == before


@pytest.mark.parametrize(
    ("root_of", "gone"),
    [
        (dataset_root, "data/swc/train/small/00000.tar"),
        (dataset_root, "data/swc/train/small/00000.tar.sha256"),
        (work_dir, "fragments/swc/train/small/00000.parquet"),
    ],
    ids=["tar", "sidecar", "fragment"],
)
def test_a_shard_missing_its_tar_sidecar_or_fragment_is_rebuilt_and_the_others_are_left(cfg, root_of, gone):
    run_construct(cfg, workers=1)
    before = shard_mtimes(cfg)
    (root_of(cfg) / gone).unlink()
    run_construct(cfg, workers=1)
    after = shard_mtimes(cfg)
    assert (root_of(cfg) / gone).exists()
    train_tar = dataset_root(cfg) / "data/swc/train/small/00000.tar"
    validation_tar = dataset_root(cfg) / "data/swc/validation/medium/00000.tar"
    assert after[train_tar] != before[train_tar]
    assert after[validation_tar] == before[validation_tar]


def test_a_truncated_tar_is_not_finished_and_is_rebuilt(cfg):
    # Review finding 6: a tar cut short by a full share or a kill exists, but its last pointer runs past its end.
    run_construct(cfg, workers=1)
    tar = dataset_root(cfg) / "data/swc/train/small/00000.tar"
    whole = tar.read_bytes()
    tar.write_bytes(whole[: len(whole) // 2])
    run_construct(cfg, workers=1)
    assert tar.read_bytes() == whole


def test_stops_when_space_is_short_and_a_rerun_after_it_continues(cfg, free_space):
    free_space[0] = 49 * GB
    with pytest.raises(OutOfSpace):
        run_construct(cfg)
    assert shard_files(cfg) == []
    free_space[0] = 100 * GB
    run_construct(cfg, workers=1)
    assert len(shard_files(cfg)) == 6


@pytest.fixture
def in_process_pool(monkeypatch) -> list[str]:
    """Threads instead of processes, so a test can replace `write_shard`; returns the shards in submission order."""
    monkeypatch.setattr(construct, "ProcessPoolExecutor", lambda *_args, **_kwargs: ThreadPoolExecutor(1))
    submitted: list[str] = []

    def record(rows, tar_path, fragment_path, _raw):
        submitted.append(rows[0]["shard"])
        sidecar, failures = tar_path.with_name(tar_path.name + ".sha256"), fragment_path.with_suffix(".failures.jsonl")
        for path in (tar_path, sidecar, failures, fragment_path):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")
        # An empty tar and a fragment whose one pointer ends at its start: finished as `_is_finished` judges it.
        tar_path.write_bytes(bytes(tarfile.RECORDSIZE))
        asyncio.run(write_parquet({fragment_path: pl.DataFrame({"byte_offset": [0], "byte_length": [0]}).lazy()}))
        return construct.ShardResult(len(rows), 0, "")

    monkeypatch.setattr(construct, "write_shard", record)
    return submitted


def many_shards(cfg, make, n: int = 5) -> None:
    # Ranks fall as shard numbers rise here, so order by number would differ from order by rank.
    rows = [
        make(name=f"m{i}", **CLEAN, **NO_CODEC) | {"rank": 1000 - i, "shard": f"swc/train/small/{i:05d}"}
        for i in range(n)
    ]
    write_plan(cfg, sorted(rows, key=lambda r: r["rank"]))


def test_shards_are_processed_in_plan_order_which_is_rank_order(cfg, in_process_pool):
    many_shards(cfg, make_row)
    run_construct(cfg, workers=1)
    assert in_process_pool == [f"swc/train/small/{i:05d}" for i in range(4, -1, -1)]


def test_space_running_short_midway_leaves_a_clean_prefix(cfg, free_space, in_process_pool):
    many_shards(cfg, make_row)
    free_space[:] = [100 * GB, 100 * GB, 1 * GB]
    with pytest.raises(OutOfSpace):
        run_construct(cfg, workers=1)
    assert in_process_pool == ["swc/train/small/00004", "swc/train/small/00003"]


def test_the_estimate_counts_against_the_margin(cfg, free_space):
    # 63 MB per hour for under a minute of audio per shard is far under 10 MB, so only the margin decides here.
    free_space[0] = 50 * GB - 1
    with pytest.raises(OutOfSpace, match="50 GB"):
        run_construct(cfg, workers=1)
    free_space[0] = 50 * GB + 10_000_000
    run_construct(cfg, workers=1)
    assert len(shard_files(cfg)) == 6


def test_a_failing_shard_stops_new_work_and_is_reported(cfg, monkeypatch, in_process_pool):
    many_shards(cfg, make_row)

    def fails(rows, *_args):
        in_process_pool.append(rows[0]["shard"])
        raise MissingCodec("no ffmpeg")

    monkeypatch.setattr(construct, "write_shard", fails)
    with pytest.raises(MissingCodec):
        run_construct(cfg, workers=1)
    assert len(in_process_pool) <= 2


def test_a_failed_shard_leaves_a_hole_and_a_rerun_fills_only_it(cfg, monkeypatch, in_process_pool):
    many_shards(cfg, make_row)
    record = construct.write_shard

    def first_fails(rows, *args):
        if rows[0]["shard"] == "swc/train/small/00004":
            raise MissingCodec("no ffmpeg")
        return record(rows, *args)

    monkeypatch.setattr(construct, "write_shard", first_fails)
    with pytest.raises(MissingCodec):
        run_construct(cfg, workers=2)
    assert "swc/train/small/00003" in in_process_pool
    assert "swc/train/small/00004" not in in_process_pool

    built = list(in_process_pool)
    in_process_pool.clear()
    monkeypatch.setattr(construct, "write_shard", record)
    run_construct(cfg, workers=2)
    assert in_process_pool[0] == "swc/train/small/00004"
    assert not set(in_process_pool) & set(built)
    assert sorted(built + in_process_pool) == [f"swc/train/small/{i:05d}" for i in range(5)]


# A shard of each tier, smallest first.
TIERED = ["swc/train/small/00000", "swc/validation/medium/00000", "swc/test/big/00000"]


def placed(rows: list[dict]) -> list[dict]:
    """`rows` with one in each shard of `TIERED`."""
    return [row | {"split": shard.split("/")[1], "shard": shard} for row, shard in zip(rows, TIERED, strict=True)]


@pytest.fixture
def tiered(cfg, rows) -> BuildConfig:
    """The test plan with one row in each shard of `TIERED`."""
    write_plan(cfg, placed(rows))
    return cfg


def finished_shards(cfg: BuildConfig) -> list[str]:
    data, fragments = dataset_root(cfg) / "data", work_dir(cfg) / "fragments"
    return [s for s in TIERED if construct._is_finished(data / f"{s}.tar", fragments / f"{s}.parquet")]


@pytest.mark.parametrize(("tier", "kept"), [("small", TIERED[:1]), ("medium", TIERED[:2]), ("big", TIERED)])
def test_construct_holds_only_the_rows_of_the_tiers_it_builds(tiered, monkeypatch, tier, kept):
    build = construct._build_shards
    held = []

    def record(cfg, source, plan, *args):
        held.extend(plan["shard"].to_list())
        return build(cfg, source, plan, *args)

    monkeypatch.setattr(construct, "_build_shards", record)
    run_construct(tiered, workers=1, tier=tier)
    assert held == kept


def test_construct_filters_the_plan_inside_each_of_its_scans(tiered, rows, monkeypatch):
    """The as-is row has no shard. Without `null_on_oob` Polars leaves the tier filter above the scan, which then
    reads every column of every augmented row.
    """
    as_is = make_row(name="as-is", **CLEAN, **NO_CODEC) | {"treatment": "as_is", "shard": None}
    write_plan(tiered, [*placed(rows), as_is])
    plans = record_parquet_plans(monkeypatch)
    run_construct(tiered, workers=1, tier="small")
    reads = [plan for plan in plans if 'col("treatment")' in plan]
    assert not any("CACHE" in plan or "FILTER" in plan for plan in reads), reads
    row_read, shard_names = selections(reads)
    assert 'col("treatment")' in row_read
    assert 'col("shard")' in row_read
    assert 'col("shard")' not in shard_names
    assert finished_shards(tiered) == TIERED[:1]


def test_construct_builds_only_its_tier_and_a_larger_tier_adds_shards(tiered):
    run_construct(tiered, workers=1, tier="small")
    assert finished_shards(tiered) == TIERED[:1]
    assert len(shard_files(tiered)) == 3  # its tar, sidecar and fragment: not even a part of another shard
    small = shard_mtimes(tiered)
    run_construct(tiered, workers=1, tier="medium")
    assert finished_shards(tiered) == TIERED[:2]
    assert {path: shard_mtimes(tiered)[path] for path in small} == small
    run_construct(tiered, workers=1)  # the default tier is Big: every shard
    assert finished_shards(tiered) == TIERED
    assert {path: shard_mtimes(tiered)[path] for path in small} == small


def test_the_failed_total_counts_every_built_shard_whatever_the_tier(tiered, rows, raw):
    corrupt(rows[1], raw)  # the only row of the medium shard
    run_construct(tiered, workers=1, tier="small")
    assert fragments_manifest(tiered)["n_failed"] == 0
    run_construct(tiered, workers=1, tier="medium")
    run_construct(tiered, workers=1, tier="small")
    assert fragments_manifest(tiered)["n_failed"] == 1


def test_construct_unknown_tier(capsys):
    with pytest.raises(SystemExit) as refused:
        construct.main(["--config", "full", "--tier", "large"])
    assert refused.value.code == 2
    assert "invalid choice: 'large'" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("args", "tier", "override"),
    [([], "big", False), (["--tier", "small"], "small", False), (["--allow-commit-change"], "big", True)],
)
def test_cli_passes_the_tier_and_the_commit_override(monkeypatch, args, tier, override):
    calls = []
    monkeypatch.setattr(construct, "run_construct", lambda *a, **kw: calls.append((a, kw)))
    construct.main(["--config", "full", *args])
    assert (calls[0][1]["tier"], calls[0][1]["allow_commit_change"]) == (tier, override)


def test_a_row_with_a_condition_nothing_builds_aborts_through_the_workers(cfg, planned_rows):
    write_plan(cfg, [planned_rows[0] | {"condition": "music", "snr_db": 5.0}, *planned_rows[1:]])
    with pytest.raises(ValueError, match="no noise for condition"):
        run_construct(cfg, workers=1)
    assert not (work_dir(cfg) / "fragments/swc/train/small/00000.parquet").exists()


def test_preflight_runs_once_before_any_worker_with_the_encoders_of_the_plan(cfg, monkeypatch):
    seen: list[set[str]] = []
    real = construct.preflight

    def recording(required):
        seen.append(required)
        return real(required)

    monkeypatch.setattr(construct, "preflight", recording)
    run_construct(cfg, workers=1)
    assert seen == [{"g722"}]


def test_a_missing_encoder_aborts_before_any_worker(cfg, monkeypatch):
    def missing(_required):
        raise MissingCodec("no g722")

    def no_pool(*_args, **_kwargs):
        pytest.fail("a worker pool started")

    monkeypatch.setattr(construct, "preflight", missing)
    monkeypatch.setattr(construct, "ProcessPoolExecutor", no_pool)
    with pytest.raises(MissingCodec):
        run_construct(cfg)


def test_second_process_is_refused(cfg):
    lock = take_share_lock_for(cfg)
    with pytest.raises(SystemExit, match="held by host"):
        run_construct(cfg)
    assert lock.exists()
    assert shard_files(cfg) == []


def take_share_lock_for(cfg: BuildConfig) -> Path:
    cache_dir().mkdir(parents=True, exist_ok=True)
    return take_share_lock(f"construct-{cfg.name}-swc")


def test_the_lock_is_released_after_a_run_and_after_a_failure(cfg, free_space):
    lock = cache_dir() / f"construct-{cfg.name}-swc.fetching"
    run_construct(cfg, workers=1)
    assert not lock.exists()
    (work_dir(cfg) / "fragments/swc/train/small/00000.parquet").unlink()
    free_space[0] = 0
    with pytest.raises(OutOfSpace):
        run_construct(cfg, workers=1)
    assert not lock.exists()


@pytest.fixture
def cfg_built(cfg) -> BuildConfig:
    run_construct(cfg, workers=1)
    return cfg


def test_a_run_records_its_time_workers_and_augmented_hours_only(cfg_built, planned_rows):
    built_hours = sum(r["duration"] for r in planned_rows if r["treatment"] == "augmented") / 3600
    assert built_hours < sum(r["duration"] for r in planned_rows) / 3600  # an as-is row is in the plan
    (run,) = json.loads(construct.timing_path(cfg_built, "swc").read_text())["runs"]
    assert run["audio_hours"] == pytest.approx(built_hours)
    assert run["workers"] == 1
    assert run["wall_s"] > 0
    run_construct(cfg_built, workers=1)  # every shard is finished: nothing built, nothing recorded
    assert len(json.loads(construct.timing_path(cfg_built, "swc").read_text())["runs"]) == 1


@pytest.fixture
def changed_plan(cfg_built) -> BuildConfig:
    return dataclasses.replace(cfg_built, plan_version="v3")


def test_plan_version_mismatch_refuses(cfg_built, changed_plan):
    before = shard_mtimes(cfg_built)
    with pytest.raises(PlanMismatch, match="plan has plan_version"):
        run_construct(changed_plan)
    assert shard_mtimes(cfg_built) == before


def test_a_plan_made_for_another_seed_is_refused_before_any_shard_exists(cfg):
    with pytest.raises(PlanMismatch, match="plan has global_seed"):
        run_construct(dataclasses.replace(cfg, global_seed=99), workers=1)
    assert shard_files(cfg) == []


def test_a_new_plan_under_the_same_version_refuses(cfg_built, planned_rows):
    write_plan(cfg_built, planned_rows[:2])
    with pytest.raises(PlanMismatch, match="plan_sha256"):
        run_construct(cfg_built)


def test_a_plan_file_that_is_not_the_one_its_manifest_hashed_is_refused_before_anything_is_built(cfg):
    # A plan rewritten after `plan` wrote its manifest (by hand, or half copied) is not the plan that was drawn.
    plan_path = work_dir(cfg) / "plan/swc.parquet"
    asyncio.run(write_parquet({plan_path: asyncio.run(read_parquet(plan_path)).head(2).lazy()}))
    with pytest.raises(PlanMismatch, match="plan_sha256"):
        run_construct(cfg, workers=1)
    assert shard_files(cfg) == []
    assert not (work_dir(cfg) / "fragments/swc/manifest.json").exists()


def test_a_plan_manifest_without_the_plan_hash_is_refused_before_anything_is_built(cfg):
    manifest_path = work_dir(cfg) / "plan/swc.manifest.json"
    manifest = json.loads(manifest_path.read_text())
    del manifest["plan_sha256"]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(PlanMismatch, match=r"plan_sha256 None .*none recorded"):
        run_construct(cfg, workers=1)
    assert shard_files(cfg) == []
    assert not (work_dir(cfg) / "fragments/swc/manifest.json").exists()


def test_the_plan_hash_is_of_the_bytes_construct_read(cfg, planned_rows, monkeypatch):
    # Review finding 9: a re-plan between the read and the hash would stamp the new plan on shards of the old one.
    plan_path = work_dir(cfg) / "plan/swc.parquet"
    read = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    preflight = construct.preflight

    def replan(required):
        write_plan(cfg, planned_rows[:2])
        return preflight(required)

    monkeypatch.setattr(construct, "preflight", replan)
    run_construct(cfg, workers=1)
    assert json.loads((work_dir(cfg) / "fragments/swc/manifest.json").read_text())["plan_sha256"] == read


def fragments_manifest(cfg: BuildConfig) -> dict:
    return json.loads((work_dir(cfg) / "fragments/swc/manifest.json").read_text())


@pytest.fixture
def full(planned_rows, monkeypatch) -> BuildConfig:
    """The full build's name over the test plan, at a clean commit `c0`."""
    monkeypatch.setattr(provenance, "git_state", lambda _repo: ("c0", False))
    built = dataclasses.replace(SLICE, name=FULL.name)
    write_plan(built, planned_rows)
    return built


def test_the_fragments_manifest_records_the_commit(full):
    run_construct(full, workers=1)
    assert (fragments_manifest(full)["commit"], fragments_manifest(full)["commit_dirty"]) == ("c0", False)


def test_the_full_build_constructs_only_from_a_clean_tree(full, monkeypatch):
    monkeypatch.setattr(provenance, "git_state", lambda _repo: ("c0", True))
    with pytest.raises(ProvenanceError, match="uncommitted changes"):
        run_construct(full, workers=1)
    assert shard_files(full) == []


def test_the_full_build_refuses_to_resume_at_another_commit_unless_told_and_records_it(full, monkeypatch):
    # Owner, Q12 (2026-11-20): one signed tag; a resume at another commit needs an explicit, recorded override.
    run_construct(full, workers=1)
    (work_dir(full) / "fragments/swc/train/small/00000.parquet").unlink()
    monkeypatch.setattr(provenance, "git_state", lambda _repo: ("c1", False))
    with pytest.raises(ProvenanceError, match=r"started at commit 'c0'.*at 'c1'.*--allow-commit-change"):
        run_construct(full, workers=1)
    assert not (work_dir(full) / "fragments/swc/train/small/00000.parquet").exists()
    run_construct(full, workers=1, allow_commit_change=True)
    assert (work_dir(full) / "fragments/swc/train/small/00000.parquet").exists()
    changes = [{"commit": "c1", "commit_dirty": False, "override": True}]
    assert (fragments_manifest(full)["commit"], fragments_manifest(full)["commit_changes"]) == ("c0", changes)
    run_construct(full, workers=1)  # at the commit of the last change: nothing to override, nothing recorded
    assert fragments_manifest(full)["commit_changes"] == changes


def test_another_build_records_a_resume_at_another_commit_and_goes_on(cfg, monkeypatch):
    monkeypatch.setattr(provenance, "git_state", lambda _repo: ("c0", False))
    run_construct(cfg, workers=1)
    monkeypatch.setattr(provenance, "git_state", lambda _repo: ("c1", True))
    run_construct(cfg, workers=1)
    assert fragments_manifest(cfg)["commit_changes"] == [{"commit": "c1", "commit_dirty": True, "override": False}]


def test_another_ffmpeg_refuses_mixing_shards(cfg_built, monkeypatch):
    other_build = {"version": codecs._delay_table()["ffmpeg"], "configuration": ["--another-build"]}
    monkeypatch.setattr(construct, "preflight", lambda _required: other_build)
    with pytest.raises(PlanMismatch, match="ffmpeg"):
        run_construct(cfg_built)


def test_a_fragments_manifest_without_commit_changes_is_refused(cfg_built):
    path = work_dir(cfg_built) / "fragments/swc/manifest.json"
    path.write_text(json.dumps({k: v for k, v in fragments_manifest(cfg_built).items() if k != "commit_changes"}))
    with pytest.raises(PlanMismatch, match="records no commit_changes: delete its shards and manifest"):
        run_construct(cfg_built, workers=1)


def test_an_ffmpeg_whose_version_is_not_that_of_the_delay_table_is_refused(cfg, monkeypatch):
    # Review finding 5: the labels are shifted by delays measured on one ffmpeg; another version may delay otherwise.
    monkeypatch.setattr(construct, "preflight", lambda _required: {"version": "7.1", "configuration": []})
    with pytest.raises(MissingCodec, match=r"ffmpeg 7\.1 is not the 8\.1\.3 that codec_delays\.json was measured"):
        run_construct(cfg, workers=1)
    assert shard_files(cfg) == []
    assert not (work_dir(cfg) / "fragments/swc/manifest.json").exists()


def test_a_deleted_build_manifest_does_not_let_a_new_plan_keep_old_shards(cfg_built, planned_rows):
    (work_dir(cfg_built) / "fragments/swc/manifest.json").unlink()
    write_plan(cfg_built, planned_rows[:2])
    before = shard_mtimes(cfg_built)
    with pytest.raises(PlanMismatch, match="manifest"):
        run_construct(cfg_built)
    assert shard_mtimes(cfg_built) == before
    assert not (work_dir(cfg_built) / "fragments/swc/manifest.json").exists()


def test_a_run_without_a_plan_says_so(raw):
    with pytest.raises(FileNotFoundError, match="plan"):
        run_construct(dataclasses.replace(SLICE, name="no-plan"))


def test_unreadable_sources_abort_the_run_and_a_rerun_repairs_it(cfg, planned_rows, raw):
    sources = [raw / row["source_path"] for row in planned_rows[:3]]
    for source in sources:
        source.chmod(0)
    try:
        with pytest.raises(PermissionError):
            run_construct(cfg, workers=1)
    finally:
        for source in sources:
            source.chmod(0o644)
    assert not list((work_dir(cfg) / "fragments").rglob("*.parquet"))
    run_construct(cfg, workers=1)
    assert len(read_fragment(work_dir(cfg) / "fragments/swc/train/small/00000.parquet")) == 2


def test_a_shard_over_the_failed_share_aborts_the_run_and_a_rerun_rebuilds_it(cfg, planned_rows, raw):
    good = [(raw / row["source_path"]).read_bytes() for row in planned_rows[:2]]
    corrupt(planned_rows[0], raw)
    corrupt(planned_rows[1], raw)
    with pytest.raises(RuntimeError, match="2 of 2 rows failed"):
        run_construct(cfg, workers=1)
    assert not (work_dir(cfg) / "fragments/swc/train/small/00000.parquet").exists()
    for row, content in zip(planned_rows[:2], good, strict=True):
        (raw / row["source_path"]).write_bytes(content)
    run_construct(cfg, workers=1)
    assert len(read_fragment(work_dir(cfg) / "fragments/swc/train/small/00000.parquet")) == 2


def test_the_failed_total_reaches_the_manifest_and_a_warning(cfg, twenty_rows, raw, caplog):
    corrupt(twenty_rows[0], raw)
    write_plan(cfg, [row | {"shard": "swc/train/small/00000"} for row in twenty_rows])
    run_construct(cfg, workers=1)
    assert json.loads((work_dir(cfg) / "fragments/swc/manifest.json").read_text())["n_failed"] == 1
    assert "1 rows failed" in caplog.text
    assert any(record.levelname == "WARNING" for record in caplog.records)
    # A re-run builds nothing, and the total still counts the shards it skipped.
    caplog.clear()
    run_construct(cfg, workers=1)
    assert json.loads((work_dir(cfg) / "fragments/swc/manifest.json").read_text())["n_failed"] == 1
    assert "1 rows failed" in caplog.text


def test_a_run_without_failures_records_zero_and_stays_quiet(cfg, caplog):
    run_construct(cfg, workers=1)
    assert json.loads((work_dir(cfg) / "fragments/swc/manifest.json").read_text())["n_failed"] == 0
    assert not [record for record in caplog.records if record.levelname == "WARNING"]


@pytest.fixture
def cfg_ab(planned_rows) -> BuildConfig:
    """A build of two sources, `a` and `b`, each planned with the same three augmented rows."""
    built = dataclasses.replace(SLICE, name="test-build", sources=("a", "b"))
    rows = [
        row | {"source": source, "shard": row["shard"].replace("swc/", f"{source}/")}
        for source in built.sources
        for row in planned_rows[:3]
    ]
    write_plan(built, rows)
    return built


def test_two_sources_construct_into_their_own_directories(cfg_ab, raw):
    run_construct(cfg_ab, ["a", "b"], workers=1)
    data, fragments = dataset_root(cfg_ab) / "data", work_dir(cfg_ab) / "fragments"
    for source in ("a", "b"):
        assert (data / source / "train/small/00000.tar").is_file()
        assert (fragments / source / "train/small/00000.parquet").is_file()
        assert (fragments / source / "manifest.json").is_file()
        assert [r["source"] for r in read_fragment(fragments / source / "train/small/00000.parquet")] == [source] * 2


def test_a_run_of_one_source_leaves_the_other_untouched(cfg_ab):
    run_construct(cfg_ab, ["a"], workers=1)
    assert not (dataset_root(cfg_ab) / "data/b").exists()
    assert not (work_dir(cfg_ab) / "fragments/b").exists()


def test_a_second_run_of_the_same_source_is_refused_while_the_first_holds_its_lock(cfg_ab):
    cache_dir().mkdir(parents=True, exist_ok=True)
    lock = take_share_lock(f"construct-{cfg_ab.name}-a")
    with pytest.raises(SystemExit, match="held by host"):
        run_construct(cfg_ab, ["a"], workers=1)
    assert lock.exists()
    assert shard_files(cfg_ab) == []


def test_another_source_may_run_while_one_holds_its_lock(cfg_ab):
    cache_dir().mkdir(parents=True, exist_ok=True)
    take_share_lock(f"construct-{cfg_ab.name}-a")
    run_construct(cfg_ab, ["b"], workers=1)
    assert (dataset_root(cfg_ab) / "data/b/train/small/00000.tar").is_file()


def test_each_source_releases_its_lock(cfg_ab):
    run_construct(cfg_ab, workers=1)
    assert not list(cache_dir().glob("construct-*.fetching"))


def test_the_space_check_counts_another_runs_shard_in_flight(cfg_ab, free_space):
    cache_dir().mkdir(parents=True, exist_ok=True)
    other = cache_dir() / f"construct-{cfg_ab.name}-a.inflight"
    other.write_text(str(40 * GB))
    free_space[0] = 60 * GB  # over the margin plus a shard, under the margin plus the other run's 40 GB
    with pytest.raises(OutOfSpace, match=r"40\.0 GB in flight"):
        run_construct(cfg_ab, ["b"], workers=1)
    assert shard_files(cfg_ab) == []
    assert not (cache_dir() / f"construct-{cfg_ab.name}-b.inflight").exists()
    other.unlink()
    run_construct(cfg_ab, ["b"], workers=1)
    assert len(shard_files(cfg_ab)) == 6


def test_a_run_records_its_shard_in_flight_and_removes_it(cfg, in_process_pool, monkeypatch):
    many_shards(cfg, make_row, 2)
    own, seen = cache_dir() / f"construct-{cfg.name}-swc.inflight", []
    record = construct.write_shard

    def watching(rows, *args):
        seen.append(int(own.read_text()))
        return record(rows, *args)

    monkeypatch.setattr(construct, "write_shard", watching)
    run_construct(cfg, workers=1)
    assert len(seen) == 2
    assert all(0 < n < 10**6 for n in seen)  # the shard's estimate, not the margin
    assert not own.exists()


def test_a_construct_clears_the_stale_inflight_file_of_its_own_source_only(cfg_ab, monkeypatch):
    cache_dir().mkdir(parents=True, exist_ok=True)
    stale_a = cache_dir() / f"construct-{cfg_ab.name}-a.inflight"
    other_b = cache_dir() / f"construct-{cfg_ab.name}-b.inflight"
    stale_a.write_text(str(40 * GB))  # left by a killed run of `a`; this run holds its lock now
    other_b.write_text(str(7))
    seen = []

    # A run that stops before it builds a shard must not leave the file either.
    def refuse(cfg, source, workers, _ok, _tier):
        seen.append(stale_a.exists())
        raise PlanMismatch("refused")

    monkeypatch.setattr(construct, "_construct_source", refuse)
    with pytest.raises(PlanMismatch):
        run_construct(cfg_ab, ["a"], workers=1)
    assert seen == [False]
    assert other_b.read_text() == "7"


def test_in_flight_bytes_sum_the_other_runs_and_skip_one_caught_half_written(raw):
    cache_dir().mkdir(parents=True, exist_ok=True)
    own = cache_dir() / "construct-x-a.inflight"
    for name, text in (("x-a", "7"), ("x-b", "100"), ("y-a", "20"), ("y-b", "")):
        (cache_dir() / f"construct-{name}.inflight").write_text(text)
    assert construct.in_flight_bytes(own) == 120


def test_a_changed_config_is_refused_within_a_source_only(cfg_ab, planned_rows):
    run_construct(cfg_ab, ["a"], workers=1)
    changed = dataclasses.replace(cfg_ab, gap_ms=150)
    with pytest.raises(PlanMismatch, match="config_sha256"):
        run_construct(changed, ["a"], workers=1)  # the plan of `a` still comes from the old configuration
    write_plan(
        changed, [row | {"source": "a", "shard": row["shard"].replace("swc/", "a/")} for row in planned_rows[:3]]
    )
    with pytest.raises(PlanMismatch, match="config_sha256"):
        run_construct(changed, ["a"], workers=1)  # re-planned, but its shards are those of the old configuration
    write_plan(
        changed, [row | {"source": "b", "shard": row["shard"].replace("swc/", "b/")} for row in planned_rows[:3]]
    )
    run_construct(changed, ["b"], workers=1)  # a source not started under the old configuration is free of it
    assert (dataset_root(cfg_ab) / "data/b/train/small/00000.tar").is_file()


def test_a_missing_plan_names_its_source(cfg_ab):
    (work_dir(cfg_ab) / "plan/b.manifest.json").unlink()
    with pytest.raises(FileNotFoundError, match="manifest for b"):
        run_construct(cfg_ab, ["b"], workers=1)


def test_an_unknown_source_is_refused_before_any_lock_or_shard(cfg_ab):
    with pytest.raises(ValueError, match="no source 'c'"):
        run_construct(cfg_ab, ["a", "c"], workers=1)
    assert shard_files(cfg_ab) == []
    assert not list(cache_dir().glob("construct-*"))


def donor(name: str, seconds: float = 4.0, seed: int = 0, silent: bool = False) -> str:
    """A reserved talker's file under raw, as a path relative to the data root."""
    path = data_dir() / "datasets/raw/mls" / f"{name}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    n = round(seconds * 16000)
    sf.write(path, np.zeros(n, np.float32) if silent else speech_like(n, seed), 16000, subtype="PCM_16")
    return path.relative_to(data_dir()).as_posix()


def snr_of(flac: bytes, row: dict) -> float:
    """Speech over (mixed - speech) in dB over the row's word union, with the foreground put back where it was."""
    speech, mixed = place_speech(row), stored(flac)
    active = np.zeros(row["total_n"], bool)
    active[row["speech_offset_n"] + 500 * 16 : row["speech_offset_n"] + 2500 * 16] = True
    return db(rms(speech[active]) / rms((mixed - speech)[active]))


def test_city_noise_takes_the_channel_named_in_its_id(raw):
    wham = raw / "datasets/raw/wham/wham_noise/tt/a.wav"
    wham.parent.mkdir(parents=True)
    two = 0.1 * np.random.default_rng(3).standard_normal((NOISE_N, 2)).astype(np.float32)
    sf.write(wham, two, 16000, subtype="FLOAT")
    results = {}
    for channel in (0, 1):
        row = make_row(**noisy(5.0) | {"condition": "city", "noise_source_ids": [f"{wham.relative_to(raw)}#{channel}"]})
        flac, _ = construct_sample(row, raw)
        results[channel] = stored(flac) - place_speech(row)
        assert snr_of(flac, row) == pytest.approx(5.0, abs=0.3)
    # The noise comes from the named channel: it correlates with that channel and not with the other.
    n = len(results[0]) - 1000
    for channel in (0, 1):
        own = np.corrcoef(results[channel][1000:], two[1000 + 1000 : 1000 + 1000 + n, channel])[0, 1]
        other = np.corrcoef(results[channel][1000:], two[1000 + 1000 : 1000 + 1000 + n, 1 - channel])[0, 1]
        assert abs(own) > 0.99 > abs(other) + 0.9


def test_a_two_channel_noise_file_needs_a_channel_and_a_mono_one_must_not_have_one(raw):
    wham = raw / "datasets/raw/wham/a.wav"
    wham.parent.mkdir(parents=True)
    sf.write(wham, np.ones((16000, 2), np.float32) * 0.1, 16000, subtype="FLOAT")
    with pytest.raises(ValueError, match="2 channels"):
        construct_sample(
            make_row(**noisy()) | {"condition": "city", "noise_source_ids": [str(wham.relative_to(raw))]}, raw
        )
    with pytest.raises(ValueError, match="1 channels"):
        construct_sample(make_row(**noisy()) | {"noise_source_ids": [NOISE_FILE + "#0"]}, raw)


def babble_row(n_talkers: int = 6, **extra) -> dict:
    ids = [donor(f"t{i}", seed=i) for i in range(n_talkers)]
    return make_row(
        **noisy(5.0) | {"condition": "babble", "noise_source_ids": ids, "noise_offsets": [0] * n_talkers} | extra
    )


def test_babble_is_six_talkers_mixed_at_the_drawn_snr(raw):
    row = babble_row()
    flac, _ = construct_sample(row, raw)
    assert snr_of(flac, row) == pytest.approx(5.0, abs=0.3)
    assert construct_sample(row, raw)[0] == flac


def test_babble_needs_several_talkers_and_a_silent_talker_is_a_decode_error(raw):
    with pytest.raises(ValueError, match="several talkers"):
        construct_sample(babble_row(1), raw)
    row = babble_row(3)
    row["noise_source_ids"][1] = donor("zero", silent=True)
    with pytest.raises(DecodeError, match="silence"):
        construct_sample(row, raw)


def test_a_talker_under_the_foreground_floor_is_a_decode_error(raw):
    row = babble_row(3)
    quiet = tone(440, 4 * 16000, amplitude=10 ** (-80 / 20) * np.sqrt(2))  # -80 dBFS RMS, not digital silence
    sf.write(data_dir() / row["noise_source_ids"][1], quiet, 16000, subtype="FLOAT")
    with pytest.raises(DecodeError, match="silence, under"):
        construct_sample(row, raw)


def test_ssn_follows_its_own_stream_at_the_drawn_snr(raw):
    row = make_row(**noisy(10.0) | {"condition": "ssn", "noise_source_ids": [donor("s")], "noise_offsets": [0]})
    flac, _ = construct_sample(row, raw)
    assert snr_of(flac, row) == pytest.approx(10.0, abs=0.3)
    assert construct_sample(row, raw)[0] == flac
    assert construct_sample(row | {"seed": row["seed"] + 1}, raw)[0] != flac
    with pytest.raises(ValueError, match="one talker"):
        construct_sample(row | {"noise_source_ids": [donor("s"), donor("u")], "noise_offsets": [0, 0]}, raw)


def competing_row(**extra) -> dict:
    rir = "datasets/raw/rirs/openslr28/room01_0.wav"
    make_rir_tree(data_dir() / "datasets/raw/rirs")
    segments = [
        {
            "clip_id": "mls/a",
            "start_n": 0,
            "end_n": 20000,
            "rir_id": rir,
            "lowpass_hz": 3000.0,
            "source_path": donor("a"),
            "source_offset_n": 0,
        },
        {
            "clip_id": "mls/b",
            "start_n": 30000,
            "end_n": 40000,
            "rir_id": rir,
            "lowpass_hz": 1500.0,
            "source_path": donor("b", seed=2),
            "source_offset_n": 2000,
        },
    ]
    return make_row(
        **CLEAN
        | {"condition": "competing", "segments": segments, "tir_db": 8.0, "dither_dbfs": -80.0, "speech_offset_n": 8000}
        | extra
    )


def test_a_competing_talker_is_added_at_the_drawn_tir_and_the_labels_stay_those_of_the_foreground(raw):
    row = competing_row()
    flac, labels = construct_sample(row, raw)
    speech, mixed = place_speech(row), stored(flac)
    track = mixed - speech
    covered = np.zeros(row["total_n"], bool)
    for s in row["segments"]:
        covered[s["start_n"] : s["end_n"]] = True
    active = np.zeros(row["total_n"], bool)
    active[row["speech_offset_n"] + 500 * 16 : row["speech_offset_n"] + 2500 * 16] = True
    assert db(rms(speech[active]) / rms(track[covered])) == pytest.approx(8.0, abs=0.5)
    assert np.abs(track[~covered]).max() < 1e-3  # padding outside the segments is the dither
    assert rms(track[~covered]) == pytest.approx(10 ** (-80 / 20), rel=0.1)
    assert labels.tolist() == construct_sample(make_row(speech_offset_n=8000), raw)[1].tolist()
    assert construct_sample(row, raw)[0] == flac


def test_a_competing_row_needs_its_rirs_and_a_tir(raw):
    row = competing_row()
    with pytest.raises(ValueError, match="rir_id"):
        construct_sample(row | {"segments": [row["segments"][0] | {"rir_id": None}]}, raw)
    with pytest.raises(ValueError, match="at least one segment"):
        construct_sample(row | {"segments": []}, raw)


def spare(name: str, offset_n: int = 0, **kw) -> dict:
    return {"source_path": donor(name, **kw), "source_offset_n": offset_n}


TALKER_KINDS = ("babble", "ssn", "competing")


def silent_talker_row(kind: str) -> tuple[dict, int, list[int]]:
    """A row of `kind` whose last talker read is silent, the index of that read, and the `talker_used` it must give.

    Every read has spares. The silent one has a silent spare first and an audible one, `good.wav`, second.
    """
    if kind == "babble":
        row = babble_row(3)
    elif kind == "ssn":
        row = make_row(**noisy(10.0) | {"condition": "ssn", "noise_source_ids": [donor("s")], "noise_offsets": [0]})
    else:
        row = competing_row()
    reads = len(row["segments"] or row["noise_source_ids"])
    last = reads - 1
    set_read(row, last, donor("zero", silent=True), 0)
    row["talker_spares"] = [[spare(f"other{i}", seed=20 + i)] for i in range(last)]
    row["talker_spares"].append([spare("zero2", silent=True), spare("good", 100, seed=11)])
    return row, last, [0] * last + [2]


def set_read(row: dict, i: int, path: str, offset_n: int) -> None:
    if row["condition"] == "competing":
        row["segments"] = [dict(s) for s in row["segments"]]
        row["segments"][i] |= {"source_path": path, "source_offset_n": offset_n}
    else:
        row["noise_source_ids"], row["noise_offsets"] = list(row["noise_source_ids"]), list(row["noise_offsets"])
        row["noise_source_ids"][i], row["noise_offsets"][i] = path, offset_n


@pytest.mark.parametrize("kind", TALKER_KINDS)
def test_a_silent_talker_read_falls_back_to_the_first_audible_spare_and_records_it(kind, raw):
    row, last, used = silent_talker_row(kind)
    flac, _, _, recorded = construct._build(row, raw)
    assert recorded == used
    as_primary = row | {"talker_spares": []}
    good = row["talker_spares"][last][1]
    set_read(as_primary, last, good["source_path"], good["source_offset_n"])
    assert construct_sample(as_primary, raw)[0] == flac


@pytest.mark.parametrize("kind", TALKER_KINDS)
def test_a_talker_read_that_does_not_decode_takes_no_spare(kind, raw):
    row, last, _ = silent_talker_row(kind)
    damaged = row["talker_spares"][last][1]
    set_read(row, last, damaged["source_path"], 0)  # an audible file, then broken
    (raw / damaged["source_path"]).write_bytes(b"not audio")
    row["talker_spares"][last] = [spare("fine", seed=12)]
    with pytest.raises(DecodeError) as caught:
        construct_sample(row, raw)
    assert "silence" not in str(caught.value)


@pytest.mark.parametrize("kind", TALKER_KINDS)
def test_a_talker_read_whose_spares_are_all_silent_fails_with_the_primary_error(kind, raw, tmp_path):
    row, last, _ = silent_talker_row(kind)
    row["talker_spares"][last] = [spare("zero2", silent=True), spare("zero3", silent=True)]
    with pytest.raises(DecodeError, match=r"zero\.wav: silence, under"):
        construct_sample(row, raw)
    result = write_shard([row], tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    assert (result.n_ok, result.n_failed) == (0, 1)
    assert "zero.wav: silence" in (tmp_path / "s.failures.jsonl").read_text()


def test_the_fragment_row_records_the_talker_reads_it_took(raw, tmp_path):
    rows = [silent_talker_row("competing")[0] | {"sample_id": "a"}, babble_row(3) | {"sample_id": "b"}]
    rows.append(make_row() | {"sample_id": "c"})
    write_shard(rows, tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    fragment = asyncio.run(read_parquet(tmp_path / "s.parquet")).sort("sample_id")
    assert fragment["talker_used"].to_list() == [[0, 2], [0, 0, 0], []]
    # The primaries and spares stay what the plan said, so a reader rebuilds the audio from the index.
    assert fragment["talker_spares"][0].to_list() == rows[0]["talker_spares"]
    assert fragment["segments"][0].to_list() == rows[0]["segments"]


def test_an_unreadable_spare_aborts_instead_of_counting_as_a_failed_clip(raw, tmp_path):
    row, last, _ = silent_talker_row("babble")
    unreadable = raw / row["talker_spares"][last][1]["source_path"]
    unreadable.chmod(0)
    try:
        with pytest.raises(PermissionError):
            write_shard([row], tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    finally:
        unreadable.chmod(0o644)
    assert finished_looking(tmp_path) == []


def test_a_transient_lands_at_its_offset_and_peak_ratio_on_the_mix(raw):
    event = {"kind": "click", "offset_n": 100, "peak_db": -6.0}
    plain, with_click = make_row(), make_row(transients=[event])
    a, b = stored(construct_sample(plain, raw)[0]), stored(construct_sample(with_click, raw)[0])
    added = b - a
    assert not added[:100].any()
    assert not added[100 + 81 :].any()
    assert np.abs(added).max() == pytest.approx(np.abs(a).max() * 10 ** (-6 / 20), rel=0.02)
    assert construct_sample(with_click, raw)[1].tolist() == construct_sample(plain, raw)[1].tolist()
    assert construct_sample(with_click, raw)[0] == construct_sample(with_click, raw)[0]


def test_no_constructed_sample_passes_full_scale_with_a_transient_added_at_the_loudest_peak(raw, monkeypatch):
    written = []
    real_write = sf.write
    monkeypatch.setattr(
        construct.sf, "write", lambda f, x, *a, **k: (written.append(np.array(x)), real_write(f, x, *a, **k))[1]
    )
    loud = make_row(tone(440, 3 * 16000, amplitude=0.95))
    loud["transients"] = [{"kind": "dtmf", "offset_n": loud["speech_offset_n"] + 24000, "peak_db": 0.0}]
    written.clear()  # the speech file of the row
    flac, _ = construct_sample(loud, raw)
    assert np.abs(written[0]).max() == pytest.approx(1.0, abs=1e-6)  # scaled down by protect_peak, not clipped
    audio = stored(flac)
    assert np.abs(audio).max() <= 1.0
    assert np.count_nonzero(np.abs(audio) >= 0.9999) < 5
    # The sum would have reached 1.9: the peak was divided after the click was added.
    assert np.abs(audio[: loud["speech_offset_n"] + 16000]).max() < 0.6


def test_the_baseline_of_a_common_voice_clip_reaches_its_fragment(raw, tmp_path):
    cv = make_row(speech_like(3 * 16000), **noisy(0.0), source="common-voice")
    other = make_row(speech_like(3 * 16000), **noisy(0.0), name="c1")
    write_shard([cv, other], tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    got = {r["clip_id"]: r["baseline_snr_db"] for r in read_fragment(tmp_path / "s.parquet")}
    assert got == {"c0": wada_snr(speech_like(3 * 16000)), "c1": None}


def test_a_noise_row_with_more_offsets_than_files_is_refused(raw):
    row = make_row(**noisy()) | {"noise_offsets": [0, 5]}
    with pytest.raises(ValueError, match="c0: 1 noise files and 2 offsets"):
        construct_sample(row, raw)


def test_a_staged_fragment_with_another_row_count_than_the_rows_built_is_refused(tmp_path, rows, raw):
    write_shard(rows, tmp_path / "s.tar", tmp_path / "s.parquet", raw)
    construct._verify_stage(tmp_path / "s.tar", tmp_path / "s.parquet", len(rows))
    with pytest.raises(RuntimeError, match=r"s\.parquet holds 3 rows, expected 4"):
        construct._verify_stage(tmp_path / "s.tar", tmp_path / "s.parquet", len(rows) + 1)
