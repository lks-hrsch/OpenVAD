# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import hashlib
import subprocess
import types
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import soundfile as sf

from ffmpeg_support import needs_ffmpeg
from openvad_bench import simsamu
from openvad_bench.conditions import taps_sha256
from openvad_bench.datasets import ACCURACY_DATASETS, DATASETS, PREPARERS, SCORED_DATASETS
from openvad_bench.paths import cache_dir, prepared_dir
from openvad_bench.prepare import DIGEST_KEY, _read_cached, missing_cache
from openvad_bench.score import NOTE_SIMSAMU, STRATUM_ORDER, load_prepared, render_markdown, results_frame, strata
from openvad_bench.simsamu import (
    COLLAR_MS,
    ROLES,
    collar_frames,
    decode_8k,
    frame_roles,
    read_turns,
    to_16k,
    turns_by_role,
)
from openvad_bench_driver import samples_sha256
from openvad_bench_driver.run import manifest_rate
from openvad_rs import interpolate_2x
from openvad_train.dataset.labels import frame_count
from openvad_train.raw import raw_dir


N8 = 8000  # one second at 8 kHz: 16000 samples and 100 frames at 16 kHz
TURNS = {  # per recording: (start_s, duration_s, label) in the RTTM; recB has two callers, as `dj_2022_arme_2` does
    "recA": [(0.0, 0.3, "patient"), (0.4, 0.3, "medecin")],
    "recB": [(0.1, 0.1, "patient_1"), (0.5, 0.1, "patient_2"), (0.8, 0.1, "medecin")],
}


def at(*spans: tuple[int, int]) -> list[tuple[int, int]]:
    return list(spans)


def rttm_of(turns) -> str:
    """The rows of a real RTTM: the file and channel fields are the text `<NA>`, times have 2 decimals."""
    return "".join(f"SPEAKER <NA> <NA> {s:.2f} {d:.2f} <NA> <NA> {label} <NA> <NA>\n" for s, d, label in turns)


def write_raw(turns: dict[str, list] | None = None):
    """The layout of the fetch: `<recording>/<recording>.{m4a,rttm}` (`metadata.csv` is not read, so it is not written).
    The `.m4a` holds stub bytes: `decode_8k` is patched."""
    raw = raw_dir("simsamu")
    raw.mkdir(parents=True, exist_ok=True)
    for recording, spans in (TURNS if turns is None else turns).items():
        (raw / recording).mkdir(exist_ok=True)
        (raw / recording / f"{recording}.m4a").write_bytes(b"stub")
        (raw / recording / f"{recording}.rttm").write_text(rttm_of(spans))
    return raw


def noise_of(path: Path) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(path.stem.encode()).digest()[:8], "big")
    return np.random.default_rng(seed).uniform(-0.5, 0.5, N8).astype(np.float32)


@pytest.fixture
def stubbed(monkeypatch):
    """No ffmpeg and no share: the decode is noise per recording (workers=1 keeps the patches)."""
    monkeypatch.setattr(simsamu, "decode_8k", noise_of)
    monkeypatch.setattr(simsamu, "ffmpeg_version", lambda: "ffmpeg version 8.1.3")
    monkeypatch.setattr(simsamu, "raw_digest", lambda _: "tree")


def manifest_of() -> pl.DataFrame:
    return pl.read_parquet(prepared_dir("simsamu") / "manifest.parquet")


def labels_of(file_id: str) -> pl.DataFrame:
    return pl.read_parquet(prepared_dir("simsamu") / "labels.parquet").filter(pl.col("file_id") == file_id)


# the RTTM and the roles


def test_read_turns_parses_the_rttm_columns():
    assert read_turns("SPEAKER <NA> <NA> 3.45 0.70 <NA> <NA> patient <NA> <NA>\n") == [(3450, 4150, "patient")]
    turns = read_turns(rttm_of([(0.01, 0.1, "patient"), (1.01, 0.0, "medecin")]) + "\n")
    assert turns == [(10, 110, "patient"), (1010, 1010, "medecin")]
    assert all(type(t) is int for turn in turns for t in turn[:2])  # `rasterise` refuses floats
    assert read_turns("") == []


def test_the_end_of_a_turn_is_the_rounded_true_end_so_abutting_turns_do_not_overlap():
    # 1.0006 + 0.5006 = 1.5012 s: the end is ms 1501, not 1001 + 501 = 1502, which would overlap the next turn by 1 ms
    # (the real files have 2 decimals; the sub-millisecond times pin the rounding)
    row = "SPEAKER <NA> <NA> {} <NA> <NA> {} <NA> <NA>\n"
    turns = read_turns(row.format("1.0006 0.5006", "patient") + row.format("1.5012 0.5000", "medecin"))
    assert turns == [(1001, 1501, "patient"), (1501, 2001, "medecin")]
    assert all(type(t) is int and start <= end for start, end, _ in turns for t in (start, end))
    labels, roles = frame_roles(turns_by_role("recA", turns), 2200 * 16)
    assert "both" not in roles.tolist()  # frame 150 is 1 ms of caller and 9 ms of regulator
    assert roles[150] == "regulator"
    assert labels[100:200].tolist() == [1] * 100


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("SPEAKER rec 1 1.250 0.500 <NA> <NA> spk0", "line 1.*8 fields, expected 10"),
        ("SPKR-INFO rec 1 <NA> <NA> <NA> unknown spk0 <NA> <NA>", "line 1.*SPEAKER"),
        ("SPEAKER rec 1 x 0.500 <NA> <NA> spk0 <NA> <NA>", "line 1.*not a number"),
        ("SPEAKER rec 1 1.250 -0.5 <NA> <NA> spk0 <NA> <NA>", "line 1.*negative"),
    ],
)
def test_a_row_that_is_not_a_turn_is_refused_with_its_line(row, message):
    with pytest.raises(ValueError, match=message):
        read_turns(row + "\n")
    with pytest.raises(ValueError, match=message.replace("line 1", "line 3")):
        read_turns(rttm_of([(0, 1, "patient")]) + f"\n{row}\n")  # a blank line counts


def test_crlf_line_ends_read_like_lf():
    turns = [(3.45, 0.7, "patient"), (4.15, 1.2, "medecin")]
    text = rttm_of(turns).replace("\n", "\r\n")
    assert text.count("\r\n") == 2
    assert read_turns(text) == read_turns(rttm_of(turns)) == [(3450, 4150, "patient"), (4150, 5350, "medecin")]


def test_the_role_of_a_turn_is_its_rttm_label():
    turns = read_turns(rttm_of([(0.0, 0.3, "patient"), (0.3, 0.2, "medecin"), (0.5, 0.1, "patient")]))
    assert turns_by_role("rec", turns) == {"caller": [(0, 300), (500, 600)], "regulator": [(300, 500)]}
    assert turns_by_role("rec", []) == {"caller": [], "regulator": []}


def test_both_callers_of_a_two_patient_recording_are_the_caller():
    # `dj_2022_arme_2`: `patient_1` and `patient_2` beside `medecin`
    turns = read_turns(
        rttm_of([(0.1, 0.1, "patient_1"), (0.5, 0.1, "patient_2"), (0.8, 0.1, "medecin"), (1.0, 0.1, "patient_10")])
    )
    assert turns_by_role("rec", turns) == {"caller": [(100, 200), (500, 600), (1000, 1100)], "regulator": [(800, 900)]}


@pytest.mark.parametrize(
    "label", ["speaker_1", "Patient", "doctor", "patient_", "patient_x", "patient_1a", "patient1", "medecin_1", ""]
)
def test_a_label_that_is_not_a_role_is_an_error_naming_the_label_and_the_recording(label):
    with pytest.raises(ValueError, match=rf"recA.*{label!r}"):
        turns_by_role("recA", [(0, 100, "patient"), (200, 300, label)])


# the frames


def test_turn_frames_are_speech_and_the_gaps_between_turns_are_not():
    labels, roles = frame_roles({"caller": at((1000, 2000), (2400, 3000))}, 3500 * 16)
    assert labels.dtype == np.uint8
    assert len(labels) == len(roles) == 350
    assert labels[:100].tolist() == [0] * 100
    assert labels[100:200].tolist() == [1] * 100
    assert labels[200:240].tolist() == [0] * 40  # no gap rule: Simsamu stays turn-level
    assert labels[240:300].tolist() == [1] * 60
    assert labels[300:].tolist() == [0] * 50
    assert set(roles[labels == 1].tolist()) == {"caller"}


@pytest.mark.parametrize(("handover_ms", "role"), [(1305, "caller"), (1307, "caller"), (1303, "regulator")])
def test_the_role_of_a_frame_is_the_role_with_the_larger_share(handover_ms, role):
    # frame 130 is ms 1300 to 1309: at 1305 each role has 5 ms, and a tie goes to the first of ROLES
    labels, roles = frame_roles({"caller": at((1000, handover_ms)), "regulator": at((handover_ms, 2000))}, 3000 * 16)
    assert labels[130] == 1
    assert roles[130] == role
    assert roles[129] == "caller"
    assert roles[131] == "regulator"


def test_overlapping_turns_make_both():
    labels, roles = frame_roles({"caller": at((1000, 1500)), "regulator": at((1300, 1800))}, 2000 * 16)
    assert roles[100:130].tolist() == ["caller"] * 30
    assert roles[130:150].tolist() == ["both"] * 20
    assert roles[150:180].tolist() == ["regulator"] * 30
    assert labels[100:180].tolist() == [1] * 80
    # one ms of overlap is enough, whatever the shares
    _, roles = frame_roles({"caller": at((1000, 1009)), "regulator": at((1008, 1020))}, 2000 * 16)
    assert roles[100] == "both"
    assert roles[101] == "regulator"


def test_two_speakers_of_one_role_are_one_role():
    _, roles = frame_roles({"caller": at((1000, 1500), (1300, 1800))}, 2000 * 16)  # two callers who overlap
    assert roles[100:180].tolist() == ["caller"] * 80


def test_a_non_speech_frame_has_no_role():
    labels, roles = frame_roles({"caller": at((1000, 1200)), "regulator": at((1202, 1206))}, 2000 * 16)
    assert labels[120] == 0  # frame 120 has 4 ms of speech of the 10
    assert roles[120] == ""
    assert roles[:100].tolist() == [""] * 100
    assert (roles[labels == 1] != "").all()
    assert (roles[labels == 0] == "").all()


def test_a_turn_past_the_audio_is_clipped():
    labels, roles = frame_roles({"regulator": at((1900, 5000))}, 2000 * 16)
    assert len(labels) == 200
    assert labels[190:].tolist() == [1] * 10
    assert roles[190:].tolist() == ["regulator"] * 10


def test_frame_roles_refuses_a_key_that_is_not_a_role():
    with pytest.raises(ValueError, match="speaker_1"):
        frame_roles({"speaker_1": at((0, 100))}, 1600)


def test_the_labels_do_not_carry_the_collar():
    labels, _ = frame_roles({"caller": at((1000, 2000)), "regulator": at((2000, 3000))}, 3000 * 16)
    assert set(labels.tolist()) == {0, 1}  # never 2


def test_collar_marks_frames_within_250_ms_of_every_turn_boundary():
    assert COLLAR_MS == 250
    collar = collar_frames({"caller": at((1000, 2000))}, 3000 * 16)
    assert collar.dtype == bool
    assert len(collar) == 300
    assert np.flatnonzero(collar).tolist() == [*range(75, 125), *range(175, 225)]  # ms 750 to 1249 and 1750 to 2249
    # the boundaries of every role count, and the collar stops at the start of the audio
    both = collar_frames({"caller": at((0, 100)), "regulator": at((1000, 1100))}, 2000 * 16)
    assert np.flatnonzero(both).tolist() == [*range(0, 35), *range(75, 135)]


def test_an_empty_rttm_is_all_non_speech():
    turns = {"caller": [], "regulator": []}
    labels, roles = frame_roles(turns, 1000 * 16)
    assert labels.tolist() == [0] * 100
    assert roles.tolist() == [""] * 100
    assert not collar_frames(turns, 1000 * 16).any()
    assert frame_roles({}, 1000 * 16)[0].tolist() == [0] * 100


def test_the_stratum_strings_are_the_roles_the_table_orders():
    assert (*ROLES, "both") == STRATUM_ORDER["simsamu"]  # the order the role table prints
    _, roles = frame_roles({"caller": at((0, 100)), "regulator": at((50, 200))}, 200 * 16)
    assert roles[:5].tolist() == ["caller"] * 5
    assert roles[5:10].tolist() == ["both"] * 5
    assert roles[10:].tolist() == ["regulator"] * 10
    assert set(roles.tolist()) == set(STRATUM_ORDER["simsamu"])


# the audio


def band_limited_noise(n: int = 2048) -> np.ndarray:
    """8 kHz noise with nothing above 3 kHz, in the pass band of the interpolator."""
    spectrum = np.fft.rfft(np.random.default_rng(0).standard_normal(n))
    spectrum[int(n * 3000 / 8000) :] = 0
    return (0.1 * np.fft.irfft(spectrum, n)).astype(np.float32)


def lag(a: np.ndarray, b: np.ndarray) -> int:
    """By how many samples `a` lags `b` (the circular cross-correlation peak)."""
    c = np.fft.irfft(np.fft.rfft(a) * np.conj(np.fft.rfft(b)), len(a))
    k = int(np.argmax(c))
    return k if k <= len(a) // 2 else k - len(a)


def test_to_16k_is_the_interpolator_advanced_by_its_delay():
    x = band_limited_noise()
    ideal = (np.fft.irfft(np.fft.rfft(x), 2 * len(x)) * 2).astype(np.float32)  # the ideal spectral upsample
    y = to_16k(x)
    assert y.dtype == np.float32
    assert len(y) == 2 * len(x)
    np.testing.assert_array_equal(y, np.concatenate([interpolate_2x(x)[33:], np.zeros(33, np.float32)]))
    assert lag(interpolate_2x(x), ideal) == 33
    assert lag(y, ideal) == 0


def test_to_16k_of_audio_whose_upsample_is_not_longer_than_the_delay_is_silence_of_that_length():
    for n in (1, 16):  # 2 * n <= 33: every output sample would lie past the end
        y = to_16k(np.ones(n, np.float32))
        assert y.dtype == np.float32
        assert y.tolist() == [0.0] * (2 * n)
    assert len(to_16k(np.ones(17, np.float32))) == 34


def test_the_decode_asks_ffmpeg_for_8_khz_mono_float(monkeypatch):
    commands = []
    data = np.array([0.5, -0.25, 0.125], "<f4").tobytes()

    def run(cmd, **kwargs):
        commands.append(cmd)
        return types.SimpleNamespace(stdout=data)

    monkeypatch.setattr(simsamu.subprocess, "run", run)
    audio = decode_8k(Path("a.m4a"))
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert audio.flags.writeable
    np.testing.assert_array_equal(audio, np.array([0.5, -0.25, 0.125], np.float32))
    (cmd,) = commands
    assert cmd[:3] == ["ffmpeg", "-nostdin", "-loglevel"]
    assert cmd[-1] == "pipe:1"
    assert "a.m4a" in cmd
    assert tuple(cmd[cmd.index("-ac") : cmd.index("-ac") + 6]) == ("-ac", "1", "-ar", "8000", "-f", "f32le")
    assert simsamu.DECODE_ARGS == ("-ac", "1", "-ar", "8000", "-f", "f32le")


@needs_ffmpeg
def test_an_m4a_decodes_to_8_khz_mono_float32(tmp_path):
    x = (0.5 * np.sin(2 * np.pi * 440 * np.arange(16_000) / 16_000)).astype(np.float32)  # 1 s at 16 kHz
    wav, m4a = tmp_path / "a.wav", tmp_path / "a.m4a"
    sf.write(str(wav), x, 16_000, subtype="FLOAT")
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(wav), "-c:a", "aac", str(m4a)], check=True)
    for path in (wav, m4a):
        audio = decode_8k(path)
        assert audio.dtype == np.float32
        assert audio.ndim == 1
        assert (
            abs(len(audio) - 8000) < 1100
        )  # AAC rounds the length up to a frame (8000 samples decode to 8192); the wav is exact
        assert float(np.abs(audio[1500:6000]).max()) == pytest.approx(0.5, abs=0.06)


# prepare


def test_prepare_writes_roles_collar_and_the_upsampling_metadata(stubbed):
    write_raw()
    simsamu.prepare("simsamu", 1)
    manifest = manifest_of()
    assert manifest["file_id"].to_list() == ["simsamu/recA", "simsamu/recB"]
    assert manifest["unit"].to_list() == ["simsamu:recA", "simsamu:recB"]
    assert manifest["source"].to_list() == ["simsamu", "simsamu"]
    assert manifest["n_samples"].to_list() == [2 * N8, 2 * N8]
    assert manifest["n_frames"].to_list() == [frame_count(2 * N8)] * 2 == [100, 100]
    for row in manifest.iter_rows(named=True):  # the cache holds the upsampled decode
        audio = _read_cached(cache_dir() / row["path"], 16_000)
        assert audio is not None
        np.testing.assert_array_equal(audio, to_16k(noise_of(Path(row["file_id"][len("simsamu/") :]))))
    labels = pl.read_parquet(prepared_dir("simsamu") / "labels.parquet")
    assert {"stratum", "collar"} <= set(labels.columns)
    assert not labels["competing"].any()
    a, b = labels_of("simsamu/recA"), labels_of("simsamu/recB")
    assert a["label"].to_list() == [1] * 30 + [0] * 10 + [1] * 30 + [0] * 30
    assert a["stratum"].to_list() == ["caller"] * 30 + [""] * 10 + ["regulator"] * 30 + [""] * 30
    assert a["collar"].to_list() == [True] * 95 + [False] * 5  # boundaries at 0, 300, 400 and 700 ms
    assert b["label"].to_list() == [0] * 10 + [1] * 10 + [0] * 30 + [1] * 10 + [0] * 20 + [1] * 10 + [0] * 10
    assert b["stratum"].to_list() == (
        [""] * 10 + ["caller"] * 10 + [""] * 30 + ["caller"] * 10 + [""] * 20 + ["regulator"] * 10 + [""] * 10
    )
    metadata = pl.read_parquet_metadata(prepared_dir("simsamu") / "manifest.parquet")
    assert metadata["upsampling"] == "interpolate_2x"
    assert metadata["resampler_delay_ms"] == "2.0625"
    assert metadata["ffmpeg_version"] == "ffmpeg version 8.1.3"
    assert metadata[DIGEST_KEY] == simsamu.source_digest()


def test_a_recording_with_one_role_makes_no_stratum_of_the_other(stubbed):
    write_raw(turns={"recA": [(0.2, 0.3, "patient")], "recB": [(0.5, 0.2, "patient_1"), (0.8, 0.1, "patient_2")]})
    simsamu.prepare("simsamu", 1)
    prepared = load_prepared("simsamu")
    assert prepared.stratum_names == ("caller",)
    assert [(s.kind, s.value) for s in strata(prepared)] == [("all", "all"), ("stratum", "caller")]
    assert prepared.collar is not None
    assert prepared.collar.any()
    assert not prepared.collar.all()


def test_a_label_without_a_role_stops_prepare_before_anything_is_written(stubbed):
    write_raw(turns={**TURNS, "recB": [*TURNS["recB"], (0.95, 0.04, "speaker_9")]})
    with pytest.raises(ValueError, match=r"recB.*speaker_9"):
        simsamu.prepare("simsamu", 1)
    assert not prepared_dir("simsamu").exists()
    assert not (cache_dir() / "simsamu").exists()


def test_a_malformed_rttm_names_its_file(stubbed):
    write_raw()
    (raw_dir("simsamu") / "recB" / "recB.rttm").write_text("SPEAKER <NA> <NA> x 0.50 <NA> <NA> medecin <NA> <NA>\n")
    with pytest.raises(ValueError, match=r"recB\.rttm.*line 1"):
        simsamu.prepare("simsamu", 1)


def test_prepare_without_the_fetched_files_says_what_to_run(stubbed):
    with pytest.raises(FileNotFoundError, match=r"no recording.*just fetch simsamu"):
        simsamu.prepare("simsamu", 1)
    write_raw(turns={})
    with pytest.raises(FileNotFoundError, match=r"no recording.*just fetch simsamu"):
        simsamu.prepare("simsamu", 1)
    write_raw()
    (raw_dir("simsamu") / "recA" / "recA.rttm").unlink()
    with pytest.raises(FileNotFoundError, match=r"recA\.rttm.*just fetch simsamu"):
        simsamu.prepare("simsamu", 1)
    assert not prepared_dir("simsamu").exists()


def test_prepare_refuses_another_dataset_name(stubbed):
    write_raw()
    with pytest.raises(ValueError, match="'simsamu-8k'"):
        simsamu.prepare("simsamu-8k", 1)


def test_the_digest_covers_the_tree_the_ffmpeg_version_the_arguments_and_the_resampler(monkeypatch, stubbed):
    digest = simsamu.source_digest()
    version = simsamu.openvad_rs_version()
    text = f"tree\nffmpeg version 8.1.3\n-ac 1 -ar 8000 -f f32le\n{version}\ntaps={taps_sha256()}"
    assert digest == hashlib.sha256(text.encode()).hexdigest()
    monkeypatch.setattr(simsamu, "raw_digest", lambda _: "another tree")
    assert simsamu.source_digest() != digest
    monkeypatch.setattr(simsamu, "raw_digest", lambda _: "tree")
    monkeypatch.setattr(simsamu, "ffmpeg_version", lambda: "ffmpeg version 9.0")
    assert simsamu.source_digest() != digest
    monkeypatch.setattr(simsamu, "ffmpeg_version", lambda: "ffmpeg version 8.1.3")
    monkeypatch.setattr(simsamu, "DECODE_ARGS", ("-ac", "1", "-ar", "16000", "-f", "f32le"))
    assert simsamu.source_digest() != digest
    monkeypatch.setattr(simsamu, "DECODE_ARGS", ("-ac", "1", "-ar", "8000", "-f", "f32le"))
    monkeypatch.setattr(simsamu, "openvad_rs_version", lambda: "9.9.9")
    assert simsamu.source_digest() != digest
    monkeypatch.setattr(simsamu, "openvad_rs_version", lambda: version)
    monkeypatch.setattr(simsamu, "taps_sha256", lambda: "other taps")  # a rebuilt wheel, the same version
    assert simsamu.source_digest() != digest


# the dataset at its original rate


NATIVE = "simsamu-8k-native"


@pytest.mark.parametrize("n", [1, 16, 17, 18, 500, 501])
def test_every_second_sample_of_the_upsample_from_the_first_is_the_8_khz_input(n):
    x = np.random.default_rng(0).uniform(-0.5, 0.5, n).astype(np.float32)  # full band: nothing is filtered away
    cut = to_16k(x)[::2]
    kept = max(n - 16, 0)  # the last 16 samples (2 ms) lie in the zero tail that the advance by 33 leaves
    assert len(cut) == n
    assert cut[:kept].tobytes() == x[:kept].tobytes()
    assert not cut[kept:].any()


def test_prepare_cuts_the_native_dataset_from_the_prepared_base(stubbed, monkeypatch):
    write_raw()
    simsamu.prepare("simsamu", 1)
    monkeypatch.setattr(simsamu, "decode_8k", None)  # nothing is decoded again
    simsamu.prepare(NATIVE, 1)
    built, base = pl.read_parquet(prepared_dir(NATIVE) / "manifest.parquet"), manifest_of()
    assert built.columns == base.columns
    assert built.drop("path", "n_samples", "sha256").equals(base.drop("path", "n_samples", "sha256"))
    assert built["n_samples"].to_list() == [N8, N8]
    for row in built.iter_rows(named=True):
        audio = _read_cached(cache_dir() / row["path"], 8_000)
        assert audio is not None  # the WAV itself says 8 kHz
        decoded = noise_of(Path(row["file_id"][len("simsamu/") :]))
        assert audio[:-16].tobytes() == decoded[:-16].tobytes()
        assert not audio[-16:].any()
        assert row["sha256"] == samples_sha256(audio)
    labels, base_labels = (prepared_dir(name) / "labels.parquet" for name in (NATIVE, "simsamu"))
    assert labels.read_bytes() == base_labels.read_bytes()
    manifest = prepared_dir(NATIVE) / "manifest.parquet"
    metadata = pl.read_parquet_metadata(manifest)
    assert "upsampling" not in metadata  # no system hears an upsample of ours, so no resampler delay is reported
    assert "resampler_delay_ms" not in metadata
    assert manifest_rate(manifest) == 8_000  # what the driver reads
    of_base, of_labels = (
        hashlib.sha256((prepared_dir("simsamu") / f"{name}.parquet").read_bytes()).hexdigest()
        for name in ("manifest", "labels")
    )
    lines = f"base_manifest={of_base}\nbase_labels={of_labels}\nnative_offset=0"
    assert metadata[DIGEST_KEY] == hashlib.sha256(lines.encode()).hexdigest()
    assert missing_cache(NATIVE) == []


def test_the_native_dataset_is_scored_like_simsamu(stubbed):
    write_raw()
    simsamu.prepare("simsamu", 1)
    simsamu.prepare(NATIVE, 1)
    native, base = load_prepared(NATIVE), load_prepared("simsamu")
    assert [(s.kind, s.value) for s in strata(native)] == [(s.kind, s.value) for s in strata(base)]
    np.testing.assert_array_equal(native.collar, base.collar)
    assert (native.resampler_delay_ms, base.resampler_delay_ms) == (0.0, 2.0625)
    row = {
        "dataset": NATIVE, "system": "silero", "chunk_samples": 256, "causal": True, "binary": False,
        "stratum_kind": "all", "stratum": "all", "run_id": "r", "threshold": 0.5, "prior": 0.5,
        "algorithmic_latency_ms": 32.0,
    }  # fmt: skip
    table = render_markdown(NATIVE, results_frame([row]))
    assert NOTE_SIMSAMU in table
    assert "Resampler delay" not in table


def test_the_native_dataset_needs_the_prepared_base():
    with pytest.raises(FileNotFoundError, match=r"just bench-prepare simsamu`"):
        simsamu.prepare(NATIVE, 1)
    assert not prepared_dir(NATIVE).exists()


def test_the_native_dataset_refuses_base_audio_that_differs_from_the_manifest(stubbed):
    write_raw()
    simsamu.prepare("simsamu", 1)
    path = cache_dir() / manifest_of()["path"][0]
    sf.write(str(path), np.zeros(2 * N8, np.float32), 16_000, subtype="FLOAT")
    with pytest.raises(ValueError, match=r"differs from the manifest; run: just bench-prepare simsamu"):
        simsamu.prepare(NATIVE, 1)


def test_the_native_dataset_refuses_to_keep_labels_that_changed_in_the_base(stubbed):
    write_raw()
    simsamu.prepare("simsamu", 1)
    simsamu.prepare(NATIVE, 1)
    labels = prepared_dir("simsamu") / "labels.parquet"  # the manifest does not name them, so it stays the same
    pl.read_parquet(labels).with_columns(label=1 - pl.col("label")).write_parquet(labels)
    with pytest.raises(ValueError, match=r"built from other source files"):
        simsamu.prepare(NATIVE, 1)


def test_the_native_simsamu_is_a_scored_8_khz_dataset_of_the_same_preparer():
    entry = DATASETS[NATIVE]
    assert (entry.family, entry.rate, entry.condition) == ("simsamu", 8_000, "8k-native")
    assert entry.scored
    assert not entry.accuracy
    assert PREPARERS[NATIVE] == "openvad_bench.simsamu"


def test_simsamu_is_a_scored_8k_dataset_with_its_own_preparer():
    entry = DATASETS["simsamu"]
    assert (entry.family, entry.rate, entry.condition) == ("simsamu", 16_000, "8k")  # "8k" prints the resampler delay
    assert entry.scored
    assert not entry.accuracy
    assert "simsamu" in SCORED_DATASETS
    assert "simsamu" not in ACCURACY_DATASETS
    assert PREPARERS["simsamu"] == "openvad_bench.simsamu"
