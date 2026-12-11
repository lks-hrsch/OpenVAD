# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import hashlib
import shutil
import subprocess
import types
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import soundfile as sf

from openvad_bench import simsamu
from openvad_bench.conditions import taps_sha256
from openvad_bench.datasets import ACCURACY_DATASETS, DATASETS, PREPARERS, SCORED_DATASETS
from openvad_bench.paths import cache_dir, prepared_dir
from openvad_bench.prepare import DIGEST_KEY, _read_cached
from openvad_bench.score import STRATUM_ORDER, load_prepared, strata
from openvad_bench.simsamu import (
    COLLAR_MS,
    ROLES,
    collar_frames,
    decode_8k,
    frame_roles,
    read_turns,
    roles_of,
    to_16k,
    turns_by_role,
)
from openvad_rs import interpolate_2x
from openvad_train.dataset.labels import frame_count
from openvad_train.raw import raw_dir


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg on PATH")
N8 = 8000  # one second at 8 kHz: 16000 samples and 100 frames at 16 kHz
HEADER = "rec_name,medecin,patient"
# synthetic ids: recA has one caller, recB two (joined by "-"); in both the regulator is the `medecin`
METADATA = f"{HEADER}\nrecA,speaker_1,speaker_2\nrecB,speaker_4,speaker_5-speaker_6\n"
TURNS = {  # per recording: (start_s, duration_s, speaker) in the RTTM
    "recA": [(0.0, 0.3, "speaker_2"), (0.4, 0.3, "speaker_1")],
    "recB": [(0.1, 0.1, "speaker_5"), (0.5, 0.1, "speaker_6"), (0.8, 0.1, "speaker_4")],
}


def at(*spans: tuple[int, int]) -> list[tuple[int, int]]:
    return list(spans)


def rttm_of(recording: str, turns) -> str:
    return "".join(f"SPEAKER {recording} 1 {s:.3f} {d:.3f} <NA> <NA> {spk} <NA> <NA>\n" for s, d, spk in turns)


def write_raw(metadata: str = METADATA, turns: dict[str, list] | None = None):
    """The layout of the fetch: `metadata.csv` at the root and `<recording>/<recording>.{m4a,rttm}` (never the
    manifest). The `.m4a` holds stub bytes: `decode_8k` is patched."""
    raw = raw_dir("simsamu")
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "metadata.csv").write_text(metadata)
    for recording, spans in (TURNS if turns is None else turns).items():
        (raw / recording).mkdir(exist_ok=True)
        (raw / recording / f"{recording}.m4a").write_bytes(b"stub")
        (raw / recording / f"{recording}.rttm").write_text(rttm_of(recording, spans))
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
    assert read_turns("SPEAKER rec 1 1.250 0.500 <NA> <NA> spk0 <NA> <NA>\n") == [(1250, 1750, "spk0")]
    turns = read_turns(rttm_of("rec", [(0.005, 0.1, "a"), (1.005, 0.0, "b")]) + "\n")
    assert turns == [(5, 105, "a"), (1005, 1005, "b")]
    assert all(type(t) is int for turn in turns for t in turn[:2])  # `rasterise` refuses floats
    assert read_turns("") == []


def test_the_end_of_a_turn_is_the_rounded_true_end_so_abutting_turns_do_not_overlap():
    # 1.0006 + 0.5006 = 1.5012 s: the end is ms 1501, not 1001 + 501 = 1502, which would overlap the next turn by 1 ms
    row = "SPEAKER rec 1 {} <NA> <NA> {} <NA> <NA>\n"
    turns = read_turns(row.format("1.0006 0.5006", "speaker_2") + row.format("1.5012 0.5000", "speaker_1"))
    assert turns == [(1001, 1501, "speaker_2"), (1501, 2001, "speaker_1")]
    assert all(type(t) is int and start <= end for start, end, _ in turns for t in (start, end))
    labels, roles = frame_roles(turns_by_role("recA", turns, roles_of(METADATA, "recA")), 2200 * 16)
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
        read_turns(rttm_of("rec", [(0, 1, "a")]) + f"\n{row}\n")  # a blank line counts


def test_the_roles_of_a_recording_come_from_its_metadata_row():
    assert roles_of(METADATA, "recA") == {"speaker_1": "regulator", "speaker_2": "caller"}
    # two ids joined by "-" are both the caller
    assert roles_of(METADATA, "recB") == {"speaker_4": "regulator", "speaker_5": "caller", "speaker_6": "caller"}


@pytest.mark.parametrize(
    ("text", "recording", "message"),
    [
        (METADATA, "recC", "recC.*not in metadata.csv"),
        (f"{HEADER}\nrecA,speaker_1,speaker_2\nrecA,speaker_1,speaker_2\n", "recA", "recA.*2 rows"),
        (f"{HEADER}\nrecA,,speaker_2\n", "recA", "recA.*empty"),
        (f"{HEADER}\nrecA,speaker_1,\n", "recA", "recA.*empty"),
        (f"{HEADER}\nrecA,speaker_1,speaker_2-\n", "recA", "recA.*empty"),
        (f"{HEADER}\nrecA,speaker_1,speaker_2-speaker_1\n", "recA", "recA.*speaker_1.*both roles"),
        (f"{HEADER}\nrecA,speaker_1\n", "recA", "line 2.*2 fields, expected 3"),
        ("rec_name,doctor,patient\nrecA,speaker_1,speaker_2\n", "recA", "header"),
        ("", "recA", "header"),
    ],
)
def test_a_metadata_that_does_not_name_the_roles_unambiguously_is_refused(text, recording, message):
    with pytest.raises(ValueError, match=message):
        roles_of(text, recording)


def test_the_turns_are_grouped_by_the_role_of_their_speaker():
    roles = roles_of(METADATA, "recB")
    turns = [(100, 200, "speaker_5"), (500, 600, "speaker_6"), (800, 900, "speaker_4"), (900, 950, "speaker_5")]
    assert turns_by_role("recB", turns, roles) == {
        "caller": [(100, 200), (500, 600), (900, 950)],
        "regulator": [(800, 900)],
    }
    assert turns_by_role("recB", [], roles) == {"caller": [], "regulator": []}


def test_a_speaker_of_the_rttm_without_a_role_is_an_error_naming_both():
    with pytest.raises(ValueError, match=r"recA.*speaker_9") as raised:
        turns_by_role("recA", [(0, 100, "speaker_2"), (200, 300, "speaker_9")], roles_of(METADATA, "recA"))
    assert "'speaker_1'" in str(raised.value)  # what the metadata does name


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
        audio = _read_cached(cache_dir() / row["path"])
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
    write_raw(turns={"recA": [(0.2, 0.3, "speaker_2")], "recB": [(0.5, 0.2, "speaker_5"), (0.8, 0.1, "speaker_6")]})
    simsamu.prepare("simsamu", 1)
    prepared = load_prepared("simsamu")
    assert prepared.stratum_names == ("caller",)
    assert [(s.kind, s.value) for s in strata(prepared)] == [("all", "all"), ("stratum", "caller")]
    assert prepared.collar is not None
    assert prepared.collar.any()
    assert not prepared.collar.all()


def test_a_speaker_without_a_role_stops_prepare_before_anything_is_written(stubbed):
    write_raw(turns={**TURNS, "recB": [*TURNS["recB"], (0.95, 0.04, "speaker_9")]})
    with pytest.raises(ValueError, match=r"recB.*speaker_9"):
        simsamu.prepare("simsamu", 1)
    assert not prepared_dir("simsamu").exists()
    assert not (cache_dir() / "simsamu").exists()


def test_a_recording_missing_from_the_metadata_stops_prepare(stubbed):
    write_raw(metadata=f"{HEADER}\nrecA,speaker_1,speaker_2\n")
    with pytest.raises(ValueError, match=r"recB.*not in metadata.csv"):
        simsamu.prepare("simsamu", 1)
    assert not prepared_dir("simsamu").exists()


def test_a_malformed_rttm_names_its_file(stubbed):
    write_raw()
    (raw_dir("simsamu") / "recB" / "recB.rttm").write_text("SPEAKER recB 1 x 0.5 <NA> <NA> speaker_4 <NA> <NA>\n")
    with pytest.raises(ValueError, match=r"recB\.rttm.*line 1"):
        simsamu.prepare("simsamu", 1)


def test_prepare_without_the_fetched_files_says_what_to_run(stubbed):
    with pytest.raises(FileNotFoundError, match=r"metadata\.csv.*just fetch simsamu"):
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


def test_simsamu_is_a_scored_8k_dataset_with_its_own_preparer():
    entry = DATASETS["simsamu"]
    assert (entry.family, entry.rate, entry.condition) == ("simsamu", 16_000, "8k")  # "8k" prints the resampler delay
    assert entry.scored
    assert not entry.accuracy
    assert "simsamu" in SCORED_DATASETS
    assert "simsamu" not in ACCURACY_DATASETS
    assert PREPARERS["simsamu"] == "openvad_bench.simsamu"
