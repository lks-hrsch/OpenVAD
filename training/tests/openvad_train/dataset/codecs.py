# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import json
import re
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from decode_support import decode_route  # noqa: F401 (decode_route is the fixture `route`)
from ffmpeg_support import needs_ffmpeg, require_encoders
from openvad_rs import GROUP_DELAY_16K
from openvad_train.dataset import codecs
from openvad_train.dataset.codecs import (
    AMR_MODES_BPS,
    DecodeError,
    MissingCodec,
    decode_16k,
    delay_ms,
    encoder_of,
    measure_delay,
    narrow_roundtrip,
    preflight,
    roundtrip,
    stored_delay_ms,
    stored_roundtrip,
)
from synthetic_support import chirp, rms, tone


@pytest.fixture
def fake_ffmpeg_without_amr(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "ffmpeg"
    script.write_text(
        "#!/bin/sh\n"
        'case "$*" in\n'
        "  *-encoders*) printf ' A....D g722   G.722 ADPCM (codec adpcm_g722)\\n"
        " A....D libopus   libopus Opus\\n' ;;\n"
        '  *) echo "ffmpeg version 9.9.9 Copyright (c) test"; echo "configuration: --enable-libopus --disable-amr" ;;\n'
        "esac\n"
    )
    script.chmod(0o755)
    probe = bin_dir / "ffprobe"
    probe.write_text('#!/bin/sh\necho "ffprobe version 9.9.9"\n')
    probe.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
    return bin_dir


def test_preflight_names_missing_encoder(fake_ffmpeg_without_amr):
    with pytest.raises(MissingCodec, match="libopencore_amrnb"):
        preflight({"libopencore_amrnb", "g722"})


def test_preflight_reports_version_and_flags(fake_ffmpeg_without_amr):
    info = preflight({"g722", "libopus"})
    assert info["version"] == "9.9.9"
    assert info["configuration"] == ["--enable-libopus", "--disable-amr"]


def test_preflight_names_a_missing_ffprobe(fake_ffmpeg_without_amr):
    (fake_ffmpeg_without_amr / "ffprobe").unlink()
    with pytest.raises(MissingCodec, match="ffprobe"):
        preflight({"g722"})


def test_preflight_without_ffmpeg_is_missing_codec(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(MissingCodec, match="ffmpeg"):
        preflight(set())


@needs_ffmpeg
def test_preflight_on_this_machine_finds_g722():
    info = preflight({"g722"})
    assert info["version"]


@needs_ffmpeg
@pytest.mark.parametrize(
    ("codec", "bitrate", "encoder"),
    [
        ("g722", 64000, "g722"),
        ("opus", 12000, "libopus"),
        ("opus", 32000, "libopus"),
        ("amr_wb", 6600, "libvo_amrwbenc"),
        ("amr_wb", 23850, "libvo_amrwbenc"),
        ("amr_nb", 4750, "libopencore_amrnb"),
        ("amr_nb", 12200, "libopencore_amrnb"),
    ],
)
def test_roundtrip_keeps_length(codec, bitrate, encoder):
    require_encoders(encoder)
    rate = 8000 if codec == "amr_nb" else 16000
    for n in (rate, rate + 123):
        x = chirp(n, 100, 0.45 * rate, rate)
        y = roundtrip(x, codec, bitrate, rate)
        assert y.shape == x.shape
        assert y.dtype == np.float32


@needs_ffmpeg
def test_roundtrip_of_sixty_seconds_does_not_deadlock():
    x = chirp(60 * 16000)
    assert len(roundtrip(x, "g722", 64000)) == len(x)


@needs_ffmpeg
def test_roundtrip_error_carries_ffmpeg_stderr():
    with pytest.raises(RuntimeError, match="out of range"):
        roundtrip(chirp(16000), "g722", -5)


def committed_measurements() -> list[tuple[str, int, float]]:
    table = json.loads(Path(codecs.__file__).with_name("codec_delays.json").read_text())["measured_ms"]
    return [(codec, int(bitrate), ms) for codec, by_bitrate in table.items() for bitrate, ms in by_bitrate.items()]


def test_the_committed_measurements_cover_every_amr_mode_and_the_opus_range():
    measured = {(c, b) for c, b, _ in committed_measurements()}
    assert {(c, b) for c in AMR_MODES_BPS for b in AMR_MODES_BPS[c]} <= measured
    assert {b for c, b in measured if c == "opus"} >= {12000, 32000}
    assert ("g722", 64000) in measured


def test_the_delay_does_not_depend_on_the_bitrate_in_the_committed_measurements():
    assert all(ms == delay_ms(codec) for codec, _, ms in committed_measurements())


@needs_ffmpeg
@pytest.mark.parametrize(("codec", "bitrate", "ms"), committed_measurements())
def test_every_committed_measurement_reproduces(codec, bitrate, ms):
    require_encoders(encoder_of(codec))
    assert measure_delay(codec, bitrate) == pytest.approx(ms, abs=0.1)


@needs_ffmpeg
@pytest.mark.parametrize(
    ("codec", "bitrate"),
    [
        ("g722", 64000),
        ("opus", 12000),
        ("opus", 32000),
        ("amr_wb", 6600),
        ("amr_wb", 23850),
        ("amr_nb", 4750),
        ("amr_nb", 12200),
    ],
)
def test_the_stored_leg_keeps_length_and_lags_by_the_stored_delay(codec, bitrate):
    require_encoders(encoder_of(codec))
    n = 2 * 16000
    x = chirp(n, 100, 3500)  # a chirp, because an impulse is a poor probe for AMR: its peak is 0.003 of 0.9
    x[:2000] = 0
    y = stored_roundtrip(x, codec, bitrate)
    assert y.shape == x.shape
    lag_ms = (np.argmax(signal.correlate(y, x, mode="full", method="fft")) - (n - 1)) / 16
    assert lag_ms == pytest.approx(stored_delay_ms(codec), abs=0.5)


def test_the_stored_delay_adds_the_resampler_to_amr_nb_only():
    assert stored_delay_ms("amr_nb") == delay_ms("amr_nb") + 66 / 16
    assert stored_delay_ms("amr_nb") == pytest.approx(9.125)
    assert [stored_delay_ms(c) for c in ("g722", "opus", "amr_wb")] == [delay_ms(c) for c in ("g722", "opus", "amr_wb")]


@needs_ffmpeg
def test_the_stored_leg_of_amr_nb_takes_16_khz_audio():
    require_encoders("libopencore_amrnb")
    x = chirp(16000, 100, 3500)
    np.testing.assert_array_equal(stored_roundtrip(x, "amr_nb", 12200), narrow_roundtrip(x, "amr_nb", 12200))


def test_delay_table_names_the_ffmpeg_it_was_measured_on():
    table = json.loads(Path(codecs.__file__).with_name("codec_delays.json").read_text())
    assert table["ffmpeg"]


def test_delay_of_an_unmeasured_codec_is_an_error():
    with pytest.raises(KeyError, match="carrier_pigeon"):
        delay_ms("carrier_pigeon")


@needs_ffmpeg
@pytest.mark.parametrize(("lost_ms", "raises"), [(10, False), (50, True)])
def test_roundtrip_refuses_a_decode_that_lost_more_than_a_frame(monkeypatch, lost_ms, raises):
    real = codecs._run
    calls = []

    def truncating(cmd, data, error):
        done = real(cmd, data, error)
        calls.append(cmd)
        if len(calls) == 2:  # the decode
            done.stdout = done.stdout[: len(done.stdout) - 4 * 16 * lost_ms - 4 * 320]
        return done

    monkeypatch.setattr(codecs, "_run", truncating)
    x = chirp(16000)
    if raises:
        with pytest.raises(RuntimeError, match="decode returned"):
            roundtrip(x, "g722", 64000)
    else:
        assert len(roundtrip(x, "g722", 64000)) == len(x)


def test_roundtrip_without_ffmpeg_is_missing_codec_not_a_codec_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(MissingCodec, match="ffmpeg"):
        roundtrip(chirp(16000), "g722", 64000)


# decode_16k


def burst(rate: int, at_s: float, n: int, dur_s: float = 0.05) -> np.ndarray:
    """A 200 to 3000 Hz chirp burst of dur_s starting at at_s, in a silent signal of n samples."""
    x = np.zeros(n, np.float32)
    i = round(at_s * rate)
    m = round(dur_s * rate)
    t = np.arange(m) / rate
    x[i : i + m] = 0.5 * signal.chirp(t, 200, dur_s, 3000)
    return x


def lag_samples_16k(y: np.ndarray, expected_at_s: float) -> float:
    """Samples by which the burst in y lags where a 16 kHz burst at expected_at_s would be."""
    ref = burst(16000, expected_at_s, len(y))
    c = signal.correlate(y, ref, mode="full", method="fft")
    return float(np.argmax(c) - (len(y) - 1))


@needs_ffmpeg
@pytest.mark.parametrize("rate", [22050, 44100, 48000])
def test_decode_resamples_and_keeps_time(tmp_path, rate, route):
    total = 4.0
    x = burst(rate, 2.2345, round(total * rate))
    path = tmp_path / "a.wav"
    sf.write(path, x, rate)
    y = decode_16k(str(path), 1.0003, 1.5)
    assert y.dtype == np.float32
    assert y.shape == (24000,)
    assert abs(lag_samples_16k(y, 2.2345 - 1.0003)) <= 16


@needs_ffmpeg
@pytest.mark.parametrize("rate", [44100, 16000])
def test_decode_ogg_with_an_offset(tmp_path, rate, route):
    x = burst(rate, 2.5, 4 * rate)
    path = tmp_path / "a.ogg"
    sf.write(path, x, rate, format="OGG", subtype="VORBIS")
    y = decode_16k(str(path), 1.25, 2.0)
    assert y.shape == (32000,)
    assert abs(lag_samples_16k(y, 2.5 - 1.25)) <= 16


def test_decode_of_a_16k_file_is_exact(tmp_path, route):
    x = burst(16000, 1.0, 3 * 16000)
    path = tmp_path / "a.flac"
    sf.write(path, x, 16000, subtype="PCM_24")
    y = decode_16k(str(path), 0.5, 1.5)
    np.testing.assert_allclose(y, x[8000:32000], atol=1e-6)


@needs_ffmpeg
@pytest.mark.parametrize(
    ("rate", "levels", "mean"), [(16000, (0.4, -0.1), 0.15), (44100, (0.4, -0.1), 0.15), (44100, (0.3, 0.0, 0.3), 0.2)]
)
def test_decode_downmixes_by_the_mean_of_channels(tmp_path, rate, levels, mean, route):
    n = 2 * rate
    path = tmp_path / "a.wav"
    sf.write(path, np.stack([np.full(n, v, np.float32) for v in levels], axis=1), rate, subtype="FLOAT")
    y = decode_16k(str(path), 0.5, 1.0)
    assert y.shape == (16000,)
    np.testing.assert_allclose(y[2000:-2000], mean, atol=1e-3)


@needs_ffmpeg
@pytest.mark.parametrize("rate", [16000, 22050])
def test_decode_returns_what_exists_when_the_file_ends_early(tmp_path, rate, route):
    path = tmp_path / "a.wav"
    sf.write(path, burst(rate, 0.1, rate), rate)
    y = decode_16k(str(path), 0.5, 2.0)
    assert abs(len(y) - 8000) <= 1


@needs_ffmpeg
@pytest.mark.parametrize("rate", [16000, 22050, 11025, 44100])
@pytest.mark.parametrize("offset_s", [1.0, 1.00005, 3.0])
def test_decode_offset_at_or_past_the_end_is_empty(tmp_path, rate, offset_s, route):
    path = tmp_path / "a.wav"
    sf.write(path, burst(rate, 0.1, rate), rate)
    assert len(decode_16k(str(path), offset_s, 1.0)) == 0


@needs_ffmpeg
def test_decode_at_the_end_is_empty_although_the_resampler_emits_a_sample_past_it(tmp_path, route):
    path = tmp_path / "a.wav"
    sf.write(path, burst(44100, 0.1, 44101), 44100)  # 16000.36 samples at 16 kHz
    assert len(decode_16k(str(path), sf.info(path).duration, 1.0)) == 0


@needs_ffmpeg
def test_decode_of_a_missing_file_raises_decode_error(tmp_path):
    with pytest.raises(DecodeError):
        decode_16k(str(tmp_path / "nope.wav"), 0.0, 1.0)


@needs_ffmpeg
def test_decode_of_a_corrupt_16k_file_raises_decode_error(tmp_path):
    path = tmp_path / "a.wav"
    path.write_bytes(b"RIFF" + b"\x00" * 60)
    with pytest.raises(DecodeError):
        decode_16k(str(path), 0.0, 1.0)


@needs_ffmpeg
def test_decode_error_carries_ffmpeg_stderr(tmp_path):
    path = tmp_path / "a.mp3"
    path.write_bytes(b"this is not audio" * 100)
    with pytest.raises(DecodeError, match="Invalid data found"):
        decode_16k(str(path), 0.0, 1.0)


@needs_ffmpeg
def test_decode_of_sixty_seconds_does_not_deadlock(tmp_path, route):
    path = tmp_path / "a.wav"
    sf.write(path, np.zeros(60 * 44100, np.float32), 44100)
    assert len(decode_16k(str(path), 0.0, 60.0)) == 60 * 16000


@needs_ffmpeg
def test_decode_leaves_the_source_untouched(tmp_path, route):
    path = tmp_path / "a.wav"
    sf.write(path, burst(44100, 0.1, 44100), 44100)
    before = path.read_bytes()
    decode_16k(str(path), 0.0, 1.0)
    assert path.read_bytes() == before


def encode_m4a(src) -> Path:
    """The AAC in MP4 copy of `src` next to it, a file soundfile cannot open."""
    path = Path(src).with_suffix(".m4a")
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-c:a", "aac", str(path)], check=True)
    return path


@needs_ffmpeg
def test_decode_without_soundfile_slices_a_full_decode(tmp_path, route):
    # An AAC file in an MP4 container is one soundfile cannot open, so this takes the ffmpeg fallback.
    src = tmp_path / "a.wav"
    sf.write(src, burst(44100, 2.5, 4 * 44100), 44100)
    path = encode_m4a(src)
    with pytest.raises(RuntimeError):
        sf.info(path)
    y = decode_16k(str(path), 1.25, 2.0)
    assert y.shape == (32000,)
    assert abs(lag_samples_16k(y, 2.5 - 1.25)) <= 16


@pytest.mark.parametrize(("offset_s", "duration_s"), [(-1.0, 1.0), (0.0, -1.0)])
def test_decode_refuses_a_negative_offset_or_duration(tmp_path, offset_s, duration_s):
    with pytest.raises(ValueError, match="negative"):
        decode_16k(str(tmp_path / "a.wav"), offset_s, duration_s)


def encode_ogg(tmp_path, seconds: float, rate: int = 44100, seed: int = 0):
    """A band-limited noise Ogg Vorbis made by ffmpeg (sf.write of 120 s Vorbis segfaulted in libsndfile 1.2.2)."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(round(seconds * rate)).astype(np.float32)
    sos = signal.butter(4, 6000, fs=rate, output="sos")
    x = (0.2 * np.asarray(signal.sosfilt(sos, noise))).astype(np.float32)
    wav, ogg = tmp_path / "n.wav", tmp_path / "n.ogg"
    sf.write(wav, x, rate, subtype="FLOAT")
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(wav), "-c:a", "libvorbis", "-q:a", "5", str(ogg)], check=True)
    return ogg


def full_decode_16k(path) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ar", "16000", "-ac", "1", "-f", "f32le", "pipe:1"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, np.float32)


def overwrite(path, at: float, n_bytes: int = 20000):
    data = bytearray(path.read_bytes())
    i = int(len(data) * at)
    data[i : i + n_bytes] = np.random.default_rng(1).integers(0, 256, n_bytes, dtype=np.uint8).tobytes()
    path.write_bytes(bytes(data))


@needs_ffmpeg
@pytest.mark.parametrize(
    ("seconds", "n_bytes", "offset_s", "duration_s"),
    [(120.0, 20000, 20.0, 90.0), (30.0, 5000, 2.0, 5.0)],  # the long one once returned audio shifted by 4 s
    ids=["long", "short"],
)
def test_decode_of_a_damaged_ogg_raises(tmp_path, seconds, n_bytes, offset_s, duration_s):
    path = encode_ogg(tmp_path, seconds)
    overwrite(path, 0.3, n_bytes)
    with pytest.raises(DecodeError, match=r"\.ogg"):
        decode_16k(str(path), offset_s, duration_s)


@needs_ffmpeg
def test_decode_of_a_damaged_m4a_without_soundfile_raises(tmp_path, route):
    path = encode_m4a(encode_ogg(tmp_path, 30.0))
    overwrite(path, 0.3, 10000)
    with pytest.raises(DecodeError, match=r"\.m4a"):
        decode_16k(str(path), 2.0, 10.0)


def count_subprocesses(monkeypatch) -> list[list[str]]:
    real, calls = codecs._run, []

    def counting(cmd, data, error):
        calls.append(cmd)
        return real(cmd, data, error)

    monkeypatch.setattr(codecs, "_run", counting)
    return calls


@needs_ffmpeg
def test_a_short_file_spawns_one_decode_and_no_separate_verify(tmp_path, monkeypatch):
    calls = count_subprocesses(monkeypatch)
    monkeypatch.setattr(codecs, "_verify_intact", lambda path: pytest.fail(f"verified {path} separately"))
    path = encode_ogg(tmp_path, 10.0)
    for _ in range(2):
        assert len(decode_16k(str(path), 1.0, 2.0)) == 32000
    assert len(calls) == 2


def write_plain(tmp_path, suffix: str, subtype: str, seconds: float = 3.0):
    """A 16 kHz mono FLAC (PCM_16) or WAV (FLOAT) of noise, the two kinds `decode_16k` reads in process."""
    x = (0.1 * np.random.default_rng(5).standard_normal(round(seconds * 16000))).astype(np.float32)
    path = tmp_path / f"a{suffix}"
    sf.write(path, x, 16000, subtype=subtype)
    return path


def via_ffmpeg(path, offset_s: float, duration_s: float, seconds: float = 3.0) -> Any:
    """What `decode_16k` gave before the in-process read: the whole-file ffmpeg route, its error included."""
    try:
        return codecs._decode_whole_file(str(path), offset_s, round(duration_s * 16000), 1, seconds)
    except DecodeError as e:
        return e


PLAIN = [(".flac", "PCM_16"), (".wav", "FLOAT")]


@needs_ffmpeg
@pytest.mark.parametrize(("suffix", "subtype"), PLAIN)
@pytest.mark.parametrize(("offset_s", "duration_s"), [(0.0, 3.0), (0.25, 1.5), (2.5, 1.5), (3.0, 1.0), (5.0, 1.0)])
def test_a_16k_mono_flac_or_wav_is_read_in_process_and_equals_the_ffmpeg_decode(
    tmp_path, monkeypatch, suffix, subtype, offset_s, duration_s
):
    path = write_plain(tmp_path, suffix, subtype)
    reference = via_ffmpeg(path, offset_s, duration_s)
    calls = count_subprocesses(monkeypatch)
    y = decode_16k(str(path), offset_s, duration_s)
    assert calls == []
    assert y.dtype == np.float32
    assert y.flags.writeable
    assert y.tobytes() == reference.tobytes()


@needs_ffmpeg
@pytest.mark.parametrize(("suffix", "subtype"), [(".flac", "PCM_24"), (".wav", "PCM_16"), (".wav", "PCM_24")])
def test_other_sample_formats_still_go_through_ffmpeg(tmp_path, monkeypatch, suffix, subtype):
    path = write_plain(tmp_path, suffix, subtype)
    calls = count_subprocesses(monkeypatch)
    decode_16k(str(path), 0.0, 1.0)
    assert len(calls) == 1


def without_pointers(error: Exception) -> str:
    return re.sub(r"0x[0-9a-f]+", "", str(error))  # ffmpeg's log names the decoder by its address


def damage(path, how: str):
    data = bytearray(path.read_bytes())
    mid = len(data) // 2
    if how == "overwrite":
        data[mid : mid + 20] = np.random.default_rng(3).integers(0, 256, 20, dtype=np.uint8).tobytes()
    elif how == "bitflip":
        data[mid] ^= 0x10
    elif how == "zeros":
        data[mid : mid + 1000] = bytes(1000)
    elif how == "truncate":
        del data[int(len(data) * 0.6) :]
    elif how == "tail":
        del data[-100:]
    path.write_bytes(bytes(data))


@needs_ffmpeg
@pytest.mark.parametrize(("suffix", "subtype"), PLAIN)
@pytest.mark.parametrize("how", ["overwrite", "bitflip", "zeros", "truncate", "tail"])
def test_a_damaged_flac_or_wav_gets_the_outcome_ffmpeg_gives(tmp_path, suffix, subtype, how):
    # Whenever soundfile objects or reads short, ffmpeg decides: its DecodeError, or the audio it manages to read.
    path = write_plain(tmp_path, suffix, subtype)
    damage(path, how)
    reference = via_ffmpeg(path, 0.5, 1.0, seconds=sf.info(path).duration if how != "truncate" else 3.0)
    try:
        got = decode_16k(str(path), 0.5, 1.0)
    except DecodeError as e:
        got = e
    if isinstance(reference, DecodeError):
        assert isinstance(got, DecodeError)
        assert without_pointers(got) == without_pointers(reference)
    else:
        assert not isinstance(got, DecodeError)
        assert got.tobytes() == reference.tobytes()


@needs_ffmpeg
def test_a_damaged_flac_raises_because_soundfile_hands_over_to_ffmpeg(tmp_path):
    path = write_plain(tmp_path, ".flac", "PCM_16")
    damage(path, "zeros")
    with pytest.raises(DecodeError, match=r"\.flac"):
        decode_16k(str(path), 0.5, 1.0)


@needs_ffmpeg
def test_a_flac_with_trailing_junk_decodes_to_the_clean_samples(tmp_path):
    # The accepted deviation from the ffmpeg route, which drops such a file (owner, 2026-11-11).
    clean = write_plain(tmp_path, ".flac", "PCM_16")
    junk = tmp_path / "junk.flac"
    junk.write_bytes(clean.read_bytes() + bytes(range(256)) * 4)
    assert decode_16k(str(junk), 0.0, 3.0).tobytes() == decode_16k(str(clean), 0.0, 3.0).tobytes()


@needs_ffmpeg
def test_a_file_soundfile_cannot_open_is_routed_by_ffprobe(tmp_path, monkeypatch):
    path = encode_m4a(encode_ogg(tmp_path, 3.0))
    calls = count_subprocesses(monkeypatch)
    monkeypatch.setattr(codecs, "_verify_intact", lambda path: pytest.fail(f"verified {path} separately"))
    assert len(decode_16k(str(path), 1.0, 1.0)) == 16000
    assert [cmd[0] for cmd in calls] == ["ffprobe", "ffmpeg"]


@needs_ffmpeg
def test_a_long_file_is_verified_once_and_then_only_seeks(tmp_path, monkeypatch):
    monkeypatch.setattr(codecs, "_LONG_FILE_S", 5.0)
    path = encode_ogg(tmp_path, 10.0, rate=16000)
    calls = count_subprocesses(monkeypatch)
    for offset in (1.0, 3.0, 7.0):
        assert len(decode_16k(str(path), offset, 1.0)) == 16000
    assert len(calls) == 1


def decode_from_threads(path, n: int = 8) -> list:
    """`decode_16k` of one file from `n` threads released together, each with its outcome: audio or its `DecodeError`.
    Anything else, such as the timeout of `slow_verification`, is raised, so it is not mistaken for an outcome.
    """
    start = threading.Barrier(n)

    def one(i: int):
        start.wait()
        try:
            return decode_16k(str(path), float(i), 1.0)
        except DecodeError as e:
            return e

    with ThreadPoolExecutor(n) as pool:
        return list(pool.map(one, range(n)))


class CountingLock:
    """The lock `_verify_intact` takes to look up the verification in flight; `all_entered` fires at the last entry."""

    def __init__(self, threads: int):
        self._lock = threading.Lock()
        self._threads = threads
        self.entered = 0
        self.all_entered = threading.Event()

    def __enter__(self):
        self._lock.acquire()
        self.entered += 1
        if self.entered == self._threads:
            self.all_entered.set()

    def __exit__(self, *_exc):
        self._lock.release()


def slow_verification(monkeypatch, threads: int = 8, timeout: float = 60) -> list[list[str]]:
    """Count the subprocesses and hold the whole-file decode until all `threads` have looked up the verification in
    flight, so that concurrent first calls overlap however slowly the machine starts them. After `timeout` s it fails.
    """
    real, calls, lock = codecs._run, [], CountingLock(threads)
    monkeypatch.setattr(codecs, "_verifying_lock", lock)

    def slow(cmd, data, error):
        calls.append(cmd)
        if "null" in cmd:
            assert lock.all_entered.wait(timeout=timeout), (
                f"only {lock.entered} of {threads} threads looked up the flight"
            )
        return real(cmd, data, error)

    monkeypatch.setattr(codecs, "_run", slow)
    return calls


@needs_ffmpeg
def test_a_timeout_waiting_for_the_threads_is_reported_as_one_not_as_a_missing_length(tmp_path, monkeypatch):
    monkeypatch.setattr(codecs, "_LONG_FILE_S", 5.0)
    path = encode_ogg(tmp_path, 10.0, rate=16000)
    slow_verification(monkeypatch, threads=9, timeout=0.5)  # 8 threads never make 9 entries
    with pytest.raises(AssertionError, match="only 8 of 9 threads looked up the flight"):
        decode_from_threads(path)


@needs_ffmpeg
def test_concurrent_first_calls_on_a_long_file_share_one_verification(tmp_path, monkeypatch):
    monkeypatch.setattr(codecs, "_LONG_FILE_S", 5.0)
    path = encode_ogg(tmp_path, 10.0, rate=16000)
    calls = slow_verification(monkeypatch)
    results = decode_from_threads(path)
    assert [len(r) for r in results] == [16000] * 8
    assert len(calls) == 1


@needs_ffmpeg
def test_concurrent_calls_on_a_damaged_long_file_all_raise_its_error_from_one_verification(tmp_path, monkeypatch):
    monkeypatch.setattr(codecs, "_LONG_FILE_S", 5.0)
    path = encode_ogg(tmp_path, 10.0, rate=16000)
    overwrite(path, 0.5, 5000)
    calls = slow_verification(monkeypatch)
    results = decode_from_threads(path)
    assert all(isinstance(r, DecodeError) and str(r).startswith(f"{path}:") for r in results)
    assert len({str(r) for r in results}) == 1
    assert len(calls) == 1
    # A failure is not remembered: the retry of a construct row verifies the file again.
    with pytest.raises(DecodeError):
        decode_16k(str(path), 0.0, 1.0)
    assert len(calls) == 2


@needs_ffmpeg
def test_a_file_at_the_limit_stays_on_the_whole_file_route(tmp_path, monkeypatch):
    path = tmp_path / "a.wav"
    sf.write(path, burst(16000, 0.1, 16000), 16000)
    calls = count_subprocesses(monkeypatch)
    monkeypatch.setattr(codecs, "_LONG_FILE_S", 1.0)
    decode_16k(str(path), 0.0, 1.0)
    assert len(calls) == 1
    monkeypatch.setattr(codecs, "_LONG_FILE_S", 0.999)
    decode_16k(str(path), 0.0, 1.0)
    assert len(calls) == 2  # now its one verify, and soundfile reads the samples


@needs_ffmpeg
def test_a_stream_without_a_known_duration_is_treated_as_long(tmp_path, monkeypatch):
    real = codecs._run

    def unknown_duration(cmd, data, error):
        done = real(cmd, data, error)
        if cmd[0] == "ffprobe":
            done.stdout = done.stdout.replace(b"duration=", b"duration=N/A\nignored=")
        return done

    path = encode_m4a(encode_ogg(tmp_path, 3.0))
    monkeypatch.setattr(codecs, "_run", unknown_duration)
    verified = []
    monkeypatch.setattr(codecs, "_verify_intact", verified.append)
    monkeypatch.setattr(codecs, "_decode_whole_file", lambda *_args: pytest.fail("took the whole-file route"))
    assert len(decode_16k(str(path), 1.0, 1.0)) == 16000
    assert verified == [str(path)]


@needs_ffmpeg
@pytest.mark.parametrize("rate", [16000, 44100])
def test_both_routes_agree_on_a_short_file(tmp_path, monkeypatch, rate):
    path = encode_ogg(tmp_path, 12.0, rate)
    # A 20 ms grid is whole samples at both rates, so the two routes share a resampler phase.
    whole = decode_16k(str(path), 4.0, 3.0)
    monkeypatch.setattr(codecs, "_LONG_FILE_S", 0.0)
    seek = decode_16k(str(path), 4.0, 3.0)
    assert len(whole) == len(seek) == 48000
    assert np.argmax(signal.correlate(whole, seek, mode="full", method="fft")) - (len(seek) - 1) == 0
    # About 1e-6 measured on real Common Voice MP3s.
    np.testing.assert_allclose(whole, seek, atol=5e-6)


@needs_ffmpeg
def test_decode_of_a_clean_ogg_passes_the_integrity_check(tmp_path, route):
    path = encode_ogg(tmp_path, 30.0)
    assert len(decode_16k(str(path), 5.0, 10.0)) == 160000


@needs_ffmpeg
@pytest.mark.parametrize("rate", [44100, 22050])
@pytest.mark.parametrize("back_s", [0.05, 0.2, 0.5, 1.5, 4.9, 6.0])
def test_decode_near_the_end_of_an_ogg_matches_a_full_decode(tmp_path, monkeypatch, rate, back_s):
    # ffmpeg-encoded Vorbis seeks wrongly (up to 832 source samples) inside its last page: the seek route's tail rule.
    monkeypatch.setattr(codecs, "_LONG_FILE_S", 0.0)
    path = encode_ogg(tmp_path, 12.0, rate)
    full = full_decode_16k(path)
    total = len(full) / 16000
    # A 20 ms grid is whole samples at 16, 22.05 and 44.1 kHz, so the segment and the full decode share a phase.
    offset = np.floor((total - back_s) / 0.02) * 0.02
    n = min(round(0.15 * 16000), len(full) - round(offset * 16000))
    y = decode_16k(str(path), offset, n / 16000)
    ref = full[round(offset * 16000) :][:n]
    assert len(y) == n
    corr = signal.correlate(y, ref, mode="full", method="fft")
    assert np.argmax(corr) - (len(ref) - 1) == 0
    np.testing.assert_allclose(y, ref, atol=2e-3)


def write_container(tmp_path, rate: int, suffix: str, seconds: float = 2.0) -> Path:
    """A burst at `rate` as a WAV, or as the M4A that takes the ffmpeg fallback."""
    path = tmp_path / "a.wav"
    sf.write(path, burst(rate, 0.1, round(seconds * rate)), rate)
    return path if suffix == ".wav" else encode_m4a(path)


@needs_ffmpeg
@pytest.mark.parametrize("suffix", [".wav", ".m4a"])
def test_decode_of_8k_audio_is_refused_because_it_does_not_upsample(tmp_path, suffix, route):
    path = write_container(tmp_path, 8000, suffix, seconds=1.0)
    with pytest.raises(ValueError, match="ADR 0009"):
        decode_16k(str(path), 0.0, 1.0)


@needs_ffmpeg
@pytest.mark.parametrize("rate", [16000, 44100])
@pytest.mark.parametrize("suffix", [".wav", ".m4a"])
def test_decoded_audio_is_writable_on_every_path(tmp_path, rate, suffix, route):
    path = write_container(tmp_path, rate, suffix)
    y = decode_16k(str(path), 0.0, 1.0)
    y *= 2.0
    assert y.flags.writeable


def test_decode_without_ffmpeg_is_missing_codec_not_a_corrupt_clip(tmp_path, monkeypatch, route):
    path = tmp_path / "a.wav"
    sf.write(path, burst(16000, 0.1, 16000), 16000)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    with pytest.raises(MissingCodec, match="ffmpeg"):
        decode_16k(str(path), 0.0, 1.0)


@pytest.mark.parametrize(("codec", "rate"), [("amr_nb", 16000), ("g722", 8000), ("amr_nb", 44100)])
def test_roundtrip_refuses_audio_at_the_wrong_rate(codec, rate):
    with pytest.raises(ValueError, match="Hz"):
        roundtrip(chirp(16000), codec, None, rate)


@pytest.mark.parametrize(
    ("run", "n", "codec", "bitrate", "message"),
    [
        (roundtrip, 16000, "mp3", None, "codec"),
        (roundtrip, 8000, "amr_nb", 12200, "8000"),  # amr_nb needs the declared rate of 8 kHz
        (narrow_roundtrip, 16000, "g722", 64000, "amr_nb"),  # the narrow leg only runs amr_nb
        (narrow_roundtrip, 16000, "amr_nb", 12.2, "bit/s"),  # and inherits the mode check
    ],
)
def test_roundtrip_refuses_bad_arguments(run, n, codec, bitrate, message):
    with pytest.raises(ValueError, match=message):
        run(chirp(n), codec, bitrate)  # pyright: ignore[reportArgumentType]


def test_narrow_roundtrip_hands_the_codec_audio_inside_the_int16_range(monkeypatch):
    seen = []

    def fake(audio, codec, bitrate, rate):
        seen.append((audio, rate))
        return audio

    monkeypatch.setattr(codecs, "roundtrip", fake)
    loud = np.where(np.arange(16000) // 40 % 2 == 0, 1.0, -1.0).astype(np.float32)  # a square wave overshoots
    narrow_roundtrip(loud, "amr_nb", 12200)
    ((audio, rate),) = seen
    assert rate == 8000
    assert audio.max() <= 32767 / 32768
    assert audio.min() >= -1.0
    assert audio.max() > 0.9  # clipped, not scaled down


@needs_ffmpeg
@pytest.mark.parametrize("n", [16000, 16001])
def test_narrow_roundtrip_keeps_length_and_dtype(n):
    require_encoders("libopencore_amrnb")
    y = narrow_roundtrip(chirp(n, 100, 3500), "amr_nb", 12200)
    assert y.shape == (n,)
    assert y.dtype == np.float32


@needs_ffmpeg
def test_amr_nb_removes_energy_above_4_khz():
    require_encoders("libopencore_amrnb")
    y = narrow_roundtrip(tone(6000), "amr_nb", 12200)
    assert rms(y) < 0.01 * rms(tone(6000))


@needs_ffmpeg
def test_narrow_roundtrip_lags_by_the_codec_table_plus_the_resampler():
    require_encoders("libopencore_amrnb")
    n = 32000
    x = chirp(n, 100, 3500)
    x[:2000] = 0
    y = narrow_roundtrip(x, "amr_nb", 12200)
    lag_ms = (np.argmax(signal.correlate(y, x, mode="full", method="fft")) - (n - 1)) / 16
    assert lag_ms == pytest.approx(delay_ms("amr_nb") + 2 * GROUP_DELAY_16K / 16, abs=0.25)


@needs_ffmpeg
def test_narrow_roundtrip_refuses_a_decode_that_lost_more_than_a_frame(monkeypatch):
    require_encoders("libopencore_amrnb")
    real = codecs._run
    calls = []

    def truncating(cmd, data, error):
        done = real(cmd, data, error)
        calls.append(cmd)
        if len(calls) == 2:  # the decode: 50 ms of 8 kHz float32 plus the padding frame
            done.stdout = done.stdout[: len(done.stdout) - 4 * 8 * 50 - 4 * 160]
        return done

    monkeypatch.setattr(codecs, "_run", truncating)
    with pytest.raises(RuntimeError, match="decode returned"):
        narrow_roundtrip(chirp(16000, 100, 3500), "amr_nb", 12200)


@pytest.mark.parametrize(
    ("codec", "bitrate"),
    [("amr_nb", 12.2), ("amr_nb", 7000), ("amr_nb", None), ("amr_wb", 23.85), ("amr_wb", 13000), ("amr_wb", None)],
)
def test_roundtrip_refuses_a_bitrate_that_is_not_an_amr_mode(codec, bitrate):
    rate = 8000 if codec == "amr_nb" else 16000
    with pytest.raises(ValueError, match="bit/s"):
        roundtrip(chirp(rate, 100, 3500, rate), codec, bitrate, rate)  # pyright: ignore[reportArgumentType]


@needs_ffmpeg
@pytest.mark.parametrize("codec", ["amr_nb", "amr_wb"])
def test_the_requested_mode_reaches_the_encoder(monkeypatch, codec):
    encoder = encoder_of(codec)
    require_encoders(encoder)
    rate = 8000 if codec == "amr_nb" else 16000
    # Magic "#!AMR\n" or "#!AMR-WB\n", then the first frame's header byte holds the mode index in bits 3 to 6.
    header = 6 if codec == "amr_nb" else 9
    real = codecs._run
    encoded = []

    def spying(cmd, data, error):
        done = real(cmd, data, error)
        if "-c:a" in cmd:
            encoded.append(done.stdout)
        return done

    monkeypatch.setattr(codecs, "_run", spying)
    outputs = []
    for index, bitrate in enumerate(AMR_MODES_BPS[codec]):
        outputs.append(roundtrip(chirp(rate, 100, 0.4 * rate, rate), codec, bitrate, rate))
        assert encoded[-1][header - 1 : header] in (b"\n",)
        assert (encoded[-1][header] >> 3) & 0xF == index
    assert not np.array_equal(outputs[0], outputs[-1])


@needs_ffmpeg
def test_a_file_without_an_audio_stream_is_a_decode_error_that_names_it(tmp_path):
    picture = tmp_path / "cover.png"  # soundfile cannot open it, and ffprobe finds a video stream only
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=16x16", "-frames:v", "1", str(picture)],
        check=True,
    )
    with pytest.raises(DecodeError, match=rf"{re.escape(str(picture))}: ffprobe found no audio stream"):
        decode_16k(str(picture), 0.0, 1.0)
