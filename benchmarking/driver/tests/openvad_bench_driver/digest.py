# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import hashlib
import struct

import numpy as np
import soundfile as sf

from openvad_bench_driver.digest import samples_sha256


def test_samples_sha256_is_over_little_endian_float32_samples():
    assert samples_sha256(np.zeros(1, np.float32)) == hashlib.sha256(b"\x00\x00\x00\x00").hexdigest()
    assert (
        samples_sha256(np.array([1.0, -0.5], np.float32)) == hashlib.sha256(struct.pack("<ff", 1.0, -0.5)).hexdigest()
    )


def test_dtype_stride_and_byte_order_do_not_change_the_hash():
    a = np.arange(8, dtype=np.float32) / 8
    assert samples_sha256(a[::2]) == samples_sha256(a[::2].copy())
    assert samples_sha256(a.astype(np.float64)) == samples_sha256(a)
    assert samples_sha256(a.astype(">f4")) == samples_sha256(a)


def test_a_float_wav_round_trip_keeps_the_hash(tmp_path):
    """The hash is over samples, because libsndfile writes a timestamped PEAK chunk into float WAVs."""
    audio = np.random.default_rng(0).uniform(-1, 1, 1000).astype(np.float32)
    sf.write(tmp_path / "a.wav", audio, 16_000, subtype="FLOAT")
    read, rate = sf.read(tmp_path / "a.wav", dtype="float32")
    assert rate == 16_000
    assert samples_sha256(read) == samples_sha256(audio)
