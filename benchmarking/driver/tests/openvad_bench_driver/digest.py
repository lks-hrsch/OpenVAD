# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import hashlib
import struct

import numpy as np
import pytest
import soundfile as sf

from openvad_bench_driver.digest import file_sha256, samples_sha256, source_digest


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


def test_source_digest_hashes_sorted_relative_paths_and_bytes(tmp_path):
    root = tmp_path / "adapter"
    (root / "src" / "pkg").mkdir(parents=True)
    (root / "src" / "pkg" / "b.py").write_bytes(b"B")
    (root / "src" / "pkg" / "a.py").write_bytes(b"A")
    (root / "src" / "pkg" / "notes.txt").write_bytes(b"ignored")
    (root / "src" / "pkg" / "__pycache__").mkdir()
    (root / "src" / "pkg" / "__pycache__" / "a.cpython-312.pyc").write_bytes(b"ignored")
    (root / "README.md").write_bytes(b"ignored")
    (root / "system.toml").write_bytes(b"T")
    expected = hashlib.sha256(b"src/pkg/a.py\0Asrc/pkg/b.py\0Bsystem.toml\0T").hexdigest()
    assert source_digest(root) == expected


def test_source_digest_sorts_whole_path_strings_and_works_without_system_toml(tmp_path):
    root = tmp_path / "driver"
    for rel in ("src/p/x.py", "src/p-a/x.py"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(rel.encode())
    # "src/p-a/x.py" sorts before "src/p/x.py" as a string ('-' < '/'), though ("p",) < ("p-a",) as path parts
    expected = hashlib.sha256(b"src/p-a/x.py\0src/p-a/x.py" + b"src/p/x.py\0src/p/x.py").hexdigest()
    assert source_digest(root) == expected


def test_source_digest_changes_with_content_name_or_system_toml_but_not_with_other_files(tmp_path):
    root = tmp_path / "adapter"
    (root / "src").mkdir(parents=True)
    (root / "src" / "a.py").write_bytes(b"A")
    (root / "system.toml").write_bytes(b"T")
    base = source_digest(root)
    (root / "src" / "data.json").write_bytes(b"{}")
    (root / "README.md").write_bytes(b"x")
    assert source_digest(root) == base
    (root / "system.toml").write_bytes(b"T2")
    assert source_digest(root) != base
    (root / "system.toml").write_bytes(b"T")
    (root / "src" / "a.py").write_bytes(b"A2")
    assert source_digest(root) != base
    (root / "src" / "a.py").write_bytes(b"A")
    (root / "src" / "a.py").rename(root / "src" / "b.py")
    assert source_digest(root) != base


def test_source_digest_is_the_same_in_another_directory(tmp_path):
    for name in ("one", "two"):
        (tmp_path / name / "src").mkdir(parents=True)
        (tmp_path / name / "src" / "a.py").write_bytes(b"A")
    assert source_digest(tmp_path / "one") == source_digest(tmp_path / "two")


def test_source_digest_of_a_directory_without_src_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="src"):
        source_digest(tmp_path)


def test_file_sha256_is_the_hash_of_the_file_bytes(tmp_path):
    data = np.random.default_rng(0).bytes((1 << 20) + 5)  # more than one read block
    (tmp_path / "f.bin").write_bytes(data)
    assert file_sha256(tmp_path / "f.bin") == hashlib.sha256(data).hexdigest()
