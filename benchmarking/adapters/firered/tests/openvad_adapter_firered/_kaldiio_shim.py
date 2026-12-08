# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The kaldiio stand-in reads the one matrix FireRedVAD needs and refuses anything else."""

import sys

import numpy as np
import pytest

from openvad_adapter_firered import _kaldiio_shim as shim


def ark(rows: int = 2, cols: int = 81, tag: bytes = b"DM ") -> bytes:
    """A Kaldi binary matrix file as `cmvn.ark` is written."""
    values = np.arange(rows * cols, dtype="<f8") / 7
    return b"\0B" + tag + b"\4" + rows.to_bytes(4, "little") + b"\4" + cols.to_bytes(4, "little") + values.tobytes()


def test_reads_the_double_matrix(tmp_path):
    (tmp_path / "cmvn.ark").write_bytes(ark())
    got = shim.load_mat(str(tmp_path / "cmvn.ark"))
    assert got.dtype == np.float64
    assert np.array_equal(got, np.arange(162).reshape(2, 81) / 7)


@pytest.mark.parametrize(
    "data",
    [ark(tag=b"FM "), ark(rows=3), ark(cols=80), ark()[:-1], ark() + b"\0", b""],
    ids=["float-matrix", "three-rows", "80-cols", "truncated", "trailing-byte", "empty"],
)
def test_refuses_anything_else(tmp_path, data):
    (tmp_path / "cmvn.ark").write_bytes(data)
    with pytest.raises(ValueError, match=r"cmvn\.ark"):
        shim.load_mat(str(tmp_path / "cmvn.ark"))


def test_fireredvad_gets_the_shim_as_kaldiio():
    from fireredvad.core import audio_feat

    assert audio_feat.kaldiio is sys.modules["kaldiio"]
    assert audio_feat.kaldiio.load_mat is shim.load_mat
