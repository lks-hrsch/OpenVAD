# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The RMS mapping pins the levels the spec names and is monotone. The tolerance is 1e-6, not 1e-9: a float32 0.01 is
0.00999999977648, which maps to 0.4999999951."""

from itertools import pairwise

import numpy as np
import pytest

from openvad_adapter_trivial._rms import EPS, FLOOR_DB, HOP, SPAN_DB, WINDOW, probability


DTYPES = [np.float32, np.float64]


def constant(value: float, dtype) -> np.ndarray:
    return np.full(WINDOW, value, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_minus_sixty_dbfs_is_zero(dtype):
    assert probability(constant(0.001, dtype)) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("dtype", DTYPES)
def test_minus_forty_dbfs_is_half(dtype):
    assert probability(constant(0.01, dtype)) == pytest.approx(0.5, abs=1e-6)


@pytest.mark.parametrize("dtype", DTYPES)
def test_minus_twenty_dbfs_and_louder_are_one(dtype):
    assert probability(constant(0.1, dtype)) == pytest.approx(1.0, abs=1e-6)
    assert probability(constant(1.0, dtype)) == 1.0


@pytest.mark.parametrize("dtype", DTYPES)
def test_silence_is_zero(dtype):
    assert probability(np.zeros(WINDOW, dtype)) == 0.0


@pytest.mark.parametrize("dtype", DTYPES)
def test_the_mapping_is_monotone(dtype):
    amplitudes = np.geomspace(1e-5, 1.0, 20)  # from below the floor to full scale: both clipped ends are covered
    got = [probability(constant(a, dtype)) for a in amplitudes]
    assert all(low <= high for low, high in pairwise(got))
    assert got[0] == 0.0
    assert got[-1] == 1.0


def test_the_constants_are_the_specs():
    assert (WINDOW, HOP, FLOOR_DB, SPAN_DB, EPS) == (320, 160, -60.0, 40.0, 1e-9)
