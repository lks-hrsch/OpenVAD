# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import dataclasses

import pytest

from openvad_bench_driver.protocol import Event, PairError


def test_event_is_a_frozen_value():
    event = Event(emit_sample=640, end_sample=512, prob=0.9)
    assert event == Event(640, 512, 0.9)
    assert hash(event) == hash(Event(640, 512, 0.9))
    with pytest.raises(dataclasses.FrozenInstanceError):
        event.prob = 0.1  # type: ignore[misc]


def test_pair_error_is_a_value_error():
    assert issubclass(PairError, ValueError)
