# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Shared driver for the benchmark adapters: detector protocol, chunk loop, causal hold and the runner."""

from .digest import samples_sha256, source_digest
from .hold import buffering_delay, hold
from .machine import machine_record, pin, single_thread_env
from .protocol import Detector, Event, Pair, PairError
from .run import predict
from .stream import chunk_bounds, chunk_digest, stream_file


__all__ = [
    "Detector",
    "Event",
    "Pair",
    "PairError",
    "buffering_delay",
    "chunk_bounds",
    "chunk_digest",
    "hold",
    "machine_record",
    "pin",
    "predict",
    "samples_sha256",
    "single_thread_env",
    "source_digest",
    "stream_file",
]
