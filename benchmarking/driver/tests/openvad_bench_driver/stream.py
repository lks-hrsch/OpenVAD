# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import hashlib

import numpy as np
import pytest

from driver_support import ScriptedDetector, WindowDetector
from openvad_bench_driver.protocol import Event, PairError
from openvad_bench_driver.stream import chunk_bounds, chunk_digest, stream_file


SR = 16_000


def test_chunk_bounds_cover_the_file_with_a_short_last_chunk():
    assert chunk_bounds(1300, 512) == [(0, 512), (512, 512), (1024, 276)]
    assert chunk_bounds(0, 512) == []
    assert chunk_bounds(512, 512) == [(0, 512)]
    assert chunk_bounds(1, 512) == [(0, 1)]
    assert chunk_bounds(200, 97) == [(0, 97), (97, 97), (194, 6)]


@pytest.mark.parametrize(("n_samples", "chunk_samples"), [(100, 0), (100, -1), (-1, 512)])
def test_chunk_bounds_reject_impossible_sizes(n_samples, chunk_samples):
    with pytest.raises(ValueError, match="must"):
        chunk_bounds(n_samples, chunk_samples)


def test_chunk_digest_is_defined_by_its_bytes():
    assert chunk_digest("ab", [(0, 512), (512, 276)]) == hashlib.sha256(b"ab\n0,512\n512,276\n").hexdigest()


def test_chunk_digest_changes_with_audio_or_chunking():
    bounds = chunk_bounds(1300, 512)
    base = chunk_digest("a" * 64, bounds)
    assert chunk_digest("a" * 64, chunk_bounds(1300, 512)) == base
    assert chunk_digest("b" * 64, bounds) != base
    assert chunk_digest("a" * 64, chunk_bounds(1300, 320)) != base


def test_stream_stamps_emit_sample():
    detector = WindowDetector(window=512)
    events = stream_file(detector, np.zeros(1600, np.float32), SR, 160, causal=True)
    assert [(e.emit_sample, e.end_sample) for e in events] == [(640, 512), (1120, 1024), (1600, 1536)]
    events = stream_file(detector, np.zeros(1600, np.float32), SR, 512, causal=True)
    assert [(e.emit_sample, e.end_sample) for e in events] == [(512, 512), (1024, 1024), (1536, 1536)]


def test_stream_pushes_the_chunks_of_chunk_bounds():
    detector = ScriptedDetector([])
    stream_file(detector, np.zeros(1300, np.float32), SR, 512, causal=True)
    assert detector.push_sizes == [512, 512, 276]


def test_stream_resets_per_file():
    detector = WindowDetector(window=512)
    audio = np.full(1600, 0.25, np.float32)
    first = stream_file(detector, audio, SR, 160, causal=True)
    second = stream_file(detector, audio, SR, 160, causal=True)
    assert first == second
    assert detector.resets == [SR, SR]


def test_short_file_emits_only_at_flush():
    """Review Focus: a file shorter than the native window gives its only pair at flush."""
    detector = WindowDetector(window=512, flush_tail=True)
    events = stream_file(detector, np.full(100, 0.8, np.float32), SR, 160, causal=True)
    assert len(events) == 1
    assert (events[0].emit_sample, events[0].end_sample) == (100, 100)
    assert events[0].prob == pytest.approx(0.8, abs=1e-6)


def test_short_file_without_any_pair_gives_no_events():
    assert stream_file(WindowDetector(window=512), np.zeros(100, np.float32), SR, 160, causal=True) == []


def test_empty_file_pushes_nothing_and_still_resets_and_flushes():
    detector = WindowDetector(window=512)
    assert stream_file(detector, np.zeros(0, np.float32), SR, 512, causal=True) == []
    assert detector.pushes == 0
    assert detector.resets == [SR]
    assert stream_file(detector, np.zeros(0, np.float32), SR, None, causal=False) == []
    assert detector.pushes == 0


def test_non_causal_gets_one_push_stamped_with_the_file_length():
    detector = ScriptedDetector([[(300, 0.5), (900, 0.6)]], flush_pairs=[(1300, 0.7)])
    events = stream_file(detector, np.zeros(1300, np.float32), SR, None, causal=False)
    assert detector.push_sizes == [1300]
    assert events == [Event(1300, 300, 0.5), Event(1300, 900, 0.6), Event(1300, 1300, 0.7)]
    stream_file(detector, np.zeros(1300, np.float32), SR, 512, causal=False)  # the chunk size is ignored
    assert detector.push_sizes == [1300]


def test_non_causal_pair_end_is_not_bounded_by_the_file():
    """Without a causal claim only the order and range of the pair are checked, not end_sample <= emit_sample."""
    detector = ScriptedDetector([[(1301, 0.5)]])
    assert stream_file(detector, np.zeros(1300, np.float32), SR, None, causal=False) == [Event(1300, 1301, 0.5)]


def test_causal_run_needs_a_chunk_size():
    with pytest.raises(ValueError, match="chunk_samples"):
        stream_file(ScriptedDetector([]), np.zeros(10, np.float32), SR, None, causal=True)


def test_numpy_scalars_become_python_numbers():
    detector = ScriptedDetector([[(np.int64(512), np.float32(0.5))]])
    (event,) = stream_file(detector, np.zeros(512, np.float32), SR, 512, causal=True)
    assert event == Event(512, 512, 0.5)
    assert type(event.end_sample) is int
    assert type(event.prob) is float


def test_boundary_probabilities_and_equal_end_samples_are_valid():
    detector = ScriptedDetector([[(100, 0.0), (100, 1.0)], [(100, 0.5)]])
    events = stream_file(detector, np.zeros(1000, np.float32), SR, 512, causal=True)
    assert [e.prob for e in events] == [0.0, 1.0, 0.5]


class Unconvertible:
    """Like a torch scalar that requires grad: turning it into an array raises RuntimeError."""

    def __array__(self, dtype=None, copy=None):
        raise RuntimeError("cannot convert")


@pytest.mark.parametrize(
    ("pair", "message"),
    [
        ((512, float("nan")), r"prob nan at end_sample 512 is not a finite number in \[0, 1\]"),
        ((512, float("inf")), "not a finite number"),
        ((512, -0.01), "not a finite number"),
        ((512, 1.0000001), "not a finite number"),
        ((512.0, 0.5), "end_sample 512.0 is not an integer"),
        ((True, 0.5), "not an integer"),
        ((-1, 0.5), "end_sample -1 is before the previous end_sample 0"),
        ((512, None), "prob None at end_sample 512 is not a finite number"),
        ((512, "0.5"), "prob '0.5' at end_sample 512 is not a finite number"),
        ((512, True), "prob True at end_sample 512 is not a finite number"),
        ((512, np.True_), "not a finite number"),
        ((512, np.array([0.5], np.float32)), "not a finite number"),
        ((512, 10**400), "not a finite number"),
        ((512, b"0.5"), "prob b'0.5' at end_sample 512 is not a finite number"),
        ((512, np.array(True)), "not a finite number"),
        ((512, Unconvertible()), "not a finite number"),
        ((512, 0.5, 1), r"is not an \(end_sample, prob\) pair"),
        (512, r"512 is not an \(end_sample, prob\) pair"),
    ],
)
def test_a_bad_single_pair_raises(pair, message):
    with pytest.raises(PairError, match=message):
        stream_file(ScriptedDetector([[pair]]), np.zeros(1000, np.float32), SR, 512, causal=True)


def test_end_sample_must_not_decrease_across_pushes():
    detector = ScriptedDetector([[(512, 0.5)], [(256, 0.5)]])
    with pytest.raises(PairError, match="end_sample 256 is before the previous end_sample 512"):
        stream_file(detector, np.zeros(1000, np.float32), SR, 512, causal=True)


def test_end_sample_must_not_decrease_between_push_and_flush():
    detector = ScriptedDetector([[(512, 0.5)]], flush_pairs=[(400, 0.5)])
    with pytest.raises(PairError, match="before the previous end_sample 512"):
        stream_file(detector, np.zeros(1000, np.float32), SR, 512, causal=True)


def test_causal_pair_cannot_end_after_it_was_emitted():
    """A pair that needs audio not yet pushed: the detector peeks, or stamps end_sample too late."""
    detector = ScriptedDetector([[(200, 0.5)]])
    with pytest.raises(PairError, match="end_sample 200 is past emit_sample 160"):
        stream_file(detector, np.zeros(1000, np.float32), SR, 160, causal=True)


def test_causal_flush_pair_cannot_end_after_the_file():
    detector = ScriptedDetector([], flush_pairs=[(1001, 0.5)])
    with pytest.raises(PairError, match="past emit_sample 1000"):
        stream_file(detector, np.zeros(1000, np.float32), SR, 512, causal=True)
