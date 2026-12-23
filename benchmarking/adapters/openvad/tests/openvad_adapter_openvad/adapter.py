# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The five standard checks of every adapter. Copied from benchmarking/adapters/_template; edit nothing per adapter.

Weights are read from $OPENVAD_DATA_DIR/models/<adapter directory> (default: the repository's data/); an adapter that
needs weights skips every test that builds a detector until `just bench-fetch` has put them there. With
OPENVAD_ADAPTER_REQUIRE_WEIGHTS set (`just check-adapters` does) a missing weights directory fails them instead.
"""

import bisect
import json
import os
import re
import time
import tomllib
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
from openvad_bench_driver import Event, chunk_bounds, stream_file
from openvad_bench_driver.run import REQUIRED_META
from openvad_bench_driver.timing import CPU_WALL_LIMIT
from openvad_bench_driver.verify import CHUNK_SIZES_BY_RATE


ROOT = Path(__file__).resolve().parents[2]  # the adapter directory
TEXT = (ROOT / "system.toml").read_text()
SPEC = tomllib.loads(TEXT)
MODULE = import_module(SPEC["module"])
ROWS = [row["name"] for row in SPEC["row"]]
ROW_SPEC = {row["name"]: row for row in SPEC["row"]}
CAUSAL = SPEC["causal"]
RATE = {row["name"]: row["variant"].get("rate", 16_000) for row in SPEC["row"]}  # what each row is fed
CPU_SLACK_SECONDS = 0.01  # clock noise on streams this short, on top of the driver's CPU_WALL_LIMIT
KEYS = [
    *("upstream", "pin", "version", "code_licence", "weights_licence", "weights_sha256", "needs_weights"),
    *("causal", "binary", "lookahead_ms", "lookahead_source", "default_threshold", "default_threshold_source"),
    *("peak_rss_mb", "module"),
]


def weights_dir() -> Path:
    data = Path(os.environ.get("OPENVAD_DATA_DIR") or ROOT.parents[2] / "data")
    return data / "models" / ROOT.name


def detector(row: str):
    if SPEC["needs_weights"] and not weights_dir().is_dir():
        message = f"no weights in {weights_dir()}: run `just bench-fetch {row}`"
        if os.environ.get("OPENVAD_ADAPTER_REQUIRE_WEIGHTS"):
            pytest.fail(message)
        pytest.skip(message)
    return MODULE.make_detector(weights_dir(), **MODULE.SYSTEMS[row])


def audio(rate: int, seed: int = 0) -> np.ndarray:
    """Noise, then a loud harmonic burst with a 4 Hz envelope, then noise; not speech, but every window is exercised."""
    rng = np.random.default_rng(seed)
    n = 52_345 * rate // 16_000
    t = np.arange(n) / rate
    x = 0.01 * rng.standard_normal(n)
    voiced = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 12)) * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t))
    burst = (t > 0.8) & (t < 2.4)
    x[burst] += 0.15 * voiced[burst]
    return x.astype(np.float32)


def stream(det, x: np.ndarray, rate: int, chunk: int | None) -> list[Event]:
    """The driver's own loop over a read-only copy of x (chunk None: the whole file at once), as its events."""
    source = x.copy()
    source.flags.writeable = False
    events = stream_file(det, source, rate, chunk, CAUSAL)
    # torch.from_numpy only warns on a read-only array and writes through it
    assert np.array_equal(source, x), "the adapter wrote into a chunk"
    return events


def pairs(events: list[Event]) -> list[tuple[int, float]]:
    return [(e.end_sample, e.prob) for e in events]


def pushed(det, x: np.ndarray, rate: int, chunk: int) -> list[Event]:
    """What push() returned for the chunks of x, stamped as the driver stamps them, without flush(): what a consumer has
    seen when the stream is cut. No validation here; the other tests do that."""
    source = x.copy()
    source.flags.writeable = False
    det.reset(rate)
    return [
        Event(offset + length, end, prob)
        for offset, length in chunk_bounds(len(source), chunk)
        for end, prob in det.push(source[offset : offset + length])
    ]


@contextmanager
def calling_thread_only():
    """The driver's timing rule over the streams of one test: the CPU time is spent on the calling thread."""
    thread, process = time.thread_time(), time.process_time()  # the thread clock first and last, as in the driver
    yield
    process, thread = time.process_time() - process, time.thread_time() - thread
    assert process <= CPU_WALL_LIMIT * thread + CPU_SLACK_SECONDS, (
        f"{process:.3f} s of CPU, {thread:.3f} s of it on the calling thread. Run inference on the calling thread "
        "(ONNX Runtime intra_op_num_threads = 1, torch.set_num_threads(1)) and export the single-thread variables of "
        "README.md before pytest starts (a NumPy BLAS pool cannot be capped after import)."
    )


def test_system_toml_is_complete_and_matches_the_module():
    template = ROOT.parent / "_template" / "test_adapter.py.tmpl"
    assert Path(__file__).read_bytes() == template.read_bytes(), f"this file differs from {template}: copy it again"
    assert "TODO" not in TEXT
    assert "TODO" not in (ROOT / "README.md").read_text()
    assert [key for key in KEYS if key not in SPEC] == []
    assert type(SPEC["peak_rss_mb"]) is int, "peak_rss_mb is an integer, as measure_rss.sh prints it"
    assert SPEC["peak_rss_mb"] > 0, "red until measured: run benchmarking/adapters/_template/measure_rss.sh"
    for sha in (SPEC["weights_sha256"], *(row["weights_sha256"] for row in SPEC["row"] if "weights_sha256" in row)):
        assert sha == "none" or re.fullmatch("[0-9a-f]{64}", sha)
        assert (sha == "none") == (not SPEC["needs_weights"])
    assert MODULE.__name__ == SPEC["module"]
    assert {row["name"]: row["variant"] for row in SPEC["row"]} == MODULE.SYSTEMS


@pytest.mark.parametrize("row", ROWS)
def test_meta_matches_system_toml(row):
    meta = detector(row).meta()
    json.dumps(meta)
    assert [key for key in REQUIRED_META if key not in meta] == []
    assert meta["system"] == row
    for key in ("version", "causal", "default_threshold"):
        assert meta[key] == SPEC[key], key
    own = SPEC | ROW_SPEC[row]  # a row may set its own weights_sha256 and lookahead_ms
    assert meta["weights_sha256"] == own["weights_sha256"], "weights_sha256"
    assert meta["lookahead_ms"] == pytest.approx(own["lookahead_ms"])


@pytest.mark.parametrize("row", ROWS)
def test_pairs_are_valid_and_do_not_depend_on_the_chunking(row):
    det, rate = detector(row), RATE[row]
    x = audio(rate)
    chunks = CHUNK_SIZES_BY_RATE[rate] if CAUSAL else (None,)  # a non-causal system gets the whole file in one push
    with calling_thread_only():
        runs = [pairs(stream(det, x, rate, chunk)) for chunk in chunks]
        # other audio, so that what reset() misses is not a fresh state
        stream(det, 2 * audio(rate, seed=1), rate, chunks[0])
        again = pairs(stream(det, x, rate, chunks[0]))
    first = runs[0]
    assert first, "no pairs"
    assert first[0][0] > 0
    assert first[-1][0] <= len(x)
    assert len({prob for _, prob in first}) > 1 or det.meta().get("constant_output") is True, (
        "every probability is the same; a system whose output is constant declares meta()['constant_output'] = True"
    )
    for chunk, got in zip(chunks, runs, strict=True):
        assert got == first, f"chunk {chunk} differs"
    assert again == first, "reset does not restore the initial state"


@pytest.mark.skipif(not CAUSAL, reason="the end-sample test is for causal systems")
@pytest.mark.parametrize("row", ROWS)
def test_nothing_after_end_sample_changes_a_pair(row):
    det, rate = detector(row), RATE[row]
    x, chunk = audio(rate), CHUNK_SIZES_BY_RATE[rate][0]
    with calling_thread_only():
        base = pairs(stream(det, x, rate, chunk))
        ends = [end for end, _ in base]
        early = [i for i, end in enumerate(ends) if end < len(x)]
        assert len(early) >= 6, f"only {len(early)} pairs end before the file does; the end-sample test needs 6"
        rng = np.random.default_rng(1)
        for index in sorted(int(i) for i in rng.choice(early, 6, replace=False)):
            end = ends[index]
            poisoned = x.copy()
            poisoned[end:] = rng.uniform(-0.9, 0.9, len(x) - end).astype(np.float32)
            count = bisect.bisect_right(ends, end)
            got = pairs(stream(det, poisoned, rate, chunk))[:count]
            assert got == base[:count], f"the pair ending at {end} used later audio"


@pytest.mark.skipif(not CAUSAL, reason="a non-causal system sees the whole file")
@pytest.mark.parametrize("row", ROWS)
def test_a_cut_file_emits_the_pairs_of_the_whole_file(row):
    det, rate = detector(row), RATE[row]
    x = audio(rate)
    cuts = sorted(int(t) for t in np.random.default_rng(2).integers(len(x) // 4, len(x), size=4))
    for chunk in CHUNK_SIZES_BY_RATE[rate]:
        whole = {e.end_sample: e.prob for e in stream(det, x, rate, chunk)}
        for t in cuts:
            got = pushed(det, x[:t], rate, chunk)
            assert got, f"chunk {chunk}: no pair from push before the cut at {t}"
            for e in got:
                assert e.emit_sample <= t
                assert whole.get(e.end_sample) == e.prob, (
                    f"chunk {chunk}, cut {t}: the pair ending at {e.end_sample} changed"
                )
