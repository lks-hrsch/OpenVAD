# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Fake detectors, fake adapters and a tiny dataset builder for the driver tests; no weights, no real audio."""

import hashlib
import sys
import types
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

from openvad_bench_driver.digest import samples_sha256


def default_meta(**overrides) -> dict:
    """The meta() every fake returns; `overrides` replace single keys."""
    return {
        "system": "fake",
        "version": "1.0",
        "weights_sha256": "none",
        "runtime": "numpy",
        "causal": True,
        "lookahead_ms": 0.0,
        "default_threshold": 0.5,
    } | overrides


class WindowDetector:
    """Buffers audio and emits one pair per `window` samples, like a model with a native call size.

    `extra` samples beyond the window end feed the probability and delay the emission until they are buffered.
    `stamp` sets end_sample: "end" is the window end, "end+extra" the end of the audio really used, "pushed" the
    number of samples pushed when the pair is emitted (a dishonest adapter). `probs` scripts the probabilities
    (default: the mean sample of the audio used, clipped to [0, 1]). `flush_tail` emits the unfinished tail at flush.
    """

    def __init__(self, window=512, extra=0, stamp="end", probs=None, flush_tail=False, meta=None):
        self.window, self.extra, self.stamp, self.probs, self.flush_tail = window, extra, stamp, probs, flush_tail
        self._meta = meta or default_meta()
        self.resets: list[int] = []  # the sample_rate of every reset
        self.pushes = 0

    def reset(self, sample_rate):
        self.resets.append(sample_rate)
        self.buf = np.zeros(0, np.float32)
        self.done = 0  # windows emitted in this file

    def _prob(self, lo, hi):
        if self.probs is not None:
            return self.probs[self.done]
        return float(np.clip(self.buf[lo:hi].astype(np.float64).mean(), 0.0, 1.0))

    def push(self, chunk):
        self.pushes += 1
        self.buf = np.concatenate([self.buf, chunk])
        pairs = []
        while (self.done + 1) * self.window + self.extra <= len(self.buf):
            end = (self.done + 1) * self.window
            prob = self._prob(self.done * self.window, end + self.extra)
            stamped = {"end": end, "end+extra": end + self.extra, "pushed": len(self.buf)}[self.stamp]
            pairs.append((stamped, prob))
            self.done += 1
        return pairs

    def flush(self):
        if self.flush_tail and len(self.buf) > self.done * self.window:
            return [(len(self.buf), self._prob(self.done * self.window, len(self.buf)))]
        return []

    def meta(self):
        return self._meta


class ConstantDetector(WindowDetector):
    """One pair per 512 samples whose probability ignores the audio: `prob`, or a tuple of them cycled per pair.

    `declared` puts constant_output in meta(). `chunk_bug` drops every pair of a 97-sample push, so that chunk size
    emits a different number of pairs than the others.
    """

    def __init__(self, prob, declared=True, chunk_bug=False):
        super().__init__(512, meta=default_meta(**({"constant_output": True} if declared else {})))
        self.cycle = prob if isinstance(prob, tuple) else (prob,)
        self.chunk_bug = chunk_bug

    def _prob(self, lo, hi):
        return self.cycle[self.done % len(self.cycle)]

    def push(self, chunk):
        pairs = super().push(chunk)
        return [] if self.chunk_bug and len(chunk) == 97 else pairs


class ScriptedDetector:
    """Returns `script[i]` from the i-th push of a file and `flush_pairs` from flush: for PairError cases."""

    def __init__(self, script, flush_pairs=(), meta=None):
        self.script, self.flush_pairs, self._meta = script, list(flush_pairs), meta or default_meta()
        self.push_sizes: list[int] = []

    def reset(self, sample_rate):
        self.i = 0
        self.push_sizes = []

    def push(self, chunk):
        self.push_sizes.append(len(chunk))
        pairs = self.script[self.i] if self.i < len(self.script) else []
        self.i += 1
        return list(pairs)

    def flush(self):
        return list(self.flush_pairs)

    def meta(self):
        return self._meta


class BoomError(Exception):
    """Raised by LagDetector to stop a run in the middle."""


class LagDetector:
    """One pair per push, 0.5 probability, end_sample trailing the pushed samples by lag = 32 * round(10 * audio[0]).

    The lag comes from the audio, so a file has the same lag in every process and order. `fail_on_reset` raises
    BoomError on that (1-based) reset.
    """

    def __init__(self, fail_on_reset=None):
        self.fail_on_reset, self.n_resets, self.total = fail_on_reset, 0, 0
        self.lag = 0

    def reset(self, sample_rate):
        self.n_resets += 1
        if self.n_resets == self.fail_on_reset:
            raise BoomError
        self.total, self.lag = 0, None

    def push(self, chunk):
        if self.lag is None:
            self.lag = 32 * round(10 * float(chunk[0]))
        self.total += len(chunk)
        return [(max(self.total - self.lag, 0), 0.5)]

    def flush(self):
        return []

    def meta(self):
        return default_meta()


def install_adapter(monkeypatch, name, detector, systems=None, fetch=None) -> types.SimpleNamespace:
    """Register an in-memory adapter module `name` whose make_detector returns `detector`; no sys.path needed."""
    module = types.SimpleNamespace(
        SYSTEMS=systems or {"fake": {}},
        make_detector=lambda weights_dir, **variant: detector,
        fetch=fetch or (lambda weights_dir: None),
    )
    monkeypatch.setitem(sys.modules, name, module)
    return module


class Dataset(NamedTuple):
    manifest: Path
    cache: Path
    rows: list[dict]


def make_dataset(
    root: Path, specs: list[tuple[str, int, int, float]], dataset: str = "toy", sample_rate: int = 16_000
) -> Dataset:
    """Write a float32 WAV per spec (file_id, n_samples, n_frames, level) and a manifest.parquet in spec order.

    The WAVs have `sample_rate`; the manifest carries it as `sample_rate` metadata unless it is 16 000 (no key).
    """
    cache = root / "cache"
    (cache / dataset).mkdir(parents=True, exist_ok=True)
    rows = []
    for file_id, n_samples, n_frames, level in specs:
        audio = np.full(n_samples, level, np.float32)
        path = f"{dataset}/{hashlib.sha256(file_id.encode()).hexdigest()[:16]}.wav"
        sf.write(cache / path, audio, sample_rate, subtype="FLOAT")
        rows.append(
            {
                "file_id": file_id,
                "path": path,
                "n_samples": n_samples,
                "n_frames": n_frames,
                "sha256": samples_sha256(audio),
            }
        )
    schema = pa.schema(
        [
            ("file_id", pa.string()),
            ("path", pa.string()),
            ("n_samples", pa.int64()),
            ("n_frames", pa.int32()),
            ("sha256", pa.string()),
        ]
    )
    if sample_rate != 16_000:
        schema = schema.with_metadata({"sample_rate": str(sample_rate)})
    manifest = root / "manifest.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), manifest)
    return Dataset(manifest, cache, rows)


def scripted_clock(passes: list[list[int]]):
    """A stand-in for time.perf_counter_ns: every timed call reads it twice; call j of pass i lasts passes[i][j] ns."""
    values, t = [], 1_000
    for durations in passes:
        for d in durations:
            values += [t, t + d]
            t += d + 7
    it = iter(values)
    return lambda: next(it)


def cli_argv(command: str, **flags) -> list[str]:
    """Build an argv: cli_argv("fetch", weights_dir=p) is ["fetch", "--weights-dir", str(p)]; None drops the flag."""
    argv = [command]
    for name, value in flags.items():
        if value is not None:
            argv += ["--" + name.replace("_", "-"), str(value)]
    return argv
