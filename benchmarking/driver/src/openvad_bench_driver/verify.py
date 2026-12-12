# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Check that an adapter's end_sample is honest, by poisoning the audio after it and by changing the chunk size."""

import argparse
import bisect
import sys
from dataclasses import dataclass, field

import numpy as np

from .protocol import Detector, Event
from .run import load_audio_checked, load_detector, load_manifest, manifest_rate
from .stream import stream_file


CHUNK_SIZES_BY_RATE = {16_000: (512, 320, 97), 8_000: (256, 160, 97)}  # the 8 kHz sizes are halved, plus the odd 97
CHUNK_SIZES = CHUNK_SIZES_BY_RATE[16_000]  # kept: the adapter test templates import it
POISON_AMPLITUDE = 0.9


@dataclass(frozen=True)
class Failure:
    """One failed check of one file at one chunk size."""

    file_index: int
    chunk_samples: int
    check: str  # "chunk-invariance" or "poison"
    end_sample: int | None
    detail: str


@dataclass(frozen=True)
class Report:
    """The number of checks run, the failures among them and the poison checks that proved nothing."""

    checks: int
    failures: list[Failure] = field(default_factory=list)
    inconclusive: int = 0  # poison checks after which no later pair changed: a peek would not have shown either


def poison(audio: np.ndarray, end_sample: int, rng: np.random.Generator) -> np.ndarray:
    """Return a copy of `audio` whose samples from end_sample on are uniform noise of amplitude POISON_AMPLITUDE."""
    out = audio.copy()
    out[end_sample:] = rng.uniform(-POISON_AMPLITUDE, POISON_AMPLITUDE, len(audio) - end_sample).astype(np.float32)
    out.flags.writeable = False  # the adapter gets read-only chunks here too, as in predict
    return out


def _pairs(events: list[Event]) -> list[tuple[int, float]]:
    """Return the (end_sample, prob) pairs of the events."""
    return [(e.end_sample, e.prob) for e in events]


def verify_detector(
    detector: Detector,
    files: list[np.ndarray],
    sample_rate: int,
    chunk_sizes: tuple[int, ...] = CHUNK_SIZES,
    pairs_per_file: int = 5,
    seed: int = 0,
) -> Report:
    """Run both checks on every file at every chunk size and return what failed."""
    checks, failures, inconclusive = 0, [], 0
    for file_index, samples in enumerate(files):
        audio = samples.view()
        audio.flags.writeable = False  # read-only chunks as in predict, without flipping the caller's flag
        rng = np.random.default_rng([seed, file_index])
        runs = {c: stream_file(detector, audio, sample_rate, c, causal=True) for c in chunk_sizes}
        first = chunk_sizes[0]
        for c in chunk_sizes[1:]:
            checks += 1
            a, b = _pairs(runs[first]), _pairs(runs[c])
            if a != b:
                i = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
                failures.append(
                    Failure(
                        file_index,
                        c,
                        "chunk-invariance",
                        None,
                        f"pair {i} differs between chunk {first} and {c}: "
                        f"{a[i] if i < len(a) else None} vs {b[i] if i < len(b) else None}",
                    )
                )
        for c in chunk_sizes:
            events = runs[c]
            ends = [e.end_sample for e in events]
            last = max(ends, default=0)  # a pair with no pair after it can never be conclusive
            candidates = [i for i, end in enumerate(ends) if end < min(len(audio), last)]
            picked = rng.choice(candidates, min(pairs_per_file, len(candidates)), replace=False) if candidates else []
            for i in sorted(int(i) for i in picked):
                end = ends[i]
                k = bisect.bisect_right(ends, end)
                poisoned = stream_file(detector, poison(audio, end, rng), sample_rate, c, causal=True)
                if _pairs(poisoned[:k]) == _pairs(events[:k]) and _pairs(poisoned[k:]) == _pairs(events[k:]):
                    inconclusive += 1  # the detector did not react to the noise at all
                    continue
                checks += 1
                if _pairs(poisoned[:k]) != _pairs(events[:k]):
                    failures.append(
                        Failure(
                            file_index,
                            c,
                            "poison",
                            end,
                            f"the pairs up to end_sample {end} changed when the audio after it was noise",
                        )
                    )
    return Report(checks, failures, inconclusive)


def distinct_probabilities(detector: Detector, audio: np.ndarray, sample_rate: int, chunk_samples: int) -> int:
    """Return the number of distinct `prob` values the detector emits for one file, 0 when it emits no pair."""
    return len({e.prob for e in stream_file(detector, audio, sample_rate, chunk_samples, causal=True)})


def spread(rows: list[dict], count: int) -> list[dict]:
    """Return `count` rows evenly spaced over the sorted manifest, whose head is a single condition."""
    count = min(count, len(rows))
    if count < 2:
        return rows[:count]
    return [rows[round(i * (len(rows) - 1) / (count - 1))] for i in range(count)]


def cmd_verify(args: argparse.Namespace) -> int:
    """Verify `--files` rows spread over the manifest; exit 1 on any failure or when no poison check ran.

    A detector that declares `constant_output` runs the chunk-invariance checks only and must emit one distinct
    probability per file: no later audio can change a pair, so a poison check could only be inconclusive.
    """
    if args.files < 1:
        print(f"error: --files must be at least 1, got {args.files}", file=sys.stderr)
        return 1
    detector = load_detector(args.adapter, args.system, args.weights_dir)
    if not detector.meta()["causal"]:
        print(f"{args.system} is non-causal: nothing to verify")
        return 0
    rate = manifest_rate(args.manifest)
    sizes = CHUNK_SIZES_BY_RATE[rate]
    files = [load_audio_checked(args.cache, row, rate) for row in spread(load_manifest(args.manifest), args.files)]
    constant = detector.meta().get("constant_output") is True
    if constant:
        report = verify_detector(detector, files, rate, sizes, pairs_per_file=0)
    else:
        report = verify_detector(detector, files, rate, sizes)
    for failure in report.failures:
        print(f"FAIL file {failure.file_index} chunk {failure.chunk_samples} {failure.check}: {failure.detail}")
    summary = f"{args.system}: {report.checks} checks, {len(report.failures)} failures"
    print(summary + (f", {report.inconclusive} inconclusive" if report.inconclusive else ""))
    if constant:
        for audio in files:
            n = distinct_probabilities(detector, audio, rate, sizes[0])
            if n != 1:
                print(f"FAIL {args.system} declares constant_output but emitted {n} distinct probabilities")
                return 1
        return 1 if report.failures else 0
    if report.checks <= len(files) * (len(sizes) - 1):  # only the chunk-invariance checks ran
        if report.inconclusive:
            print(f"FAIL every poison check is inconclusive: no pair of {args.system} changed with the noise")
        else:
            print(f"FAIL no poison check ran: no pair of {args.system} ends before the end of its file")
        return 1
    return 1 if report.failures else 0
