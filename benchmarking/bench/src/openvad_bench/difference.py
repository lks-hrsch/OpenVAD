# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The difference between pairs of systems over a group of benchmarks, with a paired 95% bootstrap interval.

The difference is the mean over the pairs (one per training seed) of the mean over the benchmarks, each benchmark
counting the same. A resample draws the units of the whole group once, by name, so a unit is drawn for both systems
and for every benchmark that holds it, and then draws the pairs. Drawing n pairs from n shows only (n - 1) / n of the
variance between seeds, so with three seeds the interval is somewhat too narrow: read the difference of every pair too.
"""

import argparse
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
import polars as pl

from openvad_bench import bootstrap, metrics, schedule, score, thresholds
from openvad_bench.datasets import SCORED_DATASETS, family
from openvad_bench.paths import prepared_dir
from openvad_bench.systems import Row


METRICS = ("F1 at the threshold", "F1 at 0.5", "AUC")


@dataclass(frozen=True)
class Benchmark:
    dataset: str
    source: str | None = None  # None: the files of every source
    without: bool = False  # the files of every source but `source`

    def __str__(self) -> str:
        return self.dataset if self.source is None else f"{self.dataset}:{'-' if self.without else ''}{self.source}"

    def files(self, manifest: pl.DataFrame) -> np.ndarray:
        """Whether each file of the manifest belongs to the benchmark."""
        if self.source is None:
            return np.ones(manifest.height, dtype=bool)
        of_source = (manifest["source"] == self.source).to_numpy()
        if not of_source.any():
            has = ", ".join(sorted(manifest["source"].unique()))
            raise SystemExit(f"{self.dataset}: no source {self.source!r}, it has {has}")
        return ~of_source if self.without else of_source


def parse_benchmark(text: str) -> Benchmark:
    """`DATASET`, `DATASET:SOURCE` or `DATASET:-SOURCE`."""
    dataset, _, source = text.partition(":")
    if dataset not in SCORED_DATASETS:
        raise argparse.ArgumentTypeError(f"unknown dataset {dataset!r}, expected one of {', '.join(SCORED_DATASETS)}")
    return Benchmark(dataset, source.removeprefix("-") or None, source.startswith("-"))


@dataclass(frozen=True)
class Difference:
    metric: str
    point: float
    low: float
    high: float
    per_pair: tuple[float, ...]


def _resampled(
    counts: np.ndarray, multiplicity: np.ndarray, statistic: Callable[[np.ndarray], float], point: float
) -> np.ndarray:
    """`point`, then the statistic of every resample, shifted by the error of the bins as in `bootstrap.bootstrap`."""
    drawn = np.array([statistic(summed) for summed in multiplicity @ counts])
    return np.concatenate([[point], drawn + (point - statistic(counts.sum(axis=0)))])


def _values(
    scores: np.ndarray,
    labels: np.ndarray,
    unit: np.ndarray,
    multiplicity: np.ndarray,
    threshold: float,
    *,
    binary: bool,
) -> np.ndarray:
    """One row per entry of METRICS: the exact value, then that of every resample."""
    n_units = multiplicity.shape[1]
    rows = []
    for at in (threshold, 0.5):
        cells = bootstrap.unit_confusions(unit, scores, labels, at, n_units)
        point = metrics.f1(metrics.confusion(scores, labels, at))
        rows.append(_resampled(cells, multiplicity, lambda v: metrics.f1(metrics.Confusion.from_vector(v)), point))
    if binary:  # a 0/1 output has no ranking
        rows.append(np.full(1 + len(multiplicity), np.nan))
    else:
        hists = bootstrap.unit_hists(unit, scores, labels, n_units)
        area = metrics.auc(scores, labels)
        rows.append(
            _resampled(hists, multiplicity, lambda v: metrics.auc_from_counts(*bootstrap.hist_roc_counts(v)), area)
        )
    return np.stack(rows)


def threshold_of(row: Row, entries: Sequence[thresholds.Entry], dataset: str) -> float:
    """The threshold of the row's strata tables on `dataset`."""
    threshold = thresholds.settings_for(entries, row, dataset)[0].threshold
    return row.default_threshold if threshold is None else threshold


def compare(
    pairs: Sequence[tuple[Row, Row]],
    benchmarks: Sequence[Benchmark],
    *,
    entries: Sequence[thresholds.Entry] = (),
    chunk_samples: int = 512,
    drop: bool = False,
    resamples: int = bootstrap.RESAMPLES,
) -> list[Difference]:
    """One difference (first minus second system of the pairs) per entry of METRICS, from the finished runs.

    With `drop`, a system's value on a condition dataset is first reduced by its value on the dataset it was made from,
    so a positive difference means that the first system loses less.
    """
    for benchmark in benchmarks if drop else ():
        if family(benchmark.dataset) == benchmark.dataset:
            raise SystemExit(f"{benchmark} is not a condition of another dataset, so nothing can be lost")
    bases = {b: replace(b, dataset=family(b.dataset)) for b in benchmarks} if drop else {}
    needed = list(dict.fromkeys([*benchmarks, *bases.values()]))
    datasets = list(dict.fromkeys(benchmark.dataset for benchmark in needed))
    rows = {row.name: row for pair in pairs for row in pair}

    jobs = {
        (job.row.name, job.dataset): job for job in schedule.plan_jobs(list(rows.values()), datasets, [chunk_samples])
    }
    missing = [
        jobs[key].label if key in jobs else ":".join(key)
        for key in ((name, dataset) for name in rows for dataset in datasets)
        if key not in jobs or not jobs[key].finished
    ]
    if missing:
        raise SystemExit(f"no finished run of {', '.join(missing)}")

    names = []
    for benchmark in needed:
        manifest = pl.read_parquet(prepared_dir(benchmark.dataset) / "manifest.parquet")
        names.append(np.unique(manifest["unit"].to_numpy()[benchmark.files(manifest)]))
        if len(names[-1]) < 2:
            raise SystemExit(f"{benchmark} has fewer than two units, so it has no interval")
    units = np.unique(np.concatenate(names))
    rng = np.random.default_rng(bootstrap.SEED)
    n = len(units)
    multiplicity = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(resamples)]).astype(float)
    picked = rng.integers(0, len(pairs), (resamples, len(pairs)))

    values: dict[tuple[str, Benchmark], np.ndarray] = {}
    for dataset in datasets:
        prepared = score.load_prepared(dataset)
        unit = np.searchsorted(units, prepared.manifest["unit"].to_numpy())  # right for the benchmark's files only
        frames = {b: b.files(prepared.manifest)[prepared.frame_file] for b in needed if b.dataset == dataset}
        for name, row in rows.items():
            scores = score.read_scores(jobs[name, dataset].out_dir, prepared)
            for benchmark, where in frames.items():
                values[name, benchmark] = _values(
                    scores[where], prepared.label[where], unit[prepared.frame_file[where]], multiplicity,
                    threshold_of(row, entries, dataset), binary=row.binary,
                )  # fmt: skip
    group = {
        name: np.mean([values[name, b] - (values[name, bases[b]] if drop else 0.0) for b in benchmarks], axis=0)
        for name in rows
    }

    per_pair = np.stack([group[first.name] - group[second.name] for first, second in pairs])
    found = []
    for i, metric in enumerate(METRICS):
        drawn = per_pair[picked, i, 1 + np.arange(resamples)[:, None]].mean(axis=1)
        finite = drawn[np.isfinite(drawn)]
        low, high = np.percentile(finite, [2.5, 97.5]) if finite.size else (np.nan, np.nan)
        points = per_pair[:, i, 0]
        found.append(Difference(metric, float(points.mean()), float(low), float(high), tuple(points.tolist())))
    return found


def render(differences: Sequence[Difference], pairs: Sequence[tuple[Row, Row]]) -> str:
    def cell(value: float) -> str:
        return f"{value:+.4f}" if math.isfinite(value) else "n/a"

    lines = [
        " | ".join(["| Metric | Difference | 95 % interval", *(f"{a.name} - {b.name}" for a, b in pairs)]) + " |",
        "|---" * (3 + len(pairs)) + "|",
    ]
    for d in differences:
        interval = f"[{cell(d.low)}, {cell(d.high)}]" if math.isfinite(d.low) else "n/a"
        lines.append("| " + " | ".join([d.metric, cell(d.point), interval, *map(cell, d.per_pair)]) + " |")
    return "\n".join(lines)
