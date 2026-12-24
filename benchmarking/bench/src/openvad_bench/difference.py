# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The difference between pairs of systems over a group of benchmarks, with a paired 95% interval.

The difference is the mean over the pairs (one per training seed) of the mean over the benchmarks, each benchmark
counting the same. Its interval has two parts, added in quadrature (`interval`): a bootstrap over the units and a t
interval over the pairs. A resample draws the units of the whole group once, by name, so a unit is drawn for both
systems and for every benchmark that holds it. The pairs are not drawn, because three pairs drawn from three give an
interval from the smallest to the largest difference, and that covers the truth in only 75% of the cases when only the
seeds vary.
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
T_95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}  # number of pairs: two-sided 95% point of Student's t, one degree less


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
    dataset, colon, source = text.partition(":")
    if dataset not in SCORED_DATASETS:
        raise argparse.ArgumentTypeError(f"unknown dataset {dataset!r}, expected one of {', '.join(SCORED_DATASETS)}")
    if colon and not source.removeprefix("-"):
        raise argparse.ArgumentTypeError(f"no source after the colon of {text!r}")
    return Benchmark(dataset, source.removeprefix("-") or None, source.startswith("-"))


@dataclass(frozen=True)
class Difference:
    metric: str
    point: float
    low: float
    high: float
    per_pair: tuple[float, ...]


@dataclass(frozen=True)
class Level:
    """The mean over the benchmarks of each of METRICS, and with `drop` that on their 16 kHz datasets."""

    system: str
    values: tuple[float, ...]
    base: tuple[float, ...] | None


def interval(per_pair: np.ndarray, drawn: np.ndarray) -> tuple[float, float]:
    """95% bounds around the mean of `per_pair`, the difference of every pair; `drawn` is that mean on every resample
    of the units. With one pair they cover the units only. A percentile beyond the mean moves its bound no further than
    the mean."""
    point, n = per_pair.mean(), len(per_pair)
    seeds = T_95[n] * per_pair.std(ddof=1) / math.sqrt(n) if n > 1 else 0.0
    low, high = np.percentile(drawn, [2.5, 97.5])
    below, above = np.maximum([point - low, high - point], 0.0)
    return float(point - np.hypot(below, seeds)), float(point + np.hypot(above, seeds))


def _resampled(
    counts: np.ndarray, multiplicity: np.ndarray, statistic: Callable[[np.ndarray], float], point: float
) -> np.ndarray:
    """`point`, then the statistic of every resample, shifted by the error of the bins as in `bootstrap.bootstrap`."""
    blocks = (multiplicity[at : at + bootstrap.BLOCK] for at in range(0, len(multiplicity), bootstrap.BLOCK))
    drawn = np.array([statistic(summed) for block in blocks for summed in block.astype(float) @ counts])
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
) -> tuple[list[Difference], list[Level]]:
    """One difference (first minus second system of the pairs) per entry of METRICS, from the finished runs, and the
    level of every system.

    With `drop`, a system's value on a condition dataset is first reduced by its value on the dataset it was made from,
    so a positive difference means that the first system loses less.
    """
    first, second = ([row.name for row in side] for side in zip(*pairs, strict=True))
    if len(set(first)) < len(first) or 1 < len(set(second)) < len(second):
        raise SystemExit("a system stands twice on one side of the pairs; only one reference may, as every second one")
    if both := set(first) & set(second):
        raise SystemExit(f"{', '.join(sorted(both))} stands on both sides of the pairs")
    if len(pairs) > max(T_95):
        raise SystemExit(f"at most {max(T_95)} pairs, got {len(pairs)}")
    given = [benchmark.dataset for benchmark in benchmarks]
    if twice := [dataset for dataset in dict.fromkeys(given) if given.count(dataset) > 1]:
        raise SystemExit(f"{', '.join(twice)} is given twice, so files could count twice")
    for benchmark in benchmarks if drop else ():
        base = family(benchmark.dataset)
        if base == benchmark.dataset:
            raise SystemExit(f"{benchmark} is not a condition of another dataset, so nothing can be lost")
        for row in (row for pair in pairs for row in pair):
            at, at_base = (threshold_of(row, entries, dataset) for dataset in (benchmark.dataset, base))
            if at != at_base:  # the change would mix the audio with the tuning
                raise SystemExit(f"{row.name} has threshold {at:g} on {benchmark.dataset} and {at_base:g} on {base}")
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
    # 60,000 units take 120 MB as int16; `_resampled` turns a block at a time into the floats that sum fast
    multiplicity = np.stack(
        [np.bincount(rng.integers(0, n, n), minlength=n).astype(np.int16) for _ in range(resamples)]
    )

    values: dict[tuple[str, Benchmark], np.ndarray] = {}
    for dataset in datasets:
        prepared = score.load_prepared(dataset)
        unit = np.searchsorted(units, prepared.manifest["unit"].to_numpy())  # right for the benchmark's files only
        frames = {b: b.files(prepared.manifest)[prepared.frame_file] for b in needed if b.dataset == dataset}
        for name, row in rows.items():
            scores = score.read_scores(jobs[name, dataset].out_dir, prepared)
            for benchmark, chosen in frames.items():
                found = _values(
                    scores[chosen], prepared.label[chosen], unit[prepared.frame_file[chosen]], multiplicity,
                    threshold_of(row, entries, dataset), binary=row.binary,
                )  # fmt: skip
                for metric, drawn in zip(METRICS, found[:, 1:], strict=True):
                    lost = np.count_nonzero(~np.isfinite(drawn))
                    if lost and not (row.binary and metric == "AUC"):
                        raise SystemExit(
                            f"{name} on {benchmark}: no {metric} in {lost} of {resamples} resamples, too few units"
                        )
                values[name, benchmark] = found

    def group(name: str, of: Sequence[Benchmark]) -> np.ndarray:
        return np.mean([values[name, benchmark] for benchmark in of], axis=0)

    level = {name: group(name, benchmarks) for name in rows}
    base_level = {name: group(name, [bases[b] for b in benchmarks]) for name in rows} if drop else {}
    levels = [Level(name, tuple(level[name][:, 0]), tuple(base_level[name][:, 0]) if drop else None) for name in rows]
    change = {name: level[name] - base_level[name] if drop else level[name] for name in rows}
    per_pair = np.stack([change[a.name] - change[b.name] for a, b in pairs])  # pairs, metrics, 1 + resamples
    differences = [
        Difference(metric, float(of[:, 0].mean()), *interval(of[:, 0], of[:, 1:].mean(axis=0)), tuple(of[:, 0]))
        for metric, of in zip(METRICS, per_pair.swapaxes(0, 1), strict=True)
    ]
    return differences, levels


def render(differences: Sequence[Difference], levels: Sequence[Level], pairs: Sequence[tuple[Row, Row]]) -> str:
    def cell(value: float, spec: str = "+.4f") -> str:
        return format(value, spec) if math.isfinite(value) else "n/a"

    def table(header: Sequence[str], body: Sequence[Sequence[str]]) -> list[str]:
        return ["| " + " | ".join(line) + " |" for line in (header, ["---"] * len(header), *body)]

    covers = "95 % interval (units only)" if len(pairs) == 1 else "95 % interval"
    difference = [
        [d.metric, cell(d.point), f"[{cell(d.low)}, {cell(d.high)}]" if math.isfinite(d.low) else "n/a"]
        + [cell(value) for value in d.per_pair]
        for d in differences
    ]
    level = []
    for x in levels:
        cells = [cell(value, ".4f") for value in x.values]
        if x.base is not None:
            cells = [f"{cell(base, '.4f')} to {value}" for base, value in zip(x.base, cells, strict=True)]
        level.append([x.system, *cells])
    return "\n".join(
        [
            *table(["Metric", "Difference", covers, *(f"{a.name} - {b.name}" for a, b in pairs)], difference),
            "",
            *table(["System", *METRICS], level),
        ]
    )
