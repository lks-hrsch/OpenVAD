# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The check against the LibriVAD paper: the AUC of `librivad-vit` on `librivad-small`, per noise and SNR, against the
paper's Table 11(a) (the NonConcat model on the NonConcat small test files). Reads the results file, never the
predictions."""

import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from openvad_bench.paths import results_dir
from openvad_bench.score import CELL_KIND, RESULT_SCHEMA, cell_value, results_frame


DATASET = "librivad-small"
FIXTURE = Path(__file__).parent / "data" / "librivad_table11a_medium.json"
TOL_MEAN = 0.003  # mean of the nine noise means vs the printed .9730
WIDEN = 0.005  # added to both sides of our 95% interval for the per-cell test
MAX_OUTSIDE = 6  # of 54 cells; Binomial(54, 0.05): P(X <= 6) = 0.982
NOISE_MEAN_BAND = 0.01  # every noise mean except Babble vs its printed mean
SEPARATE = "Babble"  # reported, never part of the noise-mean rule (0.6504 at -5 dB, where sampling noise is largest)
# These five are the rule the owner fixed before any run (G25). Change them only by a new owner decision.


@dataclass(frozen=True)
class Cell:
    noise: str
    snr_db: int
    paper: float
    auc: float
    lo: float
    hi: float
    outside: bool


@dataclass(frozen=True)
class Verdict:
    cells: list[Cell]
    noise_means: dict[str, tuple[float, float]]  # noise -> (ours, printed)
    mean_ours: float  # mean of the nine noise means
    mean_paper: float  # the printed .9730
    outside: int
    mean_ok: bool
    cells_ok: bool
    noise_means_ok: bool
    ok: bool  # all three
    run_id: str  # the one run the 54 cells come from; "none" if the results frame holds none
    labels_sha256: str  # the labels file they were scored against, "none" likewise


class IncompleteError(Exception):
    """The results lack cells of the system, or hold them from more than one run; the message names the repair."""


def load_paper() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def compare(results: pl.DataFrame, system: str) -> Verdict:
    paper = load_paper()
    primary = results.filter(
        (pl.col("system") == system)
        & (pl.col("stratum_kind") == CELL_KIND)
        & pl.col("chunk_samples").is_null()  # the non-causal run: one per dataset
        & (pl.col("collar_s") == 0.0)
    )
    found = {r["stratum"]: r for r in primary.iter_rows(named=True)}
    cells: list[Cell] = []
    missing: list[str] = []
    wanted = 0
    for noise, values in paper["cells"].items():
        for snr_db, value in zip(paper["snr_db"], values, strict=True):
            wanted += 1
            if (r := found.get(cell_value(noise, snr_db))) is not None:
                outside = not r["auc_lo"] - WIDEN <= value <= r["auc_hi"] + WIDEN
                cells.append(Cell(noise, snr_db, value, r["auc"], r["auc_lo"], r["auc_hi"], outside))
            else:
                missing.append(cell_value(noise, snr_db))
    if missing:
        raise IncompleteError(
            f"{DATASET}: {len(missing)} of {wanted} cells missing for {system}; "
            f"run: just bench-prepare {DATASET} && just bench --system {system} --dataset {DATASET}\n"
            f"first missing: {', '.join(missing[:5])}{', ...' if len(missing) > 5 else ''}"
        )
    run_ids, labels = (primary[c].fill_null("none").unique().sort().to_list() for c in ("run_id", "labels_sha256"))
    if len(run_ids) > 1:  # a null counts as a run id of its own: mixed with a real one it is a second run
        raise IncompleteError(
            f"{DATASET}: the {wanted} cells of {system} come from more than one run (run_id: {', '.join(run_ids)}); "
            "the cells of one verdict must come from one run; compare the run_id column of the results file and "
            f"run: just bench --system {system} --dataset {DATASET} --force "
            # --force drops the rows of this system and chunk size in this dataset
            "(discards the finished run and predicts the whole file again)"
        )
    noise_means = {
        noise: (statistics.fmean(c.auc for c in cells if c.noise == noise), printed)
        for noise, printed in paper["printed_noise_means"].items()
    }
    mean_ours = statistics.fmean(ours for ours, _ in noise_means.values())  # the mean of means: here only
    outside = sum(c.outside for c in cells)
    mean_ok = abs(mean_ours - paper["printed_mean"]) <= TOL_MEAN
    cells_ok = outside <= MAX_OUTSIDE
    noise_means_ok = all(
        abs(ours - printed) <= NOISE_MEAN_BAND for noise, (ours, printed) in noise_means.items() if noise != SEPARATE
    )
    return Verdict(
        cells, noise_means, mean_ours, paper["printed_mean"], outside,
        mean_ok, cells_ok, noise_means_ok, mean_ok and cells_ok and noise_means_ok, run_ids[0], ", ".join(labels),
    )  # fmt: skip


def report(verdict: Verdict, system: str) -> str:
    paper = load_paper()
    snrs = paper["snr_db"]

    def values(numbers: list[float], marks: list[str] | None = None) -> str:
        return "".join(f"{n:>7.4f}{marks[i] if marks else ' '}" for i, n in enumerate(numbers))

    def rule(text: str, ok: bool) -> str:
        return f"{text}: {'ok' if ok else 'FAILED'}"

    def cells_of(noise: str) -> list[Cell]:
        return [c for c in verdict.cells if c.noise == noise]

    lines = [
        f"{system} on {DATASET}, AUC per noise and SNR (plain files, primary pass); "
        f"* marks a cell whose paper value lies outside our 95% interval widened by {WIDEN}",
        f"paper: {paper['source']}",
        f"judged: run_id {verdict.run_id}, labels_sha256 {verdict.labels_sha256}",
        f"{'noise':<10}" + "".join(f"{f'{s} dB':>7} " for s in snrs) + f"{'mean':>9}{'printed':>9}",
    ]
    for noise, (ours, printed) in verdict.noise_means.items():
        cells = cells_of(noise)
        marks = ["*" if c.outside else " " for c in cells]
        lines.append(f"{noise:<10}{values([c.auc for c in cells], marks)}{ours:>9.4f}{printed:>9.4f}")
    lines += [
        "",
        rule(
            f"mean of the nine noise means {verdict.mean_ours:.4f}, printed {verdict.mean_paper:.4f}, "
            f"within {TOL_MEAN}",
            verdict.mean_ok,
        ),
        rule(f"cells outside {verdict.outside} of {len(verdict.cells)}, at most {MAX_OUTSIDE}", verdict.cells_ok),
        rule(
            f"noise means within {NOISE_MEAN_BAND} of the printed ones, the separate noise excepted",
            verdict.noise_means_ok,
        ),
    ]
    ours, printed = verdict.noise_means[SEPARATE]
    lines += [
        "",
        "reported separately (its cells count in the second rule, its mean in the first, never in the third):",
        f"{SEPARATE:<10}mean {ours:.4f}, printed {printed:.4f}",
        f"{'':<10}{' ' * 6}" + "".join(f"{f'{s} dB':>7} " for s in snrs),
        f"{'':<10}{'ours':<6}{values([c.auc for c in cells_of(SEPARATE)])}".rstrip(),
        f"{'':<10}{'paper':<6}{values([c.paper for c in cells_of(SEPARATE)])}".rstrip(),
        "",
        "reproduced" if verdict.ok else "not reproduced",
    ]
    return "\n".join(lines)


def check(system: str) -> int:
    """0 if the results reproduce the paper, 1 if a rule fails, 2 if the cells are missing or come from more than one
    run (the report goes to stdout, the message of the 2 to stderr). Returns the code, never raises SystemExit: its
    message form exits 1."""
    path = results_dir() / f"{DATASET}.parquet"
    stored = pl.read_parquet(path) if path.is_file() else None
    if stored is None or not RESULT_SCHEMA.keys() <= set(stored.columns):  # an older schema counts as none
        stored = results_frame([])
    try:
        verdict = compare(stored, system)
    except IncompleteError as missing:
        print(missing, file=sys.stderr)
        return 2
    print(report(verdict, system))
    return 0 if verdict.ok else 1
