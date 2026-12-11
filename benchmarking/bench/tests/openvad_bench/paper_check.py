# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import statistics

import pytest

from openvad_bench.paper_check import (
    MAX_OUTSIDE,
    NOISE_MEAN_BAND,
    SEPARATE,
    TOL_MEAN,
    WIDEN,
    check,
    compare,
    load_paper,
    report,
)
from openvad_bench.paths import results_dir
from openvad_bench.score import CELL_KIND, cell_value, results_frame


PAPER = load_paper()
NOISES = ("Babble", "City", "Domestic", "Nature", "Office", "Public", "SSN", "Street", "Transport")  # the manifest's
SNRS = [-5, 0, 5, 10, 15, 20]
SYSTEM = "librivad-vit"


def paper_value(noise: str, snr: int) -> float:
    return PAPER["cells"][noise][SNRS.index(snr)]


def row(noise, snr, auc, spread=0.002, **extra):
    return {
        "dataset": "librivad-small", "system": SYSTEM, "chunk_samples": None, "causal": False,
        "stratum_kind": CELL_KIND, "stratum": cell_value(noise, snr),
        "auc": auc, "auc_lo": auc - spread, "auc_hi": auc + spread,
    } | extra  # fmt: skip


def rows(auc_of, spread=0.002, *, skip=(), extra=()):
    """The 54 cell rows of the non-causal system, `auc_of(noise, snr)` each, as a results frame."""
    cells = [row(n, s, auc_of(n, s), spread) for n in NOISES if n not in skip for s in SNRS]
    return results_frame([*cells, *extra])


def shifted(by, *, only=None):
    """`auc_of` for `rows`: the paper's value plus `by` for the noises in `only` (default all), else unchanged."""
    return lambda n, s: paper_value(n, s) + (by if only is None or n in only else 0.0)


def write(frame):
    results_dir().mkdir(parents=True, exist_ok=True)
    frame.write_parquet(results_dir() / "librivad-small.parquet")


def test_the_fixture_has_the_54_cells_of_the_nine_noises_and_six_snrs():
    assert sorted(PAPER["cells"]) == sorted(NOISES)
    assert PAPER["snr_db"] == SNRS
    assert all(len(values) == 6 and all(0 < v < 1 for v in values) for values in PAPER["cells"].values())
    assert all(part in PAPER["source"] for part in ("2512.17281v2", "Table 11(a)", "Table 8(a)"))


def test_published_means_follow_the_papers_arithmetic():
    # 1e-4: the paper prints the Nature mean as .9895 where its six printed cells average .989583 (8.3e-5 apart),
    # and the four-decimal rounding of the cells and of the means adds up to that
    for noise, printed in PAPER["printed_noise_means"].items():
        assert abs(statistics.fmean(PAPER["cells"][noise]) - printed) <= 1e-4
    assert abs(statistics.fmean(PAPER["printed_noise_means"].values()) - PAPER["printed_mean"]) <= 1e-4


def test_the_acceptance_rule_is_the_one_fixed_before_the_run():
    assert (TOL_MEAN, WIDEN, MAX_OUTSIDE, NOISE_MEAN_BAND, SEPARATE) == (0.003, 0.005, 6, 0.01, "Babble")


def test_results_equal_to_the_paper_are_accepted():
    verdict = compare(rows(paper_value), SYSTEM)
    assert verdict.ok
    assert verdict.outside == 0
    assert verdict.mean_ours == pytest.approx(0.97302, abs=1e-5)
    assert len(verdict.cells) == 54


def test_only_the_primary_pass_of_the_system_and_its_non_causal_run_counts():
    stray = [
        row("Nature", -5, 0.5, collar_s=0.1),  # another collar
        row("Nature", -5, 0.5, chunk_samples=512, causal=True),  # a causal run
        row("Nature", -5, 0.5, system="silero"),  # another system
        row("Nature", -5, 0.5, stratum_kind="noise", stratum="Nature"),  # not a cell
    ]
    assert compare(rows(paper_value, extra=stray), SYSTEM).ok


def test_a_mean_off_by_more_than_0_003_is_refused():
    verdict = compare(rows(shifted(0.004)), SYSTEM)  # the paper value is inside [auc - 0.007, auc + 0.007]
    assert verdict.mean_ok is False
    assert verdict.cells_ok is True
    assert verdict.ok is False


def test_six_cells_outside_pass_and_seven_fail():
    six = ("City", "Domestic", "Nature", "Office", "Public", "SSN")

    def lowered(cells):
        return lambda n, s: paper_value(n, s) - (0.02 if (n, s) in cells else 0.0)

    at_minus_5 = {(n, -5) for n in six}  # each noise mean moves 0.0033, the mean of the means 0.0022
    verdict = compare(rows(lowered(at_minus_5)), SYSTEM)
    assert (verdict.outside, verdict.cells_ok, verdict.ok) == (6, True, True)

    verdict = compare(rows(lowered(at_minus_5 | {("Nature", 0)})), SYSTEM)  # Nature moves 0.0067, the mean 0.0026
    assert (verdict.outside, verdict.cells_ok, verdict.ok) == (7, False, False)
    assert verdict.mean_ok is True
    assert verdict.noise_means_ok is True


def test_a_noise_mean_off_by_more_than_0_01_is_refused_except_for_babble():
    verdict = compare(rows(shifted(0.011, only={"Office"})), SYSTEM)
    assert (verdict.outside, verdict.mean_ok, verdict.noise_means_ok, verdict.ok) == (6, True, False, False)

    verdict = compare(rows(shifted(0.011, only={"Babble"})), SYSTEM)
    assert (verdict.outside, verdict.mean_ok, verdict.noise_means_ok, verdict.ok) == (6, True, True, True)


def test_babble_is_reported_separately():
    lines = report(compare(rows(shifted(0.011, only={"Babble"})), SYSTEM), SYSTEM).splitlines()
    block = next(i for i, line in enumerate(lines) if "reported separately" in line)
    babble = next(line for line in lines[block + 1 :] if line.startswith("Babble"))
    assert "0.8944" in babble  # ours: the printed .8834 plus the shift
    assert "0.8834" in babble
    assert "Babble" not in next(line for line in lines if line.startswith("noise means"))


def test_missing_cells_are_exit_2_naming_the_commands(capsys):
    write(rows(paper_value, skip=("Domestic",)))
    assert check(SYSTEM) == 2
    assert capsys.readouterr().err.strip() == (
        "librivad-small: 6 of 54 cells missing for librivad-vit; "
        "run: just bench-prepare librivad-small && just bench --system librivad-vit --dataset librivad-small"
    )

    write(rows(paper_value).drop("collar_s"))  # a results file of an older schema counts as none
    assert check(SYSTEM) == 2
    assert "54 of 54 cells missing" in capsys.readouterr().err

    (results_dir() / "librivad-small.parquet").unlink()
    assert check(SYSTEM) == 2
    assert "54 of 54 cells missing" in capsys.readouterr().err


def test_the_report_prints_the_citation_and_the_verdict_line():
    accepted = report(compare(rows(paper_value), SYSTEM), SYSTEM)
    assert "Table 11(a)" in accepted
    assert "arXiv 2512.17281v2" in accepted
    assert accepted.splitlines()[-1] == "reproduced"
    refused = report(compare(rows(shifted(0.01)), SYSTEM), SYSTEM)
    assert refused.splitlines()[-1] == "not reproduced"
    assert "FAILED" in refused
