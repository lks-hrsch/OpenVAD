# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import argparse
import zlib
from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np
import pytest

from adapters_support import make_row, write_adapter
from openvad_bench import __main__ as cli
from openvad_bench import metrics, schedule, systems
from openvad_bench.difference import Benchmark, Difference, compare, interval, parse_benchmark
from openvad_bench.paths import runs_dir
from openvad_bench.thresholds import Entry
from prepared_support import FakeFile, write_prepared, write_run


SYSTEMS = ("a0", "a1", "b0", "b1")
PAIRS = (("a0", "b0"), ("a1", "b1"))
SKILL = {"a0": 1.5, "a1": 1.1, "b0": 0.9, "b1": 1.0}
CLIPS = Benchmark("openvad-medium-tel", "callhome", without=True)
CALLS = Benchmark("openvad-medium", "callhome")


def files_of(units: Sequence[str], source: str, seed: int, per_unit: int = 2, frames: int = 60) -> list[FakeFile]:
    """`per_unit` files of every unit with random labels, some of them masked."""
    rng = np.random.default_rng(seed)
    return [
        FakeFile(
            f"{source}/{unit}-{i}", f"{source}:{unit}", rng.choice(3, frames, p=(0.45, 0.45, 0.1)).astype(np.uint8),
            np.zeros(frames, bool), source,
        )
        for unit in units
        for i in range(per_unit)
    ]  # fmt: skip


def noisy(system: str, dataset: str) -> Callable[[FakeFile], np.ndarray]:
    """Scores that find the speech as well as `SKILL` says, with other noise for every file."""

    def scores(file: FakeFile) -> np.ndarray:
        rng = np.random.default_rng(zlib.crc32(f"{system} {dataset} {file.file_id}".encode()))
        logit = SKILL[system] * (2.0 * (file.labels == 1) - 1) + rng.normal(0, 1.5, len(file.labels))
        return (1 / (1 + np.exp(-logit))).astype(np.float32)

    return scores


@pytest.fixture
def scene(tmp_path, monkeypatch) -> Callable[..., dict[str, systems.Row]]:
    """Write the datasets and a finished run of every system on each; returns the rows by name."""

    def write(datasets: dict[str, list[FakeFile]], scores=noisy, *, binary: bool = False) -> dict[str, systems.Row]:
        root = tmp_path / "adapters"
        write_adapter(root, "own", [(name, "{}") for name in SYSTEMS], binary=binary)
        monkeypatch.setattr(systems, "ADAPTERS_ROOT", root)
        rows = {row.name: row for row in systems.load_rows(root)}
        for dataset, files in datasets.items():
            write_prepared(dataset, files)
            for row in rows.values():
                run = runs_dir() / row.name / schedule.current_run_id(row, dataset, 512)
                write_run(run, files, scores(row.name, dataset), system=row.name, chunk_samples=512)
        return rows

    return write


def two_datasets() -> dict[str, list[FakeFile]]:
    clips = files_of("abcdefgh", "mls", 1)
    calls = files_of("uvwxyz", "callhome", 2)
    return {"openvad-medium": clips + calls, "openvad-medium-tel": clips + calls}


def of(rows: dict[str, systems.Row], pairs=PAIRS, benchmarks=(CLIPS, CALLS), **options) -> dict[str, Difference]:
    found, _ = compare([(rows[a], rows[b]) for a, b in pairs], benchmarks, **{"resamples": 60, **options})
    return {difference.metric: difference for difference in found}


def pooled(files: Sequence[FakeFile], scores: Callable[[FakeFile], np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return np.concatenate([scores(f) for f in files]), np.concatenate([f.labels for f in files])


def test_the_difference_is_the_mean_over_benchmarks_and_pairs_of_the_exact_values(scene):
    datasets = two_datasets()
    found = of(scene(datasets), entries=[Entry("a0", "1.0", 0.4), Entry("b1", "1.0", 0.7)])

    def value(system: str, benchmark: Benchmark, metric: str) -> float:
        files = [f for f in datasets[benchmark.dataset] if (f.source == "callhome") != benchmark.without]
        scores, labels = pooled(files, noisy(system, benchmark.dataset))
        if metric == "AUC":
            return metrics.auc(scores, labels)
        tuned = {"a0": 0.4, "b1": 0.7}.get(system, 0.5)
        return metrics.f1(metrics.confusion(scores, labels, 0.5 if metric == "F1 at 0.5" else tuned))

    assert list(found) == ["F1 at the threshold", "F1 at 0.5", "AUC"]
    for metric, difference in found.items():
        per_pair = [np.mean([value(a, x, metric) - value(b, x, metric) for x in (CLIPS, CALLS)]) for a, b in PAIRS]
        assert difference.per_pair == pytest.approx(per_pair, abs=1e-12)
        assert difference.point == pytest.approx(np.mean(per_pair), abs=1e-12)
        assert difference.low < difference.point < difference.high


def test_the_interval_is_that_of_the_same_resamples_of_the_frames(scene):
    """A slow reference: the frames of the drawn units, a unit drawn twice twice, scored by the exact metrics."""
    datasets, resamples = two_datasets(), 60
    found = of(scene(datasets), resamples=resamples)
    chosen = {x: [f for f in datasets[x.dataset] if (f.source == "callhome") != x.without] for x in (CLIPS, CALLS)}
    units = sorted({f.unit for files in chosen.values() for f in files})
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(units), len(units)) for _ in range(resamples)]
    f1, auc = [], []
    for draw in draws:
        values = {}
        for benchmark, files in chosen.items():
            drawn = [f for i in draw for f in files if f.unit == units[i]]
            for system in SYSTEMS:
                scores, labels = pooled(drawn, noisy(system, benchmark.dataset))
                confusion = metrics.confusion(scores, labels, 0.5)
                values[system, benchmark] = np.array([metrics.f1(confusion), metrics.auc(scores, labels)])
        per_pair = [np.mean([values[a, x] - values[b, x] for x in chosen], axis=0) for a, b in PAIRS]
        mean = np.mean(per_pair, axis=0)
        f1.append(mean[0])
        auc.append(mean[1])
    for metric, drawn, tolerance in (("F1 at 0.5", f1, 1e-12), ("AUC", auc, 2e-3)):  # the area comes from score bins
        low, high = interval(np.array(found[metric].per_pair), np.array(drawn))
        assert (found[metric].low, found[metric].high) == pytest.approx((low, high), abs=tolerance)


def constant(rate: dict[tuple[str, str], float]) -> Callable[[str, str], Callable[[FakeFile], np.ndarray]]:
    """Scores that miss the speech of the share `rate[system, unit]` of the files' frames and raise no false alarm."""

    def of_system(system: str, dataset: str) -> Callable[[FakeFile], np.ndarray]:
        def scores(file: FakeFile) -> np.ndarray:
            out = np.where(file.labels == 1, 0.9, 0.1).astype(np.float32)
            missed = round(rate.get((system, f"{dataset} {file.unit}"), 0.0) * len(out))
            out[:missed] = 0.1
            return out

        return scores

    return of_system


def speech_files(units: Sequence[str]) -> list[FakeFile]:
    labels = np.ones(100, np.uint8)
    labels[-20:] = 0
    return [FakeFile(f"mls/{unit}", f"mls:{unit}", labels, np.zeros(100, bool), "mls") for unit in units]


def test_a_unit_of_two_benchmarks_is_drawn_for_both(scene):
    """`a0` is better on unit a in one dataset and worse by as much in the other: drawn together, that cancels."""
    names = ("openvad-medium-tel", "openvad-medium-tel5")
    files = speech_files("abcdef")
    rate = {("b0", f"{names[0]} mls:a"): 0.6, ("a0", f"{names[1]} mls:a"): 0.6}
    found = of(scene(dict.fromkeys(names, files), constant(rate)), [("a0", "b0")], [Benchmark(n) for n in names])
    assert found["F1 at 0.5"].point == pytest.approx(0, abs=1e-12)
    assert (found["F1 at 0.5"].low, found["F1 at 0.5"].high) == pytest.approx((0, 0), abs=1e-12)


def test_the_seeds_widen_the_interval_by_a_t_interval(scene):
    """Every unit gives the same difference, so the interval is that of the pairs alone."""
    name = "openvad-medium-tel"
    rate = {(system, f"{name} mls:{u}"): r for system, r in (("b0", 0.1), ("b1", 0.4)) for u in "abcdef"}
    rows = scene({name: speech_files("abcdef")}, constant(rate))
    both = of(rows, PAIRS, [Benchmark(name)])["F1 at 0.5"]
    # t for one degree of freedom, times the standard deviation of two values over the root of 2
    half = 12.706 * abs(both.per_pair[1] - both.per_pair[0]) / 2
    assert half > 0.1
    assert (both.low, both.high) == pytest.approx((both.point - half, both.point + half))
    one = of(rows, PAIRS[:1], [Benchmark(name)])["F1 at 0.5"]
    assert (one.low, one.high) == pytest.approx((one.point, one.point))


@pytest.mark.parametrize("n_pairs", [2, 3, 4, 5])
def test_the_interval_covers_the_truth_when_only_the_seeds_differ(n_pairs):
    rng = np.random.default_rng(0)
    worlds = rng.normal(0.0, 1.0, (4000, n_pairs))
    covered = [low <= 0 <= high for low, high in (interval(w, np.full(10, w.mean())) for w in worlds)]
    assert np.mean(covered) == pytest.approx(0.95, abs=0.015)


def test_the_parts_of_the_units_and_the_seeds_add_in_quadrature():
    per_pair = np.array([0.0, 1.0, 2.0])  # mean 1, standard deviation 1
    drawn = np.linspace(-1.0, 5.0, 1001)  # 2.5 and 97.5 percentile: -0.85 and 4.85
    seeds = 4.303 / np.sqrt(3)
    assert interval(per_pair, drawn) == pytest.approx((1 - np.hypot(1.85, seeds), 1 + np.hypot(3.85, seeds)))


@pytest.mark.parametrize(("drawn", "expected"), [((0.02, 0.05), (0.0, 0.05)), ((-0.05, -0.02), (-0.05, 0.0))])
def test_a_bound_beyond_the_difference_is_not_mirrored(drawn, expected):
    assert interval(np.array([0.0]), np.repeat(drawn, 50)) == pytest.approx(expected)


def test_the_interval_of_the_area_is_moved_onto_the_exact_value(scene):
    """`a0` ranks every frame right by scores that share one bin, `b0` ranks none; every unit is the same."""

    def scores(system: str, _: str) -> Callable[[FakeFile], np.ndarray]:
        speech = 0.5001 if system == "a0" else 0.5
        return lambda file: np.where(file.labels == 1, speech, 0.5).astype(np.float32)

    name = "openvad-medium-tel"
    area = of(scene({name: speech_files("abcdef")}, scores), PAIRS[:1], [Benchmark(name)])["AUC"]
    assert (area.low, area.point, area.high) == pytest.approx((0.5, 0.5, 0.5))


def test_drop_compares_what_each_system_loses_from_16_khz(scene):
    datasets = two_datasets()
    rows = scene(datasets)
    found = of(rows, benchmarks=[CLIPS], drop=True)
    base = replace(CLIPS, dataset="openvad-medium")
    tel, wide = of(rows, benchmarks=[CLIPS]), of(rows, benchmarks=[base])
    for metric, difference in found.items():
        assert difference.point == pytest.approx(tel[metric].point - wide[metric].point, abs=1e-12)
        assert difference.low < difference.point < difference.high


def test_drop_draws_a_unit_for_the_condition_and_its_16_khz_dataset(scene):
    """`b0` misses as much of unit a at 16 kHz as in the condition: drawn together, it never changes."""
    names = ("openvad-medium", "openvad-medium-tel")
    rate = {("b0", f"{name} mls:a"): 0.6 for name in names}
    rows = scene(dict.fromkeys(names, speech_files("abcdef")), constant(rate))
    found = of(rows, PAIRS[:1], [Benchmark(names[1])], drop=True)["F1 at 0.5"]
    assert (found.low, found.point, found.high) == pytest.approx((0, 0, 0), abs=1e-12)


def test_drop_needs_one_threshold_for_both_datasets(scene):
    rows = scene(two_datasets())
    own = [Entry("b1", "1.0", 0.7, "openvad-medium-tel")]
    with pytest.raises(SystemExit, match=r"b1 has threshold 0\.7 on openvad-medium-tel and 0\.5 on openvad-medium"):
        of(rows, benchmarks=[CLIPS], entries=own, drop=True)
    of(rows, benchmarks=[CLIPS], entries=own)


def test_drop_needs_a_condition_dataset(scene):
    with pytest.raises(SystemExit, match="openvad-medium:callhome is not a condition of another dataset"):
        of(scene(two_datasets()), drop=True)


def test_a_binary_system_has_no_area(scene):
    found = of(scene(two_datasets(), binary=True))
    assert np.isnan([found["AUC"].point, found["AUC"].low, found["AUC"].high]).all()
    assert np.isfinite([found["F1 at 0.5"].low, found["F1 at 0.5"].high]).all()


def test_a_resample_without_a_value_stops_the_comparison(scene):
    """Only unit a has speech, so some resamples have none."""
    name = "openvad-medium-tel"
    files = [f if f.unit == "mls:a" else replace(f, labels=np.zeros(100, np.uint8)) for f in speech_files("abc")]
    rows = scene({name: files}, constant({}))
    with pytest.raises(SystemExit, match=r"a0 on openvad-medium-tel: no F1 at the threshold in \d+ of 60 resamples"):
        of(rows, benchmarks=[Benchmark(name)])


@pytest.mark.parametrize(
    ("pairs", "message"),
    [
        ([("a0", "b0"), ("a0", "b1")], "a system stands twice"),
        ([("a0", "b0"), ("a1", "b0"), ("b1", "a0")], "a system stands twice"),
        ([("a0", "b0"), ("b0", "a1")], "b0 stands on both sides"),
        ([(name, "b0") for name in ("a0", "a1", "b1", "a2", "a3", "a4")], "at most 5 pairs"),
    ],
)
def test_pairs_that_are_not_one_per_seed_are_refused(pairs, message):
    with pytest.raises(SystemExit, match=message):
        compare([(make_row(a), make_row(b)) for a, b in pairs], [CLIPS])


def test_one_reference_may_stand_against_every_seed(scene):
    found = of(scene(two_datasets()), [("a0", "b0"), ("a1", "b0")])["F1 at 0.5"]
    assert found.low < found.point < found.high


def test_every_missing_run_is_named(scene):
    rows = scene(two_datasets())
    for system, dataset in (("a0", "openvad-medium"), ("b1", "openvad-medium-tel")):
        (runs_dir() / system / schedule.current_run_id(rows[system], dataset, 512) / "meta.json").unlink()
    with pytest.raises(SystemExit, match=r"no finished run of a0:openvad-medium:512, b1:openvad-medium-tel:512"):
        of(rows)


def test_a_source_the_dataset_lacks_is_an_error(scene):
    rows = scene(two_datasets())
    with pytest.raises(SystemExit, match=r"openvad-medium: no source 'calhome', it has callhome, mls"):
        of(rows, benchmarks=[Benchmark("openvad-medium", "calhome", without=True)])


def test_one_unit_gives_no_interval(scene):
    with pytest.raises(SystemExit, match="openvad-medium-tel has fewer than two units"):
        of(scene({"openvad-medium-tel": speech_files("a")}), benchmarks=[Benchmark("openvad-medium-tel")])


@pytest.mark.parametrize(
    ("text", "benchmark"),
    [("simsamu", Benchmark("simsamu")), ("openvad-medium:callhome", CALLS), ("openvad-medium-tel:-callhome", CLIPS)],
)
def test_a_benchmark_is_written_as_it_is_read(text, benchmark):
    assert parse_benchmark(text) == benchmark
    assert str(benchmark) == text


@pytest.mark.parametrize("text", ["openvad-medium:", "openvad-medium:-"])
def test_a_benchmark_with_a_colon_needs_a_source(text):
    with pytest.raises(argparse.ArgumentTypeError, match="no source after the colon"):
        parse_benchmark(text)


@pytest.mark.parametrize("again", [CALLS, Benchmark("openvad-medium"), Benchmark("openvad-medium", "ami")])
def test_a_dataset_counts_once(again):
    with pytest.raises(SystemExit, match="openvad-medium is given twice"):
        compare([(make_row("a0"), make_row("b0"))], [CALLS, CLIPS, again])


def test_the_command_prints_the_differences_and_the_thresholds(scene, tmp_path, monkeypatch, capsys):
    rows = scene(two_datasets())
    monkeypatch.setattr(cli, "RESAMPLES", 60)
    file = tmp_path / "thresholds.toml"
    file.write_text('[[threshold]]\nsystem = "a0"\nversion = "1.0"\nvalue = 0.4\n')
    before = sorted(runs_dir().rglob("*"))
    pairs = [word for a, b in PAIRS for word in ("--pair", a, b)]
    command = ["difference", *pairs, "--benchmark", str(CLIPS), "--benchmark", str(CALLS), "--thresholds", str(file)]
    assert cli.main(command) == 0
    out = capsys.readouterr().out
    found = of(rows, entries=[Entry("a0", "1.0", 0.4)])["F1 at the threshold"]
    assert "On openvad-medium-tel:-callhome, openvad-medium:callhome, chunks of 32 ms\n" in out
    assert "a0 0.4 (dev), b0 0.5 (default), a1 0.5 (default), b1 0.5 (default)" in out
    assert "| Metric | Difference | 95 % interval | a0 - b0 | a1 - b1 |" in out
    cells = f"{found.point:+.4f} | [{found.low:+.4f}, {found.high:+.4f}] | " + " | ".join(
        f"{value:+.4f}" for value in found.per_pair
    )
    assert f"| F1 at the threshold | {cells} |" in out
    assert "| System | F1 at the threshold | F1 at 0.5 | AUC |" in out
    assert sorted(runs_dir().rglob("*")) == before  # it only reads


def test_the_command_prints_the_levels_and_says_when_the_seeds_are_not_covered(scene, capsys, monkeypatch):
    datasets = two_datasets()
    scene(datasets)
    monkeypatch.setattr(cli, "RESAMPLES", 60)

    def level(system: str, dataset: str) -> str:
        files = [f for f in datasets[dataset] if f.source != "callhome"]
        return f"{metrics.f1(metrics.confusion(*pooled(files, noisy(system, dataset)), 0.5)):.4f}"

    assert cli.main(["difference", "--pair", "a0", "b0", "--benchmark", str(CLIPS), "--drop"]) == 0
    out = capsys.readouterr().out
    assert "| Metric | Difference | 95 % interval (units only) | a0 - b0 |" in out
    for dataset in ("openvad-medium-tel", "openvad-medium"):
        assert f"Thresholds on {dataset}: a0 0.5 (default), b0 0.5 (default)\n" in out
    for system in ("a0", "b0"):
        cell = f"{level(system, 'openvad-medium')} to {level(system, 'openvad-medium-tel')}"
        assert f"| {system} | {cell} | {cell} |" in out


@pytest.mark.parametrize("missing", ["--pair", "--benchmark"])
def test_the_command_needs_a_pair_and_a_benchmark(missing, capsys):
    command = {"--pair": ["--pair", "a0", "b0"], "--benchmark": ["--benchmark", "simsamu"]}
    with pytest.raises(SystemExit):
        cli.main(["difference", *(word for flag, words in command.items() if flag != missing for word in words)])
    assert missing in capsys.readouterr().err


def test_an_unknown_dataset_is_refused_by_the_command(capsys):
    with pytest.raises(SystemExit):
        cli.main(["difference", "--pair", "a0", "b0", "--benchmark", "openvad-medum"])
    assert "unknown dataset 'openvad-medum'" in capsys.readouterr().err
