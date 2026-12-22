# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""python -m openvad_bench <command>.

Commands:
    prepare         write the manifest, labels and audio cache of a dataset
    fetch           download the pinned weights of a row
    verify          check that a row's end_sample is honest on real audio
    run             predict, then score, every row on the accuracy datasets
    speed           time every causal row on librivad-small, two lanes, one per L3 group
    backfill-meta   add the static fields to the meta.json of the current runs
    difference      compare pairs of systems over a group of benchmarks, from the finished runs
"""

import argparse
import logging
import signal
import sys
import time
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path

from openvad_bench import difference, meta_extra, prepare, schedule, score, speed, systems, thresholds, topology
from openvad_bench.datasets import ACCURACY_DATASETS, DATASETS, SCORED_DATASETS, family
from openvad_bench.paths import cache_dir, prepared_dir, results_dir
from openvad_bench_driver.digest import file_sha256
from openvad_bench_driver.machine import machine_record


DEFAULT_WORKERS = 4  # the share is IOPS-bound (a build is slowed by more readers); raise it with --workers
# the smallest prepared dataset of each rate; verify reads 10 files of it
VERIFY_DATASETS = {16_000: "librivad-small", 8_000: "librivad-small-8k-native"}
RESAMPLES = 1000  # bootstrap resamples per interval; the tests lower it
STOP_SIGNALS = (signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT)  # children are in own sessions: Ctrl-\\ too


def _stop(signum: int, _frame: object) -> None:
    for other in STOP_SIGNALS:  # a second one must not cut the cleanup short
        signal.signal(other, signal.SIG_IGN)
    raise SystemExit(128 + signum)


def require_linux() -> None:
    if sys.platform != "linux":
        raise SystemExit(
            "needs Linux: children are pinned with sched_setaffinity and free memory is read from /proc/meminfo"
        )


def _manifest(dataset: str) -> Path:
    path = prepared_dir(dataset) / "manifest.parquet"
    if not path.is_file():
        raise SystemExit(f"{dataset}: no manifest; run: just bench-prepare {dataset}")
    return path


def _row(name: str) -> systems.Row:
    return systems.find_row(systems.load_rows(systems.ADAPTERS_ROOT), name)


def cmd_prepare(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")  # the progress lines of a long prepare
    with schedule.bench_lock(f"prepare {args.dataset}"):  # it reads the share and the CPU: never next to a timing run
        prepare.prepare(args.dataset, args.workers)
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    row = _row(args.row)
    if not row.needs_weights:
        print(f"{row.name} needs no weights")
        return 0
    command = schedule.driver_command(row, "fetch", "--weights-dir", str(systems.weights_dir(row)))
    with schedule.bench_lock(f"fetch {row.name}"):
        schedule.sync_environments([row.adapter_dir])
        return schedule.run_group(command, schedule.child_env(one_thread=False))


def cmd_verify(args: argparse.Namespace) -> int:
    row = _row(args.row)
    dataset = args.dataset or VERIFY_DATASETS[schedule.row_rate(row)]
    manifest = _manifest(dataset)
    runnable, skipped = schedule.split_missing_weights([row])
    if not runnable:
        raise SystemExit(skipped[0])
    command = schedule.driver_command(
        row, "verify", "--system", row.name, "--manifest", str(manifest), "--cache", str(cache_dir()),
        "--weights-dir", str(systems.weights_dir(row)), "--files", str(args.files),
    )  # fmt: skip
    with schedule.bench_lock(f"verify {row.name}"):  # the cache check and the sync load the machine too
        schedule.check_cache([dataset])
        schedule.sync_environments([row.adapter_dir])
        return schedule.run_group(command, schedule.child_env())  # exit 2 without the single-thread variables


def _cpus(jobs: int | None) -> list[int]:
    cpus = [core.cpu for core in topology.physical_cores()]  # one thread per core, the SMT siblings stay idle
    if not cpus:
        raise SystemExit("no CPUs found under /sys/devices/system/cpu")
    return cpus[:jobs] if jobs else cpus


def _score(
    datasets: list[str],
    jobs: list[schedule.Job],
    ran: set[Path],
    order: list[str],
    entries: Sequence[thresholds.Entry],
    current_runs: set[str],
) -> int:
    """Drop the results of superseded runs (not in `current_runs`, the selection or not) and those scored against other
    labels, by other scoring code or under an older results schema, then score the finished runs
    that were produced now or are not yet in the results under their run id and thresholds (`entries` say which);
    write after each run, so that a stop keeps what is done. A run is scored against each labels file there is: G = 200
    at every setting, G = 0 (a file only some datasets have) at the first, `all` stratum only. Return how many."""
    total = 0
    for dataset in dict.fromkeys(datasets):  # `--dataset X --dataset X` scores once
        finished = [job for job in jobs if job.dataset == dataset and job.finished]
        files = {reference: prepared_dir(dataset) / score.LABELS_FILES[reference] for reference in score.REFERENCES}
        # `prepare` repairs missing labels of `librivad-small` only, else with a new manifest
        if not files["g200"].is_file():
            if not finished:
                continue
            if dataset == "librivad-small":  # its manifest stays: `prepare` writes only the labels
                raise SystemExit(f"{dataset}: no labels.parquet; run: just bench-prepare {dataset}")
            raise SystemExit(
                f"{dataset}: no labels.parquet; to rebuild, delete {prepared_dir(dataset)} and {cache_dir() / dataset} "
                f"by hand and run: just bench-prepare {dataset}"
            )
        # the run id covers the manifest only; the G = 0 file is optional, and without it its rows go
        labels = {reference: file_sha256(file) for reference, file in files.items() if file.is_file()}
        references = tuple(labels)
        dropped = score.drop_stale_results(dataset, labels, order, resamples=RESAMPLES, current_runs=current_runs)
        if dropped:
            print(
                f"{dataset}: dropped {dropped} runs scored against other labels, by other scoring code or under an "
                "older results schema, or superseded by a change of the dataset, the adapter or the driver; those not "
                "scored again now come back with the next run that selects them",
                file=sys.stderr,
            )
        run_ids = score.scored_run_ids(dataset)
        stored = score.scored_settings(dataset)
        strata_at = score.scored_strata_thresholds(dataset)
        due = []
        for job in finished:
            key = (job.row.name, job.chunk_samples)
            todo = thresholds.settings_for(entries, job.row, dataset)
            strata_wanted = job.row.default_threshold if todo[0].threshold is None else todo[0].threshold
            if (
                job.out_dir in ran
                or run_ids.get(key, (None, None))[0] != job.run_id
                or stored.get(key) != thresholds.wanted(job.row, todo, references)
                or strata_at.get(key, strata_wanted) != strata_wanted  # the strata hold the first setting's threshold
            ):
                due.append((job, todo))
        if not due:
            continue
        prepared = {reference: score.load_prepared(dataset, reference) for reference in references}
        for job, todo in due:
            frames = [
                score.score_run(
                    job.out_dir, prepared[reference], job.row,
                    resamples=RESAMPLES, threshold=s.threshold, only_all=s.only_all or reference != "g200",
                )
                for reference in references
                for s in (todo if reference == "g200" else todo[:1])
            ]  # fmt: skip
            if dataset == "picovoice":  # first: a stop in between leaves the run due, so its points are written again
                score.write_roc(dataset, job.out_dir, prepared["g200"], job.row)
            score.write_results(dataset, frames, order, resamples=RESAMPLES)  # one call: the key is system and chunk
        print(f"{dataset}: scored {len(due)} runs; {results_dir() / f'{dataset}.md'}")
        total += len(due)
    return total


def cmd_run(args: argparse.Namespace) -> int:
    if args.speed:
        return cmd_speed(args)
    require_linux()
    rows = systems.load_rows(systems.ADAPTERS_ROOT)
    chosen = systems.select_rows(rows, args.system)
    entries = thresholds.load_thresholds(args.thresholds, rows) if args.thresholds else []
    datasets: list[str] = args.dataset or list(ACCURACY_DATASETS)
    chunks = [schedule.CHUNK_SAMPLES[ms] for ms in args.chunk_ms or schedule.DEFAULT_CHUNK_MS]
    order = [row.name for row in rows]
    ran: set[Path] = set()
    failed: list[schedule.JobResult] = []

    def launch(job: schedule.Job, cpu: int) -> schedule.Proc:
        if args.force:  # only now: sync and memory check have passed, and a job that never starts keeps its run
            # its rows go first, with the same run id they would otherwise keep: a stop before the rescore leaves it due
            score.drop_run_results(job.dataset, job.row.name, job.chunk_samples, order, resamples=RESAMPLES)
            schedule.discard_runs([job])
        return schedule.launch_job(job, cpu)

    with schedule.bench_lock("run"):
        schedule.require_no_drivers()
        runnable, skipped = schedule.split_missing_weights(chosen)
        for message in skipped:
            print(message, file=sys.stderr)
        for dataset, names in schedule.TOO_LONG.items():
            if dataset in datasets and (left_out := [row.name for row in runnable if row.name in names]):
                print(
                    f"skipping {', '.join(left_out)} on {dataset}: the recording does not fit in memory",
                    file=sys.stderr,
                )
        jobs = schedule.plan_jobs(runnable, datasets, chunks)
        # of every row and chunk size, before the jobs: a broken adapter must not stop the command after hours
        current_runs = {job.run_id for job in schedule.plan_jobs(rows, datasets, list(schedule.CHUNK_SAMPLES.values()))}
        todo = schedule.pending_jobs(jobs, args.force)
        if todo:
            schedule.check_cache(sorted({job.dataset for job in todo}))  # only datasets that need audio now
            schedule.sync_environments({job.row.adapter_dir for job in todo})
            results = schedule.run_jobs(
                todo, _cpus(args.jobs), schedule.read_mem_available_mb(),
                memory_mb=schedule.job_memory_mb, launch=launch, sleep=time.sleep,
            )  # fmt: skip
            for result in results:
                if result.returncode == 0:
                    ran.add(result.job.out_dir)
                else:
                    failed.append(result)
                    log = result.job.out_dir / "predict.log"
                    print(f"failed: {result.job.label} (exit {result.returncode}); log: {log}", file=sys.stderr)
        meta_extra.complete_runs(jobs)
        scored = _score(datasets, jobs, ran, order, entries, current_runs)  # after the jobs: never next to adapters
    for dataset in dict.fromkeys(datasets):  # also when nothing was due: the table is the result
        table = results_dir() / f"{dataset}.md"
        if table.is_file():
            print(table.read_text(), end="")
    print(f"ran {len(ran) + len(failed)} jobs, {len(failed)} failed; scored {scored} runs")
    return 1 if failed else 0


def cmd_speed(args: argparse.Namespace) -> int:
    require_linux()
    rows = systems.load_rows(systems.ADAPTERS_ROOT)
    selected = systems.select_rows(rows, args.system)
    chunks = [schedule.CHUNK_SAMPLES[ms] for ms in args.chunk_ms or schedule.DEFAULT_CHUNK_MS]
    runs = speed.DEFAULT_RUNS if args.runs is None else args.runs
    failed: list[speed.UnitResult] = []

    def write_table() -> str:
        return score.write_speed_results(
            [row for row in rows if schedule.row_rate(row) == schedule.SAMPLE_RATE],  # no 8 kHz row has a figure
            lambda row, chunk: schedule.current_run_id(row, speed.TIMING_DATASET, chunk),
            list(schedule.CHUNK_SAMPLES.values()),
            speed.predict_run_ids,
            [row.name for row in rows],
        )  # every unit on disk, not only the selection

    with schedule.bench_lock("speed"):  # first: nothing else may run meanwhile (spec), predict jobs included
        schedule.require_no_drivers()
        for row in selected:
            if args.system and not row.causal:  # named by hand: say why nothing happens
                print(f"skipping {row.name}: not causal, no speed figure", file=sys.stderr)
            elif args.system and schedule.row_rate(row) != schedule.SAMPLE_RATE:
                print(f"skipping {row.name}: runs at 8 kHz, no speed figure", file=sys.stderr)
        timed = [row for row in selected if row.causal and schedule.row_rate(row) == schedule.SAMPLE_RATE]
        runnable, skipped = schedule.split_missing_weights(timed)
        for message in skipped:
            print(message, file=sys.stderr)
        if not runnable:
            raise SystemExit(
                "no row to time: every selected row is not causal, runs at a rate other than 16 kHz or has no weights"
            )
        units = speed.plan_units(runnable, chunks)
        # a bare campaign resumes: it keeps units that were timed with fewer runs
        pending = [unit for unit in units if unit.due(args.runs or 0)]
        for unit in units:
            if unit not in pending and unit.due(runs):
                print(
                    f"keeping {unit.label}, timed with fewer than {runs} runs; --runs {runs} times it again",
                    file=sys.stderr,
                )
        if pending:
            schedule.check_cache([speed.TIMING_DATASET])
            schedule.sync_environments({unit.row.adapter_dir for unit in pending})
            lane_cores = speed.lanes(topology.physical_cores())
            if wrong := [name for name in machine_record()["governor"] or [] if name != "performance"]:
                now = f"scaling governor is {', '.join(wrong)}, not performance"
                print(f"warning: {now}; the units timed now record it and count as finished", file=sys.stderr)
            try:
                results = speed.run_campaign(pending, lane_cores, runs, launch=speed.launch_unit, sleep=time.sleep)
            except BaseException:  # a stop: the table shows what is finished; its own failure must not hide the stop
                with suppress(Exception):
                    write_table()
                raise
            failed = [result for result in results if result.returncode != 0]
            if failed:  # each one was reported when it ended
                print(f"{len(failed)} of {len(results)} units failed", file=sys.stderr)
        table = write_table()
    print(table)
    return 1 if failed else 0


def cmd_backfill_meta(args: argparse.Namespace) -> int:
    require_linux()
    rows = systems.load_rows(systems.ADAPTERS_ROOT)
    wanted = {systems.find_row(rows, name).name for name in args.system or [row.name for row in rows]}
    chosen = [row for row in rows if row.name in wanted]
    datasets: list[str] = args.dataset or [d for d in DATASETS if (prepared_dir(d) / "manifest.parquet").is_file()]
    with schedule.bench_lock("backfill-meta"):
        schedule.require_no_drivers()
        report = meta_extra.backfill_meta(chosen, datasets, list(schedule.CHUNK_SAMPLES.values()))
    for path in report.updated:
        print(f"updated {path}")
    for path in report.skipped:
        print(
            f"skipping {path}: not the current run id of any selected dataset and chunk "
            "(another dataset, or its adapter, driver, manifest or lock changed)",
            file=sys.stderr,
        )
    print(f"updated {len(report.updated)} runs, {report.current} already complete, {len(report.skipped)} skipped")
    return 0


def cmd_difference(args: argparse.Namespace) -> int:
    """Print the table; it only reads finished runs, so it takes no lock."""
    rows = systems.load_rows(systems.ADAPTERS_ROOT)
    pairs = [(systems.find_row(rows, first), systems.find_row(rows, second)) for first, second in args.pair]
    entries = thresholds.load_thresholds(args.thresholds, rows) if args.thresholds else []
    found, levels = difference.compare(
        pairs, args.benchmark, entries=entries, chunk_samples=schedule.CHUNK_SAMPLES[args.chunk_ms],
        drop=args.drop, resamples=RESAMPLES,
    )  # fmt: skip
    change = "Change from 16 kHz to" if args.drop else "On"
    print(f"{change} {', '.join(map(str, args.benchmark))}, chunks of {args.chunk_ms} ms")
    chosen = {row.name: row for pair in pairs for row in pair}.values()
    datasets = [benchmark.dataset for benchmark in args.benchmark]
    for dataset in dict.fromkeys(datasets + [family(name) for name in datasets if args.drop]):
        used = (
            f"{row.name} {difference.threshold_of(row, entries, dataset):.4g} "
            f"({'default' if thresholds.settings_for(entries, row, dataset)[0].threshold is None else 'dev'})"
            for row in chosen
        )
        print(f"Thresholds on {dataset}: {', '.join(used)}")
    print(f"\n{difference.render(found, levels, pairs)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m openvad_bench")
    sub = parser.add_subparsers(dest="command", required=True)

    def selection(p: argparse.ArgumentParser) -> None:
        p.add_argument("--system", action="append", metavar="ROW", help="a row name; repeat for several (default: all)")
        p.add_argument(
            "--chunk-ms",
            action="append",
            type=int,
            choices=sorted(schedule.CHUNK_SAMPLES),
            help="default: 32 and 20; 10 is opt-in (for the latency comparison)",
        )
        p.add_argument(
            "--runs", type=int, help="timed runs per unit (with --speed; default 10); times units with fewer again"
        )

    p = sub.add_parser("prepare", help="write the manifest, labels and audio cache of a dataset")
    p.add_argument("dataset", choices=tuple(DATASETS))
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)

    p = sub.add_parser("fetch", help="download the pinned weights of a row")
    p.add_argument("row")

    p = sub.add_parser("verify", help="check that a row's end_sample is honest on real audio")
    p.add_argument("row")
    p.add_argument("--files", type=int, default=10)
    p.add_argument("--dataset", choices=tuple(DATASETS), help="default: the dataset of the row's sample rate")

    p = sub.add_parser("run", help="predict, then score, every row on the accuracy datasets")
    selection(p)
    p.add_argument("--dataset", action="append", choices=SCORED_DATASETS, help="default: both accuracy datasets")
    p.add_argument("--force", action="store_true", help="discard the finished and partial runs of the selection")
    p.add_argument("--jobs", type=int, help="at most this many jobs at once (default: one per physical core)")
    p.add_argument("--speed", action="store_true", help="run the speed campaign instead (same as `speed`)")
    p.add_argument(
        "--thresholds", type=Path, metavar="FILE", help="score at the thresholds of this TOML file, not the defaults"
    )

    p = sub.add_parser("speed", help="time every causal row on librivad-small, two lanes, one per L3 group")
    selection(p)

    p = sub.add_parser("backfill-meta", help="add the static fields to the meta.json of the current runs")
    p.add_argument("--system", action="append", metavar="ROW", help="a row name; repeat for several (default: all)")
    p.add_argument("--dataset", action="append", choices=DATASETS, help="default: every prepared dataset")

    p = sub.add_parser("difference", help="compare pairs of systems over a group of benchmarks, from the finished runs")
    p.add_argument(
        "--pair", action="append", nargs=2, required=True, metavar=("ROW", "ROW"),
        help="first minus second; repeat for several training seeds",
    )  # fmt: skip
    p.add_argument(
        "--benchmark", action="append", required=True, type=difference.parse_benchmark, metavar="DATASET[:[-]SOURCE]",
        help="a benchmark of the group, or only the files of one source, or (-) of every other; repeat for several",
    )  # fmt: skip
    p.add_argument("--drop", action="store_true", help="compare how much each system changes from the 16 kHz dataset")
    p.add_argument("--chunk-ms", type=int, choices=sorted(schedule.CHUNK_SAMPLES), default=32)
    p.add_argument("--thresholds", type=Path, metavar="FILE", help="as for `run`; without it the rows' defaults")
    return parser


def _check_flags(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.command in ("run", "speed") and args.runs is not None and args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.command != "run":
        return
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be at least 1")
    if args.speed:
        used = [
            flag
            for flag, value in (
                ("--dataset", args.dataset),
                ("--force", args.force),
                ("--jobs", args.jobs),
                ("--thresholds", args.thresholds),
            )
            if value
        ]
        if used:
            parser.error(f"--speed never runs together with {', '.join(used)}")
    elif args.runs is not None:
        parser.error("--runs needs --speed")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _check_flags(parser, args)
    handlers = {
        "prepare": cmd_prepare,
        "fetch": cmd_fetch,
        "verify": cmd_verify,
        "run": cmd_run,
        "speed": cmd_speed,
        "backfill-meta": cmd_backfill_meta,
        "difference": cmd_difference,
    }
    previous = {signum: signal.getsignal(signum) for signum in STOP_SIGNALS}
    try:
        for signum, handler in previous.items():  # as SystemExit, so that the children are taken down
            if handler != signal.SIG_IGN:  # `nohup` ignores SIGHUP: keep it so
                signal.signal(signum, _stop)
        return handlers[args.command](args)
    except KeyboardInterrupt:
        return 130
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())
