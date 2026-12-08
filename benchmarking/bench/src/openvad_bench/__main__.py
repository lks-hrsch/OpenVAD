# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""python -m openvad_bench: prepare, fetch, verify, run and speed."""

import argparse
import logging
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from openvad_bench import prepare, schedule, score, systems, topology
from openvad_bench.paths import cache_dir, prepared_dir, results_dir
from openvad_bench.prepare import ACCURACY_DATASETS, DATASETS
from openvad_bench_driver.digest import file_sha256


DEFAULT_WORKERS = 4  # the share is IOPS-bound (a build is slowed by more readers); raise it with --workers
VERIFY_DATASET = "librivad-small"  # the smallest prepared dataset; verify reads 10 files of it
RESAMPLES = 1000  # bootstrap resamples per interval (04); the tests lower it
SCORED_MARK = "scored-labels.sha256"  # in a run directory: the labels.parquet it was last scored against
STOP_SIGNALS = (signal.SIGTERM, signal.SIGHUP)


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
    schedule.sync_environments([row.adapter_dir])
    command = schedule.driver_command(row, "fetch", "--weights-dir", str(systems.weights_dir(row)))
    return subprocess.run(command, env=schedule.child_env(one_thread=False), check=False).returncode


def cmd_verify(args: argparse.Namespace) -> int:
    row = _row(args.row)
    manifest = _manifest(args.dataset)
    runnable, skipped = schedule.split_missing_weights([row])
    if not runnable:
        raise SystemExit(skipped[0])
    schedule.check_cache([args.dataset])
    schedule.sync_environments([row.adapter_dir])
    command = schedule.driver_command(
        row, "verify", "--system", row.name, "--manifest", str(manifest), "--cache", str(cache_dir()),
        "--weights-dir", str(systems.weights_dir(row)), "--files", str(args.files),
    )  # fmt: skip
    with schedule.bench_lock(f"verify {row.name}"):  # the driver exits 2 without the single-thread variables
        return subprocess.run(command, env=schedule.child_env(), check=False).returncode


def _cpus(jobs: int | None) -> list[int]:
    cpus = [core.cpu for core in topology.physical_cores()]  # one thread per core, the SMT siblings stay idle
    if not cpus:
        raise SystemExit("no CPUs found under /sys/devices/system/cpu")
    return cpus[:jobs] if jobs else cpus


def _score(jobs: list[schedule.Job], ran: set[Path], order: list[str]) -> int:
    """Score the finished runs that were produced now or are not yet scored under their run id and the current labels;
    return how many."""
    total = 0
    for dataset in dict.fromkeys(job.dataset for job in jobs):  # first-seen order
        finished = [job for job in jobs if job.dataset == dataset and job.finished]
        if not finished:
            continue
        scored = score.scored_run_ids(dataset)
        labels = file_sha256(prepared_dir(dataset) / "labels.parquet")  # the run id covers the manifest only
        due = [
            job
            for job in finished
            if job.out_dir in ran
            or scored.get((job.row.name, job.chunk_samples)) != job.run_id
            or not (mark := job.out_dir / SCORED_MARK).is_file()  # gone with a run that `--force` replaced
            or mark.read_text() != labels
        ]
        if not due:
            continue
        prepared = score.load_prepared(dataset)
        frames = [score.score_run(job.out_dir, prepared, job.row, resamples=RESAMPLES) for job in due]
        score.write_results(dataset, frames, order, resamples=RESAMPLES)
        for job in due:
            (job.out_dir / SCORED_MARK).write_text(labels)
        print(f"{dataset}: scored {len(due)} runs; {results_dir() / f'{dataset}.md'}")
        total += len(due)
    return total


def cmd_run(args: argparse.Namespace) -> int:
    if args.speed:
        return cmd_speed(args)
    require_linux()
    rows = systems.load_rows(systems.ADAPTERS_ROOT)
    chosen = systems.select_rows(rows, args.system)
    datasets: list[str] = args.dataset or list(ACCURACY_DATASETS)
    chunks = [schedule.CHUNK_SAMPLES[ms] for ms in args.chunk_ms or sorted(schedule.CHUNK_SAMPLES, reverse=True)]
    ran: set[Path] = set()
    failed: list[schedule.JobResult] = []

    def launch(job: schedule.Job, cpu: int) -> schedule.Proc:
        if args.force:  # only now: sync and memory check have passed, and a job that never starts keeps its run
            schedule.discard_runs([job])
        return schedule.launch_job(job, cpu)

    with schedule.bench_lock("run"):
        runnable, skipped = schedule.split_missing_weights(chosen)
        for message in skipped:
            print(message, file=sys.stderr)
        jobs = schedule.plan_jobs(runnable, datasets, chunks)
        todo = schedule.pending_jobs(jobs, args.force)
        if todo:
            schedule.check_cache(sorted({job.dataset for job in todo}))  # only datasets that need audio now (Q12)
            schedule.sync_environments({job.row.adapter_dir for job in todo})
            results = schedule.run_jobs(
                todo, _cpus(args.jobs), schedule.read_mem_available_mb(),
                launch=launch, sleep=time.sleep,
            )  # fmt: skip
            for result in results:
                if result.returncode == 0:
                    ran.add(result.job.out_dir)
                else:
                    failed.append(result)
                    log = result.job.out_dir / "predict.log"
                    print(f"failed: {result.job.label} (exit {result.returncode}); log: {log}", file=sys.stderr)
        scored = _score(jobs, ran, [row.name for row in rows])  # after the jobs: never next to running adapters
    print(f"ran {len(ran) + len(failed)} jobs, {len(failed)} failed; scored {scored} runs")
    return 1 if failed else 0


def cmd_speed(args: argparse.Namespace) -> int:
    raise SystemExit("speed is not built yet (plan 05, task F4)")  # F4 replaces this body


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m openvad_bench")
    sub = parser.add_subparsers(dest="command", required=True)

    def selection(p: argparse.ArgumentParser) -> None:
        p.add_argument("--system", action="append", metavar="ROW", help="a row name; repeat for several (default: all)")
        p.add_argument(
            "--chunk-ms", action="append", type=int, choices=sorted(schedule.CHUNK_SAMPLES), help="default: 32 and 20"
        )
        p.add_argument("--runs", type=int, help="timed runs per unit (with --speed; default 10)")

    p = sub.add_parser("prepare", help="write the manifest, labels and audio cache of a dataset")
    p.add_argument("dataset", choices=DATASETS)
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)

    p = sub.add_parser("fetch", help="download the pinned weights of a row")
    p.add_argument("row")

    p = sub.add_parser("verify", help="check that a row's end_sample is honest on real audio")
    p.add_argument("row")
    p.add_argument("--files", type=int, default=10)
    p.add_argument("--dataset", choices=DATASETS, default=VERIFY_DATASET)

    p = sub.add_parser("run", help="predict, then score, every row on the accuracy datasets")
    selection(p)
    p.add_argument("--dataset", action="append", choices=ACCURACY_DATASETS, help="default: both accuracy datasets")
    p.add_argument("--force", action="store_true", help="discard the finished and partial runs of the selection")
    p.add_argument("--jobs", type=int, help="at most this many jobs at once (default: one per physical core)")
    p.add_argument("--speed", action="store_true", help="run the speed campaign instead (same as `speed`)")

    p = sub.add_parser("speed", help="time every causal row on librivad-small, two lanes, one per L3 group")
    selection(p)
    return parser


def _check_flags(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.command != "run":
        return
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be at least 1")
    if args.speed:
        used = [
            flag
            for flag, value in (("--dataset", args.dataset), ("--force", args.force), ("--jobs", args.jobs))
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
    for signum in STOP_SIGNALS:  # as SystemExit, so that `run_jobs` takes its children down
        if signal.getsignal(signum) != signal.SIG_IGN:  # `nohup` ignores SIGHUP: keep it so
            signal.signal(signum, _stop)
    handlers = {"prepare": cmd_prepare, "fetch": cmd_fetch, "verify": cmd_verify, "run": cmd_run, "speed": cmd_speed}
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
