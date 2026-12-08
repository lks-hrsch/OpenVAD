# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Command line of the driver: predict, time, verify and fetch one adapter system."""

import argparse
import importlib
import sys
from collections.abc import Sequence
from pathlib import Path

from .machine import require_single_thread_env
from .run import predict


def _chunk_samples(text: str) -> int | None:
    """Parse `--chunk-samples`: an integer, or `none` for a non-causal system."""
    return None if text == "none" else int(text)


def _cores(text: str) -> list[int]:
    """Parse `--cores 1,2,3` into a list of logical CPUs."""
    return [int(c) for c in text.split(",")]


def build_parser() -> argparse.ArgumentParser:
    """Return the parser with the four subcommands of the interface contract."""
    parser = argparse.ArgumentParser(prog="python -m openvad_bench_driver")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser, *, data: bool = True) -> None:
        """Add the flags every command shares; `data` adds the system, manifest and cache flags."""
        p.add_argument("--adapter", required=True, help="adapter module, e.g. openvad_adapter_silero")
        p.add_argument("--weights-dir", type=Path, required=True)
        if data:
            p.add_argument("--system", required=True, help="row name in the module's SYSTEMS")
            p.add_argument("--manifest", type=Path, required=True)
            p.add_argument("--cache", type=Path, required=True)

    p = sub.add_parser("predict", help="write predictions, events and meta.json for a manifest")
    common(p)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chunk-samples", type=_chunk_samples, required=True, help="N, or none for a non-causal system")
    p.add_argument("--part-size", type=int, default=256)

    p = sub.add_parser("time", help="time a causal system and write timing.json")
    common(p)
    p.add_argument("--chunk-samples", type=int, required=True)
    p.add_argument("--cores", type=_cores, required=True, help="logical cpus to rotate over, e.g. 1,2,3")
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--out", type=Path, required=True)

    p = sub.add_parser("verify", help="check that end_sample is honest on real audio")
    common(p)
    p.add_argument("--files", type=int, default=10)

    p = sub.add_parser("fetch", help="download the system's pinned weights")
    common(p, data=False)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one subcommand and return its exit code."""
    args = build_parser().parse_args(argv)
    if args.command == "fetch":
        args.weights_dir.mkdir(parents=True, exist_ok=True)
        importlib.import_module(args.adapter).fetch(args.weights_dir)
        return 0
    try:
        require_single_thread_env()
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.command == "predict":
        predict(
            args.adapter,
            args.system,
            args.manifest,
            args.cache,
            args.out,
            args.chunk_samples,
            args.weights_dir,
            args.part_size,
        )
        return 0
    # Looked up by name so that this file does not change when D3 (timing.py) and D4 (verify.py) land.
    module, function = {"time": ("timing", "cmd_time"), "verify": ("verify", "cmd_verify")}[args.command]
    return getattr(importlib.import_module(f".{module}", __package__), function)(args)


if __name__ == "__main__":
    raise SystemExit(main())
