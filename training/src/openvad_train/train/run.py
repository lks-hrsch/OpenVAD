# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Train OpenVAD on the local cache into the run folder `$OPENVAD_DATA_DIR/runs/<name>/`.

`config.json` says what the run was started with, `metrics.jsonl` has one line per 100 steps and per validation,
`last.pt` is the checkpoint `--resume` continues from and `model.safetensors` holds the weights with the best
validation ROC AUC. SIGTERM and SIGINT finish the current step, write `last.pt` and exit with 0.
"""

import argparse
import asyncio
import json
import math
import os
import platform
import signal
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from torch import Tensor
from torch.utils.data import DataLoader

from openvad.model import OpenVAD
from openvad.weights import save_weights
from openvad_train.dataset.parquet_io import read_parquet
from openvad_train.dataset.provenance import git_state
from openvad_train.raw import data_dir, file_hash, write_json_atomic, write_text_atomic
from openvad_train.train.data import EpochBatches, SmallSegments
from openvad_train.train.step import load_checkpoint, masked_bce, save_checkpoint, seed_all, train_step


LOG_EVERY = 100  # steps
CHECK_EVERY = 500  # steps between two checkpoints, each followed by a validation
WORKERS = 4


def score(logits: Tensor, targets: Tensor) -> dict:
    """Mean loss, ROC AUC (None if a class is absent) and number of the frames that are not masked."""
    keep = targets < 2
    speech = (targets[keep] == 1).numpy()
    positive, negative = int(speech.sum()), int((~speech).sum())
    auc = None
    if positive and negative:
        # Ties share their mean rank, so a tied pair counts as half. Float32 scores would give float32 ranks.
        ranks = rankdata(logits[keep].double().numpy())
        auc = float((ranks[speech].sum() - positive * (positive + 1) / 2) / (positive * negative))
    return {"loss": masked_bce(logits, targets).item(), "auc": auc, "frames": positive + negative}


def evaluate(model: OpenVAD, segments: SmallSegments, snr_db: Sequence[float | None], batch_size: int) -> dict:
    """The `score` over all segments, and under `snr` over those of each SNR (`none`: a sample without one)."""
    model.eval()
    device = next(model.parameters()).device
    logits, targets = [], []
    with torch.no_grad():
        for audio, target in _loader(segments, batch_size=batch_size):
            logits.append(model(audio.to(device)).cpu())
            targets.append(target)
    logits, targets = torch.cat(logits), torch.cat(targets)
    by_snr = {}
    for snr in sorted(set(snr_db), key=lambda s: math.inf if s is None else s):
        rows = torch.tensor([s == snr for s in snr_db])
        by_snr["none" if snr is None else f"{snr:g}"] = score(logits[rows], targets[rows])
    return {**score(logits, targets), "snr": by_snr}


def run(args: argparse.Namespace, stop: Callable[[], bool]) -> None:
    """Train until `args.steps`, or until `stop`, asked once after each step, returns true."""
    # shortcut: the default of the cache contract; use `train_cache_dir` once `train/cache.py` is merged
    cache = Path(os.environ.get("OPENVAD_TRAIN_CACHE", "/tmp/openvad-train"))
    for split in ("train", "validation"):
        if not (cache / f"{split}.parquet").exists():
            raise SystemExit(f"no {split} cache in {cache}; build it with: just train-cache {split}")
    segments = SmallSegments(cache, "train", args.seed)
    validation = SmallSegments(cache, "validation", args.seed)
    snr_db = asyncio.run(read_parquet(cache / "validation.parquet", ["snr_db"]))["snr_db"].to_list()

    seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = OpenVAD().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=args.steps)

    commit, dirty = git_state(Path(__file__).parent)
    code = {
        "commit": commit,
        "dirty": dirty,
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
    }
    config = {
        "arguments": {"steps": args.steps, "batch_size": args.batch_size, "lr": args.lr, "seed": args.seed},
        "cache": {
            split: {"rows": len(rows), "sha256": file_hash(cache / f"{split}.parquet", "sha256")}
            for split, rows in (("train", segments), ("validation", validation))
        },
        **code,
    }
    folder = data_dir() / "runs" / args.name
    last, metrics = folder / "last.pt", folder / "metrics.jsonl"
    step = 0
    if args.resume:
        if not (folder / "config.json").exists():
            raise SystemExit(f"nothing to resume in {folder}")
        started = json.loads((folder / "config.json").read_text())
        for key in ("arguments", "cache"):
            if started[key] != config[key]:
                raise SystemExit(f"{folder} was started with other {key}: {started[key]}, now {config[key]}")
        if last.exists():
            step, _ = load_checkpoint(last, model, optimizer, scheduler)
        config = {**started, "resumed": [*started.get("resumed", []), {"step": step, **code}]}
    else:
        try:
            folder.mkdir(parents=True)
        except FileExistsError:
            raise SystemExit(f"{folder} exists: continue it with --resume or choose another --name") from None
    write_json_atomic(folder / "config.json", config)

    # A run that was killed has train lines after its last checkpoint: those steps run again.
    lines = [json.loads(line) for line in metrics.read_text().splitlines()] if metrics.exists() else []
    lines = [line for line in lines if line["step"] <= step]
    write_text_atomic(metrics, "".join(json.dumps(line) + "\n" for line in lines))
    validated = {line["step"]: line["auc"] for line in lines if line["split"] == "validation"}
    best = max((auc for auc in validated.values() if auc is not None), default=-math.inf)

    def log(split: str, values: dict) -> None:
        line = json.dumps({"step": step, "split": split, **values}, allow_nan=False)
        print(line, flush=True)
        with metrics.open("a") as file:
            file.write(line + "\n")

    def validate() -> None:
        nonlocal best
        scores = evaluate(model, validation, snr_db, args.batch_size)
        better = scores["auc"] is not None and scores["auc"] > best
        if better:
            best = scores["auc"]
            save_weights(model, folder / "model.tmp")
            os.replace(folder / "model.tmp", folder / "model.safetensors")
        log("validation", {"best": better, **scores})

    def is_due() -> bool:
        return step % CHECK_EVERY == 0 or step == args.steps

    if step and is_due() and step not in validated:  # killed between the checkpoint and the end of its validation
        validate()
    batches = EpochBatches(len(segments), args.batch_size, args.seed, args.steps, first_step=step)
    results, began = [], time.perf_counter()
    for audio, targets in _loader(segments, batch_sampler=batches):
        lr = scheduler.get_last_lr()[0]
        results.append(train_step(model, optimizer, scheduler, audio.to(device), targets.to(device)))
        step += 1
        stopping = stop()
        if step % LOG_EVERY == 0 or step == args.steps or stopping:
            loss, norm = np.mean(results, axis=0).tolist()
            log("train", {"loss": loss, "grad_norm": norm, "lr": lr, "seconds": time.perf_counter() - began})
            results = []
        if is_due() or stopping:
            save_checkpoint(last, model, optimizer, scheduler, step, args.seed)
        if is_due():
            validate()
        if not results:
            began = time.perf_counter()
        if stopping:
            print(f"stopped at step {step}; continue with --resume", flush=True)
            break


def _loader(segments: SmallSegments, **batches) -> DataLoader:
    return DataLoader(
        segments,
        num_workers=WORKERS,
        worker_init_fn=_ignore_signals,
        pin_memory=torch.cuda.is_available(),
        **batches,
    )


def _ignore_signals(_worker: int) -> None:
    """Ctrl+C and a shutdown signal every process: a worker that died would end the run without its checkpoint."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="the run folder")
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3, help="the peak of the one-cycle schedule")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="continue the run; repeat its other arguments")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    signals = []  # not a threading.Event: a second signal inside its `set` would deadlock
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda number, _: signals.append(number))
    # ADR 0015: what CUDA needs to repeat a run.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)  # the workstation is shared, and the GPU does the work
    run(args, lambda: bool(signals))


if __name__ == "__main__":
    main()
