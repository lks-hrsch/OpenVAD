# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Train OpenVAD on the local cache into the run folder `$OPENVAD_DATA_DIR/runs/<name>/`.

`config.json` says what the run was started with, `metrics.jsonl` has one line per 100 steps and per validation,
`last.pt` is the checkpoint `--resume` continues from and `model.safetensors` holds the weights with the best
validation ROC AUC. SIGTERM, SIGINT and SIGHUP finish the current step, write `last.pt` and exit with 0.
"""

import argparse
import asyncio
import fcntl
import json
import math
import os
import platform
import signal
import subprocess
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from torch import Tensor
from torch.utils.data import DataLoader

from openvad.model import BACKBONES, REPRESENTATIONS, OpenVAD
from openvad.weights import parameter_count, save_weights
from openvad_train.dataset.parquet_io import read_parquet
from openvad_train.dataset.provenance import git_state, status_lines
from openvad_train.raw import cache_dir, data_dir, file_hash, take_share_lock, write_json_atomic, write_text_atomic
from openvad_train.train.cache import cached_tier, lock_cache, train_cache_dir
from openvad_train.train.data import SEGMENT, CachedSegments, EpochBatches, pad_clips
from openvad_train.train.step import load_checkpoint, masked_bce, save_checkpoint, seed_all, train_step


LOG_EVERY = 100  # steps
CHECK_EVERY = 500  # steps between two checkpoints, each followed by a validation
WORKERS = 4
REPO = Path(__file__).parent
AUDIO_OPTIONS = ("no_phone_line", "packet_loss", "gain", "line_noise", "low_pass", "upsampling", "loudness")
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)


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


def evaluate(model: OpenVAD, clips: CachedSegments, groups: Sequence[str], batch_size: int) -> dict:
    """The `score` over the frames of all clips, and under `snr` over those of each group; `groups` names that of each
    clip. A batch has no more audio than `batch_size` train segments, or is one clip.
    """
    model.eval()
    device = next(model.parameters()).device
    names = sorted(set(groups))
    group_of = torch.tensor([names.index(group) for group in groups])
    batches = clips.batches(batch_size * SEGMENT)
    logits, targets, members = [], [], []
    with torch.no_grad():
        for batch, (audio, target) in zip(
            batches, _loader(clips, batch_sampler=batches, collate_fn=pad_clips), strict=True
        ):
            keep = target < 2
            logits.append(model(audio.to(device)).cpu()[keep])
            targets.append(target[keep])
            members.append(group_of[batch][:, None].expand_as(keep)[keep])
    logits, targets, members = torch.cat(logits), torch.cat(targets), torch.cat(members)
    by_group = {name: score(logits[members == i], targets[members == i]) for i, name in enumerate(names)}
    return {**score(logits, targets), "snr": by_group}


def run(args: argparse.Namespace, stop: Callable[[], bool]) -> None:
    """Train until `args.steps`, or until `stop`, asked once after each step, returns true."""
    cache_dir().mkdir(parents=True, exist_ok=True)
    lock = take_share_lock(f"run-{args.name}")
    try:
        with lock_cache(train_cache_dir(), fcntl.LOCK_SH):
            _run(args, stop)
    finally:
        lock.unlink(missing_ok=True)


def _run(args: argparse.Namespace, stop: Callable[[], bool]) -> None:
    cache = train_cache_dir()
    for split in ("train", "validation"):
        if not all((cache / f"{split}.{kind}").is_file() for kind in ("parquet", "pcm")):
            raise SystemExit(f"no {split} cache in {cache}; build it with: just train-cache {split}")
    folder = data_dir() / "runs" / args.name
    last, metrics = folder / "last.pt", folder / "metrics.jsonl"
    if args.resume and not (folder / "config.json").exists():
        raise SystemExit(f"nothing to resume in {folder}")
    if not args.resume and folder.exists():
        raise SystemExit(f"{folder} exists: continue it with --resume or choose another --name")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    environment = _environment(device)
    if environment["dirty"] is not False and not args.allow_dirty:
        raise SystemExit("the code is not committed, so nobody could repeat this run: commit it or pass --allow-dirty")

    line = {"gain_db": args.gain, "line_noise": args.line_noise, "low_pass": args.low_pass}
    channel = {
        "phone_line": not args.no_phone_line,
        "packet_loss": args.packet_loss,
        "upsampling": args.upsampling,
        "loudness": args.loudness,
        **line,
    }
    segments = CachedSegments(cache, "train", args.seed, **channel)
    validation = CachedSegments(cache, "validation", args.seed)
    rows = asyncio.run(read_parquet(cache / "validation.parquet", ["condition", "snr_db"]))
    # A row without an SNR is clean, has a competing talker or is used as it is: three groups, not one.
    groups = [condition if snr is None else f"{snr:g}" for condition, snr in rows.iter_rows()]
    config = {
        "arguments": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seed": args.seed,
            "representation": args.representation,
            "backbone": args.backbone,
            # Only when on: runs from before these options stay resumable.
            **{key: vars(args)[key] for key in AUDIO_OPTIONS if vars(args)[key]},
        },
        "cache": {
            "tier": cached_tier(cache / "train.parquet"),
            **{
                split: {
                    "rows": n,
                    "index_sha256": file_hash(cache / f"{split}.parquet", "sha256"),
                    "audio_sha256": file_hash(cache / f"{split}.pcm", "sha256"),
                }
                for split, n in (("train", len(segments)), ("validation", len(validation)))
            },
        },
        "validation": "whole clips",  # runs without this entry had the first 4 s of each
    }

    seed_all(args.seed)
    model = OpenVAD(args.representation, args.backbone).to(device)
    parameters, peaks = _parameter_groups(model, args.lr)
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, peaks, total_steps=args.steps)
    step, now = 0, datetime.now(UTC).isoformat(timespec="seconds")
    if args.resume:
        started = json.loads((folder / "config.json").read_text())
        if "validation" not in started:
            raise SystemExit(
                f"{folder} validated on the first 4 s of each clip and a run now does on whole clips, so its scores "
                "before and after a resume would not compare: start a new run"
            )
        for key, value in config.items():
            if started.get(key) != value:
                raise SystemExit(f"{folder} was started with other {key}: {started.get(key)}, now {value}")
        if started.get("gpu") and not environment["gpu"]:
            raise SystemExit(f"{folder} was started on a {started['gpu']}, and there is no GPU now")
        for key, value in environment.items():
            if started.get(key) != value:
                print(f"warning: {key} was {started.get(key)} at the start of the run and is {value} now", flush=True)
        if last.exists():
            step, _ = load_checkpoint(last, model, optimizer, scheduler)
        config = {**started, "resumed": [*started.get("resumed", []), {"step": step, "time": now, **environment}]}
    else:
        config = {**config, "parameters": parameter_count(model), "time": now, **environment}
    batches = EpochBatches(len(segments), args.batch_size, args.seed, args.steps, first_step=step)
    folder.mkdir(parents=True, exist_ok=True)
    if environment["dirty"]:
        (folder / f"uncommitted-{step}.patch").write_bytes(_uncommitted())
    write_json_atomic(folder / "config.json", config)

    # A run that was killed has train lines after its last checkpoint: those steps run again.
    # The text after the last newline is a line that the kill cut in half.
    lines = [json.loads(line) for line in metrics.read_text().split("\n")[:-1]] if metrics.exists() else []
    lines = [line for line in lines if line["step"] <= step]
    write_text_atomic(metrics, "".join(json.dumps(line) + "\n" for line in lines))
    validated = {line["step"]: line["auc"] for line in lines if line["split"] == "validation"}
    best = max((auc for auc in validated.values() if auc is not None), default=-math.inf)

    def log(split: str, values: dict) -> None:
        line = json.dumps({"step": step, "split": split, **values}, allow_nan=False)
        print(line, flush=True)
        with metrics.open("a") as file:
            file.write(line + "\n")

    def log_train() -> None:
        loss, norm, _ = np.mean(results, axis=0).tolist()
        seconds = time.perf_counter() - began
        rate = results[-1][2]
        log("train", {"steps": len(results), "loss": loss, "grad_norm": norm, "lr": rate, "seconds": seconds})

    def validate() -> None:
        nonlocal best
        scores = evaluate(model, validation, groups, args.batch_size)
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
    results, began = [], time.perf_counter()  # (loss, gradient norm, rate) of each step since the last train line
    for audio, targets in _loader(segments, batch_sampler=batches):
        lr = scheduler.get_last_lr()[0]
        try:
            loss, norm = train_step(model, optimizer, scheduler, audio.to(device), targets.to(device))
        except FloatingPointError as error:
            if results:
                log_train()
            step += 1
            log("failed", {"error": str(error)})
            raise
        results.append((loss, norm, lr))
        step += 1
        stopping = stop()
        if step % LOG_EVERY == 0 or step == args.steps or stopping:
            log_train()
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


def _parameter_groups(model: OpenVAD, lr: float) -> tuple[list[dict], list[float]]:
    """The groups of the optimiser and the peak rate of each.

    PCEN's parameters have their own: ten times the rate of the rest, as notebook 07 trained them, and no weight decay,
    which would pull s, alpha, delta and r towards 1.
    """
    if model.representation != "pcen":
        return [{"params": list(model.parameters())}], [lr]
    rest = [p for name, p in model.named_parameters() if not name.startswith("pcen.")]
    return [{"params": rest}, {"params": list(model.pcen.parameters()), "weight_decay": 0.0}], [lr, 10 * lr]


def _environment(device: str) -> dict:
    """What a resumed run should share with its start."""
    commit, dirty = git_state(REPO)
    return {
        "commit": commit,
        "dirty": dirty,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
        },
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "host": platform.node(),
    }


def _uncommitted() -> bytes:
    """The changed and untracked files by name, then the changes as a patch, which `git apply` takes as it is."""
    command = ["git", "diff", "--no-ext-diff", "--binary", "HEAD"]
    diff = subprocess.run(command, cwd=REPO, capture_output=True, check=True).stdout
    return "\n".join([*status_lines(REPO, limit=1000), "", ""]).encode() + diff


def _loader(segments: CachedSegments, **batches) -> DataLoader:
    return DataLoader(
        segments,
        num_workers=WORKERS,
        worker_init_fn=_ignore_signals,
        pin_memory=torch.cuda.is_available(),
        **batches,
    )


def _ignore_signals(_worker: int) -> None:
    """Ctrl+C and a shutdown signal every process: a worker that died would end the run without its checkpoint."""
    for number in STOP_SIGNALS:
        signal.signal(number, signal.SIG_IGN)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="the run folder")
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--lr", type=float, default=1e-3, help="the peak of the one-cycle schedule; PCEN takes ten times it"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--representation", choices=REPRESENTATIONS, default="log_mel", help="the input of the model")
    parser.add_argument("--backbone", choices=BACKBONES, default="gru", help="what follows the first convolutions")
    parser.add_argument("--no-phone-line", action="store_true", help="leave out the 8 kHz and G.711 step in training")
    parser.add_argument("--packet-loss", action="store_true", help="add lost and concealed packets to the train audio")
    # Lists, as `config.json` gives them back. The ranges bring the simulated calls close to CallHome. That of the noise
    # holds in front of the narrowband step, which takes 3 dB off white noise with the upper half of the band.
    line = parser.add_argument_group("line of the simulated calls in the train audio, each drawn per sample")
    line.add_argument("--gain", action="store_const", const=[-8, 0], help="gain of -8 to 0 dB")
    line.add_argument("--line-noise", action="store_const", const=[-66, -54], help="white noise of -66 to -54 dBFS")
    line.add_argument("--low-pass", action="store_const", const=[3300, 3500], help="edge at 3.3 to 3.5 kHz, on half")
    parser.add_argument(
        "--upsampling", action="store_true", help="narrowband train audio as from other upsampling filters than ours"
    )
    parser.add_argument(
        "--loudness", action="store_const", const=[-30, 10], help="last step, on all train audio: gain of -30 to 10 dB"
    )
    parser.add_argument("--resume", action="store_true", help="continue the run; repeat its other arguments")
    parser.add_argument("--allow-dirty", action="store_true", help="run uncommitted code and save its changes")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    signals = []  # not a threading.Event: a second signal inside its `set` would deadlock
    for number in STOP_SIGNALS:
        if signal.getsignal(number) is not signal.SIG_IGN:  # `nohup` has SIGHUP ignored: keep it so
            signal.signal(number, lambda number, _: signals.append(number))
    # ADR 0015: what CUDA needs to repeat a run.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)  # the workstation is shared, and the GPU does the work
    run(args, lambda: bool(signals))


if __name__ == "__main__":
    main()
