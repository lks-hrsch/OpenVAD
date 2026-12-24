# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Pin the ten checkpoints of the second test of hypothesis 1 for the benchmark (branch exp/h1-repeat).

    OPENVAD_DATA_DIR=<the share> OPENVAD_TRAIN_CACHE=<the Medium cache> .venv/bin/python experiments/h1-repeat/pin.py

It checks the run folders, copies their weights to `experiments/h1-repeat` in the data folder, links the prepared
benchmarks there, and writes the rows into the openvad adapter's `system.toml` and one threshold per checkpoint into
`thresholds.toml` beside this file: the one with the best F1 on the whole clips of the validation cache, which holds no
test audio. Commit both before the first prediction. The benchmark then runs with
`OPENVAD_DATA_DIR=<the share>/experiments/h1-repeat`.
"""

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from openvad.weights import load_weights
from openvad_bench import metrics
from openvad_train.raw import data_dir
from openvad_train.train.cache import train_cache_dir
from openvad_train.train.data import SEGMENT, SmallSegments, pad_clips


ARMS = {"noline": {"no_phone_line": True}, "loss": {"packet_loss": True}}
RUNS = [f"medium-50k-{arm}-s{seed}" for arm in ARMS for seed in range(5)]
COMMIT = "e0b3db561f4a83e0a938c139f6794b96a4d046d2"  # adds rule.md; all ten were trained from it
SYSTEM_TOML = Path(__file__).parents[2] / "benchmarking/adapters/openvad/system.toml"
THRESHOLDS = Path(__file__).with_name("thresholds.toml")
VERSION = "0.1.0"  # of the adapter


def check(runs: Sequence[str]) -> dict[str, float]:
    """The validation AUC of the saved weights of every run, once all are complete and differ in arm and seed only."""
    best, caches = {}, []
    for name in runs:
        folder = data_dir() / "runs" / name
        config = json.loads((folder / "config.json").read_text())
        arm, seed = name.removeprefix("medium-50k-").rsplit("-s", 1)
        same = {"steps": 50_000, "batch_size": 128, "lr": 0.001, "representation": "log_mel", "backbone": "gru"}
        wanted = {**same, "seed": int(seed), "loudness": [-30, 10], **ARMS[arm]}
        if config["arguments"] != wanted or config["validation"] != "whole clips":
            raise SystemExit(f"{name}: trained with {config['arguments']}, expected {wanted} and whole clips")
        for part in (config, *config.get("resumed", [])):
            if part["commit"] != COMMIT or part["dirty"]:
                raise SystemExit(f"{name}: trained from {part['commit']}, dirty {part['dirty']}, expected {COMMIT}")
        lines = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
        validations = [line for line in lines if line["split"] == "validation"]
        if not validations or validations[-1]["step"] != wanted["steps"]:
            raise SystemExit(f"{name}: not finished")
        best[name] = max(line["auc"] for line in validations)
        caches.append(config["cache"])
    if any(cache != caches[0] for cache in caches):
        raise SystemExit("the runs were trained or validated on different caches")
    return best


def validation_scores(paths: Sequence[Path]) -> tuple[list[np.ndarray], np.ndarray]:
    """The float32 probabilities of every weights file, and the labels, on the whole validation clips."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = [load_weights(path).to(device).eval() for path in paths]
    clips = SmallSegments(train_cache_dir(), "validation", 0)
    loader = DataLoader(clips, batch_sampler=clips.batches(32 * SEGMENT), collate_fn=pad_clips, num_workers=4)
    probs: list[list[np.ndarray]] = [[] for _ in models]
    labels = []
    with torch.inference_mode():
        for audio, target in loader:
            scored = target != metrics.MASKED
            labels.append(target[scored].numpy())
            audio = audio.to(device)
            for model, out in zip(models, probs, strict=True):
                out.append(torch.sigmoid(model(audio)).cpu()[scored].numpy())
    return [np.concatenate(out) for out in probs], np.concatenate(labels)


def best_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """The score with the highest F1 as the threshold (the highest of equals), and that F1."""
    tp, fp = metrics.roc_counts(scores, labels)
    distinct = np.unique(scores[labels != metrics.MASKED])[::-1]
    f1 = 2 * tp / (tp + fp + tp[-1])
    at = int(np.argmax(f1))
    threshold = float(distinct[at])
    assert metrics.f1(metrics.confusion(scores, labels, threshold)) == f1[at]
    return threshold, float(f1[at])


def pin(runs: Sequence[str], out: Path, system_toml: Path, thresholds: Path) -> None:
    logged = check(runs)
    models = out / "models" / "openvad"
    models.mkdir(parents=True, exist_ok=True)
    (out / "benchmarks").mkdir(exist_ok=True)
    prepared = out / "benchmarks" / "prepared"
    if not prepared.is_symlink():
        prepared.symlink_to(data_dir() / "benchmarks" / "prepared")
    hashes = []
    for name in runs:
        weights = (data_dir() / "runs" / name / "model.safetensors").read_bytes()
        (models / f"{name}.safetensors").write_bytes(weights)
        hashes.append(hashlib.sha256(weights).hexdigest())
    scores, labels = validation_scores([models / f"{name}.safetensors" for name in runs])
    rows, entries = [], []
    print("run, sha256, AUC on the validation clips, threshold, F1 there, F1 at 0.5")
    for name, sha256, probs in zip(runs, hashes, scores, strict=True):
        area = metrics.auc(probs, labels)
        if abs(area - logged[name]) > 1e-4:  # other weights or other audio than in training
            raise SystemExit(f"{name}: validation AUC {area:.6f}, the run logged {logged[name]:.6f}")
        threshold, f1 = best_threshold(probs, labels)
        half = metrics.f1(metrics.confusion(probs, labels, 0.5))
        print(f"{name}, {sha256[:12]}, {area:.4f}, {threshold:.4f}, {f1:.4f}, {half:.4f}")
        variant = f'{{ run = "{name}", sha256 = "{sha256}" }}'
        rows.append(f'[[row]]\nname = "{name}"\nvariant = {variant}\nweights_sha256 = "{sha256}"\n')
        entries.append(f'[[threshold]]\nsystem = "{name}"\nversion = "{VERSION}"\nvalue = {threshold!r}\n')
    head = system_toml.read_text().partition("[[row]]")[0]
    system_toml.write_text(head + "\n".join(rows))
    thresholds.write_text("\n".join(entries))


if __name__ == "__main__":
    pin(RUNS, data_dir() / "experiments" / "h1-repeat", SYSTEM_TOML, THRESHOLDS)
