# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Pin the 13 checkpoints of hypothesis 1 for the benchmark (branch exp/h1, never merged).

    OPENVAD_DATA_DIR=<the share> uv run python experiments/h1/pin.py

It checks the run folders, copies their weights to `experiments/h1` in the data folder, links the prepared
benchmarks there, and writes the rows into the openvad adapter's `system.toml` and one threshold per checkpoint into
`thresholds.toml` beside this file: the one with the best F1 on the whole clips of the validation cache, which holds no
test audio. (The runs validated on the first 4 s of each clip, where the best thresholds are higher by about 0.17.)
Commit both before the first prediction. The benchmark then runs with `OPENVAD_DATA_DIR=<the share>/experiments/h1`.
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
from openvad_train.dataset.labels import SAMPLE_RATE
from openvad_train.raw import data_dir
from openvad_train.train import data
from openvad_train.train.cache import train_cache_dir


ARMS = {"-noline": {"no_phone_line": True}, "": {}, "-loss": {"packet_loss": True}}
SEEDS = {"-noline": 5, "": 3, "-loss": 5}  # the first and the last arm decide
RUNS = [f"small-logmel-gru{arm}-s{seed}" for arm in ARMS for seed in range(SEEDS[arm])]
SYSTEM_TOML = Path(__file__).parents[2] / "benchmarking/adapters/openvad/system.toml"
THRESHOLDS = Path(__file__).with_name("thresholds.toml")
VERSION = "0.1.0"  # of the adapter


def check(runs: Sequence[str]) -> dict[str, float]:
    """The validation AUC of the saved weights of every run, once all are complete and differ in arm and seed only."""
    best, caches = {}, []
    for name in runs:
        folder = data_dir() / "runs" / name
        config = json.loads((folder / "config.json").read_text())
        arm, seed = name.removeprefix("small-logmel-gru").rsplit("-s", 1)
        same = {"steps": 10_000, "batch_size": 128, "lr": 0.001, "representation": "log_mel", "backbone": "gru"}
        wanted = {**same, "seed": int(seed), **ARMS[arm]}
        if config["arguments"] != wanted or config["dirty"]:
            raise SystemExit(f"{name}: trained with {config['arguments']}, dirty {config['dirty']}, expected {wanted}")
        lines = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
        validations = [line for line in lines if line["split"] == "validation"]
        if not validations or validations[-1]["step"] != wanted["steps"]:
            raise SystemExit(f"{name}: not finished")
        best[name] = max(line["auc"] for line in validations)
        caches.append(config["cache"])
    if any(cache != caches[0] for cache in caches):
        raise SystemExit("the runs were trained or validated on different caches")
    return best


def validation_scores(paths: Sequence[Path], seconds: int) -> tuple[list[np.ndarray], np.ndarray]:
    """The float32 probabilities of every weights file, and the labels, on the first `seconds` of each clip."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = [load_weights(path).to(device) for path in paths]
    data.SEGMENT, data._FRAMES = seconds * SAMPLE_RATE, seconds * SAMPLE_RATE // data.STRIDE
    probs: list[list[np.ndarray]] = [[] for _ in models]
    labels = []
    with torch.inference_mode():
        for audio, target in DataLoader(data.SmallSegments(train_cache_dir(), "validation", 0), batch_size=32):
            scored = target != metrics.MASKED
            labels.append(target[scored].numpy())
            for model, out in zip(models, probs, strict=True):
                out.append(torch.sigmoid(model(audio.to(device))).cpu()[scored].numpy())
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
    paths = [models / f"{name}.safetensors" for name in runs]
    start, start_labels = validation_scores(paths, 4)  # what the runs logged
    scores, labels = validation_scores(paths, 64)  # whole clips: the longest has 53.5 s
    rows, entries = [], []
    print("run, sha256, AUC on the first 4 s, on whole clips, threshold, F1 there, F1 at 0.5")
    for name, sha256, first, probs in zip(runs, hashes, start, scores, strict=True):
        area = metrics.auc(first, start_labels)
        if abs(area - logged[name]) > 1e-4:  # other weights or other audio than in training
            raise SystemExit(f"{name}: validation AUC {area:.6f}, the run logged {logged[name]:.6f}")
        threshold, f1 = best_threshold(probs, labels)
        half = metrics.f1(metrics.confusion(probs, labels, 0.5))
        whole = metrics.auc(probs, labels)
        print(f"{name}, {sha256[:12]}, {area:.4f}, {whole:.4f}, {threshold:.4f}, {f1:.4f}, {half:.4f}")
        variant = f'{{ run = "{name}", sha256 = "{sha256}" }}'
        rows.append(f'[[row]]\nname = "{name}"\nvariant = {variant}\nweights_sha256 = "{sha256}"\n')
        entries.append(f'[[threshold]]\nsystem = "{name}"\nversion = "{VERSION}"\nvalue = {threshold!r}\n')
    head = system_toml.read_text().partition("[[row]]")[0]
    system_toml.write_text(head + "\n".join(rows))
    thresholds.write_text("\n".join(entries))


if __name__ == "__main__":
    pin(RUNS, data_dir() / "experiments" / "h1", SYSTEM_TOML, THRESHOLDS)
