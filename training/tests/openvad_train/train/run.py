# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from openvad.weights import load_weights
from openvad_train.raw import file_hash
from openvad_train.train import run
from openvad_train.train.data import SmallSegments


SNRS = [None, 0.0, -5.0]


def write_split(folder: Path, split: str, rows: int) -> None:
    """`rows` samples of 4 s in the cache contract's format: loud noise where the label is speech, quiet elsewhere."""
    rng = np.random.default_rng(rows)
    labels = rng.integers(0, 3, (rows, 40), np.uint8).repeat(10, axis=1)
    gain = np.where(labels == 1, 2000, 500).repeat(160, axis=1)
    (gain * rng.standard_normal(gain.shape)).astype("<i2").tofile(folder / f"{split}.pcm")
    pl.DataFrame(
        {
            "sample_id": [f"{split}-{i}" for i in range(rows)],
            "source": ["librispeech"] * rows,
            "language": ["en"] * rows,
            "condition": ["clean"] * rows,
            "snr_db": [SNRS[i % 3] for i in range(rows)],
            "band": ["wide"] * rows,
            "start": [64_000 * i for i in range(rows)],
            "samples": [64_000] * rows,
            "labels": labels.tolist(),
        },
        schema_overrides={"snr_db": pl.Float64, "labels": pl.List(pl.UInt8)},
    ).write_parquet(folder / f"{split}.parquet")


@pytest.fixture(autouse=True)
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "cache"
    folder.mkdir()
    write_split(folder, "train", 8)
    write_split(folder, "validation", 6)
    monkeypatch.setenv("OPENVAD_TRAIN_CACHE", str(folder))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(run, "WORKERS", 0)
    monkeypatch.setattr(run, "LOG_EVERY", 1)
    monkeypatch.setattr(run, "CHECK_EVERY", 3)
    return folder


class StopAfter:
    """A stop request that arrives during the given step of the run; with `crash` the run dies there instead."""

    def __init__(self, steps: int, crash: bool = False):
        self.left, self.crash = steps, crash

    def __call__(self) -> bool:
        self.left -= 1
        if self.left == 0 and self.crash:
            raise KeyboardInterrupt
        return self.left == 0


def train(tmp_path: Path, name: str, *options: str, stop: Callable[[], bool] = lambda: False) -> Path:
    arguments = ["--name", name, "--steps", "7", "--batch-size", "2", *options]
    run.run(run.parse_args(arguments), stop)
    return tmp_path / "data/runs" / name


def metrics(folder: Path, split: str | None = None) -> list[dict]:
    lines = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    for line in lines:
        line.pop("seconds", None)
    return [line for line in lines if split in (None, line["split"])]


def assert_same_run(a: Path, b: Path) -> None:
    assert metrics(a) == metrics(b)
    assert (a / "model.safetensors").read_bytes() == (b / "model.safetensors").read_bytes()
    first, second = (torch.load(folder / "last.pt", weights_only=True) for folder in (a, b))
    assert first["step"] == second["step"]
    assert first["scheduler"] == second["scheduler"]
    assert all(torch.equal(first["model"][name], second["model"][name]) for name in first["model"])
    for key, state in first["optimizer"]["state"].items():
        assert all(torch.equal(state[name], second["optimizer"]["state"][key][name]) for name in state)


def test_a_run_writes_its_files(tmp_path: Path, cache: Path) -> None:
    folder = train(tmp_path, "a", "--seed", "5")
    assert {p.name for p in folder.iterdir()} == {"config.json", "metrics.jsonl", "last.pt", "model.safetensors"}
    config = json.loads((folder / "config.json").read_text())
    assert config["arguments"] == {"steps": 7, "batch_size": 2, "lr": 1e-3, "seed": 5}
    assert config["cache"] == {
        "train": {"rows": 8, "sha256": file_hash(cache / "train.parquet", "sha256")},
        "validation": {"rows": 6, "sha256": file_hash(cache / "validation.parquet", "sha256")},
    }
    assert {"commit", "dirty", "versions", "gpu"} <= config.keys()
    assert config["versions"]["torch"] == torch.__version__
    assert [line["step"] for line in metrics(folder, "train")] == [1, 2, 3, 4, 5, 6, 7]
    validation = metrics(folder, "validation")
    assert [line["step"] for line in validation] == [3, 6, 7]
    assert list(validation[0]["snr"]) == ["-5", "0", "none"]
    assert torch.load(folder / "last.pt", weights_only=True)["step"] == 7


def test_a_train_line_is_the_mean_since_the_line_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    every = metrics(train(tmp_path, "a", "--steps", "5"), "train")
    monkeypatch.setattr(run, "LOG_EVERY", 2)
    lines = metrics(train(tmp_path, "b", "--steps", "5"), "train")
    assert [line["step"] for line in lines] == [2, 4, 5]
    for line, steps in zip(lines, [every[0:2], every[2:4], every[4:5]], strict=True):
        for key in ("loss", "grad_norm"):
            assert line[key] == pytest.approx(np.mean([s[key] for s in steps]))


@pytest.mark.parametrize("stop", [StopAfter(2), StopAfter(3), StopAfter(4), StopAfter(5, crash=True)])
def test_a_resumed_run_equals_an_uninterrupted_one(tmp_path: Path, stop: StopAfter) -> None:
    whole = train(tmp_path, "whole")
    if stop.crash:
        with pytest.raises(KeyboardInterrupt):
            train(tmp_path, "resumed", stop=stop)
    else:
        train(tmp_path, "resumed", stop=stop)
    folder = tmp_path / "data/runs/resumed"
    stopped = torch.load(folder / "last.pt", weights_only=True)["step"]
    assert stopped < 7
    assert_same_run(whole, train(tmp_path, "resumed", "--resume"))
    resumed = json.loads((folder / "config.json").read_text())["resumed"]
    assert [entry["step"] for entry in resumed] == [stopped]
    assert "commit" in resumed[0]


def test_a_run_that_died_before_its_first_checkpoint_starts_again(tmp_path: Path) -> None:
    with pytest.raises(KeyboardInterrupt):
        train(tmp_path, "resumed", stop=StopAfter(2, crash=True))
    assert not (tmp_path / "data/runs/resumed/last.pt").exists()
    assert_same_run(train(tmp_path, "whole"), train(tmp_path, "resumed", "--resume"))


@pytest.mark.parametrize("step", [3, 7])
def test_resume_makes_up_for_a_validation_that_was_cut_off(tmp_path: Path, step: int) -> None:
    whole = train(tmp_path, "whole")
    folder = train(tmp_path, "resumed", stop=StopAfter(step))
    lines = (folder / "metrics.jsonl").read_text().splitlines(keepends=True)
    assert json.loads(lines[-1])["split"] == "validation"
    (folder / "metrics.jsonl").write_text("".join(lines[:-1]))
    assert_same_run(whole, train(tmp_path, "resumed", "--resume"))


def test_the_kept_weights_are_the_best_ones_of_the_metrics(
    tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run, "CHECK_EVERY", 1)
    train(tmp_path, "a", "--lr", "0.3", stop=StopAfter(1))
    folder = train(tmp_path, "a", "--lr", "0.3", "--resume", stop=StopAfter(2))
    best, *later = metrics(folder, "validation")
    # This rate wrecks the model in the second step. The best value must also survive the resume.
    assert max(line["auc"] for line in later) < best["auc"] - 0.1
    assert [line["best"] for line in (best, *later)] == [True, False, False]
    kept = load_weights(folder / "model.safetensors")
    scores = run.evaluate(kept, SmallSegments(cache, "validation", 0), [0.0] * 6, 2)
    assert scores["auc"] == pytest.approx(best["auc"], abs=1e-4)
    assert scores["loss"] == pytest.approx(best["loss"], abs=1e-4)


def test_scores_leave_out_masked_frames_and_count_ties_as_half() -> None:
    rng = np.random.default_rng(0)
    logits = torch.from_numpy(rng.integers(-4, 5, (3, 40)).astype(np.float32))
    targets = torch.from_numpy(rng.integers(0, 3, (3, 40)).astype(np.uint8))
    speech, other = logits[targets == 1], logits[targets == 0]
    pairs = (speech[:, None] > other).double() + 0.5 * (speech[:, None] == other).double()
    loss = torch.cat([torch.nn.functional.softplus(-speech), torch.nn.functional.softplus(other)]).mean()
    scores = run.score(logits, targets)
    assert scores["auc"] == pytest.approx(pairs.mean().item(), abs=1e-12)
    assert scores["loss"] == pytest.approx(loss.item(), abs=1e-6)
    assert scores["frames"] == len(speech) + len(other)


def test_the_auc_of_a_single_class_is_null() -> None:
    assert run.score(torch.zeros(1, 4), torch.tensor([[1, 1, 2, 1]], dtype=torch.uint8))["auc"] is None


def test_each_snr_is_scored_on_its_own_rows(cache: Path) -> None:
    torch.manual_seed(0)
    model, segments = run.OpenVAD(), SmallSegments(cache, "validation", 0)
    scores = run.evaluate(model, segments, [SNRS[i % 3] for i in range(6)], 4)
    for first, key in enumerate(["none", "0", "-5"]):
        audio, targets = zip(*(segments[i] for i in (first, first + 3)), strict=True)
        with torch.no_grad():
            expected = run.score(model(torch.stack(audio)), torch.stack(targets))
        assert scores["snr"][key] == pytest.approx(expected, abs=1e-6)


def test_a_run_that_diverges_keeps_the_checkpoint_before(tmp_path: Path) -> None:
    folder = train(tmp_path, "a", "--lr", "1e30", stop=StopAfter(1))
    before = (folder / "last.pt").read_bytes()
    with pytest.raises(FloatingPointError):
        train(tmp_path, "a", "--lr", "1e30", "--resume")
    assert (folder / "last.pt").read_bytes() == before


def test_an_existing_folder_without_resume_is_an_error(tmp_path: Path) -> None:
    folder = train(tmp_path, "a", stop=StopAfter(1))
    before = (folder / "last.pt").read_bytes()
    with pytest.raises(SystemExit, match="--resume"):
        train(tmp_path, "a")
    assert (folder / "last.pt").read_bytes() == before


def test_resume_without_a_run_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="nothing to resume"):
        train(tmp_path, "a", "--resume")


def test_resume_with_other_arguments_or_another_cache_is_an_error(tmp_path: Path, cache: Path) -> None:
    train(tmp_path, "a", stop=StopAfter(1))
    with pytest.raises(SystemExit, match="other arguments"):
        train(tmp_path, "a", "--resume", "--lr", "0.1")
    write_split(cache, "train", 9)
    with pytest.raises(SystemExit, match="other cache"):
        train(tmp_path, "a", "--resume")


@pytest.mark.parametrize("split", ["train", "validation"])
def test_a_missing_cache_names_the_command_that_builds_it(tmp_path: Path, cache: Path, split: str) -> None:
    (cache / f"{split}.parquet").unlink()
    with pytest.raises(SystemExit, match=f"just train-cache {split}"):
        train(tmp_path, "a")
    assert not (tmp_path / "data/runs").exists()


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGINT])
def test_a_signal_to_the_whole_process_group_ends_the_run_with_a_checkpoint(
    tmp_path: Path, number: signal.Signals
) -> None:
    command = [sys.executable, "-m", "openvad_train.train.run", "--name", "a", "--steps", "100000", "--batch-size", "1"]
    folder = tmp_path / "data/runs/a"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    with subprocess.Popen(command, env=env, start_new_session=True) as process:  # with the real loader workers
        try:
            deadline = time.monotonic() + 100
            while not (folder / "metrics.jsonl").exists() or not (folder / "metrics.jsonl").read_text():
                assert process.poll() is None
                assert time.monotonic() < deadline
                time.sleep(0.05)
            os.killpg(process.pid, number)
            assert process.wait(timeout=60) == 0
        finally:
            process.kill()
    step = torch.load(folder / "last.pt", weights_only=True)["step"]
    assert step >= 100
    assert metrics(folder, "train")[-1]["step"] == step
