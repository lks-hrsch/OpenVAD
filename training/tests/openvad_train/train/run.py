# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import fcntl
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
from openvad_train.raw import file_hash, take_share_lock
from openvad_train.train import cache as train_cache
from openvad_train.train import run
from openvad_train.train.data import CachedSegments


SNRS = [None, 0.0, None, -5.0]
CONDITIONS = ["clean", "babble", "competing", "babble"]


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
            "condition": [CONDITIONS[i % 4] for i in range(rows)],
            "snr_db": [SNRS[i % 4] for i in range(rows)],
            "band": ["wide"] * rows,
            "start": [64_000 * i for i in range(rows)],
            "samples": [64_000] * rows,
            "labels": labels.tolist(),
        },
        schema_overrides={"snr_db": pl.Float64, "labels": pl.List(pl.UInt8)},
    ).write_parquet(folder / f"{split}.parquet")


def git(repo: Path, *arguments: str) -> None:
    subprocess.run(["git", "-c", "commit.gpgsign=false", *arguments], cwd=repo, check=True, capture_output=True)


@pytest.fixture(autouse=True)
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A clean repository in place of this one, whose working tree a test must not depend on."""
    folder = tmp_path / "repo"
    folder.mkdir()
    for name in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{name}_NAME", "t")
        monkeypatch.setenv(f"GIT_{name}_EMAIL", "t@example.org")
    git(folder, "init", "-q")
    (folder / "code.py").write_text("a = 1\n")
    git(folder, "add", ".")
    git(folder, "commit", "-q", "-m", "first")
    monkeypatch.setattr(run, "REPO", folder)
    return folder


@pytest.fixture(autouse=True)
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "cache"
    folder.mkdir()
    write_split(folder, "train", 8)
    write_split(folder, "validation", 8)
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
    first, second = (torch.load(folder / "last.pt", "cpu", weights_only=True) for folder in (a, b))
    assert first["step"] == second["step"]
    assert first["scheduler"] == second["scheduler"]
    assert all(torch.equal(first["model"][name], second["model"][name]) for name in first["model"])
    for key, state in first["optimizer"]["state"].items():
        assert all(torch.equal(state[name], second["optimizer"]["state"][key][name]) for name in state)


def test_a_run_writes_its_files(tmp_path: Path, cache: Path) -> None:
    folder = train(tmp_path, "a", "--seed", "5")
    assert {p.name for p in folder.iterdir()} == {"config.json", "metrics.jsonl", "last.pt", "model.safetensors"}
    config = json.loads((folder / "config.json").read_text())
    assert config["arguments"] == {
        "steps": 7,
        "batch_size": 2,
        "lr": 1e-3,
        "seed": 5,
        "representation": "log_mel",
        "backbone": "gru",
    }
    assert config["parameters"] == 45_121  # folded, as in the exported file
    assert config["validation"] == "whole clips"
    assert config["cache"] == {
        "tier": "small",
        **{
            split: {
                "rows": 8,
                "index_sha256": file_hash(cache / f"{split}.parquet", "sha256"),
                "audio_sha256": file_hash(cache / f"{split}.pcm", "sha256"),
            }
            for split in ("train", "validation")
        },
    }
    assert {"commit", "dirty", "versions", "gpu", "host", "time"} <= config.keys()
    assert config["versions"].keys() == {"python", "torch", "numpy", "cuda", "cudnn"}
    assert [line["step"] for line in metrics(folder, "train")] == [1, 2, 3, 4, 5, 6, 7]
    validation = metrics(folder, "validation")
    assert [line["step"] for line in validation] == [3, 6, 7]
    assert set(validation[0]["snr"]) == {"-5", "0", "clean", "competing"}
    assert torch.load(folder / "last.pt", weights_only=True)["step"] == 7


def test_a_train_line_is_the_mean_since_the_line_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    every = metrics(train(tmp_path, "a", "--steps", "5"), "train")
    monkeypatch.setattr(run, "LOG_EVERY", 2)
    lines = metrics(train(tmp_path, "b", "--steps", "5"), "train")
    assert [(line["step"], line["steps"]) for line in lines] == [(2, 2), (4, 2), (5, 1)]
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("backbone", ["gru", "lstm"])
def test_two_runs_on_the_gpu_give_the_same_weights(tmp_path: Path, cache: Path, backbone: str) -> None:
    """ADR 0015: the cuDNN kernels repeat under the settings of `main`, which a new torch could change."""
    write_split(cache, "train", 128)  # a full batch: small ones repeat without the settings too
    options = ["--steps", "30", "--batch-size", "128", "--backbone", backbone, "--allow-dirty"]
    command = [sys.executable, "-m", "openvad_train.train.run", *options, "--name"]
    runs = [subprocess.Popen([*command, name]) for name in ("a", "b")]
    try:
        assert [process.wait(timeout=100) for process in runs] == [0, 0]
    finally:
        for process in runs:
            process.kill()
    assert_same_run(tmp_path / "data/runs/a", tmp_path / "data/runs/b")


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
    options = ("--lr", "0.3", "--representation", "stft")  # this rate wrecks the STFT model in the second step
    train(tmp_path, "a", *options, stop=StopAfter(1))
    folder = train(tmp_path, "a", *options, "--resume", stop=StopAfter(2))
    best, *later = metrics(folder, "validation")
    # The best value must also survive the resume.
    assert max(line["auc"] for line in later) < best["auc"] - 0.1
    assert [line["best"] for line in (best, *later)] == [True, False, False]
    kept = load_weights(folder / "model.safetensors")
    scores = run.evaluate(kept, CachedSegments(cache, "validation", 0), ["0"] * 8, 2)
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
    model, segments = run.OpenVAD(), CachedSegments(cache, "validation", 0)
    groups = ["clean", "0", "competing", "-5"]
    scores = run.evaluate(model, segments, groups * 2, 4)
    for first, key in enumerate(groups):
        audio, targets = zip(*(segments[i] for i in (first, first + 4)), strict=True)
        with torch.no_grad():
            expected = run.score(model(torch.stack(audio)), torch.stack(targets))
        assert scores["snr"][key] == pytest.approx(expected, abs=1e-6)


def test_the_scores_count_every_frame_of_every_clip_once_whatever_the_batch(cache: Path) -> None:
    lengths = [300, 8_000, 20_100, 64_000, 64_000, 90_000, 1_600, 264_000]
    starts = np.cumsum(lengths) - lengths
    rng = np.random.default_rng(1)
    labels = [rng.integers(0, 3, round(samples / 160)).astype(np.uint8) for samples in lengths]
    path = cache / "validation.parquet"
    clips = {"start": starts, "samples": pl.Series(lengths), "labels": pl.Series([mine.tolist() for mine in labels])}
    pl.read_parquet(path).with_columns(band=pl.lit("narrow_native"), **clips).write_parquet(path)
    torch.manual_seed(0)
    model, groups = run.OpenVAD().eval(), ["clean", "0", "competing", "-5"] * 2
    pcm = torch.from_numpy(np.fromfile(cache / "validation.pcm", "<i2").astype(np.float32) / 32768)
    alone = []  # the logits and targets of each clip by itself
    for start, samples, mine in zip(starts, lengths, labels, strict=True):
        audio = torch.zeros(1, (samples + 255) // 256 * 256)
        audio[0, :samples] = pcm[start : start + samples]
        centres = np.arange(128, samples, 256)
        centres = centres[centres // 160 < len(mine)]
        with torch.no_grad():
            alone.append((model(audio)[0, : len(centres)], torch.from_numpy(mine[centres // 160])))
    for batch_size in (1, 2, 100):
        scores = run.evaluate(model, CachedSegments(cache, "validation", 0), groups, batch_size)
        by_snr = scores.pop("snr")
        assert scores == pytest.approx(run.score(*map(torch.cat, zip(*alone, strict=True))), abs=1e-6)
        assert list(by_snr) == ["-5", "0", "clean", "competing"]
        for first, group in enumerate(groups[:4]):
            expected = run.score(*map(torch.cat, zip(alone[first], alone[first + 4], strict=True)))
            assert by_snr[group] == pytest.approx(expected, abs=1e-6)


def test_the_rate_warms_up_to_lr_at_30_percent_of_the_steps_and_ends_near_zero(tmp_path: Path) -> None:
    rates = [line["lr"] for line in metrics(train(tmp_path, "a", "--steps", "10", "--lr", "0.002"), "train")]
    assert rates[0] == pytest.approx(0.002 / 25)
    assert max(rates) == rates[2] == pytest.approx(0.002)  # the third of ten steps
    assert rates[-1] == pytest.approx(0.002 / 250_000)


def test_a_run_that_diverges_keeps_the_checkpoint_before(tmp_path: Path) -> None:
    folder = train(tmp_path, "a", "--lr", "1e30", stop=StopAfter(1))
    before = (folder / "last.pt").read_bytes()
    with pytest.raises(FloatingPointError):
        train(tmp_path, "a", "--lr", "1e30", "--resume")
    assert (folder / "last.pt").read_bytes() == before
    last = metrics(folder)[-1]
    assert (last["step"], last["split"]) == (2, "failed")
    assert "not finite" in last["error"]


def test_a_failure_first_writes_the_steps_since_the_last_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run, "LOG_EVERY", 100)
    with pytest.raises(FloatingPointError):
        train(tmp_path, "a", "--lr", "1e30")
    lines = metrics(tmp_path / "data/runs/a")
    assert [(line["split"], line["step"]) for line in lines] == [("train", 1), ("failed", 2)]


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
    for other in (("--lr", "0.1"), ("--representation", "stft"), ("--backbone", "lstm")):
        with pytest.raises(SystemExit, match="other arguments"):
            train(tmp_path, "a", "--resume", *other)
    with (cache / "train.pcm").open("r+b") as pcm:  # the same rows with one other sample
        pcm.write(b"\x01\x02")
    with pytest.raises(SystemExit, match="other cache"):
        train(tmp_path, "a", "--resume")
    config = tmp_path / "data/runs/a/config.json"
    config.write_text(
        json.dumps({key: value for key, value in json.loads(config.read_text()).items() if key != "cache"})
    )
    with pytest.raises(SystemExit, match="other cache: None"):
        train(tmp_path, "a", "--resume")


def test_a_run_names_the_tier_of_its_cache(tmp_path: Path, cache: Path) -> None:
    index = cache / "train.parquet"
    pl.read_parquet(index).with_columns(tier=pl.lit("medium")).write_parquet(index)
    train(tmp_path, "a", stop=StopAfter(1))
    folder = train(tmp_path, "a", "--resume")
    assert json.loads((folder / "config.json").read_text())["cache"]["tier"] == "medium"


def test_a_run_that_validated_on_the_first_4_s_does_not_resume(tmp_path: Path) -> None:
    path = train(tmp_path, "a", stop=StopAfter(1)) / "config.json"
    config = json.loads(path.read_text())
    del config["validation"], config["cache"]["tier"]  # the config of such a run has neither
    path.write_text(json.dumps(config))
    with pytest.raises(SystemExit, match=r"first 4 s of each clip.*whole clips"):
        train(tmp_path, "a", "--resume")
    assert json.loads(path.read_text()) == config


@pytest.mark.parametrize(("representation", "backbone"), [("log_stft", "conv"), ("pcen", "gru")])
def test_a_run_trains_the_representation_and_backbone_it_is_given(
    tmp_path: Path, representation: str, backbone: str
) -> None:
    options = ("--representation", representation, "--backbone", backbone)
    stopped = train(tmp_path, "v", *options, stop=StopAfter(1))
    folder = train(tmp_path, "v", *options, "--resume")
    model = load_weights(folder / "model.safetensors")
    assert (model.representation, model.backbone) == (representation, backbone)
    config = json.loads((stopped / "config.json").read_text())
    assert config["parameters"] == sum(p.numel() for p in model.parameters())


def test_pcen_trains_in_a_group_of_its_own_and_every_other_model_in_one(tmp_path: Path) -> None:
    plain = train(tmp_path, "plain", "--representation", "log_mel")
    pcen = train(tmp_path, "pcen", "--representation", "pcen")
    only, main, front = (
        group
        for folder in (plain, pcen)
        for group in torch.load(folder / "last.pt", weights_only=True)["optimizer"]["param_groups"]
    )
    assert only["weight_decay"] == main["weight_decay"] == 0.01
    assert front["weight_decay"] == 0
    assert (len(front["params"]), len(main["params"])) == (4, len(only["params"]))
    assert front["max_lr"] == 10 * main["max_lr"] == 10 * only["max_lr"]
    assert [line["lr"] for line in metrics(pcen, "train")] == [line["lr"] for line in metrics(plain, "train")]


def test_a_resumed_pcen_run_restores_both_groups(tmp_path: Path) -> None:
    options = ("--representation", "pcen")
    whole = train(tmp_path, "whole", *options)
    train(tmp_path, "resumed", *options, stop=StopAfter(3))
    resumed = train(tmp_path, "resumed", *options, "--resume")
    assert_same_run(whole, resumed)
    first, second = (torch.load(folder / "last.pt", weights_only=True) for folder in (whole, resumed))
    assert first["optimizer"]["param_groups"] == second["optimizer"]["param_groups"]


OPTIONS = {
    "--no-phone-line": ("no_phone_line", True),
    "--packet-loss": ("packet_loss", True),
    "--gain": ("gain", [-8, 0]),
    "--line-noise": ("line_noise", [-66, -54]),
    "--low-pass": ("low_pass", [3300, 3500]),
    "--upsampling": ("upsampling", True),
    "--loudness": ("loudness", [-30, 10]),
}


@pytest.mark.parametrize("flag", OPTIONS)
def test_an_audio_option_changes_the_training_and_is_recorded_only_when_on(tmp_path: Path, flag: str) -> None:
    clean, other = train(tmp_path, "clean"), train(tmp_path, "other", flag)
    assert metrics(clean, "train") != metrics(other, "train")
    started = [json.loads((folder / "config.json").read_text())["arguments"] for folder in (clean, other)]
    assert not started[0].keys() & {key for key, _ in OPTIONS.values()}
    assert started[1] == {**started[0], OPTIONS[flag][0]: OPTIONS[flag][1]}


def test_validation_is_the_same_without_the_phone_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    heard = []

    def evaluate(_model: object, segments: CachedSegments, *_: object) -> dict:
        heard.append([segments[i][0].numpy().tobytes() for i in range(len(segments))])
        return {"auc": 0.5}

    monkeypatch.setattr(run, "evaluate", evaluate)
    train(tmp_path, "with", "--steps", "1")
    train(tmp_path, "without", "--steps", "1", "--no-phone-line")
    assert len(heard) == 2
    assert heard[0] == heard[1]


@pytest.mark.parametrize(
    ("start", "resume"), [pair for flag in ("--packet-loss", "--gain") for pair in (([flag], []), ([], [flag]))]
)
def test_resume_with_the_audio_options_of_the_start(tmp_path: Path, start: list[str], resume: list[str]) -> None:
    train(tmp_path, "a", *start, stop=StopAfter(1))
    with pytest.raises(SystemExit, match="other arguments"):
        train(tmp_path, "a", *resume, "--resume")
    train(tmp_path, "a", *start, "--resume", stop=StopAfter(1))


def test_a_half_written_last_line_does_not_stop_a_resume(tmp_path: Path) -> None:
    whole = train(tmp_path, "whole")
    folder = train(tmp_path, "resumed", stop=StopAfter(4))
    with (folder / "metrics.jsonl").open("a") as file:
        file.write('{"step": 5, "spl')
    assert_same_run(whole, train(tmp_path, "resumed", "--resume"))


def test_resume_on_other_code_warns(tmp_path: Path, repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    train(tmp_path, "a", stop=StopAfter(1))
    train(tmp_path, "a", "--resume", stop=StopAfter(1))
    assert "warning" not in capsys.readouterr().out
    git(repo, "commit", "-q", "--allow-empty", "-m", "second")
    train(tmp_path, "a", "--resume", stop=StopAfter(1))
    warnings = [line for line in capsys.readouterr().out.splitlines() if line.startswith("warning")]
    assert len(warnings) == 1
    assert "commit" in warnings[0]


def test_a_gpu_run_is_not_resumed_on_the_cpu(tmp_path: Path) -> None:
    folder = train(tmp_path, "a", stop=StopAfter(1))
    config = json.loads((folder / "config.json").read_text())
    (folder / "config.json").write_text(json.dumps({**config, "gpu": "NVIDIA GeForce RTX 4090"}))
    with pytest.raises(SystemExit, match="RTX 4090"):
        train(tmp_path, "a", "--resume")


def test_uncommitted_code_needs_allow_dirty_and_is_saved(tmp_path: Path, repo: Path) -> None:
    (repo / "code.py").write_text("a = 2\n")
    (repo / "new.py").write_text("")
    with pytest.raises(SystemExit, match="--allow-dirty"):
        train(tmp_path, "a")
    assert not (tmp_path / "data/runs").exists()
    folder = train(tmp_path, "a", "--allow-dirty", stop=StopAfter(1))
    assert json.loads((folder / "config.json").read_text())["dirty"] is True
    patch = folder / "uncommitted-0.patch"
    assert "?? new.py" in patch.read_text()  # not in the diff, so at least its name
    git(repo, "checkout", "code.py")
    git(repo, "apply", str(patch))
    assert (repo / "code.py").read_text() == "a = 2\n"


def test_code_without_a_commit_counts_as_uncommitted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "plain").mkdir()
    monkeypatch.setattr(run, "REPO", tmp_path / "plain")
    with pytest.raises(SystemExit, match="--allow-dirty"):
        train(tmp_path, "a")
    assert json.loads((train(tmp_path, "a", "--allow-dirty") / "config.json").read_text())["commit"] is None


def test_a_bad_batch_size_leaves_no_folder(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        train(tmp_path, "a", "--batch-size", "9")
    assert not (tmp_path / "data/runs").exists()


def test_a_run_that_is_already_running_is_refused(tmp_path: Path) -> None:
    train(tmp_path, "a", stop=StopAfter(1))
    take_share_lock("run-a")
    with pytest.raises(SystemExit, match="held by"):
        train(tmp_path, "a", "--resume")


@pytest.mark.parametrize("split", ["train", "validation"])
@pytest.mark.parametrize("kind", ["parquet", "pcm"])
def test_a_missing_cache_names_the_command_that_builds_it(tmp_path: Path, cache: Path, split: str, kind: str) -> None:
    (cache / f"{split}.{kind}").unlink()
    with pytest.raises(SystemExit, match=f"just train-cache {split}"):
        train(tmp_path, "a")
    assert not (tmp_path / "data/runs").exists()


def test_a_cache_is_not_built_under_a_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    built = []
    monkeypatch.setattr(train_cache, "build_cache", lambda split, tier: built.append(split))

    def stop() -> bool:
        with pytest.raises(SystemExit, match="in use"):
            train_cache.main(["train"])
        return True

    train(tmp_path, "a", stop=stop)
    assert built == []
    train_cache.main(["train"])
    assert built == ["train"]
    with (
        train_cache.lock_cache(train_cache.train_cache_dir(), fcntl.LOCK_EX),
        pytest.raises(SystemExit, match="in use"),
    ):
        train(tmp_path, "b")


def test_two_runs_share_a_cache(tmp_path: Path) -> None:
    train(tmp_path, "a", stop=lambda: train(tmp_path, "b", stop=StopAfter(1)).exists())


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_a_signal_to_the_whole_process_group_ends_the_run_with_a_checkpoint(
    tmp_path: Path, number: signal.Signals
) -> None:
    if signal.getsignal(number) == signal.SIG_IGN:
        pytest.skip(f"{number.name} is ignored here (nohup), so the run ignores it too")
    options = ["--name", "a", "--steps", "100000", "--batch-size", "1", "--allow-dirty"]
    command = [sys.executable, "-m", "openvad_train.train.run", *options]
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
