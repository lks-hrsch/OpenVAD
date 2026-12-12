# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The ViT's two scores, the float32 limits of the logit map and the three rows built from them.

A stub model stands in for the transformer, so none of it needs weights except the one test that reads real logits,
which skips without them (as the template's tests do).
"""

import os
import re
import tomllib
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import spearmanr

from openvad_adapter_librivad_vit import adapter
from openvad_adapter_librivad_vit._mfcc import frame_count
from openvad_adapter_librivad_vit._placement import pairs
from openvad_adapter_librivad_vit._score import SCORES, logit_probability, score_function, softmax_probability
from openvad_adapter_librivad_vit.adapter import SEQUENCE, ViTDetector


ROOT = Path(__file__).resolve().parents[2]  # the adapter directory
SAMPLE_RATE = 16_000
CONCAT = "medium-LibriSpeechConcat"
SAMPLES = 52_345  # 325 frames: three full windows and one of 25 frames, zero-padded and cut back
FRAMES = frame_count(SAMPLES)


def logits(l1) -> torch.Tensor:
    """(n, 2) float32 logits with class 0 at zero and the given class-1 logits."""
    out = torch.zeros(len(l1), 2)
    out[:, 1] = torch.as_tensor(np.asarray(l1, np.float32))
    return out


@pytest.fixture(params=["one at a time", "in full blocks"])
def mapped(request):
    """The logit probability of the given class-1 logits through each of torch's two sigmoid loops.

    torch evaluates the full blocks of a batch (32 elements on the AVX512 workstation, fewer on a narrower CPU) with a
    vector exp and the batch's tail one element at a time with the scalar exp; the two differ by at most 1.2e-7 at
    about 4 percent of the points. A file's frames take both, so a limit of the map has to hold on each.
    """

    def run(*l1):
        if request.param == "one at a time":
            return np.array([logit_probability(logits([v])).item() for v in l1], np.float32)
        padded = np.resize(np.asarray(l1, np.float32), -(-len(l1) // 64) * 64)  # a multiple of every block size
        return logit_probability(logits(padded)).numpy()[: len(l1)]

    return run


def test_softmax_probability_is_the_class_1_softmax():
    x = torch.randn(1000, 2, generator=torch.Generator().manual_seed(0)) * 5
    got = softmax_probability(x)
    assert got.dtype == torch.float32
    assert torch.equal(got, torch.softmax(x, dim=-1)[:, 1])


def test_logit_probability_is_sigmoid_of_the_class_1_logit_over_8():
    # the class-0 logits differ and must not matter
    got = logit_probability(torch.tensor([[5.0, 0.0], [-3.0, 8.0]]))
    assert got.dtype == torch.float32
    assert got[0] == 0.5
    assert got[1] == torch.sigmoid(torch.tensor(1.0))


def test_logit_variant_ranks_like_the_class_1_logit():
    l1 = np.sort(np.clip(np.random.default_rng(0).normal(0, 20, 10_000), -40, 40).astype(np.float32))
    p = logit_probability(logits(l1)).numpy()
    # The seam between torch's vector and scalar loops (the tail of these 10 000 values) lies on the clipped 40.0
    # plateau, where both loops agree, so this assertion does not cover the seam.
    assert (np.diff(p) >= 0).all()
    # Two logits tie when closer than the tie width, which reaches 1.4e-4 at 40 (module docstring), so not every
    # gap above 1e-4 separates.
    assert (np.diff(p)[np.diff(l1) > 2e-4] > 0).all()
    assert spearmanr(l1, p).statistic == pytest.approx(1.0, abs=1e-6)


def test_logit_map_is_strictly_increasing_on_integer_logits_to_100(mapped):
    assert (np.diff(mapped(*np.arange(-100, 101))) > 0).all()


def test_logit_map_does_not_saturate_below_125_and_does_at_140(mapped):
    below, above = mapped(125, 140)
    assert below < 1.0
    assert above == 1.0


def test_logit_map_ties_below_2e_6_and_not_at_1e_5(mapped):
    zero, tiny, small = mapped(0.0, 1e-7, 1e-5)
    assert zero == tiny
    assert zero != small


def test_an_unknown_score_name_is_refused():
    with pytest.raises(ValueError, match="sigmoid"):
        score_function("sigmoid")


def test_score_function_returns_the_named_function():
    assert SCORES == ("softmax", "logit")
    assert score_function("softmax") is softmax_probability
    assert score_function("logit") is logit_probability


class Windows:
    """A model that answers each call with the next SEQUENCE rows of fixed logits, as the real one answers a window."""

    def __init__(self, rows: torch.Tensor):
        self.rows, self.calls = rows, 0

    def __call__(self, features: torch.Tensor) -> torch.Tensor:
        assert features.shape[:2] == (1, SEQUENCE)
        window = self.rows[self.calls * SEQUENCE : (self.calls + 1) * SEQUENCE]
        self.calls += 1
        return window


def flushed(score: str) -> tuple[list[tuple[int, float]], torch.Tensor]:
    """flush() of a stub-model detector on SAMPLES noise samples, and the logits the stub gave (whole windows)."""
    rows = torch.randn(-(-FRAMES // SEQUENCE) * SEQUENCE, 2, generator=torch.Generator().manual_seed(0)) * 5
    detector = ViTDetector("row", "medium-LibriSpeech", Windows(rows), score)
    detector.push(np.random.default_rng(0).standard_normal(SAMPLES).astype(np.float32) * 0.1)
    return detector.flush(), rows


@pytest.fixture
def wiring_only(monkeypatch):
    """make_detector with the file check, the model and the load replaced: what is left is the choice of the row."""
    monkeypatch.setattr(adapter, "require_file", lambda *args: None)
    monkeypatch.setattr(adapter, "build_model", torch.nn.Module)
    monkeypatch.setattr(adapter.torch, "load", lambda *args, **kwargs: {})
    monkeypatch.setattr(adapter, "one_thread", lambda: None)


def test_system_name_follows_the_whole_variant(wiring_only, tmp_path):
    assert list(adapter.SYSTEMS) == ["librivad-vit", "librivad-vit-concat", "librivad-vit-logit"]
    for name, variant in adapter.SYSTEMS.items():
        detector = adapter.make_detector(tmp_path, **variant)
        assert detector.meta()["system"] == name
        # the row's score reaches the detector, so a dropped argument cannot turn the logit row into softmax
        assert detector._score is score_function(variant.get("score", "softmax")), name
    # the score defaults to softmax: a variant without one is the NonConcat softmax row, not the logit row
    assert adapter.make_detector(tmp_path, checkpoint="medium-LibriSpeech").meta()["system"] == "librivad-vit"


@pytest.mark.parametrize(
    "variant", [{"checkpoint": CONCAT, "score": "logit"}, {"checkpoint": "medium-LibriSpeech", "score": "sigmoid"}]
)
def test_a_variant_without_a_row_is_refused_by_name(tmp_path, variant):
    with pytest.raises(ValueError, match=f"{variant['checkpoint']}.*{variant['score']}"):
        adapter.make_detector(tmp_path, **variant)


def test_fetch_downloads_each_checkpoint_once(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(adapter, "fetch_file", lambda url, dest, sha256: calls.append((url, dest, sha256)))
    adapter.fetch(tmp_path)
    assert len(calls) == 2
    assert sorted(dest.name for _, dest, _ in calls) == sorted(adapter.local_name(c) for c in adapter.CHECKPOINTS)
    for url, dest, sha256 in calls:
        path, pinned = adapter.CHECKPOINTS[dest.name.removesuffix(".model")]
        assert url.endswith(path)
        assert sha256 == pinned


def test_softmax_row_output_is_unchanged():
    got, rows = flushed("softmax")
    by_window = torch.cat([torch.softmax(w, -1)[:, 1] for w in rows.split(SEQUENCE)])  # each window on its own
    assert got == pairs(SAMPLES, by_window[:FRAMES].numpy())


def test_the_logit_row_publishes_the_logit_probability():
    got, rows = flushed("logit")
    assert got == pairs(SAMPLES, torch.sigmoid(rows[:FRAMES, 1] / 8).numpy())
    assert got != flushed("softmax")[0]


def test_an_unknown_score_is_refused_when_the_detector_is_built():
    with pytest.raises(ValueError, match="sigmoid"):
        ViTDetector("row", "medium-LibriSpeech", Windows(torch.zeros(SEQUENCE, 2)), "sigmoid")


def test_concat_checkpoint_hash_is_pinned():
    sha256 = adapter.CHECKPOINTS[CONCAT][1]
    rows = {row["name"]: row for row in tomllib.loads((ROOT / "system.toml").read_text())["row"]}
    # The hash is the SHA-256 of the downloaded Concat checkpoint; the two places that hold it must agree.
    assert re.fullmatch("[0-9a-f]{64}", sha256), f"CHECKPOINTS[{CONCAT!r}] is not 64 lowercase hex digits"
    assert rows.get("librivad-vit-concat", {}).get("weights_sha256") == sha256, (
        "the weights_sha256 of the row librivad-vit-concat in system.toml differs from CHECKPOINTS or is missing"
    )


def test_every_row_declares_the_hash_of_its_checkpoint():
    declared = tomllib.loads((ROOT / "system.toml").read_text())
    rows = declared["row"]
    assert [row["name"] for row in rows] == list(adapter.SYSTEMS)
    for row in rows:  # a row's own weights_sha256, else the top-level one
        pinned = adapter.CHECKPOINTS[row["variant"]["checkpoint"]][1]
        assert row.get("weights_sha256", declared["weights_sha256"]) == pinned, row["name"]


def test_only_the_logit_row_is_a_check_variant():
    rows = tomllib.loads((ROOT / "system.toml").read_text())["row"]
    # None is a row without a default key; the logit row alone says default = false
    assert {row["name"]: row.get("default") for row in rows} == {
        "librivad-vit": None,
        "librivad-vit-concat": None,
        "librivad-vit-logit": False,
    }


def test_a_missing_concat_checkpoint_names_the_fetch_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="just bench-fetch librivad-vit-concat"):
        adapter.make_detector(tmp_path, checkpoint=CONCAT)


def synthetic_audio(n: int = 52_345) -> np.ndarray:
    """The template's audio: noise, a loud harmonic burst with a 4 Hz envelope, noise."""
    t = np.arange(n) / SAMPLE_RATE
    x = 0.01 * np.random.default_rng(0).standard_normal(n)
    voiced = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 12)) * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t))
    burst = (t > 0.8) & (t < 2.4)
    x[burst] += 0.15 * voiced[burst]
    return x.astype(np.float32)


def test_real_logits_stay_below_the_saturation_range():
    data = Path(os.environ.get("OPENVAD_DATA_DIR") or ROOT.parents[2] / "data")
    weights = data / "models" / ROOT.name
    variant = adapter.SYSTEMS["librivad-vit-logit"]
    if not (weights / adapter.local_name(variant["checkpoint"])).is_file():
        message = f"no weights in {weights}: run `just bench-fetch librivad-vit-logit`"
        if os.environ.get("OPENVAD_ADAPTER_REQUIRE_WEIGHTS"):
            pytest.fail(message)
        pytest.skip(message)
    detector = adapter.make_detector(weights, **variant)
    got = detector._class_logits(synthetic_audio())
    assert got.shape[1] == 2
    # A synthetic burst, not speech: the real evidence is the range check on real speech in the README, "The logit row".
    assert got[:, 1].abs().max() < 100, "the logit row's sigmoid(l1 / 8) loses its ranking near 100 (see _score.py)"
