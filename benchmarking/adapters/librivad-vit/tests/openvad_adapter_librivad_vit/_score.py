# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The ViT's softmax score and the two rows built from it.

A stub model stands in for the transformer, so none of it needs weights.
"""

import re
import tomllib
from pathlib import Path

import numpy as np
import pytest
import torch

from openvad_adapter_librivad_vit import adapter
from openvad_adapter_librivad_vit._mfcc import frame_count
from openvad_adapter_librivad_vit._placement import pairs
from openvad_adapter_librivad_vit._score import softmax_probability
from openvad_adapter_librivad_vit.adapter import SEQUENCE, ViTDetector


ROOT = Path(__file__).resolve().parents[2]  # the adapter directory
CONCAT = "medium-LibriSpeechConcat"
SAMPLES = 52_345  # 325 frames: three full windows and one of 25 frames, zero-padded and cut back
FRAMES = frame_count(SAMPLES)


def test_softmax_probability_is_the_class_1_softmax():
    x = torch.randn(1000, 2, generator=torch.Generator().manual_seed(0)) * 5
    got = softmax_probability(x)
    assert got.dtype == torch.float32
    assert torch.equal(got, torch.softmax(x, dim=-1)[:, 1])


class Windows:
    """A model that answers each call with the next SEQUENCE rows of fixed logits, as the real one answers a window."""

    def __init__(self, rows: torch.Tensor):
        self.rows, self.calls = rows, 0

    def __call__(self, features: torch.Tensor) -> torch.Tensor:
        assert features.shape[:2] == (1, SEQUENCE)
        window = self.rows[self.calls * SEQUENCE : (self.calls + 1) * SEQUENCE]
        self.calls += 1
        return window


def flushed() -> tuple[list[tuple[int, float]], torch.Tensor]:
    """flush() of a stub-model detector on SAMPLES noise samples, and the logits the stub gave (whole windows)."""
    rows = torch.randn(-(-FRAMES // SEQUENCE) * SEQUENCE, 2, generator=torch.Generator().manual_seed(0)) * 5
    detector = ViTDetector("row", "medium-LibriSpeech", Windows(rows))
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
    assert list(adapter.SYSTEMS) == ["librivad-vit", "librivad-vit-concat"]
    for name, variant in adapter.SYSTEMS.items():
        assert adapter.make_detector(tmp_path, **variant).meta()["system"] == name


def test_a_checkpoint_without_a_row_is_refused_by_name(tmp_path):
    with pytest.raises(ValueError, match="medium-Other"):
        adapter.make_detector(tmp_path, checkpoint="medium-Other")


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


def test_row_output_is_the_softmax_probability_of_each_window():
    got, rows = flushed()
    by_window = torch.cat([torch.softmax(w, -1)[:, 1] for w in rows.split(SEQUENCE)])  # each window on its own
    assert got == pairs(SAMPLES, by_window[:FRAMES].numpy())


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


def test_a_missing_concat_checkpoint_names_the_fetch_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="just bench-fetch librivad-vit-concat"):
        adapter.make_detector(tmp_path, checkpoint=CONCAT)
