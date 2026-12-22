# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Only the pinned weights file is loaded; a missing, other or broken one says what to do."""

from pathlib import Path

import pytest
import torch
from openvad.model import OpenVAD
from openvad.weights import save_weights
from openvad_bench_driver.digest import file_sha256

from openvad_adapter_openvad import _weights, adapter, fetch, make_detector


@pytest.fixture
def weights(tmp_path) -> Path:
    torch.manual_seed(0)
    path = tmp_path / "model.safetensors"
    save_weights(OpenVAD(), path)
    return path


def test_the_pinned_file_makes_a_one_thread_detector(weights, monkeypatch):
    monkeypatch.setattr(adapter, "WEIGHTS_SHA256", file_sha256(weights))
    torch.set_num_threads(2)

    detector = make_detector(weights.parent)
    fetch(weights.parent)

    assert detector.meta()["weights_sha256"] == file_sha256(weights)
    assert torch.get_num_threads() == 1


def test_what_is_loaded_is_what_was_hashed(weights, monkeypatch):
    pinned, load = file_sha256(weights), _weights.load_weights

    def replaced_meanwhile(path):
        weights.write_bytes(b"another file, copied over this one while it is being loaded")
        return load(path)

    monkeypatch.setattr(_weights, "load_weights", replaced_meanwhile)

    _weights.load_pinned(weights, pinned)


@pytest.mark.parametrize("call", [make_detector, fetch])
def test_a_missing_file_says_how_to_make_it(tmp_path, call):
    with pytest.raises(FileNotFoundError, match=r"model\.safetensors is missing.*just train"):
        call(tmp_path)


@pytest.mark.parametrize("call", [make_detector, fetch])
def test_another_file_than_the_pinned_one_is_refused(weights, call, monkeypatch):
    monkeypatch.setattr(adapter, "WEIGHTS_SHA256", "ab" * 32)  # whatever is pinned for real
    with pytest.raises(ValueError, match=f"sha256 {file_sha256(weights)}, pinned {'ab' * 32}"):
        call(weights.parent)


def test_a_file_is_not_loaded_before_its_hash_is_right(tmp_path, monkeypatch):
    (tmp_path / "model.safetensors").write_bytes(b"from anywhere")
    monkeypatch.setattr(_weights, "load_weights", lambda path: pytest.fail("loaded"))

    with pytest.raises(ValueError, match=r"model\.safetensors: sha256 .*just train"):
        make_detector(tmp_path)


@pytest.mark.parametrize("content", [b"", b"not safetensors at all", b"\x02\x00\x00\x00\x00\x00\x00\x00{}"])
def test_a_broken_file_that_is_pinned_is_named_as_such(tmp_path, content, monkeypatch):
    path = tmp_path / "model.safetensors"
    path.write_bytes(content)
    monkeypatch.setattr(adapter, "WEIGHTS_SHA256", file_sha256(path))

    with pytest.raises(ValueError, match=r"model\.safetensors is not an OpenVAD weights file"):
        make_detector(tmp_path)
