# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import pytest

from fetch_support import real_wav
from openvad_train import raw
from openvad_train.sources import noise_frames


def _tree(root, files: dict[str, int], **wav):
    for name, frames in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(real_wav(frames, **wav))
    return root


def test_the_counts_are_the_header_counts_of_the_files_the_pool_draws_from(tmp_path):
    wham = _tree(
        tmp_path / "wham",
        {"wham_noise/tr/b.wav": 30, "wham_noise/tr/a.wav": 20, "wham_noise/cv/c.wav": 10, "wham_noise/tt/d.wav": 5},
        channels=2,
        subtype="FLOAT",
    )
    (wham / "wham_noise/metadata").mkdir()
    (wham / "wham_noise/metadata/noise_meta_tt.csv").write_text("x")
    assert noise_frames.noise_frames(wham, "wham") == {
        "wham_noise/cv/c.wav": 10,
        "wham_noise/tr/a.wav": 20,
        "wham_noise/tr/b.wav": 30,
        "wham_noise/tt/d.wav": 5,
    }
    demand = _tree(tmp_path / "demand", {"DKITCHEN/ch01.wav": 7, "DKITCHEN/ch16.wav": 8, "TBUS/ch01.wav": 9})
    assert noise_frames.noise_frames(demand, "demand") == {
        "DKITCHEN/ch01.wav": 7,
        "DKITCHEN/ch16.wav": 8,
        "TBUS/ch01.wav": 9,
    }
    musan = _tree(
        tmp_path / "musan",
        {"musan/noise/free-sound/noise-free-sound-0000.wav": 11, "musan/music/fma/music-fma-0000.wav": 12},
    )
    assert noise_frames.noise_frames(musan, "musan") == {"musan/noise/free-sound/noise-free-sound-0000.wav": 11}


@pytest.mark.parametrize(("subtype", "channels"), [("PCM_16", 1), ("FLOAT", 2), ("PCM_24", 2)])
def test_a_count_is_the_frame_count_for_every_subtype(tmp_path, subtype, channels):
    root = _tree(tmp_path / "demand", {"DKITCHEN/ch01.wav": 1601}, subtype=subtype, channels=channels)
    assert noise_frames.noise_frames(root, "demand") == {"DKITCHEN/ch01.wav": 1601}


def test_a_dataset_without_noise_files_has_no_counts_to_record(tmp_path):
    (tmp_path / "demand").mkdir()
    with pytest.raises(RuntimeError, match="no file"):
        noise_frames.noise_frames(tmp_path / "demand", "demand")


def _fetched(name, files, **info):
    """A raw tree with a manifest as a fetch of before this module wrote it."""
    root = _tree(raw.raw_dir(name), files)
    raw.write_manifest(root, {"dataset": name, "licence": "L", **info})
    return root


def _manifest(name: str) -> dict:
    manifest = raw.read_manifest(raw.raw_dir(name))
    assert manifest is not None
    return manifest


def test_the_command_adds_the_counts_to_the_manifest_and_nothing_else():
    root = _fetched("demand", {"DKITCHEN/ch01.wav": 7, "TBUS/ch01.wav": 9}, sources=[{"url": "u"}])
    before = _manifest("demand")
    noise_frames.main(["demand"])
    after = _manifest("demand")
    assert after == {**before, "frames": {"DKITCHEN/ch01.wav": 7, "TBUS/ch01.wav": 9}}
    assert raw.is_complete(root)  # the fetch still finds the tree to match its manifest
    assert not list(root.glob(".*"))


def test_the_command_replaces_counts_a_manifest_already_has():
    _fetched("demand", {"A/ch01.wav": 7}, frames={"A/ch01.wav": 1})
    noise_frames.main(["demand"])
    assert _manifest("demand")["frames"] == {"A/ch01.wav": 7}


def test_the_command_takes_several_datasets():
    _fetched("demand", {"A/ch01.wav": 7})
    _fetched("musan", {"musan/noise/x/noise-x-0000.wav": 3})
    noise_frames.main(["demand", "musan"])
    assert _manifest("musan")["frames"] == {"musan/noise/x/noise-x-0000.wav": 3}
    assert _manifest("demand")["frames"] == {"A/ch01.wav": 7}


def test_the_command_needs_a_manifest():
    _tree(raw.raw_dir("demand"), {"A/ch01.wav": 7})
    with pytest.raises(RuntimeError, match="manifest"):
        noise_frames.main(["demand"])
    (raw.raw_dir("demand") / "manifest.json").write_text("{")  # unreadable
    with pytest.raises(RuntimeError, match="manifest"):
        noise_frames.main(["demand"])
    assert (raw.raw_dir("demand") / "manifest.json").read_text() == "{"
