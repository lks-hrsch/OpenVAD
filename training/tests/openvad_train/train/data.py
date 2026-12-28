# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import torch
from torch.utils.data import DataLoader

from openvad_train.dataset.conceal import silent_frames
from openvad_train.dataset.config import FULL
from openvad_train.dataset.narrowband import apply_narrowband, eval_seed, label_shift_samples
from openvad_train.dataset.packet_loss import apply_channel, draw_loss
from openvad_train.train.data import SEGMENT, STRIDE, CachedSegments, EpochBatches, frame_targets, pad_clips
from openvad_train.train.line import apply_line, apply_upsampling


FRAMES = 250
LINE: dict[str, Any] = {"gain_db": (-8, 0), "line_noise": (-66, -54), "low_pass": (3300, 3500)}
LOUDNESS: dict[str, Any] = {"loudness": (-30, 10)}


def write_cache(folder: Path, split: str, rows: list[tuple[str, str, np.ndarray, np.ndarray]]) -> Path:
    """One pair of files in the cache contract's format from `(sample_id, band, pcm, labels)` rows."""
    starts = np.cumsum([0] + [len(pcm) for _, _, pcm, _ in rows])[:-1]
    np.concatenate([pcm for _, _, pcm, _ in rows]).astype("<i2").tofile(folder / f"{split}.pcm")
    pl.DataFrame(
        {
            "sample_id": [r[0] for r in rows],
            "source": ["librispeech"] * len(rows),
            "language": ["en"] * len(rows),
            "condition": ["clean"] * len(rows),
            "snr_db": [None] * len(rows),
            "band": [r[1] for r in rows],
            "start": starts,
            "samples": [len(r[2]) for r in rows],
            "labels": [r[3].tolist() for r in rows],
        },
        schema_overrides={"snr_db": pl.Float64, "start": pl.Int64, "samples": pl.Int64, "labels": pl.List(pl.UInt8)},
    ).write_parquet(folder / f"{split}.parquet")
    return folder


def ramp(samples: int) -> np.ndarray:
    """PCM whose value names the 10 ms frame, so a segment tells where it was cut."""
    return (np.arange(samples) // 160).astype(np.int16)


def noisy(samples: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(-8000, 8000, samples).astype(np.int16)


def as_float(pcm: np.ndarray) -> np.ndarray:
    return pcm.astype(np.float32) / 32768


def ones(samples: int) -> np.ndarray:
    return np.ones(round(samples / 160), np.uint8)


def test_frame_targets_takes_the_label_at_the_centre_sample() -> None:
    labels = np.array([0, 0, 1, 1, 0, 2, 1, 1], np.uint8)
    # centres 128, 384, 640, 896, 1152, 1408 lie in labels 0, 2, 4 (640 starts it), 5 (masked), 7 and 8 (past the end)
    targets = frame_targets(labels, 6)
    assert targets.dtype == np.uint8
    assert targets.tolist() == [0, 1, 0, 2, 1, 2]


def test_train_crops_on_the_10_ms_grid_and_labels_move_with_it(tmp_path: Path) -> None:
    samples = 96_000
    labels = (np.arange(600) // 7 % 3).astype(np.uint8)
    cache = write_cache(tmp_path, "train", [("a", "narrow_native", ramp(samples), labels)])
    dataset = CachedSegments(cache, "train", seed=3)
    starts = set()
    for epoch in range(8):
        audio, targets = dataset[epoch]
        start = int(audio[0] * 32768) * 160
        assert 0 <= start <= samples - SEGMENT
        assert np.array_equal(audio.numpy(), as_float(ramp(samples)[start : start + SEGMENT]))
        assert targets.tolist() == [labels[(start + k * STRIDE + STRIDE // 2) // 160] for k in range(FRAMES)]
        starts.add(start)
    assert len(starts) > 1


@pytest.mark.parametrize(("split", "frames"), [("train", FRAMES), ("validation", 4)])
def test_a_short_row_is_padded_and_the_padding_is_masked(tmp_path: Path, split: str, frames: int) -> None:
    # 890 samples round up to 6 labels (960 samples), yet the centre of frame 3 (896) is already padding.
    cache = write_cache(tmp_path, split, [("a", "narrow_native", noisy(890), ones(890))])
    audio, targets = CachedSegments(cache, split, seed=0)[0]
    assert (audio.shape, audio.numpy().dtype) == ((frames * STRIDE,), np.float32)
    assert np.array_equal(audio.numpy()[:890], as_float(noisy(890)))
    assert not audio.numpy()[890:].any()
    assert targets.numpy().dtype == np.uint8
    assert targets.tolist() == [1, 1, 1] + [2] * (frames - 3)


@pytest.mark.parametrize("split", ["train", "validation"])
def test_each_index_reads_its_own_row(tmp_path: Path, split: str) -> None:
    rows = [
        ("a", "narrow_native", noisy(890, 1), ones(890)),
        ("b", "narrow_leg", noisy(1600, 2), np.zeros(10, np.uint8)),
        ("c", "wide", noisy(3200, 3), np.array([2, 2] + [1] * 18, np.uint8)),
    ]
    targets = [[1] * 3 + [2] * 247, [0] * 6 + [2] * 244, [2] + [1] * 11 + [2] * 238]
    dataset = CachedSegments(write_cache(tmp_path, split, rows), split, seed=4)
    for index, (sample_id, band, pcm, _) in enumerate(rows):
        frames = FRAMES if split == "train" else -(-len(pcm) // STRIDE)  # a validation clip has its own length
        padded = np.zeros(frames * STRIDE, np.float32)
        padded[: len(pcm)] = as_float(pcm)
        seed = [4, 0, index] if split == "train" else eval_seed(sample_id)
        audio, got = dataset[index]
        assert np.array_equal(audio.numpy(), apply_narrowband(padded, band, np.random.default_rng(seed)))
        assert got.tolist() == targets[index][:frames]


def test_a_validation_clip_is_whole_and_every_frame_has_its_label(tmp_path: Path) -> None:
    # 640 samples are 2.5 strides, 768 end in the middle of a label and the last two are longer than a train segment.
    pcms = [noisy(samples, samples) for samples in (300, 640, 768, 70_000, 200_100)]
    labels = [np.random.default_rng(len(pcm)).integers(0, 3, round(len(pcm) / 160)).astype(np.uint8) for pcm in pcms]
    rows = [(str(i), "narrow_native", pcm, mine) for i, (pcm, mine) in enumerate(zip(pcms, labels, strict=True))]
    dataset = CachedSegments(write_cache(tmp_path, "validation", rows), "validation", seed=0)
    for index, (pcm, mine) in enumerate(zip(pcms, labels, strict=True)):
        audio, targets = dataset[index]
        assert np.array_equal(audio.numpy()[: len(pcm)], as_float(pcm))
        assert not audio.numpy()[len(pcm) :].any()
        assert len(audio) == STRIDE * len(targets)
        centres = range(STRIDE // 2, len(audio), STRIDE)
        in_label = [centre < len(pcm) and centre // 160 < len(mine) for centre in centres]
        expected = [int(mine[c // 160]) if known else 2 for c, known in zip(centres, in_label, strict=True)]
        assert targets.tolist() == expected


def test_the_batches_hold_every_clip_once_with_little_padding(tmp_path: Path) -> None:
    lengths = [*np.random.default_rng(0).integers(200, 9000, 60).tolist(), 40_000]
    rows = [(str(i), "wide", noisy(samples), ones(samples)) for i, samples in enumerate(lengths)]
    dataset = CachedSegments(write_cache(tmp_path, "validation", rows), "validation", seed=0)
    batches = dataset.batches(32_000)
    assert sorted(index for batch in batches for index in batch) == list(range(61))
    assert batches[0] == [60]  # longer than a batch may be
    sizes = [pad_clips([dataset[i] for i in batch])[0].numel() for batch in batches]
    assert max(sizes[1:]) <= 32_000
    assert sum(sizes) < 1.2 * sum(lengths)


def test_padded_clips_end_in_silence_and_masked_targets() -> None:
    clips = [(torch.ones(512), torch.tensor([1, 0], dtype=torch.uint8)), (torch.ones(256), torch.ones(1).byte())]
    audio, targets = pad_clips(clips)
    assert audio.sum(1).tolist() == [512, 256]
    assert (targets.dtype, targets.tolist()) == (torch.uint8, [[1, 0], [1, 2]])


def test_a_train_sample_draws_only_from_seed_epoch_and_index(tmp_path: Path) -> None:
    pcms = [noisy(SEGMENT), noisy(SEGMENT), noisy(SEGMENT), noisy(96_000, 1)]
    cache = write_cache(tmp_path, "train", [(f"s{i}", "wide", p, ones(len(p))) for i, p in enumerate(pcms)])
    dataset = CachedSegments(cache, "train", seed=7)
    processed_crops = 0
    for epoch in range(8):
        for index, pcm in enumerate(pcms):
            rng = np.random.default_rng([7, epoch, index])
            # the crop draws first (nothing for a row of one segment), then the two of the narrowband step
            start = 160 * int(rng.integers((len(pcm) - SEGMENT) // 160 + 1))
            cut = as_float(pcm[start : start + SEGMENT])
            expected = apply_narrowband(cut, "wide", rng)
            processed_crops += len(pcm) > SEGMENT and expected is not cut
            assert np.array_equal(dataset[epoch * len(pcms) + index][0].numpy(), expected)
    assert processed_crops > 0  # otherwise the order of the draws would not show


def test_packet_loss_changes_only_the_lost_packets_and_masks_their_silence(tmp_path: Path) -> None:
    bands = ("wide", "narrow_leg", "narrow_native")
    labels = [np.random.default_rng(i).integers(0, 2, 600).astype(np.uint8) for i in range(len(bands))]
    cache = write_cache(tmp_path, "train", [(b, b, noisy(96_000, i), labels[i]) for i, b in enumerate(bands)])
    plain = CachedSegments(cache, "train", seed=7)
    lossy = CachedSegments(cache, "train", seed=7, packet_loss=True)
    reach = 64 + label_shift_samples()  # the 4 ms cross-fade after a gap, and the lag of the narrowband step
    centres = (np.arange(FRAMES) * STRIDE + STRIDE // 2) // 160  # the 10 ms frame that gives a target
    seen, masked, kept = set(), set(), set()
    for key in range(60 * len(bands)):
        epoch, index = divmod(key, len(bands))
        rng = np.random.default_rng([7, epoch, index])
        rng.integers(200 + 1)  # the crop
        rng.random(2)  # the narrowband decision and the law
        lost = draw_loss(200, rng) & (bands[index] != "narrow_native")
        (audio, targets), (expected, expected_targets) = lossy[key], plain[key]
        silent = silent_frames(lost)[centres]
        assert targets.tolist() == np.where(silent, 2, expected_targets).tolist()
        masked |= {bands[index]} if silent.any() else set()
        kept |= {bands[index]} if (lost[centres // 2] & ~silent).any() else set()
        # Equal audio everywhere else means the same crop, narrowband decision and law; no loss means the same bytes.
        reached = np.convolve(np.repeat(lost, 320), np.ones(reach + 1))[:SEGMENT] > 0
        assert audio.numpy()[~reached].tobytes() == expected.numpy()[~reached].tobytes()
        assert bool((audio != expected).any()) == bool(lost.any())
        seen.add((bands[index], bool(lost.any())))
    assert len(seen) == 5  # with and without a loss in both bands that can have one, and never in real calls
    assert masked == kept == {"wide", "narrow_leg"}


def test_packet_loss_in_a_short_row_keeps_its_padding_masked(tmp_path: Path) -> None:
    cache = write_cache(tmp_path, "train", [("a", "narrow_leg", noisy(30_000), ones(30_000))])
    plain = CachedSegments(cache, "train", seed=0)
    lossy = CachedSegments(cache, "train", seed=0, packet_loss=True)
    masked = 0
    for epoch in range(60):
        targets, expected = lossy[epoch][1].numpy(), plain[epoch][1].numpy()
        assert expected.tolist() == [1] * 117 + [2] * 133  # the centre of frame 117 is sample 30 080
        assert set(targets[targets != expected]) <= {2}
        masked += int((targets != expected).sum())
    assert masked > 0


@pytest.mark.parametrize("packet_loss", [False, True])
def test_the_line_settings_draw_nothing_from_the_stream_of_a_sample(tmp_path: Path, packet_loss: bool) -> None:
    bands = ("wide", "narrow_leg", "narrow_native")
    cache = write_cache(tmp_path, "train", [(b, b, noisy(96_000, i), ones(96_000)) for i, b in enumerate(bands)])
    plain = CachedSegments(cache, "train", seed=7, packet_loss=packet_loss)
    # A gain of 0 dB and a noise far below the last bit change no sample, so any other draw would show.
    silent = CachedSegments(cache, "train", 7, packet_loss=packet_loss, gain_db=(0, 0), line_noise=(-400, -400))
    line = CachedSegments(cache, "train", seed=7, packet_loss=packet_loss, **LINE)
    channel = apply_channel if packet_loss else apply_narrowband
    narrowed = set()
    for key in range(24 * len(bands)):
        epoch, index = divmod(key, len(bands))
        assert silent[key][0].numpy().tobytes() == plain[key][0].numpy().tobytes()
        rng = np.random.default_rng([7, epoch, index])
        start = 160 * int(rng.integers(200 + 1))
        audio = as_float(noisy(96_000, index)[start : start + SEGMENT])
        if bands[index] != "narrow_native":
            same = np.random.default_rng([7, epoch, index])
            same.integers(200 + 1)
            narrow = apply_narrowband(audio, bands[index], same) is not audio  # the channel's own decision
            audio = apply_line(audio, narrow, np.random.default_rng([7, epoch, index, 1]), **LINE)
            narrowed.add((bands[index], narrow))
        expected = channel(audio, bands[index], rng)
        expected = expected[0] if isinstance(expected, tuple) else expected  # `apply_channel` adds the silent frames
        assert line[key][0].numpy().tobytes() == expected.tobytes()
        assert line[key][1].tolist() == plain[key][1].tolist()
    assert len(narrowed) == 3


def test_without_the_phone_line_every_sample_is_the_raw_crop_of_the_same_key(tmp_path: Path) -> None:
    bands = ("wide", "narrow_leg", "narrow_native")
    cache = write_cache(tmp_path, "train", [(b, b, noisy(96_000, i), ones(96_000)) for i, b in enumerate(bands)])
    plain, bare = CachedSegments(cache, "train", seed=7), CachedSegments(cache, "train", seed=7, phone_line=False)
    changed = set()
    for key in range(8 * len(bands)):
        epoch, index = divmod(key, len(bands))
        start = 160 * int(np.random.default_rng([7, epoch, index]).integers(200 + 1))
        crop = as_float(noisy(96_000, index)[start : start + SEGMENT])
        assert bare[key][0].numpy().tobytes() == crop.tobytes()
        assert bare[key][1].tolist() == plain[key][1].tolist()
        if plain[key][0].numpy().tobytes() != crop.tobytes():
            changed.add(bands[index])
    assert changed == {"wide", "narrow_leg"}  # otherwise the option would have had nothing to leave out


@pytest.mark.parametrize(
    "option", [{"packet_loss": True}, {"upsampling": True}, *({key: value} for key, value in LINE.items())]
)
def test_what_needs_the_phone_line_is_refused_without_it(tmp_path: Path, option: dict) -> None:
    cache = write_cache(tmp_path, "train", [("a", "wide", noisy(1600), ones(1600))])
    with pytest.raises(ValueError, match="need the phone line"):
        CachedSegments(cache, "train", seed=0, phone_line=False, **option)


def test_validation_keeps_its_phone_line(tmp_path: Path) -> None:
    cache = write_cache(tmp_path, "validation", [("a", "wide", noisy(1600), ones(1600))])
    with pytest.raises(ValueError, match="validation keeps its phone line"):
        CachedSegments(cache, "validation", seed=0, phone_line=False)


def test_real_calls_keep_their_level_and_line(tmp_path: Path) -> None:
    cache = write_cache(tmp_path, "train", [("a", "narrow_native", noisy(96_000), ones(96_000))])
    plain, line = CachedSegments(cache, "train", seed=7), CachedSegments(cache, "train", seed=7, **LINE)
    for epoch in range(8):
        assert line[epoch][0].numpy().tobytes() == plain[epoch][0].numpy().tobytes()


@pytest.mark.parametrize(
    "option", [{"packet_loss": True}, {"upsampling": True}, LOUDNESS, *({key: value} for key, value in LINE.items())]
)
def test_validation_takes_no_packet_loss_no_loudness_and_no_line_setting(tmp_path: Path, option: dict) -> None:
    cache = write_cache(tmp_path, "validation", [("a", "wide", noisy(1600), ones(1600))])
    with pytest.raises(ValueError, match="train split only"):
        CachedSegments(cache, "validation", seed=0, **option)


@pytest.mark.parametrize("options", [{}, {"phone_line": False}, {"packet_loss": True, **LINE}, {"upsampling": True}])
def test_loudness_is_one_gain_on_every_band_behind_everything_else(tmp_path: Path, options: dict) -> None:
    bands = ("wide", "narrow_leg", "narrow_native")
    cache = write_cache(tmp_path, "train", [(b, b, noisy(96_000, i), ones(96_000)) for i, b in enumerate(bands)])
    plain = CachedSegments(cache, "train", seed=7, **options)
    loud = CachedSegments(cache, "train", seed=7, **options, **LOUDNESS)
    gains = []
    for key in range(60 * len(bands)):
        epoch, index = divmod(key, len(bands))
        (audio, targets), (before, expected_targets) = (tuple(part.numpy() for part in d[key]) for d in (loud, plain))
        assert audio.dtype == np.float32
        assert targets.tolist() == expected_targets.tolist()
        # One factor for all samples: the other draws are the same, and no G.711 step rounds behind the gain.
        factor = np.abs(audio).max() / np.abs(before).max()
        np.testing.assert_allclose(audio, before * factor, rtol=1e-5)
        gains.append(20 * np.log10(factor))
        for used in ([7, epoch, index], [7, epoch, index, 1]):  # the streams of the sample and of its line
            assert abs((gains[-1] + 30) / 40 - np.random.default_rng(used).random()) > 1e-5
    assert -30.001 < min(gains) < -29
    assert 9 < max(gains) < 10.001
    assert abs(np.mean(gains) + 10) < 2  # uniform in dB


def test_upsampling_is_for_every_narrowband_sample_and_no_other(tmp_path: Path) -> None:
    bands = ("wide", "narrow_leg", "narrow_native")
    cache = write_cache(tmp_path, "train", [(b, b, noisy(96_000, i), ones(96_000)) for i, b in enumerate(bands)])
    plain = CachedSegments(cache, "train", seed=7, packet_loss=True)
    mixed = CachedSegments(cache, "train", seed=7, packet_loss=True, upsampling=True)
    seen = set()
    for key in range(24 * len(bands)):
        epoch, index = divmod(key, len(bands))
        (audio, targets), (before, expected_targets) = (tuple(part.numpy() for part in d[key]) for d in (mixed, plain))
        assert targets.tolist() == expected_targets.tolist()
        rng = np.random.default_rng([7, epoch, index])
        rng.integers(200 + 1)  # the crop
        narrow = bands[index] != "wide" or rng.random() < FULL.p_narrow
        expected = apply_upsampling(before, np.random.default_rng([7, epoch, index, 3])) if narrow else before
        assert audio.tobytes() == expected.tobytes()
        seen.add((bands[index], narrow))
    assert len(seen) == 4


def test_loudness_clips_at_full_scale(tmp_path: Path) -> None:
    pcm = (4 * noisy(SEGMENT)).astype(np.int16)
    cache = write_cache(tmp_path, "train", [("a", "narrow_native", pcm, ones(SEGMENT))])
    audio = CachedSegments(cache, "train", seed=0, loudness=(10, 10))[0][0].numpy()
    np.testing.assert_allclose(audio, np.clip(as_float(pcm) * 10**0.5, -1, 1), rtol=1e-6)
    assert (audio.min(), audio.max()) == (-1, 1)


def test_validation_starts_at_zero_and_is_seeded_by_the_sample_id(tmp_path: Path) -> None:
    pcm = noisy(80_000)
    ids = [f"v{i}" for i in range(12)]
    cache = write_cache(tmp_path, "validation", [(i, "wide", pcm, ones(80_000)) for i in ids])
    dataset = CachedSegments(cache, "validation", seed=0)
    processed = 0
    for index, sample_id in enumerate(ids):
        raw = np.pad(as_float(pcm), (0, 128))  # to a whole number of strides
        expected = apply_narrowband(raw, "wide", np.random.default_rng(eval_seed(sample_id)))
        processed += expected is not raw
        assert np.array_equal(dataset[index][0].numpy(), expected)
        assert np.array_equal(dataset[index][0].numpy(), expected)  # again: repeatable
        assert np.array_equal(CachedSegments(cache, "validation", seed=9)[index][0].numpy(), expected)
    assert 0 < processed < len(ids)  # both kinds of draw were seen


@pytest.mark.parametrize(
    "options", [{}, {"phone_line": False}, {"packet_loss": True, "upsampling": True}, LINE, LOUDNESS]
)
def test_workers_give_the_same_bytes_as_the_main_process(tmp_path: Path, options: dict) -> None:
    rows = [(f"s{i}", "wide" if i % 2 else "narrow_leg", noisy(70_000, i), ones(70_000)) for i in range(6)]
    cache = write_cache(tmp_path, "train", rows)
    dataset = CachedSegments(cache, "train", seed=1, **options)
    batches = EpochBatches(len(dataset), batch_size=3, seed=1, steps=4)
    expected = [[dataset[key] for key in keys] for keys in batches]  # opens the memmap before the dataset is pickled
    assert len(pickle.dumps(dataset)) < (cache / "train.pcm").stat().st_size  # the pickle does not carry the audio
    loader = DataLoader(dataset, batch_sampler=batches, num_workers=2, multiprocessing_context="spawn")
    for (audio, targets), samples in zip(loader, expected, strict=True):
        assert audio.numpy().tobytes() == b"".join(a.numpy().tobytes() for a, _ in samples)
        assert targets.numpy().tobytes() == b"".join(t.numpy().tobytes() for _, t in samples)


def test_every_row_once_per_epoch_in_a_fresh_order() -> None:
    keys = [key for batch in EpochBatches(rows=12, batch_size=4, seed=0, steps=6) for key in batch]
    first, second = keys[:12], keys[12:]
    assert sorted(first) == list(range(12))
    assert sorted(second) == list(range(12, 24))
    assert [k % 12 for k in first] != [k % 12 for k in second]


def test_the_incomplete_last_batch_of_an_epoch_is_dropped() -> None:
    batches = list(EpochBatches(rows=10, batch_size=3, seed=0, steps=6))
    assert [len(b) for b in batches] == [3] * 6
    for epoch in range(2):
        keys = [key for batch in batches[3 * epoch : 3 * epoch + 3] for key in batch]
        assert len(set(keys)) == 9
        assert all(10 * epoch <= key < 10 * (epoch + 1) for key in keys)


def test_two_seeds_give_different_batches() -> None:
    assert list(EpochBatches(rows=12, batch_size=4, seed=0, steps=6)) != list(EpochBatches(12, 4, seed=1, steps=6))


def test_the_order_of_an_epoch_is_not_the_stream_of_any_sample() -> None:
    keys = [key for batch in EpochBatches(rows=12, batch_size=4, seed=0, steps=3) for key in batch]
    for index in range(12):
        assert keys != np.random.default_rng([0, 0, index]).permutation(12).tolist()


def test_a_negative_first_step_is_an_error() -> None:
    with pytest.raises(ValueError, match="first_step"):
        EpochBatches(rows=10, batch_size=3, seed=0, steps=8, first_step=-1)


@pytest.mark.parametrize("first_step", [0, 3, 4, 8])
def test_a_resumed_sampler_yields_the_batches_it_would_have_seen(first_step: int) -> None:
    whole = list(EpochBatches(rows=10, batch_size=3, seed=5, steps=8))
    resumed = EpochBatches(rows=10, batch_size=3, seed=5, steps=8, first_step=first_step)
    assert list(resumed) == whole[first_step:]
    assert len(resumed) == 8 - first_step


def test_a_batch_larger_than_the_split_is_an_error() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        EpochBatches(rows=3, batch_size=4, seed=0, steps=1)


def test_only_train_and_validation_are_read(tmp_path: Path) -> None:
    cache = write_cache(tmp_path, "test", [("a", "wide", noisy(1600), ones(1600))])
    with pytest.raises(ValueError, match="train or validation"):
        CachedSegments(cache, "test", seed=0)


def test_audio_that_does_not_match_the_rows_is_an_error(tmp_path: Path) -> None:
    cache = write_cache(tmp_path, "train", [("a", "wide", noisy(1600), ones(1600))])
    with (cache / "train.pcm").open("r+b") as pcm:
        pcm.truncate(100)
    with pytest.raises(ValueError, match=r"train\.pcm"):
        CachedSegments(cache, "train", seed=0)
