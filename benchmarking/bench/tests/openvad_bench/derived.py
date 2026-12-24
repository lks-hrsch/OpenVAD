# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import hashlib
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import openvad_bench.derived as derived
import openvad_bench.prepare as prep
from openvad_bench.derived import Built, build
from openvad_bench.paths import cache_dir, prepared_dir
from openvad_bench.prepare import DIGEST_KEY, MARKER, _read_cached, cache_relpath
from openvad_bench_driver import samples_sha256
from prepared_support import librivad_files, write_audio, write_prepared


DATASET = "derived-test"
ITEMS = [(f"synthetic/{i}", 4 + i) for i in range(4)]  # (file_id, n_frames), in ascending file_id order
IDS = [file_id for file_id, _ in ITEMS]
EXTRA = {"law": pl.String}
METADATA = {"upsampling": "interpolate_2x"}


def noise_of(file_id: str, n_frames: int) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(file_id.encode()).digest()[:8], "big")
    return np.random.default_rng(seed).uniform(-0.5, 0.5, 160 * n_frames).astype(np.float32)


def make_noise(item: tuple[str, int]) -> Built:
    """Module level, so that the spawn pool can pickle it."""
    file_id, n_frames = item
    labels = [0] * (n_frames - 2) + [1, 2]
    return Built(
        audio=noise_of(file_id, n_frames),
        record={
            "file_id": file_id,
            "n_frames": n_frames,
            "unit": f"synthetic:{file_id}",
            "source": "synthetic",
            "condition": "as_is",
            "noise": None,
            "snr_db": None,
            "concat": None,
            "law": "A",
        },
        labels={"file_id": file_id, "labels": labels, "segments": None, "codec_delay_ms": 0},
    )


def make_unlabelled(item: tuple[str, int]) -> Built:
    return replace(make_noise(item), labels=None)


def with_labels(built: Built, **fields) -> Built:
    return replace(built, labels={**(built.labels or {}), **fields})


def counting(calls: list[str], make=make_noise):
    def counted(item):
        calls.append(item[0])
        return make(item)

    return counted


def run(*, items=ITEMS, make=make_noise, digest="digest-a", workers=1, dataset=DATASET, **options) -> None:
    build(dataset, digest, items, make, workers, metadata=METADATA, extra_schema=EXTRA, **options)


def manifest_of(dataset: str = DATASET) -> pl.DataFrame:
    return pl.read_parquet(prepared_dir(dataset) / "manifest.parquet")


def hashes_of(dataset: str = DATASET) -> dict[str, str]:
    """The `samples_sha256` of every cached file of the manifest, by `file_id`."""
    found = {}
    for file_id, path in manifest_of(dataset).select("file_id", "path").iter_rows():
        audio = _read_cached(cache_dir() / path, 16_000)
        assert audio is not None, f"{path} is not cached"
        found[file_id] = samples_sha256(audio)
    return found


def wav_of(file_id: str, dataset: str = DATASET) -> Path:
    return cache_dir() / cache_relpath(dataset, file_id)


@pytest.fixture
def written(monkeypatch) -> list[str]:
    """The file names of the parquet files written, in order: `_write_labels` goes through the prepare module's
    `_write_parquet_atomic`, the manifest through this module's."""
    order: list[str] = []
    real = prep._write_parquet_atomic

    def record(frame, path, metadata=None):
        order.append(Path(path).name)
        real(frame, path, metadata)

    monkeypatch.setattr(prep, "_write_parquet_atomic", record)
    monkeypatch.setattr(derived, "_write_parquet_atomic", record)
    return order


def test_build_writes_the_labels_first_and_the_manifest_last(written):
    run()
    assert written == ["labels.parquet", "manifest.parquet"]
    metadata = pl.read_parquet_metadata(prepared_dir(DATASET) / "manifest.parquet")
    assert metadata[DIGEST_KEY] == "digest-a"
    assert metadata["upsampling"] == "interpolate_2x"
    assert (cache_dir() / DATASET / MARKER).read_text().strip() == "digest-a"
    labels = pl.read_parquet(prepared_dir(DATASET) / "labels.parquet")
    assert labels.columns == ["file_id", "frame", "label", "competing"]
    assert labels.group_by("file_id").len().sort("file_id")["len"].to_list() == [n for _, n in ITEMS]
    assert labels.filter(pl.col("file_id") == "synthetic/0")["label"].to_list() == [0, 0, 1, 2]


def test_the_manifest_carries_the_extra_columns_and_the_hash_of_the_cached_samples():
    run()
    manifest = manifest_of()
    assert manifest.columns == [*prep.MANIFEST_SCHEMA, "law"]
    assert manifest.schema["law"] == pl.String
    assert manifest["file_id"].to_list() == IDS
    assert manifest["law"].to_list() == ["A"] * len(ITEMS)
    for row in manifest.iter_rows(named=True):
        audio = _read_cached(cache_dir() / row["path"], 16_000)
        assert audio is not None
        assert row["path"] == cache_relpath(DATASET, row["file_id"])
        assert row["n_samples"] == len(audio) == 160 * row["n_frames"]
        assert row["sha256"] == samples_sha256(audio)
        np.testing.assert_array_equal(audio, noise_of(row["file_id"], row["n_frames"]))


def test_a_second_build_makes_nothing_when_the_cache_is_complete():
    run()
    before = (prepared_dir(DATASET) / "manifest.parquet").read_bytes()
    calls: list[str] = []
    run(make=counting(calls))
    assert calls == []
    assert (prepared_dir(DATASET) / "manifest.parquet").read_bytes() == before


def test_a_cleared_cache_is_refilled_with_the_same_samples():
    run()
    manifest = manifest_of()
    before = (prepared_dir(DATASET) / "manifest.parquet").read_bytes()
    for wav in (cache_dir() / DATASET).glob("*.wav"):
        wav.unlink()
    calls: list[str] = []
    run(make=counting(calls))
    assert calls == IDS
    assert hashes_of() == dict(zip(manifest["file_id"], manifest["sha256"], strict=True))
    assert (prepared_dir(DATASET) / "manifest.parquet").read_bytes() == before


def test_only_a_missing_or_changed_file_is_made_again():
    run()
    wanted = hashes_of()
    wav_of(IDS[1]).unlink()
    other = np.random.default_rng(7).uniform(-0.5, 0.5, 160 * ITEMS[2][1]).astype(np.float32)
    prep._write_cached(wav_of(IDS[2]), other, 16_000)
    calls: list[str] = []
    run(make=counting(calls))
    assert calls == [IDS[1], IDS[2]]
    assert hashes_of() == wanted


@pytest.mark.parametrize("stale", ["manifest", "marker"])
def test_another_digest_is_refused(stale):
    run()
    if stale == "manifest":
        (cache_dir() / DATASET / MARKER).unlink()
    else:
        (prepared_dir(DATASET) / "manifest.parquet").unlink()
    calls: list[str] = []
    with pytest.raises(ValueError, match="other source files") as raised:
        run(make=counting(calls), digest="digest-b")
    assert calls == []
    assert str(prepared_dir(DATASET)) in str(raised.value)
    assert str(cache_dir() / DATASET) in str(raised.value)


def test_a_cache_without_a_marker_and_without_a_manifest_is_refused():
    run()
    (cache_dir() / DATASET / MARKER).unlink()
    (prepared_dir(DATASET) / "manifest.parquet").unlink()
    with pytest.raises(ValueError, match="no source digest file"):
        run()


def test_a_manifest_of_another_length_is_refused():
    run()
    with pytest.raises(ValueError, match="4 rows") as raised:
        run(items=ITEMS[:3])
    assert str(prepared_dir(DATASET)) in str(raised.value)


def test_a_refill_that_differs_from_the_manifest_is_refused():
    run()

    def make_other(item):
        built = make_noise(item)
        return replace(built, audio=built.audio[::-1].copy()) if item == ITEMS[1] else built

    wav_of(IDS[1]).unlink()
    with pytest.raises(ValueError, match="differ from the manifest") as raised:
        run(make=make_other)
    assert str(prepared_dir(DATASET)) in str(raised.value)
    assert str(cache_dir() / DATASET) in str(raised.value)
    assert not wav_of(IDS[1]).exists()


def test_a_refill_made_from_another_item_is_refused():
    run()
    wav_of(IDS[1]).unlink()
    with pytest.raises(ValueError, match=r"synthetic/2.*synthetic/1"):
        run(items=[ITEMS[0], ITEMS[2], ITEMS[2], ITEMS[3]])


def prepared_base():
    """A prepared "base" with real audio: its manifest, its labels file, the items and the `make` that halves them."""
    write_prepared("base", librivad_files(noises=("Babble",), snrs=(0, 5), n_frames=12))
    write_audio("base")
    base = manifest_of("base")

    def make_half(item):
        _, row = item
        audio = _read_cached(cache_dir() / row["path"], 16_000)
        assert audio is not None
        record = {k: row[k] for k in base.columns if k not in ("path", "n_samples", "sha256")}
        return Built(audio=audio * np.float32(0.5), record=record | {"law": "none"})

    items = [(row["file_id"], row) for row in base.iter_rows(named=True)]
    return base, prepared_dir("base") / "labels.parquet", items, make_half


def test_labels_from_is_copied_byte_for_byte():
    base, labels, items, make_half = prepared_base()
    for row in base.iter_rows(named=True):  # write_audio leaves the manifest true to the audio it wrote
        audio = _read_cached(cache_dir() / row["path"], 16_000)
        assert audio is not None
        assert row["n_samples"] == len(audio) == 160 * row["n_frames"]
        assert row["sha256"] == samples_sha256(audio)
    assert base["sha256"].n_unique() == base.height
    wanted = hashes_of("base")
    write_audio("base")
    assert hashes_of("base") == wanted

    run(items=items, make=make_half, dataset="base-8k", labels_from=labels)
    assert (prepared_dir("base-8k") / "labels.parquet").read_bytes() == labels.read_bytes()
    derived_manifest = manifest_of("base-8k")
    assert derived_manifest["file_id"].to_list() == base["file_id"].to_list()
    assert derived_manifest["n_frames"].to_list() == base["n_frames"].to_list()
    assert derived_manifest["law"].to_list() == ["none"] * base.height
    assert derived_manifest["path"].to_list() != base["path"].to_list()
    assert hashes_of("base-8k") == dict(zip(derived_manifest["file_id"], derived_manifest["sha256"], strict=True))


def test_the_copied_labels_are_whole_before_the_manifest_is_written(monkeypatch):
    _, labels, items, make_half = prepared_base()
    out = prepared_dir("base-8k")
    real = derived._write_parquet_atomic
    reached = []

    def check_then_write(frame, path, metadata=None):
        reached.append(Path(path).name)
        assert (out / "labels.parquet").is_file(), "the manifest is written before the labels"
        assert (out / "labels.parquet").read_bytes() == labels.read_bytes()
        assert not (out / "labels.parquet.tmp").exists()
        real(frame, path, metadata)

    monkeypatch.setattr(derived, "_write_parquet_atomic", check_then_write)
    run(items=items, make=make_half, dataset="base-8k", labels_from=labels)
    assert reached == ["manifest.parquet"]


def test_a_failed_manifest_write_leaves_the_copied_labels_and_no_manifest_and_a_retry_finishes(monkeypatch):
    _, labels, items, make_half = prepared_base()
    out = prepared_dir("base-8k")
    with monkeypatch.context() as patched:

        def refuse(frame, path, metadata=None):
            raise OSError("the disk is full")

        patched.setattr(derived, "_write_parquet_atomic", refuse)
        with pytest.raises(OSError, match="the disk is full"):
            run(items=items, make=make_half, dataset="base-8k", labels_from=labels)
    assert (out / "labels.parquet").read_bytes() == labels.read_bytes()
    assert not (out / "labels.parquet.tmp").exists()
    assert not (out / "manifest.parquet").exists()
    run(items=items, make=make_half, dataset="base-8k", labels_from=labels)  # the same digest
    assert (out / "labels.parquet").read_bytes() == labels.read_bytes()
    assert manifest_of("base-8k")["file_id"].to_list() == [file_id for file_id, _ in items]


def test_labels_and_labels_from_together_are_refused(tmp_path):
    labels = tmp_path / "labels.parquet"
    labels.write_bytes(b"not read")
    with pytest.raises(ValueError, match="labels_from"):
        run(labels_from=labels)


def test_a_missing_labels_from_is_refused_before_any_item_is_made(tmp_path):
    calls: list[str] = []
    with pytest.raises(FileNotFoundError, match="no labels to copy"):
        run(make=counting(calls, make_unlabelled), labels_from=tmp_path / "absent.parquet")
    assert calls == []


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda b: replace(b, record={k: v for k, v in b.record.items() if k != "unit"}), "unit"),
        (lambda b: replace(b, record={**b.record, "snr": 1}), "snr"),
        (lambda b: replace(b, audio=b.audio.astype(np.float64)), "float32"),
        (lambda b: replace(b, audio=b.audio[:0]), "float32"),
        (lambda b: with_labels(b, file_id="other"), "other"),
        (lambda b: replace(b, labels=None), "labels_from"),
        (lambda b: replace(b, audio=b.audio[:160], record={**b.record, "n_frames": 7}), "7 frames for 160 samples"),
        (
            lambda b: with_labels(
                replace(b, audio=np.zeros(160 * 22, np.float32), record={**b.record, "n_frames": 22}),
                labels=[0] * 34,
            ),
            "34 label values for 22 frames",
        ),
        (lambda b: with_labels(b, labels=[3] * b.record["n_frames"]), "0, 1 or 2"),
        (lambda b: replace(b, labels={k: v for k, v in (b.labels or {}).items() if k != "segments"}), "segments"),
        (lambda b: with_labels(b, extra=[1]), r"synthetic/0: its labels row has the unknown \['extra'\]"),
    ],
    ids=[
        "missing column",
        "unknown column",
        "float64",
        "empty",
        "labels of another file",
        "no labels",
        "short audio",
        "labels of the wrong length",
        "label value 3",
        "labels row without segments",
        "unknown labels key",
    ],
)
def test_a_built_item_that_does_not_fit_is_refused_and_nothing_is_published(mutate, message):
    with pytest.raises(ValueError, match=message):
        run(make=lambda item: mutate(make_noise(item)))
    assert not prepared_dir(DATASET).exists()


def per_frame_classes(item):
    n_frames = item[1]
    return {"stratum": ["a"] * (n_frames - 2) + ["b"] * 2, "collar": [False] * (n_frames - 1) + [True]}


def test_per_frame_stratum_and_collar_lists_reach_labels_parquet():
    run(make=lambda item: with_labels(make_noise(item), **per_frame_classes(item)))
    labels = pl.read_parquet(prepared_dir(DATASET) / "labels.parquet")
    assert labels.columns == ["file_id", "frame", "label", "competing", "stratum", "collar"]
    assert labels.schema["stratum"] == pl.String
    assert labels.schema["collar"] == pl.Boolean
    first = labels.filter(pl.col("file_id") == "synthetic/0")
    assert first["stratum"].to_list() == ["a", "a", "b", "b"]
    assert first["collar"].to_list() == [False, False, False, True]


def test_a_stratum_list_of_the_wrong_length_is_refused_before_the_manifest_is_written():
    # only `prepare._write_labels` checks the list lengths, in the parent after every item is made
    with pytest.raises(ValueError, match="synthetic/0: stratum has 3 values for 4 frames"):
        run(make=lambda item: with_labels(make_noise(item), **{**per_frame_classes(item), "stratum": ["a"] * 3}))
    assert not (prepared_dir(DATASET) / "manifest.parquet").exists()


@pytest.mark.parametrize("delta", [-160, 160, -161, 161])
def test_the_audio_may_be_one_frame_off_the_frame_count_and_no_more(delta):
    def make(item):
        built = make_noise(item)
        return replace(built, audio=noise_of(item[0], item[1] + 2)[: 160 * item[1] + delta])

    if abs(delta) > 160:
        with pytest.raises(ValueError, match="frames for"):
            run(make=make)
    else:
        run(make=make)
        assert manifest_of()["n_samples"].to_list() == [160 * n + delta for _, n in ITEMS]


def test_a_refused_item_leaves_no_file_in_the_cache():
    def make(item):
        built = make_noise(item)
        return replace(built, audio=built.audio[:160]) if item == ITEMS[1] else built

    with pytest.raises(ValueError, match="frames for 160 samples"):
        run(make=make)
    assert wav_of(IDS[0]).exists()
    assert not wav_of(IDS[1]).exists()


def test_items_out_of_order_are_refused_and_nothing_is_published():
    with pytest.raises(ValueError, match="ascending"):
        run(items=ITEMS[::-1])
    assert not prepared_dir(DATASET).exists()


def test_items_out_of_order_are_refused_with_labels_from_too(tmp_path):
    labels = tmp_path / "labels.parquet"
    labels.write_bytes(b"not read")
    with pytest.raises(ValueError, match="ascending"):
        run(items=ITEMS[::-1], make=make_unlabelled, labels_from=labels)
    assert not prepared_dir(DATASET).exists()


def test_a_first_run_that_died_is_redone_in_full_and_never_with_another_digest():
    def dies_on_the_third(item):
        if item == ITEMS[2]:
            raise RuntimeError("the decoder died")
        return make_noise(item)

    with pytest.raises(RuntimeError, match="the decoder died"):
        run(make=dies_on_the_third)
    assert not prepared_dir(DATASET).exists()
    calls: list[str] = []
    with pytest.raises(ValueError, match="other source files"):
        run(make=counting(calls), digest="digest-b")
    assert calls == []
    run(make=counting(calls))  # the same digest: nothing of the dead run is trusted, so every item is made again
    assert calls == IDS
    assert manifest_of()["file_id"].to_list() == IDS


@pytest.mark.parametrize(("items", "workers", "message"), [([], 1, "no items"), (ITEMS, 0, "workers")])
def test_no_items_or_no_workers_is_refused(items, workers, message):
    with pytest.raises(ValueError, match=message):
        run(items=items, workers=workers)


def test_the_log_counts_the_items_done(caplog):
    with caplog.at_level(logging.INFO, logger="openvad_bench.derived"):
        run()
    assert f"{DATASET}: 4 of 4 work items done" in caplog.messages


def make_8k(item: tuple[str, int]) -> Built:
    built = make_noise(item)
    return replace(built, audio=built.audio[::2].copy())


def test_a_build_at_8_khz_writes_8_khz_audio_and_the_rate_the_driver_reads():
    run(make=make_8k, rate=8_000)
    metadata = pl.read_parquet_metadata(prepared_dir(DATASET) / "manifest.parquet")
    assert metadata["sample_rate"] == "8000"
    assert metadata["upsampling"] == "interpolate_2x"  # the caller's metadata stays
    assert manifest_of()["n_samples"].to_list() == [80 * n for _, n in ITEMS]
    assert all(_read_cached(wav_of(file_id), 8_000) is not None for file_id in IDS)
    calls: list[str] = []
    wav_of(IDS[2]).unlink()
    run(make=counting(calls, make_8k), rate=8_000)
    assert calls == [IDS[2]]  # the other files are hits at 8 kHz


def test_a_build_at_16_khz_writes_no_rate():  # the finished manifests, and so their run ids, stay as they are
    run()
    assert "sample_rate" not in pl.read_parquet_metadata(prepared_dir(DATASET) / "manifest.parquet")


def test_the_frame_check_of_a_build_at_8_khz_counts_80_samples():
    with pytest.raises(ValueError, match="frames for"):
        run(rate=8_000)  # 16 kHz audio: twice as long as its frames


def test_two_workers_build_the_same_dataset_as_one(monkeypatch):
    # pytest imports this file under its path from the repository root (--import-mode=importlib), the name by which
    # the spawned workers unpickle `make_noise`; they get the parent's sys.path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]))
    run(dataset="serial", workers=1)
    run(dataset="parallel", workers=2)
    serial, parallel = manifest_of("serial"), manifest_of("parallel")
    assert parallel.drop("path").equals(serial.drop("path"))
    assert hashes_of("parallel") == hashes_of("serial")
    assert (prepared_dir("parallel") / "labels.parquet").read_bytes() == (
        prepared_dir("serial") / "labels.parquet"
    ).read_bytes()
