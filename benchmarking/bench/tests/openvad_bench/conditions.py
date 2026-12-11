# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import re
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from adapters_support import write_manifest_stub
from openvad_bench import __main__ as cli
from openvad_bench import conditions
from openvad_bench.conditions import CONDITIONS, STOPBAND_EDGE_HZ, condition_digest, render
from openvad_bench.datasets import ACCURACY_DATASETS, DATASETS, PREPARERS, SCORED_DATASETS
from openvad_bench.paths import cache_dir, prepared_dir
from openvad_bench.prepare import DIGEST_KEY, _read_cached, _write_cached, cache_relpath, missing_cache
from openvad_bench.prepare import prepare as prepare_dataset
from openvad_bench.score import (
    NOTE_BG_FAR,
    NOTE_LIBRIVAD_INTERVALS,
    NOTE_TASK_DIFFERENCE,
    load_prepared,
    render_markdown,
    results_frame,
    strata,
)
from openvad_bench_driver import samples_sha256
from openvad_train.dataset import g711, narrowband
from prepared_support import librivad_files, openvad_files, write_audio, write_prepared


def band_limited_noise(seconds: float = 2.0, top_hz: float = 3000.0, seed: int = 0) -> np.ndarray:
    n = int(16_000 * seconds)
    spectrum = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    spectrum[np.fft.rfftfreq(n, 1 / 16_000) > top_hz] = 0
    x = np.fft.irfft(spectrum, n)
    return (x / x.std() * 0.1).astype(np.float32)


def advance(filtered: np.ndarray) -> np.ndarray:
    """What `render` does to the resampler's output: drop the lag from the front, zero-pad the tail."""
    lag = narrowband.label_shift_samples()
    return np.concatenate([filtered[lag:], np.zeros(lag, np.float32)])


def lag_of(reference: np.ndarray, other: np.ndarray) -> int:
    """The integer lag by which `other` trails `reference`."""
    n = len(reference)
    corr = np.fft.irfft(np.fft.rfft(other) * np.conj(np.fft.rfft(reference)), n)
    lag = int(np.argmax(corr))
    return lag - n if lag >= n // 2 else lag


def band_energy(a: np.ndarray, low: float = STOPBAND_EDGE_HZ, high: float = 8000.0) -> float:
    """Energy of the Hann-windowed spectrum in [low, high] Hz; the window keeps passband leakage out of the stopband."""
    spectrum = np.abs(np.fft.rfft(a * np.hanning(len(a)))) ** 2
    freqs = np.fft.rfftfreq(len(a), 1 / 16_000)
    return float(spectrum[(freqs >= low) & (freqs <= high)].sum())


def test_resample_only_lags_by_the_label_shift():  # pins the premise of the advance
    x = band_limited_noise()
    assert lag_of(x, narrowband.resample_only(x)) == narrowband.label_shift_samples() == 66


@pytest.mark.parametrize("condition", ["8k", "tel"])
def test_rendered_audio_has_cross_correlation_lag_zero_with_its_input(condition):
    x = band_limited_noise()
    assert lag_of(x, render(x, condition, "f/1")) == 0


def test_8k_render_is_the_resampler_advanced_by_the_lag_with_a_zero_tail():
    x = band_limited_noise()
    assert np.array_equal(render(x, "8k", "f/1"), advance(narrowband.resample_only(x)))


def test_8k_render_is_silent_above_the_stopband_edge():
    x = np.random.default_rng(0).standard_normal(64_000).astype(np.float32) * 0.1
    y = render(x, "8k", "f/1")
    assert band_energy(y) / band_energy(x) < 1e-6  # two 70 dB stages; measured about 2e-8
    assert 0.95 < band_energy(y, 0, 3000) / band_energy(x, 0, 3000) < 1.05


def test_render_keeps_length_and_dtype_and_leaves_the_input_alone():
    x = band_limited_noise()[:16_001]  # odd length: the round trip gains a sample
    before = x.copy()
    y = render(x, "8k", "f/1")
    assert (y.shape, y.dtype) == (x.shape, np.float32)
    assert np.array_equal(x, before)


@pytest.mark.parametrize("condition", ["8k", "tel"])
# around the lag of 66 and the parity of the round trip
@pytest.mark.parametrize("length", [1, 66, 67, 68, 131, 133, 16_001])
def test_render_keeps_the_length_and_the_dtype_with_a_zero_tail_at_every_length(condition, length):
    x = band_limited_noise()[:length]
    y = render(x, condition, "f/1")
    assert (y.shape, y.dtype) == (x.shape, np.float32)
    assert not y[-narrowband.label_shift_samples() :].any()  # for a file not longer than the lag, the whole of it


def test_audio_not_longer_than_the_lag_renders_silence():
    y = render(np.full(40, 0.3, np.float32), "8k", "f/1")
    assert y.shape == (40,)
    assert not y.any()


def test_an_unknown_or_unrendered_condition_is_an_error():
    for name in ("16k", "8k-native", "band"):
        with pytest.raises(ValueError, match="condition"):
            render(band_limited_noise(), name, "f/1")


@pytest.mark.parametrize("condition", ["8k", "tel"])
@pytest.mark.parametrize("length", [40, 16_000])  # not longer than the lag, and longer
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_audio_is_an_error_short_or_long(condition, length, bad):
    x = np.full(length, 0.1, np.float32)
    x[length // 2] = bad
    with pytest.raises(ValueError, match="non-finite"):
        render(x, condition, "f/1")


def test_over_range_input_is_clipped_by_the_telephone_law():
    # A sustained over-range square wave survives the decimator, so G.711 clips it at 1.0 before the interpolator.
    x = np.tile(np.repeat(np.array([1.5, -1.5], np.float32), 160), 6)
    y = render(x, "tel", "f/1")
    assert (y.shape, y.dtype) == (x.shape, np.float32)
    assert np.isfinite(y).all()
    unclipped = np.abs(render(x, "8k", "f/1")[200:-200]).max()
    assert unclipped > 1.5  # measured 1.74: the premise, the decimated wave is over range
    assert np.abs(y[200:-200]).max() < 1.3  # measured 1.20: the interpolator rings about 20 % over the clipped 1.0


def test_the_default_telephone_law_is_a_law():  # pins G13 directly
    assert conditions.TEL_LAW == "A"


def test_law_is_none_for_8k_and_a_for_tel():
    assert conditions.law_of("8k", "f/1") == "none"
    assert conditions.law_of("tel", "f/1") == "A"


def test_a_fixed_mu_law_setting_renders_the_mu_law_round_trip(monkeypatch):
    monkeypatch.setattr(conditions, "TEL_LAW", "mu")
    x = band_limited_noise()
    assert conditions.law_of("tel", "f/1") == "mu"
    assert np.array_equal(render(x, "tel", "f/1"), advance(narrowband._telephone(x, 1.0)))


def test_tel_render_is_the_a_law_round_trip_advanced_by_the_lag():
    x = band_limited_noise()
    y = render(x, "tel", "f/1")
    assert np.array_equal(y, advance(narrowband._telephone(x, 0.0)))
    assert not np.array_equal(y, advance(narrowband._telephone(x, 0.95)))  # a swapped law fails
    assert not np.array_equal(y, render(x, "8k", "f/1"))  # G.711 is really applied
    assert not y[-narrowband.label_shift_samples() :].any()


def test_the_mix_option_seeds_the_law_by_the_file_id(monkeypatch):
    monkeypatch.setattr(conditions, "TEL_LAW", None)
    for i in range(50):
        f = f"f/{i}"
        u = np.random.default_rng(narrowband.eval_seed(f)).random()
        assert conditions.law_of("tel", f) == conditions.law_of("tel", f) == ("A" if u < narrowband._P_ALAW else "mu")
    assert {conditions.law_of("tel", f"f/{i}") for i in range(200)} == {"A", "mu"}


def test_the_mix_option_renders_as_the_training_telephone_step_does(monkeypatch):
    monkeypatch.setattr(conditions, "TEL_LAW", None)
    x = band_limited_noise()
    ids = [f"f/{i}" for i in range(200)]
    for law in ("A", "mu"):
        f = next(f for f in ids if conditions.law_of("tel", f) == law)
        rng = np.random.default_rng(narrowband.eval_seed(f))
        assert np.array_equal(render(x, "tel", f), advance(narrowband.telephone(x, rng)))


def test_an_unknown_law_setting_is_an_error(monkeypatch):
    monkeypatch.setattr(conditions, "TEL_LAW", "x")
    with pytest.raises(ValueError, match="law"):
        conditions.law_of("tel", "f/1")
    with pytest.raises(ValueError, match="law"):
        render(np.full(40, 0.3, np.float32), "tel", "f/1")  # also for audio that renders as silence


def test_law_of_an_unknown_condition_is_an_error():
    with pytest.raises(ValueError, match="condition"):
        conditions.law_of("16k", "f/1")


def pin_other_inputs(monkeypatch, tmp_path):
    """Stub manifest of dataset `base` and three temporary transform files; the version and the taps hash are fixed."""
    write_manifest_stub("base")
    files = (tmp_path / "one.py", tmp_path / "two.py", tmp_path / "three.py")
    for path in files:
        path.write_bytes(b"code " + path.name.encode())
    monkeypatch.setattr(conditions, "TRANSFORM_FILES", files)
    monkeypatch.setattr(conditions, "openvad_rs_version", lambda: "1.0")
    monkeypatch.setattr(conditions, "taps_sha256", lambda: "aa" * 32)
    return files


def test_the_transform_files_are_the_narrowband_and_g711_sources_and_this_module():
    assert [str(p) for p in conditions.TRANSFORM_FILES] == [narrowband.__file__, g711.__file__, conditions.__file__]
    assert [p.name for p in conditions.TRANSFORM_FILES] == ["narrowband.py", "g711.py", "conditions.py"]


def test_the_render_module_is_part_of_the_digest(monkeypatch, tmp_path):
    write_manifest_stub("base")
    real = condition_digest("base", "tel")
    copy = tmp_path / "conditions.py"
    shutil.copyfile(conditions.__file__, copy)
    monkeypatch.setattr(conditions, "TRANSFORM_FILES", (Path(narrowband.__file__), Path(g711.__file__), copy))
    assert condition_digest("base", "tel") == real  # the unchanged copy stands in for the real file
    with copy.open("ab") as f:
        f.write(b"\n")
    assert condition_digest("base", "tel") != real


def test_digest_is_64_hex_and_stable(monkeypatch, tmp_path):
    pin_other_inputs(monkeypatch, tmp_path)
    digest = condition_digest("base", "tel")
    assert re.fullmatch("[0-9a-f]{64}", digest)
    assert condition_digest("base", "tel") == digest


def test_digest_of_the_real_inputs_is_64_hex():
    write_manifest_stub("base")
    assert re.fullmatch("[0-9a-f]{64}", condition_digest("base", "8k"))
    assert re.fullmatch("[0-9a-f]{64}", conditions.taps_sha256())
    assert re.fullmatch(r"\d+\.\d+\.\d+.*", conditions.openvad_rs_version())


def _set(name, value):
    return lambda monkeypatch, tmp_path: monkeypatch.setattr(conditions, name, value)


def _rewrite_manifest(monkeypatch, tmp_path):
    write_manifest_stub("base", b"other manifest")


def _nothing(monkeypatch, tmp_path):
    pass


@pytest.mark.parametrize(
    ("setup", "change"),
    [
        pytest.param(_nothing, _rewrite_manifest, id="base manifest bytes"),
        pytest.param(_nothing, _set("TEL_LAW", "mu"), id="law A to mu"),
        pytest.param(_nothing, _set("TEL_LAW", None), id="law A to mix"),
        pytest.param(_set("TEL_LAW", "mu"), _set("TEL_LAW", None), id="law mu to mix"),
        pytest.param(_set("TEL_LAW", None), lambda mp, tp: mp.setattr(narrowband, "_P_ALAW", 0.8), id="mix share"),
        pytest.param(_nothing, _set("openvad_rs_version", lambda: "1.1"), id="resampler version"),
        pytest.param(_nothing, _set("taps_sha256", lambda: "bb" * 32), id="resampler taps"),
    ],
)
def test_digest_changes_with_each_input(monkeypatch, tmp_path, setup, change):
    pin_other_inputs(monkeypatch, tmp_path)
    setup(monkeypatch, tmp_path)
    before = condition_digest("base", "tel")
    change(monkeypatch, tmp_path)
    assert condition_digest("base", "tel") != before


@pytest.mark.parametrize("name", ["one.py", "two.py", "three.py"])  # every file of the pinned tuple, none is dropped
def test_digest_changes_with_a_byte_of_each_transform_file(monkeypatch, tmp_path, name):
    pin_other_inputs(monkeypatch, tmp_path)
    before = condition_digest("base", "tel")
    (tmp_path / name).write_bytes(b"code " + name.encode() + b"!")
    assert condition_digest("base", "tel") != before


def test_digest_changes_with_the_condition(monkeypatch, tmp_path):
    pin_other_inputs(monkeypatch, tmp_path)
    assert condition_digest("base", "8k") != condition_digest("base", "tel")


def test_the_law_does_not_enter_the_8k_digest_when_tel_changes_law(monkeypatch, tmp_path):
    pin_other_inputs(monkeypatch, tmp_path)
    digests = set()
    for law in ("A", "mu", None):
        monkeypatch.setattr(conditions, "TEL_LAW", law)
        digests.add(condition_digest("base", "8k"))
    monkeypatch.setattr(narrowband, "_P_ALAW", 0.8)
    digests.add(condition_digest("base", "8k"))
    assert len(digests) == 1  # the 8 kHz render has no law, so the telephone settings must not invalidate it


@pytest.mark.parametrize("law", ["A", "mu"])
def test_the_mix_share_enters_the_tel_digest_only_with_the_mix_option(monkeypatch, tmp_path, law):
    pin_other_inputs(monkeypatch, tmp_path)
    monkeypatch.setattr(conditions, "TEL_LAW", law)
    before = condition_digest("base", "tel")
    monkeypatch.setattr(narrowband, "_P_ALAW", 0.8)
    assert condition_digest("base", "tel") == before


def test_a_missing_base_manifest_points_at_bench_prepare(monkeypatch, tmp_path):
    pin_other_inputs(monkeypatch, tmp_path)
    with pytest.raises(FileNotFoundError, match="just bench-prepare other"):
        condition_digest("other", "8k")


def test_digest_of_an_unknown_condition_is_an_error_even_without_a_manifest():
    for name in ("16k", "8k-native", "band"):
        with pytest.raises(ValueError, match="condition"):
            condition_digest("base", name)


def test_digest_of_an_unknown_law_setting_is_an_error(monkeypatch, tmp_path):
    pin_other_inputs(monkeypatch, tmp_path)
    monkeypatch.setattr(conditions, "TEL_LAW", "x")
    with pytest.raises(ValueError, match="law"):
        condition_digest("base", "tel")


BASES = {
    "openvad-medium": openvad_files,
    "librivad-medium": lambda: librivad_files(("Babble", "Noise1"), (0, 5)),
}


def prepare_base(name: str = "openvad-medium") -> pl.DataFrame:
    """A fake prepared dataset with real cached audio; its manifest."""
    write_prepared(name, BASES[name]())
    write_audio(name)
    return pl.read_parquet(prepared_dir(name) / "manifest.parquet")


def cached(relpath: str) -> np.ndarray:
    audio = _read_cached(cache_dir() / relpath)
    assert audio is not None, f"{relpath} is not cached"
    return audio


def manifest_of(dataset: str) -> pl.DataFrame:
    return pl.read_parquet(prepared_dir(dataset) / "manifest.parquet")


@pytest.mark.parametrize("condition", CONDITIONS)
@pytest.mark.parametrize("base", BASES)
def test_prepare_renders_every_file_and_keeps_the_labels(base, condition):
    base_manifest = prepare_base(base)
    dataset = f"{base}-{condition}"
    conditions.prepare(dataset, 1)
    built = manifest_of(dataset)
    assert built["file_id"].to_list() == base_manifest["file_id"].to_list() == sorted(base_manifest["file_id"])
    assert built.drop("path", "sha256", "law").equals(base_manifest.drop("path", "sha256"))  # unit, n_frames, strata
    labels, base_labels = (prepared_dir(name) / "labels.parquet" for name in (dataset, base))
    assert labels.read_bytes() == base_labels.read_bytes()
    for row, base_path in zip(built.iter_rows(named=True), base_manifest["path"], strict=True):
        rendered = cached(row["path"])
        assert row["path"] == cache_relpath(dataset, row["file_id"])
        assert np.array_equal(rendered, render(cached(base_path), condition, row["file_id"]))
        assert row["sha256"] == samples_sha256(rendered)


@pytest.mark.parametrize(
    ("condition", "setting", "law"), [("8k", "A", "none"), ("tel", "A", "A"), ("tel", "mu", "mu")], ids=str
)
def test_the_manifest_records_law_upsampling_and_delay(monkeypatch, condition, setting, law):
    monkeypatch.setattr(conditions, "TEL_LAW", setting)
    base = prepare_base()
    dataset = f"openvad-medium-{condition}"
    conditions.prepare(dataset, 1)
    metadata = pl.read_parquet_metadata(prepared_dir(dataset) / "manifest.parquet")
    assert metadata["upsampling"] == "interpolate_2x"
    assert metadata["resampler_delay_ms"] == "2.0625"
    assert metadata[DIGEST_KEY] == condition_digest("openvad-medium", condition)
    built = manifest_of(dataset)
    assert set(built["law"]) == {law}
    assert set(built["condition"]) == {"as_is"}  # the base's own column, not the render
    # the audio went through the setting too (for tel/mu: not the A-law render), not only the column
    assert np.array_equal(cached(built["path"][0]), render(cached(base["path"][0]), condition, built["file_id"][0]))


def test_the_law_mix_is_drawn_per_file_id_by_prepare(monkeypatch):
    monkeypatch.setattr(conditions, "TEL_LAW", None)
    base = prepare_base()
    conditions.prepare("openvad-medium-tel", 1)
    built = manifest_of("openvad-medium-tel")
    assert set(built["law"]) == {"A", "mu"}  # both laws occur over the ten files: a wrong file id would show
    for row, base_path in zip(built.iter_rows(named=True), base["path"], strict=True):
        assert row["law"] == conditions.law_of("tel", row["file_id"])
        assert np.array_equal(cached(row["path"]), render(cached(base_path), "tel", row["file_id"]))


def test_a_base_manifest_out_of_order_is_built_in_file_id_order():
    base_manifest = prepare_base()
    base_manifest.reverse().write_parquet(prepared_dir("openvad-medium") / "manifest.parquet")
    conditions.prepare("openvad-medium-8k", 1)
    assert manifest_of("openvad-medium-8k")["file_id"].to_list() == sorted(base_manifest["file_id"])


def test_prepare_refuses_an_unprepared_base():
    with pytest.raises(FileNotFoundError, match="just bench-prepare openvad-medium"):
        conditions.prepare("openvad-medium-8k", 1)


def test_prepare_refuses_a_base_whose_audio_is_missing():
    (cache_dir() / prepare_base()["path"][3]).unlink()
    with pytest.raises(FileNotFoundError, match="run: just bench-prepare openvad-medium"):
        conditions.prepare("openvad-medium-8k", 1)


def test_prepare_refuses_a_base_whose_audio_changed():
    relpath = prepare_base()["path"][3]
    _write_cached(cache_dir() / relpath, np.zeros(len(cached(relpath)), np.float32))
    with pytest.raises(ValueError, match="differs from the manifest; run: just bench-prepare openvad-medium"):
        conditions.prepare("openvad-medium-8k", 1)
    assert not (prepared_dir("openvad-medium-8k") / "manifest.parquet").exists()


def test_a_changed_law_is_a_refused_rebuild(monkeypatch):
    prepare_base()
    conditions.prepare("openvad-medium-tel", 1)
    monkeypatch.setattr(conditions, "TEL_LAW", "mu")
    with pytest.raises(ValueError, match="other source files"):
        conditions.prepare("openvad-medium-tel", 1)


def test_a_rebuilt_cache_has_the_same_samples():
    prepare_base()
    dataset = "openvad-medium-tel"
    conditions.prepare(dataset, 1)
    before = (prepared_dir(dataset) / "manifest.parquet").read_bytes()
    for wav in (cache_dir() / dataset).glob("*.wav"):
        wav.unlink()
    assert len(missing_cache(dataset)) == 10
    conditions.prepare(dataset, 1)
    assert missing_cache(dataset) == []
    assert (prepared_dir(dataset) / "manifest.parquet").read_bytes() == before


def test_a_two_worker_build_equals_a_one_worker_build(monkeypatch, tmp_path):
    built = {}
    for workers in (1, 2):
        monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path / f"w{workers}" / "data"))
        monkeypatch.setenv("OPENVAD_BENCH_CACHE", str(tmp_path / f"w{workers}" / "cache"))
        prepare_base()
        conditions.prepare("openvad-medium-tel", workers)
        manifest = prepared_dir("openvad-medium-tel") / "manifest.parquet"
        hashes = {p: samples_sha256(cached(p)) for p in manifest_of("openvad-medium-tel")["path"]}
        built[workers] = (manifest.read_bytes(), hashes)
    assert built[1] == built[2]
    assert len(built[2][1]) == 10


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("openvad-medium-tel", ("openvad-medium", "tel")),
        ("openvad-medium-8k", ("openvad-medium", "8k")),
        ("librivad-medium-8k", ("librivad-medium", "8k")),
        ("librivad-small-tel", ("librivad-small", "tel")),
    ],
)
def test_split_parses_the_suffix(name, expected):
    assert conditions.split(name) == expected


@pytest.mark.parametrize("name", ["openvad-medium", "openvad-medium-16k", "-8k", "tel"])
def test_split_refuses_a_name_without_a_condition_suffix(name):
    with pytest.raises(ValueError, match=re.escape(repr(name))):
        conditions.split(name)


def test_prepare_refuses_no_workers():
    with pytest.raises(ValueError, match="workers must be at least 1, got 0"):
        conditions.prepare("openvad-medium-8k", 0)


# the four registered condition datasets

CONDITION_DATASETS = {"librivad-medium-8k", "librivad-medium-tel", "openvad-medium-8k", "openvad-medium-tel"}


def result_row(dataset: str, kind: str = "all", stratum: str = "all", **extra) -> dict:
    """The least a results row needs to be rendered: one causal system, no interval, no boundary delay."""
    return {
        "dataset": dataset, "system": "silero", "chunk_samples": 512, "causal": True, "binary": False,
        "stratum_kind": kind, "stratum": stratum, "run_id": "silero-run", "threshold": 0.5, "prior": 0.5,
        "algorithmic_latency_ms": 32.0,
    } | extra  # fmt: skip


def test_registered_condition_datasets_match_their_names():
    found = set()
    for name, entry in DATASETS.items():
        # the loop is filtered on the two families and the two conditions: other lanes' datasets are not counted
        if entry.family not in {"librivad-medium", "openvad-medium"} or entry.condition not in ("8k", "tel"):
            continue
        found.add(name)
        assert name == f"{entry.family}-{entry.condition}"
        assert conditions.split(name) == (entry.family, entry.condition)
        assert PREPARERS[name] == "openvad_bench.conditions"
        assert entry.rate == 16_000
        assert entry.scored
        assert not entry.accuracy
        assert name in SCORED_DATASETS
        assert name not in ACCURACY_DATASETS
    assert found == CONDITION_DATASETS


@pytest.mark.parametrize("dataset", sorted(CONDITION_DATASETS))
def test_the_cli_takes_a_condition_dataset_and_a_bare_run_stays_on_the_bases(dataset):
    parser = cli.build_parser()
    assert parser.parse_args(["run", "--dataset", dataset]).dataset == [dataset]
    assert parser.parse_args(["prepare", dataset]).dataset == dataset
    assert parser.parse_args(["run"]).dataset is None  # `cmd_run` then takes the accuracy datasets
    assert ACCURACY_DATASETS == ("librivad-medium", "openvad-medium")


def test_condition_dataset_gets_the_strata_of_its_base():
    write_prepared("openvad-medium", openvad_files())
    write_prepared("openvad-medium-8k", openvad_files())
    found = [(s.kind, s.value) for s in strata(load_prepared("openvad-medium-8k"))]
    assert found == [(s.kind, s.value) for s in strata(load_prepared("openvad-medium"))]
    assert {("all", "all"), ("competing", "competing")} <= set(found)  # later lanes may add strata to the family
    files = librivad_files(("Babble", "Noise1"), (0,))
    write_prepared("librivad-medium", files)
    write_prepared("librivad-medium-tel", files)
    found = [(s.kind, s.value) for s in strata(load_prepared("librivad-medium-tel"))]
    assert found == [(s.kind, s.value) for s in strata(load_prepared("librivad-medium"))]
    assert {kind for kind, _ in found} == {"all", "noise", "snr_db", "concat"}


def test_condition_dataset_table_carries_the_task_difference_note():
    competing = {"bg_far": 0.5, "bg_far_lo": 0.4, "bg_far_hi": 0.6, "competing_miss": 0.25}
    openvad = "openvad-medium-8k"
    frame = results_frame(
        [result_row(openvad), result_row(openvad, kind="competing", stratum="competing", **competing)]
    )
    table = render_markdown(openvad, frame)
    assert table.splitlines()[0] == f"# {openvad}"
    assert "## Competing talker" in table.splitlines()
    assert NOTE_TASK_DIFFERENCE in table
    assert NOTE_BG_FAR in table
    assert NOTE_LIBRIVAD_INTERVALS not in table
    librivad = "librivad-medium-tel"
    table = render_markdown(librivad, results_frame([result_row(librivad)]))
    assert table.splitlines()[0] == f"# {librivad}"
    assert NOTE_LIBRIVAD_INTERVALS in table
    assert NOTE_TASK_DIFFERENCE not in table
    assert NOTE_BG_FAR not in table
    assert "## Competing talker" not in table.splitlines()


@pytest.mark.parametrize("dataset", sorted(CONDITION_DATASETS))
def test_condition_dataset_prints_the_resampler_delay_column(dataset):
    base = conditions.split(dataset)[0]
    for name, printed in ((dataset, True), (base, False)):
        lines = render_markdown(name, results_frame([result_row(name, resampler_delay_ms=2.0625)])).splitlines()
        header = next(i for i, line in enumerate(lines) if line.startswith("| System | Chunk (ms) | Threshold |"))
        columns = [cell.strip() for cell in lines[header].strip("|").split("|")]
        cells = [cell.strip() for cell in lines[header + 2].strip("|").split("|")]
        if printed:
            assert columns[columns.index("Latency (ms)") + 1] == "Resampler delay (ms)" == columns[-1]
            assert cells[-1] == "2.0625"
        else:
            assert "Resampler delay (ms)" not in columns
            assert "2.0625" not in cells


@pytest.mark.parametrize("dataset", sorted(CONDITION_DATASETS))
def test_prepare_builds_a_registered_condition_dataset_from_its_prepared_base(dataset):
    base_name, condition = conditions.split(dataset)
    base = prepare_base(base_name)
    prepare_dataset(dataset, 1)  # the front's own entry point, through the registry
    built = manifest_of(dataset)
    assert built["file_id"].to_list() == base["file_id"].to_list()
    assert set(built["law"]) == {"none" if condition == "8k" else "A"}
    metadata = pl.read_parquet_metadata(prepared_dir(dataset) / "manifest.parquet")
    assert (metadata["upsampling"], metadata["resampler_delay_ms"]) == ("interpolate_2x", "2.0625")
    assert metadata[DIGEST_KEY] == condition_digest(base_name, condition)
    assert missing_cache(dataset) == []
    prepared = load_prepared(dataset)  # the labels and the manifest agree, as the scorer demands
    assert (prepared.dataset, prepared.file_ids) == (dataset, sorted(base["file_id"]))
