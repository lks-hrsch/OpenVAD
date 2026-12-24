# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import hashlib
import importlib.util
import re
import shutil
from importlib.metadata import version
from pathlib import Path
from types import ModuleType

import numpy as np
import polars as pl
import pytest

from adapters_support import write_manifest_stub
from openvad_bench import __main__ as cli
from openvad_bench import conditions, render_loss
from openvad_bench import render as render_rule
from openvad_bench.conditions import CONDITIONS, NATIVE_CONDITIONS, condition_digest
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
from openvad_bench_driver.run import manifest_rate
from openvad_rs import decimate_2x, half_band_taps
from openvad_train.dataset import conceal, g711, narrowband, packet_loss
from prepared_support import librivad_files, openvad_files, write_audio, write_prepared


def audio() -> np.ndarray:
    """Finite audio well past the lag: the wrapper tests compare renders, so its content is the rule's concern."""
    return (np.random.default_rng(0).standard_normal(3200) * 0.1).astype(np.float32)


def render(x: np.ndarray, condition: str, file_id: str) -> np.ndarray:
    """`conditions.render` with the file's own loss pattern for `tel5`, as `prepare` calls it."""
    lost = render_loss.lost_packets(file_id, len(x)) if condition == "tel5" else None
    return conditions.render(x, condition, file_id, lost)


@pytest.mark.parametrize(("condition", "law"), [("8k", "none"), ("tel", "A")])
def test_the_render_wrapper_renders_the_law_of_its_condition(condition, law):
    x = audio()
    assert conditions.law_of(condition, "f/1") == law
    assert np.array_equal(render(x, condition, "f/1"), render_rule.render(x, law))
    assert np.array_equal(render(x, condition, "f/1"), render_rule.render(x, conditions.law_of(condition, "f/1")))
    assert not np.array_equal(render(x, "8k", "f/1"), render(x, "tel", "f/1"))  # the two conditions differ


def test_an_unknown_or_unrendered_condition_is_an_error():
    for name in ("16k", "tel5-native", "native", "band"):
        for x in (audio(), np.full(40, 0.3, np.float32)):  # law_of runs first: also for audio that renders as silence
            with pytest.raises(ValueError, match="condition"):
                render(x, name, "f/1")


@pytest.mark.parametrize("condition", CONDITIONS)
@pytest.mark.parametrize("length", [40, 16_000])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_the_wrapper_rejects_non_finite_audio_short_or_long(condition, length, bad):
    x = np.full(length, 0.1, np.float32)
    x[length // 2] = bad
    with pytest.raises(ValueError, match="non-finite"):
        render(x, condition, "f/1")


def test_the_default_telephone_law_is_a_law():
    assert conditions.TEL_LAW == "A"


def test_law_is_none_for_8k_and_a_for_tel():
    assert conditions.law_of("8k", "f/1") == "none"
    assert conditions.law_of("tel", "f/1") == "A"


def test_a_fixed_mu_law_setting_renders_the_mu_law(monkeypatch):
    monkeypatch.setattr(conditions, "TEL_LAW", "mu")
    x = audio()
    assert conditions.law_of("tel", "f/1") == "mu"
    assert np.array_equal(render(x, "tel", "f/1"), render_rule.render(x, "mu"))
    assert not np.array_equal(render(x, "tel", "f/1"), render_rule.render(x, "A"))
    assert np.array_equal(render(x, "8k", "f/1"), render_rule.render(x, "none"))  # the 8k render has no law to set


def test_the_mix_option_takes_the_law_of_the_rules_draw_per_file_id(monkeypatch):
    monkeypatch.setattr(conditions, "TEL_LAW", None)
    for i in range(50):
        f = f"f/{i}"
        assert conditions.law_of("tel", f) == conditions.law_of("tel", f) == render_rule.mix_law(f)
    assert {conditions.law_of("tel", f"f/{i}") for i in range(200)} == {"A", "mu"}
    assert conditions.law_of("8k", "f/1") == "none"  # the mix is a telephone option


def test_the_mix_option_renders_each_file_through_its_drawn_law(monkeypatch):
    monkeypatch.setattr(conditions, "TEL_LAW", None)
    x = audio()
    ids = [f"f/{i}" for i in range(200)]
    for law, other in (("A", "mu"), ("mu", "A")):
        f = next(f for f in ids if render_rule.mix_law(f) == law)
        assert conditions.law_of("tel", f) == law
        assert np.array_equal(render(x, "tel", f), render_rule.render(x, law))
        assert not np.array_equal(render(x, "tel", f), render_rule.render(x, other))


def test_an_unknown_law_setting_is_an_error(monkeypatch):
    monkeypatch.setattr(conditions, "TEL_LAW", "x")
    with pytest.raises(ValueError, match="law"):
        conditions.law_of("tel", "f/1")
    with pytest.raises(ValueError, match="law"):
        render(np.full(40, 0.3, np.float32), "tel", "f/1")  # also for audio that renders as silence


@pytest.mark.parametrize("setting", ["none", ""])  # "none" is the 8k law, not a way to switch G.711 off for `tel`
def test_a_tel_law_setting_of_none_or_empty_is_an_error_for_every_length(monkeypatch, setting):
    monkeypatch.setattr(conditions, "TEL_LAW", setting)
    with pytest.raises(ValueError, match="law"):
        conditions.law_of("tel", "f/1")
    for length in (40, 16_000):  # not longer than the lag, and longer
        with pytest.raises(ValueError, match="law"):
            render(np.full(length, 0.3, np.float32), "tel", "f/1")
    assert conditions.law_of("8k", "f/1") == "none"  # the 8k condition ignores the setting


@pytest.mark.parametrize(("condition", "law"), [("8k-native", "none"), ("tel-native", "A")])
@pytest.mark.parametrize("length", [3200, 3201, 133])
def test_a_native_render_is_the_8_khz_signal_of_its_16_khz_render(condition, law, length):
    x = audio()[:length]
    native = conditions.render(x, condition, "f/1")
    assert (native.shape, native.dtype) == ((length // 2,), np.float32)
    assert native.tobytes() == render(x, NATIVE_CONDITIONS[condition], "f/1")[1::2].tobytes()
    # the interpolator copies its input, so this is the decimated signal (after G.711), advanced by 17 samples, with
    # the zero tail of the 16 kHz render (66 samples there, 33 here)
    narrow = decimate_2x(x)
    narrow = g711.alaw_roundtrip(narrow) if law == "A" else narrow
    assert np.array_equal(native[:-33], narrow[17:][: len(native) - 33])
    assert not native[-33:].any()
    assert conditions.law_of(condition, "f/1") == law


def test_a_native_render_leads_its_input_by_half_an_8_khz_sample():
    t = np.arange(16_000) / 16_000
    x = (0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    native = conditions.render(x, "8k-native", "f/1")[100:-100]
    assert np.abs(native - x[1::2][100:-100]).max() < 1e-3  # sample j holds what the input has at 2 j + 1, not at 2 j
    assert np.abs(native - x[0::2][100:-100]).max() > 0.05


@pytest.mark.parametrize("condition", NATIVE_CONDITIONS)
def test_a_native_render_of_audio_not_longer_than_the_lag_is_silence(condition):
    assert conditions.render(np.full(40, 0.3, np.float32), condition, "f/1").tolist() == [0.0] * 20


def test_a_native_telephone_render_follows_the_law_setting(monkeypatch):
    monkeypatch.setattr(conditions, "TEL_LAW", None)
    x = audio()
    f = next(f for f in (f"f/{i}" for i in range(200)) if render_rule.mix_law(f) == "mu")
    assert conditions.law_of("tel-native", f) == "mu"
    assert np.array_equal(conditions.render(x, "tel-native", f), render_rule.render(x, "mu")[1::2])


def test_law_of_an_unknown_condition_is_an_error():
    with pytest.raises(ValueError, match="condition"):
        conditions.law_of("16k", "f/1")


@pytest.mark.parametrize("setting", ["A", "mu", None])
def test_tel5_takes_the_law_of_tel(monkeypatch, setting):
    monkeypatch.setattr(conditions, "TEL_LAW", setting)
    laws = [conditions.law_of("tel5", f"f/{i}") for i in range(100)]
    assert laws == [conditions.law_of("tel", f"f/{i}") for i in range(100)]


@pytest.mark.parametrize("setting", ["A", "mu", None])
def test_tel5_without_loss_is_tel_bit_for_bit(monkeypatch, setting):
    monkeypatch.setattr(conditions, "TEL_LAW", setting)
    x = np.tile(audio(), 50)[:-1]  # an odd length; 10 s, because 9 % of the files of 2 s lose nothing
    for file_id in ("f/1", "f/2"):
        assert render(x, "tel5", file_id).tobytes() != render(x, "tel", file_id).tobytes()
    monkeypatch.setattr(packet_loss, "draw_mean_burst", lambda rate, rng: 1.4)  # 0.0 has no fit
    monkeypatch.setattr(render_loss, "LOSS_RATE", 0.0)
    for file_id in ("f/1", "f/2"):
        assert render(x, "tel5", file_id).tobytes() == render(x, "tel", file_id).tobytes()


def test_a_loss_pattern_is_wanted_exactly_for_tel5():
    x = audio()
    lost = render_loss.lost_packets("f/1", len(x))
    for condition, pattern in (("tel5", None), ("tel", lost), ("8k", lost)):
        with pytest.raises(ValueError, match="loss pattern"):
            conditions.render(x, condition, "f/1", pattern)


def test_tel5_repeats_per_file_id_and_differs_between_files():
    x = np.tile(audio(), 10)
    assert np.array_equal(render(x, "tel5", "f/1"), render(x, "tel5", "f/1"))
    assert not np.array_equal(render(x, "tel5", "f/1"), render(x, "tel5", "f/2"))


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


REAL_TRANSFORMS = {"narrowband.py": narrowband.__file__, "g711.py": g711.__file__, "render.py": render_rule.__file__}
TEL_LAW_LINE = 'TEL_LAW: str | None = "A"'


def load_edited(tmp_path: Path, name: str, *edits: tuple[str, str], suffix: str = "") -> ModuleType:
    """`conditions.py` with `edits` applied and `suffix` appended, loaded as its own module `name`.

    A source edit is the supported way to change `TEL_LAW`: the copy re-reads every other input from the real modules.
    """
    source = Path(conditions.__file__).read_text()
    for old, new in edits:
        assert source.count(old) == 1, old  # the replace must happen, or a test would compare the module with itself
        source = source.replace(old, new)
    path = tmp_path / f"{name}.py"
    path.write_text(source + suffix)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def law_modules(tmp_path) -> dict[str, ModuleType]:
    """`conditions.py` with the law setting edited to A (the real one), mu and the mix."""
    settings = {"A": '"A"', "mu": '"mu"', "mix": "None"}
    modules = {
        key: load_edited(tmp_path, f"conditions_{key}", (TEL_LAW_LINE, f"TEL_LAW: str | None = {setting}"))
        for key, setting in settings.items()
    }
    assert [module.TEL_LAW for module in modules.values()] == ["A", "mu", None]  # the edits took effect
    return modules


def test_the_transform_files_are_the_narrowband_g711_and_render_sources():
    assert [str(p) for p in conditions.TRANSFORM_FILES] == [narrowband.__file__, g711.__file__, render_rule.__file__]
    assert [p.name for p in conditions.TRANSFORM_FILES] == ["narrowband.py", "g711.py", "render.py"]


def test_conditions_py_is_not_hashed():
    assert Path(conditions.__file__) not in conditions.TRANSFORM_FILES


def test_an_edit_of_conditions_py_moves_no_digest(tmp_path):
    write_manifest_stub("base")
    edited = load_edited(tmp_path, "conditions_edited", suffix="\n# an edit that changes no behaviour\n")
    assert (tmp_path / "conditions_edited.py").read_bytes() != Path(conditions.__file__).read_bytes()
    for condition in CONDITIONS:
        assert edited.condition_digest("base", condition) == condition_digest("base", condition)


@pytest.mark.parametrize("name", REAL_TRANSFORMS)
def test_digest_changes_with_a_byte_of_each_real_transform_file(monkeypatch, tmp_path, name):
    write_manifest_stub("base")
    real = {condition: condition_digest("base", condition) for condition in CONDITIONS}
    files = list(conditions.TRANSFORM_FILES)
    index = [p.name for p in files].index(name)
    assert files[index] == Path(REAL_TRANSFORMS[name])  # the entry edited is the real source, not a stand-in
    copy = tmp_path / name  # the digest line carries the name
    shutil.copyfile(files[index], copy)
    files[index] = copy
    monkeypatch.setattr(conditions, "TRANSFORM_FILES", tuple(files))
    for condition in CONDITIONS:
        assert condition_digest("base", condition) == real[condition]  # the unchanged copy stands in for the real file
    with copy.open("ab") as f:
        f.write(b"\n")
    for condition in CONDITIONS:
        assert condition_digest("base", condition) != real[condition]


LOSS_SOURCES = {
    "render_loss.py": render_loss.__file__,
    "packet_loss.py": packet_loss.__file__,
    "packet_loss_bursts.json": packet_loss.BURSTS_FILE,
    "conceal.py": conceal.__file__,
}


def sha256_of(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pinned_lines(condition: str, law: str) -> list[str]:
    """The digest lines of `8k` and `tel`, written out: datasets are prepared with them, so they must never change."""
    return [
        f"base_manifest={sha256_of(prepared_dir('base') / 'manifest.parquet')}",
        f"condition={condition}",
        f"law={law}",
        f"transform=narrowband.py:{sha256_of(narrowband.__file__)}",
        f"transform=g711.py:{sha256_of(g711.__file__)}",
        f"transform=render.py:{sha256_of(render_rule.__file__)}",
        f"openvad_rs={version('openvad-rs')}",
        f"taps={hashlib.sha256(half_band_taps().tobytes()).hexdigest()}",
    ]


@pytest.mark.parametrize(
    ("condition", "setting", "law"), [("8k", "A", "none"), ("tel", "A", "A"), ("tel", None, "mix0.9")], ids=str
)
def test_the_digests_of_8k_and_tel_are_those_of_the_pinned_lines(monkeypatch, condition, setting, law):
    write_manifest_stub("base")
    monkeypatch.setattr(conditions, "TEL_LAW", setting)
    expected = hashlib.sha256("\n".join(pinned_lines(condition, law)).encode()).hexdigest()
    assert condition_digest("base", condition) == expected


@pytest.mark.parametrize(
    ("condition", "setting", "law"),
    [("8k-native", "A", "none"), ("tel-native", "A", "A"), ("tel-native", None, "mix0.9")],
    ids=str,
)
def test_a_native_digest_adds_the_sample_it_starts_at(monkeypatch, condition, setting, law):
    write_manifest_stub("base")
    monkeypatch.setattr(conditions, "TEL_LAW", setting)
    lines = [*pinned_lines(condition, law), "native_offset=1"]
    assert condition_digest("base", condition) == hashlib.sha256("\n".join(lines).encode()).hexdigest()


def test_the_tel5_digest_adds_the_loss_files_and_the_rate():
    write_manifest_stub("base")
    lines = [
        *pinned_lines("tel5", "A"),
        *(f"loss={name}:{sha256_of(path)}" for name, path in LOSS_SOURCES.items()),
        "loss_rate=0.05",
    ]
    assert condition_digest("base", "tel5") == hashlib.sha256("\n".join(lines).encode()).hexdigest()


def _edit_loss_file(name):
    def change(monkeypatch, tmp_path):
        copy = tmp_path / name
        copy.write_bytes(Path(LOSS_SOURCES[name]).read_bytes() + b"\n")
        files = tuple(copy if path.name == name else path for path in conditions.LOSS_FILES)
        assert copy in files
        monkeypatch.setattr(conditions, "LOSS_FILES", files)

    return change


@pytest.mark.parametrize(
    "change",
    [
        *(pytest.param(_edit_loss_file(name), id=name) for name in LOSS_SOURCES),
        pytest.param(lambda mp, tp: mp.setattr(render_loss, "LOSS_RATE", 0.1), id="rate"),
    ],
)
def test_a_change_of_the_loss_moves_the_tel5_digest_only(monkeypatch, tmp_path, change):
    write_manifest_stub("base")
    before = {condition: condition_digest("base", condition) for condition in CONDITIONS}
    change(monkeypatch, tmp_path)
    moved = {condition for condition in CONDITIONS if condition_digest("base", condition) != before[condition]}
    assert moved == {"tel5"}


def test_the_8k_digest_ignores_the_law_setting_and_the_tel_digest_follows_it(law_modules):
    write_manifest_stub("base")
    eight = {key: module.condition_digest("base", "8k") for key, module in law_modules.items()}
    assert set(eight.values()) == {condition_digest("base", "8k")}  # the 8 kHz render has no law
    tel = {key: module.condition_digest("base", "tel") for key, module in law_modules.items()}
    assert len(set(tel.values())) == 3  # A, mu and the mix
    assert tel["A"] == condition_digest("base", "tel")  # the A copy is the real module


def test_the_mix_share_enters_the_tel_digest_only_with_the_mix_option(monkeypatch, law_modules):
    write_manifest_stub("base")
    before = {(key, c): module.condition_digest("base", c) for key, module in law_modules.items() for c in CONDITIONS}
    monkeypatch.setattr(narrowband, "_P_ALAW", 0.8)
    for key, module in law_modules.items():
        for telephone in ("tel", "tel5"):
            assert (module.condition_digest("base", telephone) != before[key, telephone]) == (key == "mix")
        assert module.condition_digest("base", "8k") == before[key, "8k"]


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
    assert len({condition_digest("base", condition) for condition in CONDITIONS}) == len(CONDITIONS)


def test_a_missing_base_manifest_points_at_bench_prepare(monkeypatch, tmp_path):
    pin_other_inputs(monkeypatch, tmp_path)
    with pytest.raises(FileNotFoundError, match="just bench-prepare other"):
        condition_digest("other", "8k")


@pytest.mark.parametrize("setting", ["A", None])
@pytest.mark.parametrize("manifest", [False, True])
def test_digest_of_an_unknown_condition_is_an_error_with_and_without_a_manifest(monkeypatch, setting, manifest):
    monkeypatch.setattr(conditions, "TEL_LAW", setting)
    if manifest:
        write_manifest_stub("base")
    for name in ("16k", "tel5-native", "native", "band"):
        with pytest.raises(ValueError, match="condition"):
            condition_digest("base", name)


@pytest.mark.parametrize("setting", ["x", "none", ""])
def test_digest_of_an_unknown_law_setting_is_an_error(monkeypatch, tmp_path, setting):
    pin_other_inputs(monkeypatch, tmp_path)
    monkeypatch.setattr(conditions, "TEL_LAW", setting)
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
    audio = _read_cached(cache_dir() / relpath, 16_000)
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
    new = {"law", "lost_share"} if condition == "tel5" else {"law"}
    assert set(built.columns) - set(base_manifest.columns) == new
    assert built.drop("path", "sha256", *new).equals(base_manifest.drop("path", "sha256"))  # unit, n_frames, strata
    labels, base_labels = (prepared_dir(name) / "labels.parquet" for name in (dataset, base))
    assert labels.read_bytes() == base_labels.read_bytes()
    for row, base_path in zip(built.iter_rows(named=True), base_manifest["path"], strict=True):
        rendered = cached(row["path"])
        assert row["path"] == cache_relpath(dataset, row["file_id"])
        assert np.array_equal(rendered, render(cached(base_path), condition, row["file_id"]))
        assert row["sha256"] == samples_sha256(rendered)


@pytest.mark.parametrize("condition", NATIVE_CONDITIONS)
@pytest.mark.parametrize("base", BASES)
def test_prepare_builds_the_native_dataset_of_a_condition(base, condition):
    base_manifest = prepare_base(base)
    of_16k = f"{base}-{NATIVE_CONDITIONS[condition]}"
    conditions.prepare(of_16k, 1)
    dataset = f"{base}-{condition}"
    conditions.prepare(dataset, 1)
    built, twin = manifest_of(dataset), manifest_of(of_16k)
    same = ["file_id", "n_frames", "unit", "source", "condition", "noise", "snr_db", "concat", "law"]
    assert built.columns == twin.columns
    assert built.select(same).equals(twin.select(same))  # files, order, units and strata of the 16 kHz condition
    assert built["n_samples"].to_list() == [n // 2 for n in base_manifest["n_samples"]]
    labels, twin_labels = (prepared_dir(name) / "labels.parquet" for name in (dataset, of_16k))
    assert labels.read_bytes() == twin_labels.read_bytes()
    for path, twin_path, sha in zip(built["path"], twin["path"], built["sha256"], strict=True):
        native = _read_cached(cache_dir() / path, 8_000)
        assert native is not None  # the WAV itself says 8 kHz
        assert np.array_equal(native, cached(twin_path)[1::2])
        assert sha == samples_sha256(native)
    metadata = pl.read_parquet_metadata(prepared_dir(dataset) / "manifest.parquet")
    assert "upsampling" not in metadata  # nothing was upsampled, so no resampler delay is reported
    assert metadata[DIGEST_KEY] == condition_digest(base, condition)
    assert manifest_rate(prepared_dir(dataset) / "manifest.parquet") == 8_000  # what the driver reads
    assert manifest_rate(prepared_dir(of_16k) / "manifest.parquet") == 16_000
    assert missing_cache(dataset) == []


@pytest.mark.parametrize(
    ("condition", "setting", "law"),
    [("8k", "A", "none"), ("tel", "A", "A"), ("tel", "mu", "mu"), ("tel5", "mu", "mu")],
    ids=str,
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


def test_the_tel5_manifest_holds_the_share_of_lost_packets_of_each_file(monkeypatch):
    monkeypatch.setattr(packet_loss, "draw_mean_burst", lambda rate, rng: 1.4)  # 0.4 has no fit
    monkeypatch.setattr(render_loss, "LOSS_RATE", 0.4)  # the files are 20 packets long: at 5 % most lose nothing
    prepare_base()
    conditions.prepare("openvad-medium-tel5", 1)
    built = manifest_of("openvad-medium-tel5")
    assert built.schema["lost_share"] == pl.Float64
    for row in built.iter_rows(named=True):
        lost = render_loss.lost_packets(row["file_id"], row["n_samples"])
        assert len(lost) == 20
        assert row["lost_share"] == lost.sum() / 20
    assert built["lost_share"].n_unique() > 1


def test_the_share_of_lost_packets_is_that_of_the_pattern_in_the_audio(monkeypatch):
    base = prepare_base()
    patterns = []

    def another_pattern_at_every_call(file_id: str, n_samples: int) -> np.ndarray:
        patterns.append(np.arange(n_samples // 320) >= 19 - len(patterns))  # one lost packet more each time
        return patterns[-1]

    monkeypatch.setattr(render_loss, "lost_packets", another_pattern_at_every_call)
    conditions.prepare("openvad-medium-tel5", 1)
    built = manifest_of("openvad-medium-tel5")
    assert built["lost_share"].to_list() == [n / 20 for n in range(1, 11)]
    for row, base_path, lost in zip(built.iter_rows(named=True), base["path"], patterns, strict=True):
        assert np.array_equal(cached(row["path"]), render_loss.render(cached(base_path), "A", lost))


@pytest.mark.parametrize("n_samples", [0, 1, 66])
def test_a_file_that_renders_as_silence_has_lost_nothing(monkeypatch, n_samples):
    monkeypatch.setattr(packet_loss, "draw_mean_burst", lambda rate, rng: 1.4)  # 0.6 has no fit
    monkeypatch.setattr(render_loss, "LOSS_RATE", 0.6)
    x = np.full(n_samples, 0.3, np.float32)
    _write_cached(cache_dir() / "short.wav", x, 16_000)
    for i in range(20):
        row = {"file_id": f"f/{i}", "path": "short.wav", "sha256": samples_sha256(x)}
        built = conditions._render_item(("base", "tel5", row))
        assert built.record["lost_share"] == 0.0
        assert np.array_equal(built.audio, np.zeros(n_samples, np.float32))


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
    _write_cached(cache_dir() / relpath, np.zeros(len(cached(relpath)), np.float32), 16_000)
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
        ("openvad-medium-tel5", ("openvad-medium", "tel5")),
        ("openvad-medium-tel-native", ("openvad-medium", "tel-native")),
        ("librivad-small-8k-native", ("librivad-small", "8k-native")),
    ],
)
def test_split_parses_the_suffix(name, expected):
    assert conditions.split(name) == expected


@pytest.mark.parametrize(
    "name",
    [
        "openvad-medium",
        "openvad-medium-16k",
        "-8k",
        "tel",
        "-8k-native",
        "openvad-medium-native",
        "openvad-medium-tel5-native",
    ],
)
def test_split_refuses_a_name_without_a_condition_suffix(name):
    with pytest.raises(ValueError, match=re.escape(repr(name))):
        conditions.split(name)


def test_prepare_refuses_no_workers():
    with pytest.raises(ValueError, match="workers must be at least 1, got 0"):
        conditions.prepare("openvad-medium-8k", 0)


# the six registered condition datasets

CONDITION_DATASETS = {f"{base}-{condition}" for base in BASES for condition in ("8k", "tel", "tel5")}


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
        # the loop is filtered on the two families and the three conditions: other lanes' datasets are not counted
        if entry.family not in {"librivad-medium", "openvad-medium"} or entry.condition not in ("8k", "tel", "tel5"):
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


def test_registered_native_datasets_match_their_names():
    # `simsamu-8k-native` is cut, not rendered: its own preparer, tested with simsamu
    found = {name: entry for name, entry in DATASETS.items() if entry.rate == 8_000 and entry.family != "simsamu"}
    assert set(found) == {f"{base}-{c}" for base in BASES for c in NATIVE_CONDITIONS} | {"librivad-small-8k-native"}
    for name, entry in found.items():
        assert conditions.split(name) == (entry.family, entry.condition)
        assert PREPARERS[name] == "openvad_bench.conditions"
        assert entry.scored
        assert not entry.accuracy  # a bare run stays on the bases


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
