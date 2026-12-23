# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import re
from pathlib import Path

import pytest

from adapters_support import write_adapter
from openvad_bench.paths import data_dir
from openvad_bench.systems import ADAPTERS_ROOT, Row, find_row, load_rows, select_rows, weights_dir


def test_load_rows_reads_every_row_of_every_adapter(tmp_path):
    write_adapter(tmp_path, "silero", version="6.3", peak_rss_mb=400)
    write_adapter(
        tmp_path,
        "webrtc",
        rows=[("webrtc-m0", "{ mode = 0 }"), ("webrtc-m1", "{ mode = 1 }")],
        needs_weights=False,
        binary=True,
        weights_sha256="none",
        peak_rss_mb=50,
    )
    rows = load_rows(tmp_path)
    assert [row.name for row in rows] == ["silero", "webrtc-m0", "webrtc-m1"]
    assert rows[0] == Row(
        name="silero",
        adapter_dir=tmp_path / "silero",
        module="openvad_adapter_silero",
        variant={},
        causal=True,
        binary=False,
        needs_weights=True,
        lookahead_ms=0.0,
        default_threshold=0.5,
        peak_rss_mb=400,
        version="6.3",
        weights_sha256="ab" * 32,
        upstream="https://example.invalid/silero",
        pin="1.0",
    )
    assert [row.variant for row in rows[1:]] == [{"mode": 0}, {"mode": 1}]
    assert [(row.binary, row.needs_weights, row.weights_sha256, row.peak_rss_mb) for row in rows[1:]] == [
        (True, False, "none", 50)
    ] * 2


def test_adapters_come_in_sorted_directory_order(tmp_path):
    for name in ("ten", "pyannote", "silero"):
        write_adapter(tmp_path, name)
    assert [row.name for row in load_rows(tmp_path)] == ["pyannote", "silero", "ten"]


def test_missing_key_names_the_file_and_the_key(tmp_path):
    adapter = write_adapter(tmp_path, "silero")
    path = adapter / "system.toml"
    path.write_text(path.read_text().replace("needs_weights = true\n", ""))
    with pytest.raises(ValueError, match=r"silero/system\.toml.*needs_weights"):
        load_rows(tmp_path)


@pytest.mark.parametrize(
    ("key", "line"), [("lookahead_ms", "lookahead_ms = 0\n"), ("default_threshold", "default_threshold = 0.5\n")]
)
def test_a_missing_number_names_the_file_row_and_key(tmp_path, key, line):
    adapter = write_adapter(tmp_path, "silero", rows=[("silero-a", "{}")])
    path = adapter / "system.toml"
    path.write_text(path.read_text().replace(line, ""))
    with pytest.raises(ValueError, match=rf"silero/system\.toml.*{key}.*silero-a"):
        load_rows(tmp_path)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        *[("lookahead_ms", value) for value in ("nan", "inf", -1, True, '"0"')],
        *[("default_threshold", value) for value in ("nan", "inf", -0.1, 1.1, True, '"0.5"')],
    ],
)
def test_a_bad_number_names_the_file_row_and_key(tmp_path, key, value):
    write_adapter(tmp_path, "silero", rows=[("silero-a", "{}")], **{key: value})
    with pytest.raises(ValueError, match=rf"silero/system\.toml.*silero-a.*{key}"):
        load_rows(tmp_path)


def test_the_bounds_of_the_numbers_are_allowed(tmp_path):
    write_adapter(tmp_path, "a", lookahead_ms=15.5, default_threshold=0)
    write_adapter(tmp_path, "b", default_threshold=1)
    assert [(row.lookahead_ms, row.default_threshold) for row in load_rows(tmp_path)] == [(15.5, 0.0), (0.0, 1.0)]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        *[(key, value) for key in ("needs_weights", "causal", "binary") for value in ('"false"', "0")],
        *[("peak_rss_mb", value) for value in ('"400"', "400.0", "0", "-1", "true")],
        *[(key, value) for key in ("name", "version", "module", "weights_sha256") for value in ('""', "1")],
        *[("variant", value) for value in ('"mode"', "[1]")],
    ],
)
def test_a_value_of_the_wrong_type_names_the_file_and_field(tmp_path, key, value):
    path = write_adapter(tmp_path, "silero") / "system.toml"
    text, found = re.subn(rf"(?m)^{key} = .*$", f"{key} = {value}", path.read_text())
    assert found == 1
    path.write_text(text)
    with pytest.raises(ValueError, match=rf"silero/system\.toml.*{key}"):
        load_rows(tmp_path)


def test_a_toml_error_names_the_file(tmp_path):
    path = write_adapter(tmp_path, "silero") / "system.toml"
    path.write_text("version = \n")
    with pytest.raises(ValueError, match=r"silero/system\.toml"):
        load_rows(tmp_path)


@pytest.mark.parametrize("tail", ['[row]\nname = "silero"\n', "row = 1\n", "row = [1]\n"])
def test_row_must_be_a_list_of_tables(tmp_path, tail):
    path = write_adapter(tmp_path, "silero") / "system.toml"
    path.write_text(path.read_text().split("[[row]]")[0] + tail)
    with pytest.raises(ValueError, match=r"silero/system\.toml.*row"):
        load_rows(tmp_path)


def test_a_row_may_not_set_any_other_key(tmp_path):
    adapter = write_adapter(tmp_path, "silero")
    path = adapter / "system.toml"
    text = path.read_text()
    for key in ("default = false", "causal = false", 'upstream = "x"'):
        path.write_text(text + key + "\n")
        with pytest.raises(ValueError, match=rf"silero/system\.toml.*{key.split()[0]}"):
            load_rows(tmp_path)


def test_a_row_may_set_its_own_weights_sha256(tmp_path):
    write_adapter(tmp_path, "vit", rows=[("vit", "{}"), ("vit-concat", "{}", {"weights_sha256": "cd" * 32})])
    assert [row.weights_sha256 for row in load_rows(tmp_path)] == ["ab" * 32, "cd" * 32]


def test_a_row_without_one_takes_the_system_value(tmp_path):
    write_adapter(tmp_path, "vit", rows=[("vit", "{}"), ("vit-other", "{}")], weights_sha256="ef" * 32)
    assert [row.weights_sha256 for row in load_rows(tmp_path)] == ["ef" * 32] * 2


def test_an_empty_row_weights_sha256_is_refused(tmp_path):
    write_adapter(tmp_path, "vit", rows=[("vit", "{}"), ("vit-concat", "{}", {"weights_sha256": ""})])
    with pytest.raises(
        ValueError, match=r"vit/system\.toml: row 'vit-concat': weights_sha256 must be a non-empty string"
    ):
        load_rows(tmp_path)


def test_a_row_may_set_its_own_lookahead_ms(tmp_path):
    rows = [("cue", "{}"), ("cue-8k", "{ rate = 8000 }", {"lookahead_ms": 31.5})]
    write_adapter(tmp_path, "cue", rows=rows, lookahead_ms=30)
    assert [row.lookahead_ms for row in load_rows(tmp_path)] == [30.0, 31.5]


@pytest.mark.parametrize("value", [-1, True, "31.5"])
def test_a_bad_row_lookahead_ms_is_refused(tmp_path, value):
    write_adapter(tmp_path, "cue", rows=[("cue", "{}"), ("cue-8k", "{}", {"lookahead_ms": value})])
    with pytest.raises(ValueError, match=r"cue/system\.toml: row 'cue-8k': lookahead_ms must be a finite number >= 0"):
        load_rows(tmp_path)


def test_model_source_is_optional_and_relative_to_the_adapter(tmp_path):
    adapter = write_adapter(tmp_path, "silero")
    assert load_rows(tmp_path)[0].model_source is None
    path = adapter / "system.toml"
    text = path.read_text()
    path.write_text(text.replace("[[row]]", 'model_source = "../model"\n\n[[row]]'))
    assert load_rows(tmp_path)[0].model_source == adapter / "../model"
    path.write_text(text.replace("[[row]]", 'model_source = ""\n\n[[row]]'))
    with pytest.raises(ValueError, match=r"silero/system\.toml: model_source must be a non-empty string"):
        load_rows(tmp_path)


def test_only_the_openvad_row_names_a_model_source_and_it_is_the_canonical_model():
    rows = load_rows(ADAPTERS_ROOT)
    # every other row hashes what it hashed before (schedule.py's tests), so its stored runs are still found
    assert [row.name for row in rows if row.model_source is not None] == ["openvad-pytorch"]
    row = find_row(rows, "openvad-pytorch")
    assert row.model_source is not None
    assert row.model_source.resolve() == ADAPTERS_ROOT.parents[1] / "inferencing" / "openvad"
    assert (row.model_source / "src" / "openvad" / "model.py").is_file()


def test_upstream_and_pin_are_required_text(tmp_path):
    adapter = write_adapter(tmp_path, "silero")
    path = adapter / "system.toml"
    text = path.read_text()
    path.write_text(text.replace('pin = "1.0"\n', ""))
    with pytest.raises(ValueError, match=r"silero/system\.toml: missing key 'pin'"):
        load_rows(tmp_path)
    path.write_text(text.replace('upstream = "https://example.invalid/silero"', 'upstream = ""'))
    with pytest.raises(ValueError, match=r"silero/system\.toml: row 'silero': upstream must be a non-empty string"):
        load_rows(tmp_path)


def test_the_real_adapters_load():
    rows = load_rows(ADAPTERS_ROOT)
    assert all(row.upstream and row.pin for row in rows)
    assert len({row.name for row in rows}) == len(rows)


def test_a_row_without_a_name_is_an_error(tmp_path):
    adapter = write_adapter(tmp_path, "silero")
    path = adapter / "system.toml"
    path.write_text(path.read_text().replace('name = "silero"\n', ""))
    with pytest.raises(ValueError, match=r"silero/system\.toml.*name"):
        load_rows(tmp_path)


def test_duplicate_row_names_are_an_error(tmp_path):
    write_adapter(tmp_path, "a", rows=[("silero", "{}")])
    write_adapter(tmp_path, "b", rows=[("silero", "{}")])
    with pytest.raises(ValueError, match=r"row 'silero' is defined in both a/system\.toml and b/system\.toml"):
        load_rows(tmp_path)


def test_adapter_without_rows_is_an_error(tmp_path):
    adapter = write_adapter(tmp_path, "silero")
    path = adapter / "system.toml"
    path.write_text(path.read_text().split("[[row]]")[0])
    with pytest.raises(ValueError, match=r"silero/system\.toml.*row"):
        load_rows(tmp_path)


def test_select_rows_keeps_adapter_order_and_rejects_unknown_names(tmp_path):
    for name in ("pyannote", "silero", "ten"):
        write_adapter(tmp_path, name)
    rows = load_rows(tmp_path)
    assert select_rows(rows, None) == rows
    assert select_rows(rows, []) == rows
    assert [row.name for row in select_rows(rows, ["ten", "pyannote"])] == ["pyannote", "ten"]
    with pytest.raises(SystemExit, match=r"unknown system 'nope'; known: pyannote, silero, ten"):
        select_rows(rows, ["silero", "nope"])
    assert find_row(rows, "silero").name == "silero"
    with pytest.raises(SystemExit, match="unknown system 'nope'"):
        find_row(rows, "nope")


def test_weights_dir_is_per_adapter_under_the_data_dir(tmp_path):
    write_adapter(tmp_path, "webrtc", rows=[("webrtc-m0", "{}"), ("webrtc-m3", "{}")])
    first, last = load_rows(tmp_path)
    assert weights_dir(first) == weights_dir(last) == data_dir() / "models" / "webrtc"


def test_adapters_root_is_benchmarking_adapters():
    assert ADAPTERS_ROOT.name == "adapters"
    assert (ADAPTERS_ROOT.parent / "driver").is_dir()
    assert isinstance(ADAPTERS_ROOT, Path)


def test_no_adapter_at_all_is_refused(tmp_path):
    with pytest.raises(SystemExit, match=r"no rows: no \*/system\.toml under"):
        load_rows(tmp_path)


def test_a_binary_row_needs_a_threshold_above_zero(tmp_path):
    write_adapter(tmp_path, "webrtc", binary=True, default_threshold=0)
    message = r"webrtc/system\.toml: row 'webrtc': default_threshold must be > 0 for a binary system, got 0"
    with pytest.raises(ValueError, match=message):
        load_rows(tmp_path)
