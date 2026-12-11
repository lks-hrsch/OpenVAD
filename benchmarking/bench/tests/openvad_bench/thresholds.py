# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import re

import pytest

from adapters_support import make_row
from openvad_bench.thresholds import Entry, Setting, load_thresholds, settings_for, wanted


ROWS = [make_row("silero"), make_row("pyannote", version="2.0"), make_row("webrtc-m0", binary=True)]


def write(tmp_path, text):
    path = tmp_path / "thresholds.toml"
    path.write_text(text)
    return path


def test_load_reads_the_entries(tmp_path):
    path = write(
        tmp_path,
        """
[[threshold]]
system = "silero"
version = "1.0"
value = 0.42

[[threshold]]
system = "silero"
version = "1.0"
dataset = "librivad-medium"
value = 0.35

[[threshold]]
system = "pyannote"
version = "2.0"
value = 1
""",
    )
    assert load_thresholds(path, ROWS) == [
        Entry("silero", "1.0", 0.42),
        Entry("silero", "1.0", 0.35, "librivad-medium"),
        Entry("pyannote", "2.0", 1.0),
    ]
    assert all(type(entry.value) is float for entry in load_thresholds(path, ROWS))  # `value = 1` is the float 1.0


def test_a_file_without_entries_has_none(tmp_path):
    assert load_thresholds(write(tmp_path, ""), ROWS) == []


def test_a_missing_file_is_an_error_naming_the_path(tmp_path):
    path = tmp_path / "absent.toml"
    with pytest.raises(SystemExit, match=f"{re.escape(str(path))}: No such file"):  # the path is in every message
        load_thresholds(path, ROWS)


def test_a_file_that_is_not_toml_is_an_error_naming_the_path(tmp_path):
    path = write(tmp_path, "[[threshold]\n")
    with pytest.raises(SystemExit, match=f"{re.escape(str(path))}: Expected"):
        load_thresholds(path, ROWS)


ENTRY = 'system = "silero"\nversion = "1.0"\nvalue = 0.3\n'


@pytest.mark.parametrize(
    ("text", "key"),
    [
        (f"[[threshold]]\n{ENTRY}tuned = true\n", "tuned"),  # a key the entry does not have
        (f"[[thresholds]]\n{ENTRY}", "thresholds"),  # a misspelt table would otherwise be an empty file
        (f"top = 1\n[[threshold]]\n{ENTRY}", "top"),
    ],
)
def test_an_unknown_key_is_an_error(tmp_path, text, key):
    with pytest.raises(SystemExit, match=f"unknown key '{key}'"):
        load_thresholds(write(tmp_path, text), ROWS)


@pytest.mark.parametrize("key", ["system", "version", "value"])
def test_a_missing_key_is_an_error(tmp_path, key):
    text = "".join(line for line in ENTRY.splitlines(keepends=True) if not line.startswith(key))
    with pytest.raises(SystemExit, match=f"missing key '{key}'"):
        load_thresholds(write(tmp_path, f"[[threshold]]\n{text}"), ROWS)


def test_an_unknown_system_is_an_error_listing_the_known_names(tmp_path):
    text = '[[threshold]]\nsystem = "nope"\nversion = "1.0"\nvalue = 0.3\n'
    with pytest.raises(SystemExit, match="unknown system 'nope'; known: silero, pyannote, webrtc-m0"):
        load_thresholds(write(tmp_path, text), ROWS)


def test_an_entry_for_a_binary_row_is_an_error(tmp_path):
    text = '[[threshold]]\nsystem = "webrtc-m0"\nversion = "1.0"\nvalue = 0.3\n'
    with pytest.raises(SystemExit, match="'webrtc-m0' is a binary system"):
        load_thresholds(write(tmp_path, text), ROWS)


def test_an_entry_of_another_version_is_an_error(tmp_path):
    text = '[[threshold]]\nsystem = "pyannote"\nversion = "1.0"\nvalue = 0.3\n'
    with pytest.raises(
        SystemExit, match=r"threshold of 'pyannote' is for version '1\.0', the row is at '2\.0'; tune again"
    ):
        load_thresholds(write(tmp_path, text), ROWS)


@pytest.mark.parametrize("value", ["-0.1", "1.5", "true", "false", '"0.3"', "nan", "inf", "[0.3]"])
def test_a_value_outside_0_to_1_is_an_error(tmp_path, value):
    text = f'[[threshold]]\nsystem = "silero"\nversion = "1.0"\nvalue = {value}\n'
    with pytest.raises(SystemExit, match="value must be a number in"):
        load_thresholds(write(tmp_path, text), ROWS)


@pytest.mark.parametrize("value", ["0", "0.0", "1", "1.0"])
def test_the_end_points_are_valid(tmp_path, value):
    text = f'[[threshold]]\nsystem = "silero"\nversion = "1.0"\nvalue = {value}\n'
    assert load_thresholds(write(tmp_path, text), ROWS)[0].value == float(value)


@pytest.mark.parametrize("dataset", ["", 'dataset = "librivad-medium"\n'])
def test_two_entries_for_one_system_and_dataset_are_an_error(tmp_path, dataset):
    entry = f'[[threshold]]\nsystem = "silero"\nversion = "1.0"\n{dataset}value = 0.3\n'
    with pytest.raises(SystemExit, match="listed twice"):
        load_thresholds(write(tmp_path, entry + entry), ROWS)


def test_settings_follow_the_most_specific_entry():
    row = make_row("silero")
    transferred = Entry("silero", "1.0", 0.42)
    own = Entry("silero", "1.0", 0.35, "librivad-medium")
    other_dataset = Entry("silero", "1.0", 0.2, "openvad-medium")
    other_system = Entry("pyannote", "2.0", 0.1)

    def settings(*entries):
        return settings_for(entries, row, "librivad-medium")

    assert settings() == [Setting(None, False)]
    assert settings(other_dataset, other_system) == [Setting(None, False)]
    assert settings(transferred, other_system) == [Setting(0.42, False)]
    assert settings(own) == [Setting(0.35, False)]
    assert settings(transferred, own, other_dataset) == [Setting(0.42, False), Setting(0.35, True)]
    assert settings(transferred, Entry("silero", "1.0", 0.42, "librivad-medium")) == [Setting(0.42, False)]


def test_wanted_is_the_threshold_and_source_as_scored():
    row = make_row("silero", default_threshold=0.5)
    assert wanted(row, [Setting(None, False)]) == {(0.5, "default", "g200")}
    assert wanted(row, [Setting(0.42, False), Setting(0.35, True)]) == {(0.42, "dev", "g200"), (0.35, "dev", "g200")}
    assert wanted(row, [Setting(0.5, False)]) == {
        (0.5, "dev", "g200")
    }  # an entry equal to the default is still a dev threshold


def test_wanted_adds_the_primary_setting_for_each_extra_reference():
    row = make_row("silero", default_threshold=0.5)
    both = ("g200", "g0")
    assert wanted(row, [Setting(0.3, False)], both) == {(0.3, "dev", "g200"), (0.3, "dev", "g0")}
    assert wanted(row, [Setting(None, False)], both) == {(0.5, "default", "g200"), (0.5, "default", "g0")}
    # the second setting scores the `all` stratum of the first reference only; the G = 0 table has the first setting
    assert wanted(row, [Setting(0.42, False), Setting(0.35, True)], both) == {
        (0.42, "dev", "g200"),
        (0.35, "dev", "g200"),
        (0.42, "dev", "g0"),
    }
    assert wanted(row, [Setting(0.3, False)], ("g200",)) == wanted(row, [Setting(0.3, False)])
