# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import json
import subprocess
import sys
from pathlib import Path

import pytest

from openvad_train import notebook_outputs


CLEAN = {"cell_type": "code", "source": "1", "metadata": {}, "outputs": [], "execution_count": None}
MARKDOWN = {"cell_type": "markdown", "source": "# Title", "metadata": {}}


def notebook(path: Path, *cells: dict) -> str:
    path.write_text(json.dumps({"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
    return str(path)


def test_a_clean_notebook_passes(tmp_path, capsys):
    assert notebook_outputs.main([notebook(tmp_path / "a.ipynb", CLEAN, MARKDOWN)]) == 0
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "cell",
    [
        CLEAN | {"outputs": [{"output_type": "stream", "name": "stdout", "text": "1"}]},
        CLEAN | {"execution_count": 0},
        MARKDOWN | {"attachments": {"a.png": {"image/png": "AA=="}}},
    ],
    ids=["outputs", "execution_count", "attachments"],
)
def test_a_cell_that_keeps_something_is_reported(tmp_path, capsys, cell):
    path = notebook(tmp_path / "a.ipynb", CLEAN, cell)
    assert notebook_outputs.main([path]) == 1
    line, hint = capsys.readouterr().out.splitlines()
    assert line.startswith(f"{path}:")
    assert "jupyter nbconvert --clear-output --inplace FILE" in hint
    assert "attachments" in hint


def test_saved_widget_state_is_reported(tmp_path, capsys):
    path = tmp_path / "a.ipynb"
    path.write_text(json.dumps({"cells": [CLEAN], "metadata": {"widgets": {}}, "nbformat": 4, "nbformat_minor": 5}))
    assert notebook_outputs.main([str(path)]) == 1
    assert "metadata.widgets" in capsys.readouterr().out


def test_every_offending_file_gets_one_line(tmp_path, capsys):
    ran = CLEAN | {"execution_count": 1}
    first = notebook(tmp_path / "a.ipynb", ran, ran)
    clean = notebook(tmp_path / "b.ipynb", CLEAN)
    last = notebook(tmp_path / "c.ipynb", ran)
    assert notebook_outputs.main([first, clean, last]) == 1
    *lines, hint = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0] for line in lines] == [first, last]
    assert "--clear-output" in hint  # once, after the files


def test_no_arguments_is_success(capsys):
    assert notebook_outputs.main([]) == 0
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("content", "error"),
    # The second is nbformat 3, whose cells the check cannot see: it must not pass as clean.
    [("{", json.JSONDecodeError), ('{"worksheets": [], "nbformat": 3}', KeyError)],
    ids=["not JSON", "no cells"],
)
def test_a_file_that_cannot_be_checked_raises(tmp_path, content, error):
    path = tmp_path / "a.ipynb"
    path.write_text(content)
    with pytest.raises(error):
        notebook_outputs.main([str(path)])


def test_runs_as_a_script_with_the_standard_library_only(tmp_path):
    # -S leaves site-packages out: the pre-commit hook runs the script with a bare Python.
    script = [sys.executable, "-S", notebook_outputs.__file__]
    path = notebook(tmp_path / "a.ipynb", CLEAN | {"execution_count": 1})
    ran = subprocess.run([*script, path], capture_output=True, text=True)
    assert (ran.returncode, ran.stderr) == (1, "")
    assert ran.stdout.startswith(f"{path}:")
    assert subprocess.run(script, check=False).returncode == 0
