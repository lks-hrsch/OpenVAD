# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import json
import os
import subprocess
import sys
import textwrap

import pytest

from driver_support import WindowDetector, cli_argv, install_adapter, make_dataset
from openvad_bench_driver import __main__ as cli
from openvad_bench_driver.machine import single_thread_env


SPECS = [("a", 1600, 10, 0.4), ("b", 1600, 10, 0.2), ("c", 800, 5, 0.1)]


def predict_argv(data, out, chunk="160", **extra):
    return cli_argv(
        "predict",
        adapter="fake_adapter",
        system="fake",
        manifest=data.manifest,
        cache=data.cache,
        out=out,
        chunk_samples=chunk,
        weights_dir=out.parent / "w",
        **extra,
    )


def test_parser_knows_the_four_commands_with_their_flags():
    parser = cli.build_parser()
    common = cli_argv("predict", adapter="m", system="s", manifest="m.parquet", cache="c", weights_dir="w")
    p = parser.parse_args([*common, "--out", "o", "--chunk-samples", "none"])
    assert (p.chunk_samples, p.part_size) == (None, 256)
    common[0] = "time"
    p = parser.parse_args([*common, "--chunk-samples", "512", "--cores", "1,2,3", "--out", "t.json"])
    assert (p.chunk_samples, p.cores, p.runs) == (512, [1, 2, 3], 10)
    common[0] = "verify"
    assert parser.parse_args(common).files == 10
    assert parser.parse_args(["fetch", "--adapter", "m", "--weights-dir", "w"]).command == "fetch"


def test_a_missing_required_flag_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["predict", "--adapter", "m"])
    assert exit_info.value.code == 2
    assert "--system" in capsys.readouterr().err


def test_predict_command_writes_the_run(monkeypatch, tmp_path, one_thread):
    data = make_dataset(tmp_path, SPECS)
    install_adapter(monkeypatch, "fake_adapter", WindowDetector(512))
    out = tmp_path / "run"
    assert cli.main(predict_argv(data, out, "160", part_size=2)) == 0
    assert sorted(p.name for p in (out / "events").iterdir()) == ["part-0000.parquet", "part-0001.parquet"]
    assert json.loads((out / "meta.json").read_text())["chunk_samples"] == 160


def test_predict_command_takes_none_for_a_non_causal_system(monkeypatch, tmp_path, one_thread):
    data = make_dataset(tmp_path, SPECS)
    install_adapter(monkeypatch, "fake_adapter", WindowDetector(512, meta={**WindowDetector().meta(), "causal": False}))
    out = tmp_path / "run"
    assert cli.main(predict_argv(data, out, "none")) == 0
    assert json.loads((out / "meta.json").read_text())["chunk_samples"] is None


def test_predict_refuses_a_process_that_is_not_single_thread(monkeypatch, tmp_path, one_thread, capsys):
    data = make_dataset(tmp_path, SPECS)
    install_adapter(monkeypatch, "fake_adapter", WindowDetector(512))
    monkeypatch.delenv("OMP_NUM_THREADS")
    assert cli.main(predict_argv(data, tmp_path / "run")) == 2
    assert "OMP_NUM_THREADS" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_fetch_command_creates_the_weights_dir_and_calls_the_adapter(monkeypatch, tmp_path):
    install_adapter(monkeypatch, "fake_adapter", WindowDetector(512), fetch=lambda d: (d / "w.bin").write_bytes(b"abc"))
    weights = tmp_path / "models" / "fake"
    assert cli.main(["fetch", "--adapter", "fake_adapter", "--weights-dir", str(weights)]) == 0
    assert (weights / "w.bin").read_bytes() == b"abc"


FAKE_ADAPTER = textwrap.dedent(
    """
    class Detector:
        def reset(self, sample_rate):
            self.n = 0
        def push(self, chunk):
            self.n += len(chunk)
            return [(self.n, 0.5)]
        def flush(self):
            return []
        def meta(self):
            return {"system": "cli", "version": "1", "weights_sha256": "none", "runtime": "none", "causal": True,
                    "lookahead_ms": 0.0, "default_threshold": 0.5}

    SYSTEMS = {"cli": {}}
    def make_detector(weights_dir, **variant):
        return Detector()
    def fetch(weights_dir):
        (weights_dir / "fetched").write_text("yes")
    """
)


def run_module(tmp_path, argv, env_extra):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), os.environ.get("PYTHONPATH", "")]), **env_extra}
    return subprocess.run(
        [sys.executable, "-m", "openvad_bench_driver", *argv], env=env, capture_output=True, text=True
    )


def test_the_module_runs_as_a_script(tmp_path):
    (tmp_path / "cli_adapter.py").write_text(FAKE_ADAPTER)
    data = make_dataset(tmp_path, SPECS)
    out = tmp_path / "run"
    argv = cli_argv(
        "predict",
        adapter="cli_adapter",
        system="cli",
        manifest=data.manifest,
        cache=data.cache,
        out=out,
        chunk_samples=320,
        weights_dir=tmp_path / "w",
    )
    refused = run_module(tmp_path, argv, {"OMP_NUM_THREADS": "4"})
    assert refused.returncode == 2
    assert "not a single-thread process" in refused.stderr
    done = run_module(tmp_path, argv, single_thread_env())
    assert done.returncode == 0, done.stderr
    assert json.loads((out / "meta.json").read_text())["system"] == "cli"
    fetched = run_module(tmp_path, ["fetch", "--adapter", "cli_adapter", "--weights-dir", str(tmp_path / "w2")], {})
    assert fetched.returncode == 0, fetched.stderr
    assert (tmp_path / "w2" / "fetched").read_text() == "yes"
