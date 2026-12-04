# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import inspect
import signal
from pathlib import Path

import pytest

from openvad_train.dataset import __main__ as cli
from openvad_train.dataset import (
    align,
    construct,
    handcheck,
    index,
    plan,
    publish,
    ready,
    release,
    report,
    train_model,
    verify,
)
from openvad_train.dataset.config import CONFIGS, FULL, SLICE
from signal_support import stop_while_holding


def test_an_unknown_stage_is_an_error_that_lists_the_stages():
    with pytest.raises(SystemExit, match="unknown stage 'nonesuch'; stages: index, align"):
        cli.main(["nonesuch"])


def test_stage_receives_its_arguments(monkeypatch):
    seen: list[list[str]] = []
    monkeypatch.setitem(cli.STAGES, "index", seen.append)
    cli.main(["index", "--source", "swc"])
    assert seen == [["--source", "swc"]]


def test_the_stage_is_registered_and_passes_its_arguments(monkeypatch):
    seen = []
    monkeypatch.setattr(
        construct, "run_construct", lambda c, sources, workers, **_options: seen.append((c.name, sources, workers))
    )
    cli.main(["construct", "--config", "slice", "--workers", "3"])
    cli.main(["construct", "--config", "full", "--source", "mls", "--source", "swc"])
    assert seen == [(SLICE.name, None, 3), ("openvad-v1", ["mls", "swc"], 11)]


def test_publish_is_registered_and_takes_a_config(monkeypatch):
    seen = []
    monkeypatch.setattr(publish, "run_publish", lambda c, sources: seen.append((c.name, sources)))
    cli.main(["publish", "--config", "slice"])
    cli.main(["publish", "--config", "full", "--source", "mls", "--source", "swc"])
    assert seen == [(SLICE.name, None), ("openvad-v1", ["mls", "swc"])]


def test_align_is_registered_and_takes_a_config_and_languages(monkeypatch):
    seen = []
    monkeypatch.setattr(align, "run_align", lambda c, sources, languages: seen.append((c.name, sources, languages)))
    cli.main(["align", "--config", "slice", "--languages", "de,fr"])
    cli.main(["align", "--config", "full", "--source", "mls", "--source", "swc"])
    assert seen == [(SLICE.name, None, ["de", "fr"]), ("openvad-v1", ["mls", "swc"], None)]


def test_ready_compare_is_registered_and_passes_its_options(monkeypatch):
    seen = []
    monkeypatch.setattr(
        ready,
        "run_ready_compare",
        lambda c, per_language, languages: seen.append((c.name, per_language, languages)) or {"config": c.name},
    )
    monkeypatch.setattr(ready, "report_markdown", lambda report: "table")
    cli.main(["ready-compare", "--config", "full", "--per-language", "7", "--languages", "ab,ba"])
    cli.main(["ready-compare", "--config", "slice"])
    assert seen == [(FULL.name, 7, ["ab", "ba"]), (SLICE.name, ready.PER_LANGUAGE, None)]


def test_index_takes_a_config_and_sources(monkeypatch):
    seen = []
    monkeypatch.setattr(index, "run_index", lambda c, sources: seen.append((c, sources)))
    cli.main(["index", "--config", "full"])
    cli.main(["index", "--config", "slice", "--source", "common-voice"])
    assert seen == [(FULL, None), (SLICE, ["common-voice"])]


def _record(monkeypatch, calls, name, result):
    """Replace `handcheck.<name>`, noting each call's arguments by parameter name (so a positional mix-up shows)."""
    signature = inspect.signature(getattr(handcheck, name))

    def stub(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        calls.append((name, dict(bound.arguments)))
        return result

    monkeypatch.setattr(handcheck, name, stub)


def test_the_hand_check_flags_reach_the_draw_by_name(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path))  # whatever a stub misses, the share is never touched
    pairs = {("common-voice", "fr"), ("swc", "nl")}
    calls: list = []
    _record(monkeypatch, calls, "dropped_pairs", pairs)
    _record(monkeypatch, calls, "sample_handcheck", ["h0126", "h0127"])
    draw = ["handcheck-sample", "--config", "full", "--per-language", "7", "--first-number", "126"]
    drawn = {"cfg": FULL, "per_language": 7, "languages": ("fr", "nl"), "first_number": 126}

    cli.main([*draw, "--languages", "fr,nl", "--exclude-dropped"])
    assert calls == [
        ("dropped_pairs", {"cfg": FULL, "languages": ("fr", "nl")}),
        ("sample_handcheck", drawn | {"exclude": pairs}),
    ]
    printed = capsys.readouterr().out
    assert "common-voice/fr" in printed
    assert "swc/nl" in printed
    assert "handcheck-assign <USER> h0126-h0127" in printed  # the draw hands nothing over

    calls.clear()
    cli.main([*draw, "--languages", "fr,nl"])  # no flag: nothing is excluded and the plans are not read
    assert calls == [("sample_handcheck", drawn | {"exclude": ()})]


def test_the_new_draws_reach_their_functions_by_name(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path))
    pairs = {("mls", "cs")}
    calls: list = []
    _record(monkeypatch, calls, "dropped_pairs", pairs)
    _record(monkeypatch, calls, "sample_new_languages", ["h0226"])
    _record(monkeypatch, calls, "sample_voxpopuli_zero_start", ["h0201"])
    cli.main(["handcheck-sample", "--config", "full", "--new-languages", "--languages", "cs,bg"])
    assert calls == [
        (
            "sample_new_languages",
            {"cfg": FULL, "languages": ("cs", "bg"), "per_language": 10, "first_number": 226, "exclude": ()},
        )
    ]
    calls.clear()  # the dropped pairs of the named languages are left out with --exclude-dropped
    draw = ["handcheck-sample", "--config", "full", "--new-languages", "--languages", "bg,cs"]
    cli.main([*draw, "--per-language", "5", "--exclude-dropped"])
    assert calls == [
        ("dropped_pairs", {"cfg": FULL, "languages": ("bg", "cs")}),
        (
            "sample_new_languages",
            {"cfg": FULL, "languages": ("bg", "cs"), "per_language": 5, "first_number": 226, "exclude": pairs},
        ),
    ]
    assert "mls/cs" in capsys.readouterr().out
    calls.clear()
    # the VoxPopuli draw leaves the pairs the plans drop out by default, and draws from them with --include-dropped
    cli.main(["handcheck-sample", "--config", "full", "--voxpopuli-zero-start"])
    assert calls == [
        ("dropped_pairs", {"cfg": FULL, "languages": ()}),
        ("sample_voxpopuli_zero_start", {"cfg": FULL, "count": 25, "first_number": 201, "exclude": pairs}),
    ]
    calls.clear()
    cli.main(["handcheck-sample", "--config", "full", "--voxpopuli-zero-start", "--include-dropped"])
    assert calls == [("sample_voxpopuli_zero_start", {"cfg": FULL, "count": 25, "first_number": 201, "exclude": ()})]
    calls.clear()
    cli.main(["handcheck-sample", "--config", "full", "--voxpopuli-zero-start", "--first-number", "300"])
    assert calls[1][1]["first_number"] == 300


@pytest.mark.parametrize(
    "flags",
    [
        ["--new-languages"],  # the languages are named, not detected
        ["--new-languages", "--voxpopuli-zero-start"],
        ["--voxpopuli-zero-start", "--languages", "pl"],
        ["--voxpopuli-zero-start", "--per-language", "5"],
        ["--include-dropped"],
        ["--voxpopuli-zero-start", "--include-dropped", "--exclude-dropped"],
    ],
)
def test_the_draw_modes_exclude_each_other(flags):
    with pytest.raises(SystemExit):
        cli.main(["handcheck-sample", "--config", "full", *flags])


def test_the_hand_check_scores_every_labelled_clip_against_the_tables_of_the_config(monkeypatch, capsys):
    calls: list = []
    _record(monkeypatch, calls, "score_handcheck", {"owner_review": ["fr"], "misses": []})
    cli.main(["handcheck-score", "--config", "full"])
    assert calls == [("score_handcheck", {"cfg": FULL})]
    assert "below 90% frame agreement, for the owner: fr" in capsys.readouterr().out


def test_the_labeller_stages_are_registered_and_reach_their_functions(monkeypatch, tmp_path, capsys):
    assert cli.STAGES["handcheck-add-user"] is handcheck.main_add_user
    assert cli.STAGES["handcheck-assign"] is handcheck.main_assign
    calls: list = []
    _record(monkeypatch, calls, "add_user", tmp_path / "XYZ")
    _record(monkeypatch, calls, "assign_clips", ["h0226", "h0227"])
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path))
    cli.main(["handcheck-add-user", "XYZ"])
    cli.main(["handcheck-assign", "XYZ", "h0226-h0227"])
    assert calls == [
        ("add_user", {"user": "XYZ"}),
        ("assign_clips", {"user": "XYZ", "names": ["h0226", "h0227"]}),
    ]
    assert "handed 2 clips" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("stage", "main"),
    [
        ("align-release", release.main),
        ("train-g2p", align.main_train_g2p),
        ("train-model", train_model.main),
        ("train-model-check", train_model.main_check),
    ],
)
def test_a_stage_is_registered(stage, main):
    assert cli.STAGES[stage] is main


def test_plan_takes_a_config_and_sources(monkeypatch):
    seen = []
    monkeypatch.setattr(plan, "run_plan", lambda c, sources: seen.append((c.name, sources)))
    cli.main(["plan", "--config", "full", "--source", "mls"])
    assert seen == [("openvad-v1", ["mls"])]


def test_verify_takes_a_config_and_sources_and_stops_with_its_error(monkeypatch):
    seen = []

    def fail(c, sources):
        seen.append((c.name, sources))
        raise verify.VerifyError("tars differ")

    monkeypatch.setattr(verify, "run_verify", fail)
    with pytest.raises(SystemExit, match="tars differ"):
        cli.main(["verify", "--config", "full", "--source", "mls"])
    assert seen == [("openvad-v1", ["mls"])]


def test_the_configurations_are_the_slice_and_the_full_build_and_every_stage_refuses_any_other():
    assert tuple(CONFIGS) == ("slice", "full")
    for stage in ("index", "align", "plan", "construct", "publish", "verify", "report", "handcheck-score"):
        with pytest.raises(SystemExit):
            cli.main([stage, "--config", "nonesuch"])


def test_report_is_registered_and_takes_a_config(monkeypatch):
    seen = []
    monkeypatch.setattr(report, "run_report", lambda c, sources: seen.append((c.name, sources)) or Path("report.md"))
    cli.main(["report", "--config", "slice"])
    cli.main(["report", "--config", "full", "--source", "swc"])
    assert seen == [(SLICE.name, None), ("openvad-v1", ["swc"])]


_STAGE_HOLDING_A_LOCK = """
import runpy, sys, time
from openvad_train.dataset import index
from openvad_train.raw import cache_dir, take_share_lock

def stage(args):
    cache_dir().mkdir(parents=True, exist_ok=True)
    lock = take_share_lock("align-probe")
    try:
        print("held", flush=True)
        time.sleep(60)
    finally:
        lock.unlink(missing_ok=True)

index.main = stage
sys.argv = ["openvad_train.dataset", "index"]
runpy.run_module("openvad_train.dataset", run_name="__main__")
"""


@pytest.mark.parametrize(
    "sigs",
    [
        pytest.param([signal.SIGTERM], id="SIGTERM"),
        pytest.param([signal.SIGHUP], id="SIGHUP"),
        pytest.param([signal.SIGTERM, signal.SIGHUP], id="SIGTERM-then-SIGHUP"),
    ],
)
def test_a_shutdown_or_a_closed_terminal_stops_a_stage_as_ctrl_c_does_and_releases_its_lock(tmp_path, sigs):
    lock = tmp_path / "cache/align-probe.fetching"
    err = stop_while_holding(_STAGE_HOLDING_A_LOCK, {"OPENVAD_DATA_DIR": str(tmp_path)}, sigs, lock)
    assert "KeyboardInterrupt" in err
    assert "During handling" not in err  # a second signal did not interrupt the cleanup
    assert not lock.exists()
