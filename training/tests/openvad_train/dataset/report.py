# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import asyncio
import dataclasses
import json
import re
import shutil
import tarfile
from collections import Counter
from types import SimpleNamespace

import polars as pl
import pytest

from build_support import data_root, make_build  # noqa: F401 (data_root is the fixture `data`)
from openvad_train.dataset import align, construct, report, verify
from openvad_train.dataset.__main__ import STAGES
from openvad_train.dataset.config import (
    CONFIGS,
    FULL,
    SLICE,
    BuildConfig,
    QualityBar,
    dataset_root,
    work_dir,
)
from openvad_train.dataset.handcheck import _summary, handcheck_dir
from openvad_train.dataset.parquet_io import read_parquet, write_parquet
from openvad_train.dataset.publish import SPLITS, run_publish
from openvad_train.dataset.report import PLACEHOLDER_KEYS, _placeholders, run_report
from openvad_train.dataset.schema import Clip
from openvad_train.dataset.verify import VerifyError, VerifyReport
from openvad_train.raw import write_manifest


@pytest.fixture
def cfg(data) -> BuildConfig:
    # 1 TB per hour of audio, so a fixture of seconds projects to GB and a zeroed projection cannot hide in rounding.
    return dataclasses.replace(make_build(data, max_samples=500), flac_mb_per_hour=1e6)


@pytest.fixture
def mfa_cfg(cfg) -> BuildConfig:
    return dataclasses.replace(cfg, sources=("swc", "common-voice"))


def set_free(monkeypatch, free: float) -> None:
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: SimpleNamespace(free=free))


@pytest.fixture
def low_disk(monkeypatch) -> None:
    set_free(monkeypatch, 10**9)


@pytest.fixture
def published(data) -> BuildConfig:
    """An as-is build, constructed and published."""
    cfg = make_build(data, as_is=True)
    construct.run_construct(cfg, workers=1)
    run_publish(cfg)
    return cfg


def planned_gb(cfg: BuildConfig, *sources: str) -> float:
    """The projection recomputed from the plan files of `sources` (default: all), independently of the report."""
    hours = 0.0
    for source in sources or cfg.sources:
        plan = asyncio.run(read_parquet(work_dir(cfg) / f"plan/{source}.parquet", ["duration", "treatment"]))
        hours += float(plan.filter(pl.col("treatment") == "augmented")["duration"].sum()) / 3600
    return hours * cfg.flac_mb_per_hour * 1e6 / 1e9


def add_source(cfg: BuildConfig, source: str, row_hours: float | None = None) -> BuildConfig:
    """`source` with the plan of `swc` under another name (shards renamed), or `swc` itself rewritten. `row_hours` sets
    the duration of every row; nothing is built, so it is for reports over fake shards only.
    """
    plan_dir = work_dir(cfg) / "plan"
    plan = asyncio.run(read_parquet(plan_dir / "swc.parquet"))
    plan = plan.with_columns(
        source=pl.lit(source),
        shard=pl.col("shard").str.replace("^swc/", f"{source}/"),
        duration=pl.col("duration") if row_hours is None else pl.lit(row_hours * 3600),
    )
    asyncio.run(write_parquet({plan_dir / f"{source}.parquet": plan.lazy()}))
    manifest = json.loads((plan_dir / "swc.manifest.json").read_text())
    (plan_dir / f"{source}.manifest.json").write_text(json.dumps(manifest | {"source": source}))
    return cfg if source in cfg.sources else dataclasses.replace(cfg, sources=(*cfg.sources, source))


def plan_drops(cfg: BuildConfig, source: str, languages: list[str]) -> None:
    """The languages the plan of `source` records as left out by the failure rule."""
    path = work_dir(cfg) / "plan" / f"{source}.manifest.json"
    path.write_text(
        json.dumps(json.loads(path.read_text()) | {"failure_rule": "applied", "failed_languages": languages})
    )


def write_construct_timing(cfg: BuildConfig, source: str, runs: list[dict]) -> None:
    path = construct.timing_path(cfg, source)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"runs": runs}))


_FRAGMENT = {"duration": pl.Float64, "byte_offset": pl.Int64, "byte_length": pl.Int64}
# The shards of the synthetic build's `swc` rows.
SWC_SHARDS = (
    "swc/train/small/00000",
    "swc/train/small/00001",
    "swc/validation/medium/00000",
    "swc/test/big/00000",
)


def finish(cfg: BuildConfig, shard: str, tar_bytes: int = 10**9, dropped: int = 0) -> None:
    """A finished shard without building it: its fragment holds the rows of the plan for the shard but `dropped`
    (rows construct could not build), and its tar is a sparse file of about `tar_bytes`, the size its last pointer
    implies.
    """
    source = shard.split("/")[0]
    plan = asyncio.run(read_parquet(work_dir(cfg) / f"plan/{source}.parquet", ["shard", "duration"]))
    durations = plan.filter(pl.col("shard") == shard)["duration"].to_list()[dropped:]
    end = tar_bytes - tarfile.RECORDSIZE
    fragment = work_dir(cfg) / "fragments" / f"{shard}.parquet"
    fragment.parent.mkdir(parents=True, exist_ok=True)
    pointers = {"byte_offset": [0] * len(durations), "byte_length": [0] * (len(durations) - 1) + [end]}
    asyncio.run(write_parquet({fragment: pl.DataFrame({"duration": durations} | pointers, schema=_FRAGMENT).lazy()}))
    tar = dataset_root(cfg) / "data" / f"{shard}.tar"
    tar.parent.mkdir(parents=True, exist_ok=True)
    with tar.open("wb") as f:
        f.truncate(construct._tar_size(end))
    tar.with_name(tar.name + ".sha256").write_text("0" * 64)


def test_report_flags_overflow(cfg, low_disk):
    text = run_report(cfg).read_text()
    assert "exceeds free space" in text
    assert "plan_version" in text
    assert f"max_samples: {cfg.max_samples}" in text
    assert "limit:" not in text
    gb = planned_gb(cfg)
    assert gb > 1  # the fixture really projects to gigabytes
    assert f"Projected {gb:.1f} GB" in text
    assert f"{gb + 50 - 1:.1f} GB." in text  # the shortfall: projection plus the margin over the 1 GB free


def test_a_projection_that_leaves_exactly_the_margin_fits(cfg, monkeypatch):
    figures = [report._figures(cfg, source) for source in cfg.sources]
    left = sum(f.left_hours * f.rate * 1e6 for f in figures if f)
    set_free(monkeypatch, left + report._SPACE_MARGIN_BYTES)
    assert "fits." in run_report(cfg).read_text()
    set_free(monkeypatch, left + report._SPACE_MARGIN_BYTES - 1)
    assert "exceeds free space" in run_report(cfg).read_text()


def test_report_fits_when_there_is_room(cfg):
    text = run_report(cfg).read_text()
    assert "fits." in text
    assert "exceeds free space" not in text
    assert "| train | clean | 2 | " in text


def test_the_gb_column_adds_up_to_the_projection(cfg):
    text = run_report(cfg).read_text()
    column = [float(m) for m in re.findall(r"^\| \w+ \| \w+ \| \d+ \| [\d.]+ \| ([\d.]+) \|$", text, re.M)]
    assert sum(column) == pytest.approx(planned_gb(cfg), abs=0.03)


def test_report_lists_every_placeholder(cfg):
    text = run_report(cfg).read_text()
    # As a table row, so a key such as `room_p` cannot be matched by prose elsewhere.
    assert all(f"| `{k}` | " in text for k in PLACEHOLDER_KEYS)


def test_every_proposal_and_provisional_value_has_a_key():
    reasons = [reason for _, reason in _placeholders(FULL).values()]
    for n in range(1, 17):
        assert any(r.startswith(f"item {n}:") for r in reasons), n
    assert {"p_narrow", "codec_shares", "p_alaw", "bar_max_failure_rate"} <= set(PLACEHOLDER_KEYS)
    assert {"p_lossless", "loss_rates", "loss_bursts", "p_short_burst"} <= set(PLACEHOLDER_KEYS)
    assert "bar_max_drop_share" not in PLACEHOLDER_KEYS
    assert "competing_tir_coverage" in PLACEHOLDER_KEYS
    texts = {k: reason for k, (_, reason) in _placeholders(FULL).items()}
    assert "owner, 2026-12-01" in texts["baseline_snr_wada_only"]
    assert texts["bar_max_failure_rate"].startswith("set by the owner (2026-11-27)")
    assert texts["competing_tir_coverage"].startswith("owner, 2026-11-10:")
    assert "provisional" not in texts["competing_tir_coverage"]


def test_only_the_values_that_live_nowhere_else_say_so():
    said = {k for k, (_, reason) in _placeholders(FULL).items() if "lives only in the spec" in reason}
    assert said == {"dtx_cng_deferred", "large_prefix_comparison", "wada_snr_informational", "swc_alignment_quality"}
    values = {k: v for k, (v, _) in _placeholders(FULL).items()}
    assert "tt" in values["wham_tt_city_test"]
    assert values["transient_kinds"] == "click, dtmf"
    assert "LPC order 12" in values["babble_talkers"]
    assert "narrow_native" in values["callhome_16khz"]
    assert (
        values["padding_and_chunks"]
        == "dither -90.0 to -70.0 dBFS, chunks of at most 6.6 s speech padded to 10.0 to 20.0 s"
    )


def test_missing_inputs_are_pending_and_never_a_crash(mfa_cfg):
    text = run_report(mfa_cfg).read_text()
    for what in (
        "pending: no align table",
        "pending: the owner has not labelled the hand-check clips",
        "pending: nothing is published",
        "- construction: pending: no construct run has recorded its time",
        "- alignment: pending: no align run has recorded its calls. "
        "Produced by `just dataset align --config test-build`.",
    ):
        assert what in text, what


def test_no_plan_gives_pending_and_no_projection_number(data):
    full = dataclasses.replace(FULL, name="openvad-v1")
    text = run_report(full).read_text()
    assert "pending: no plan. Produced by `just dataset plan --config full`." in text  # the totals
    assert "pending: no plan. Produced by `just dataset plan --config full --source swc`." in text  # a source
    assert "days" not in text.split("### Throughput")[1].split("### Dropped")[0]
    # Even with timing records, the construction figure has nothing to project over.
    write_construct_timing(full, "swc", [{"wall_s": 3600, "workers": 1, "audio_hours": 5}])
    assert "- construction: pending: no plan to project over" in run_report(full).read_text()


def test_every_command_the_report_prints_names_a_stage_and_a_config_it_accepts(data):
    texts = [run_report(SLICE).read_text()]
    _calls(FULL, (1.0, 66.0), (3.0, 118.0))  # a record without an index prints the index command
    texts.append(run_report(FULL).read_text())
    commands = [m for t in texts for m in re.findall(r"just dataset ([\w-]+)([^`]*)", t)]
    assert {stage for stage, _ in commands} >= {"plan", "construct", "publish", "verify", "align", "index"}
    for stage, rest in commands:
        assert stage in STAGES, f"just dataset {stage} is no stage"
        match = re.match(r" --config (\S+)", rest)
        assert match, f"just dataset {stage}{rest} has no --config"
        assert match.group(1) in CONFIGS, f"just dataset {stage} refuses --config {match.group(1)}"
    assert "`just dataset plan --config full`" in texts[1]  # the choice, not the build name `openvad-v1`
    # No backticked text ends in the build name, except the work directory.
    assert "openvad-v1`" not in texts[1].split("## Placeholders")[0].replace("work/openvad-v1", "")


def test_a_rerun_counts_only_what_is_left_to_build_against_free_space(cfg, monkeypatch):
    gb = planned_gb(cfg)
    free = (gb + 50) * 1e9 - 1e9  # a gigabyte short of everything: the whole plan does not fit
    set_free(monkeypatch, free)
    assert "exceeds free space" in run_report(cfg).read_text()
    set_free(monkeypatch, 10**16)  # room for the build itself
    construct.run_construct(cfg, workers=1)
    set_free(monkeypatch, free)  # the built tars are gone from free space; only the margin is left to find
    text = run_report(cfg).read_text()
    assert "fits." in text
    assert "0.0 GB still to build" in text


def _words(cfg: BuildConfig, counts: dict[str, dict]) -> None:
    out = work_dir(cfg) / "words/common-voice"
    out.mkdir(parents=True, exist_ok=True)
    write_manifest(out, {"stage": "align", "source": "common-voice", "languages": counts})


def _index(cfg: BuildConfig, rows: list[tuple[str, str, bool, float]]) -> None:
    # The whole `Clip` schema: the report reads the pool of the build from the same file, with a transcript.
    full = [
        (f"{lang}/c{i}", "common-voice", lang, f"{lang}-s{i}", split, "p.mp3", 0.0, d, "CC0", "text", reserved, None)
        for i, (lang, split, reserved, d) in enumerate(rows)
    ]
    frame = pl.DataFrame(full, schema=[f.name for f in dataclasses.fields(Clip)], orient="row")
    (work_dir(cfg) / "index").mkdir(parents=True, exist_ok=True)
    asyncio.run(write_parquet({work_dir(cfg) / "index/common-voice.parquet": frame.lazy()}))


def _language(kept: int, dropped: dict[str, int], outcome: str = "fitted", **calibration) -> dict:
    return {"kept": kept, "dropped": dropped, "calibration": {"outcome": outcome, **calibration}}


def test_the_quality_bar_keeps_and_drops_whatever_the_pool(mfa_cfg):
    _words(
        mfa_cfg,
        {
            "xx": _language(90, {"no_alignment": 2, "word_too_long": 3, "rate_outlier": 5}),
            "yy": _language(40, {"no_alignment": 1, "phone_too_long": 40}),  # half the aligned clips fail a fixed rule
            "ww": _language(80, {"no_alignment": 10}),  # more than 5% of the clips sent to MFA fail alignment
            "zz": _language(
                0,
                {"no_transcript": 7},
                "too_few_to_calibrate",
                clips=200,
                aligned=200,
                passing_fixed_rules=32,
                fixed_rule_drops={"phone_too_long": 168},
            ),
        },
    )
    _index(
        mfa_cfg,
        [
            ("xx", "train", False, 50 * 3600.0),
            ("yy", "train", False, 100 * 3600.0),
            ("ww", "train", False, 100 * 3600.0),
            ("zz", "train", False, 600 * 3600.0),
            ("zz", "train", True, 100 * 3600.0),  # reserved speakers are not in the pool
            ("zz", "test", False, 100 * 3600.0),
        ],
    )
    add_source(mfa_cfg, "common-voice")
    plan_drops(mfa_cfg, "common-voice", ["ww", "zz"])
    text = run_report(dataclasses.replace(mfa_cfg, quality_bar=QualityBar(max_failure_rate=0.05))).read_text()
    assert "Read from `work/test-build`" in text
    assert "| xx | 100 | 2.0% | 3.1% | 50.0 | keep |" in text
    # The fixed-rule drop share is shown and judges nothing (owner, 2026-11-21): yy keeps with half its clips dropped.
    assert "| yy | 81 | 1.2% | 50.0% | 100.0 | keep |" in text
    assert "| ww | 90 | 11.1% | 0.0% | 100.0 | drop |" in text
    assert (
        "| zz | 200 (calibration run; 32 passed the fixed rules) | 0.0% | 84.0% | 600.0 | drop (did not calibrate) |"
    ) in text
    # No pool-size exception (owner, 2026-11-21): zz has a 600 h pool and is dropped like ww.
    assert "Dropped by the failure rule: common-voice ww, common-voice zz." in text


def test_a_build_reads_the_words_tables_of_its_own_work_dir_and_no_other(mfa_cfg):
    _words(dataclasses.replace(mfa_cfg, name="other-build"), {"pp": _language(10, {})})
    _words(mfa_cfg, {"tt": _language(10, {"no_alignment": 1})})
    text = run_report(mfa_cfg).read_text()
    assert "Read from `work/test-build`" in text
    assert "| tt | " in text
    assert "| pp | " not in text
    _words(dataclasses.replace(mfa_cfg, name="lonely-build"), {"qq": _language(10, {})})
    assert "| qq | " not in run_report(dataclasses.replace(mfa_cfg, name="no-tables")).read_text()


def sections(text: str) -> dict[str, str]:
    """The `## <heading>` sections of a report by heading."""
    return {part.split("\n", 1)[0]: part for part in text.split("\n## ")}


def test_each_source_reads_the_align_manifest_of_its_own(cfg):
    two = dataclasses.replace(cfg, sources=("common-voice", "mls"))
    _words(two, {"xx": _language(90, {"no_alignment": 2})})
    other = work_dir(two) / "words/mls"
    other.mkdir(parents=True)
    write_manifest(other, {"stage": "align", "source": "mls", "languages": {"yy": _language(90, {})}})
    by_heading = sections(run_report(two).read_text())
    assert "| xx | " in by_heading["common-voice"]
    assert "| yy | " not in by_heading["common-voice"]
    assert "| yy | " in by_heading["mls"]
    assert "| xx | " not in by_heading["mls"]


def test_a_source_section_runs_construction_then_alignment_then_publication_then_the_bar(mfa_cfg):
    section = sections(run_report(mfa_cfg).read_text())["common-voice"]
    order = ["- construction:", "- alignment:", "- published:", "### Quality bar"]
    assert [section.index(line) for line in order] == sorted(section.index(line) for line in order)


def test_a_source_that_is_not_aligned_by_mfa_has_no_quality_bar(cfg):
    # The fixture leaves a words manifest for swc that has no counts; swc is not aligned, so nothing reads it.
    by_heading = sections(run_report(cfg).read_text())
    assert "### Quality bar" not in by_heading["swc"]
    assert "- alignment:" not in by_heading["swc"]


def test_a_build_with_a_bar_is_judged_by_it_and_one_without_by_the_proposal(mfa_cfg):
    _words(mfa_cfg, {"xx": _language(90, {"no_alignment": 2, "word_too_long": 3, "rate_outlier": 5})})
    _index(mfa_cfg, [("xx", "train", False, 50 * 3600.0)])
    proposal = run_report(mfa_cfg).read_text()
    assert "Provisional bar: failure at most 1% of the clips sent to MFA" in proposal
    assert "| xx | 100 | 2.0% | 3.1% | 50.0 | drop |" in proposal
    lenient = dataclasses.replace(mfa_cfg, quality_bar=QualityBar(max_failure_rate=0.05))
    text = run_report(lenient).read_text()
    assert "Provisional bar" not in text
    assert "Quality bar of the build: failure at most 5% of the clips sent to MFA" in text
    assert "fixed-rule drops are shown, not judged" in text
    assert "| xx | 100 | 2.0% | 3.1% | 50.0 | keep |" in text


def test_the_bar_placeholders_follow_the_build_that_sets_one():
    unset = _placeholders(SLICE)
    assert unset["bar_max_failure_rate"][0] == "0.01"
    assert "provisional" in unset["bar_max_failure_rate"][1]
    values = _placeholders(FULL)
    assert values["bar_max_failure_rate"][0] == "0.01"
    assert "provisional" not in values["bar_max_failure_rate"][1]


def test_a_source_section_lists_the_held_out_languages_with_their_reasons_and_clips(mfa_cfg):
    add_source(mfa_cfg, "common-voice")
    path = work_dir(mfa_cfg) / "plan/common-voice.manifest.json"
    held = {
        "held_out_languages": {"it": "owner hold: italian", "ca": "owner hold: catalan"},
        "held_out_language": 7,
        "held_out_note": "held-out languages still donate talkers",
    }
    path.write_text(json.dumps(json.loads(path.read_text()) | held))
    text = sections(run_report(mfa_cfg).read_text())["common-voice"]
    assert "- held out (7 clips left out of the plan): ca (owner hold: catalan); it (owner hold: italian)" in text
    assert "held-out languages still donate talkers" in text
    assert "held out" not in sections(run_report(mfa_cfg).read_text())["swc"]


def test_a_source_that_lost_no_clip_to_the_hold_prints_no_held_out_line(mfa_cfg):
    # `plan` writes the whole hold and its note into every source's manifest, as-is sources included.
    path = work_dir(mfa_cfg) / "plan/swc.manifest.json"
    hold = {"held_out_languages": {"ca": "owner hold"}, "held_out_language": 0, "held_out_note": "still donate talkers"}
    path.write_text(json.dumps(json.loads(path.read_text()) | hold))
    text = sections(run_report(mfa_cfg).read_text())["swc"]
    assert "held out" not in text
    assert "donate talkers" not in text


def test_a_source_section_counts_the_clips_the_plan_left_out_for_being_too_short(mfa_cfg):
    add_source(mfa_cfg, "common-voice")
    path = work_dir(mfa_cfg) / "plan/common-voice.manifest.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"short_clips": 3}))
    sections_ = sections(run_report(mfa_cfg).read_text())
    assert "- too short (3 clips under 512 samples at 16 kHz left out of the plan)" in sections_["common-voice"]
    assert "too short" not in sections_["swc"]


def test_the_plan_manifest_says_which_languages_the_plan_left_out(mfa_cfg):
    add_source(mfa_cfg, "common-voice")
    path = work_dir(mfa_cfg) / "plan/common-voice.manifest.json"
    manifest = json.loads(path.read_text())
    applied = {"failure_rule": "applied", "quality_bar": {"max_failure_rate": 0.05}}
    path.write_text(json.dumps(manifest | applied | {"failed_languages": ["yy"], "uncalibrated_languages": ["zz"]}))
    _words(mfa_cfg, {"xx": _language(90, {})})
    text = sections(run_report(mfa_cfg).read_text())["common-voice"]
    assert "applied with the bar (failure rate at most 5%); dropped: yy;" in text
    assert "dropped: yy; did not calibrate: zz." in text
    path.write_text(json.dumps(manifest | {"failure_rule": "not applied: no quality bar set"}))
    assert "Failure rule in the plan: not applied: no quality bar set." in run_report(mfa_cfg).read_text()


def test_the_totals_gather_the_dropped_languages_of_every_source_and_name_the_unjudged(cfg):
    two = dataclasses.replace(cfg, sources=("common-voice", "mls"))
    _words(two, {"yy": _language(40, {"no_alignment": 40})})
    _index(two, [("yy", "train", False, 100 * 3600.0)])
    add_source(two, "common-voice")
    plan_drops(two, "common-voice", ["yy"])
    text = run_report(two).read_text()
    assert "Dropped by the failure rule: common-voice yy." in text
    assert "No align table to judge: mls." in text


def test_the_totals_take_the_dropped_languages_from_the_plans_and_not_from_the_current_align_manifest(mfa_cfg):
    # The align manifest now fails `yy`, but the plan was made before and dropped `zz`: the plan is what was built.
    _words(mfa_cfg, {"yy": _language(40, {"no_alignment": 40}), "zz": _language(40, {})})
    _index(mfa_cfg, [("yy", "train", False, 100 * 3600.0), ("zz", "train", False, 100 * 3600.0)])
    text = run_report(mfa_cfg).read_text()
    assert "Dropped by the failure rule: none." in text
    assert "No plan to read it from: common-voice." in text
    add_source(mfa_cfg, "common-voice")
    plan_drops(mfa_cfg, "common-voice", ["zz"])
    text = run_report(mfa_cfg).read_text()
    assert "Dropped by the failure rule: common-voice zz." in text
    assert "No plan to read it from" not in text


def _handcheck_report(cfg: BuildConfig, partly: bool, left_out: dict[str, int] | None = None) -> None:
    """A report.json made by the real summary: German scored, English with nothing in it (`None` shares)."""
    where = handcheck_dir(cfg)
    where.mkdir(parents=True, exist_ok=True)
    scored = Counter(
        clips=2, frames=900, agree=855, onsets_paired=4, onsets_within_20=3, onsets_within_50=4, offsets_paired=4,
        offsets_within_20=0, offsets_within_50=4,
    )  # fmt: skip
    nothing = Counter(empty=2)
    totals = scored if partly else scored + scored
    per_language = {"de": _summary(scored)} | ({"en": _summary(nothing)} if partly else {})
    report = {
        "gap_ms": 200,
        "empty_textgrids": 2 if partly else 0,
        **_summary(totals),
        "per_language": per_language,
        "left_out": left_out or {},
    }
    (where / "report.json").write_text(json.dumps(report))


def _hand_check_section(text: str) -> str:
    return text.split("## Hand check")[1].split("## Placeholders")[0]


def test_a_scored_hand_check_is_reported_by_language_with_the_clips_it_left_unscored(cfg):
    _handcheck_report(cfg, partly=False, left_out={"ab": 3, "ca": 2})
    section = _hand_check_section(run_report(cfg).read_text())
    assert "4 clips scored" in section
    assert "| all | 4 | 0.950 | 0.75 / 1.00 | 0.00 / 1.00 |" in section
    assert "- unscored, not in the words tables of this build: 5 clips (ab 3, ca 2)" in section


@pytest.mark.parametrize("written", [True, False], ids=["empty", "absent"])
def test_a_hand_check_that_left_nothing_out_says_so(cfg, written):
    _handcheck_report(cfg, partly=False)
    if not written:  # a score of before the count: no `left_out` key
        path = handcheck_dir(cfg) / "report.json"
        path.write_text(json.dumps({k: v for k, v in json.loads(path.read_text()).items() if k != "left_out"}))
    assert "- unscored, not in the words tables of this build: 0 clips\n" in run_report(cfg).read_text()


def test_a_hand_check_report_says_how_many_clips_drifted_since_the_draw(cfg):
    _handcheck_report(cfg, partly=False)
    path = handcheck_dir(cfg) / "report.json"
    drift = {"checked": 125, "drifted": 55, "dropped": ["h0190"]}
    path.write_text(json.dumps(json.loads(path.read_text()) | {"drift": drift}))
    text = run_report(cfg).read_text()
    assert "drifted since the draw: 55 of 125 clips" in text
    assert "no longer in the tables: h0190" in text


def test_a_partly_labelled_hand_check_prints_n_a_instead_of_crashing(cfg):
    _handcheck_report(cfg, partly=True)
    text = run_report(cfg).read_text()
    assert "- 2 clips scored, 2 still empty; gap 200 ms" in text
    assert "| en | 0 | n/a | n/a / n/a | n/a / n/a |" in text
    assert "| de | 2 | 0.950 | 0.75 / 1.00 | 0.00 / 1.00 |" in text


@pytest.mark.parametrize(
    ("score", "pending"),
    [
        ({"clips": 0, "empty_textgrids": 75}, "pending: all 75 hand-check TextGrids are still empty"),
        (
            {"clips": 0, "empty_textgrids": 0, "left_out": {"ab": 3, "ca": 5}},
            "pending: no hand-check clip is scored: 8 clips (ab 3, ca 5) are not in the words tables of this build.",
        ),
        (
            {"clips": 0, "empty_textgrids": 4, "left_out": {"ab": 3}},
            "pending: no hand-check clip is scored: 4 TextGrids are still empty and 3 clips (ab 3) are not in the "
            "words tables of this build.",
        ),
    ],
    ids=["all empty", "all unscored", "empty and unscored"],
)
def test_a_hand_check_with_no_clip_scored_is_pending_and_says_why(cfg, score, pending):
    where = handcheck_dir(cfg)
    where.mkdir(parents=True)
    (where / "report.json").write_text(json.dumps(score))
    section = _hand_check_section(run_report(cfg).read_text())
    assert pending in section
    assert ("still empty" in section) == bool(score["empty_textgrids"])  # no word of empty TextGrids if there are none


def _key(cfg: BuildConfig) -> None:
    """The key of three clips h076 to h078, as `handcheck-sample` wrote it for the build."""
    where = handcheck_dir(cfg)
    where.mkdir(parents=True, exist_ok=True)
    names = ["h076", "h077", "h078"]
    (where / "key.json").write_text(
        json.dumps({"gap_ms": 200, "per_language": 2, "files": {name: {} for name in names}})
    )


def test_the_hand_check_is_pending_until_it_is_scored_and_names_the_clips_of_the_key(cfg):
    _key(cfg)
    section = _hand_check_section(run_report(cfg).read_text())
    assert "pending: the owner has not labelled the hand-check clips (3 clips, h076 to h078)" in section
    assert "handcheck-score --config test-build" in section


def test_a_hand_check_without_a_key_is_pending_and_names_no_clips(cfg):
    section = _hand_check_section(run_report(cfg).read_text())
    assert "pending: the owner has not labelled the hand-check clips." in section
    assert "h076" not in section


def test_a_hand_check_report_of_another_build_is_not_read(cfg):
    _handcheck_report(dataclasses.replace(cfg, name="other-build"), partly=False)
    assert "pending: the owner has not labelled the hand-check clips" in _hand_check_section(
        run_report(cfg).read_text()
    )


def test_construction_throughput_is_measured_from_the_timing_record(cfg):
    runs = [
        {"wall_s": 1800, "workers": 11, "audio_hours": 36.0},
        {"wall_s": 1800, "workers": 11, "audio_hours": 36.0},
    ]
    write_construct_timing(cfg, "swc", runs)
    text = run_report(cfg).read_text()
    assert (
        "- construction: 72.0 audio h per wall-clock hour measured over 2 run(s) with [11] workers; the plan's " in text
    )
    assert "augmented h is" in text


def _clip_index(
    cfg: BuildConfig,
    per_speaker: int,
    hours: float,
    speakers: int = 10,
    source: str = "common-voice",
    also: dict[str, float] | None = None,
) -> None:
    """The index of an MFA source of `speakers` German speakers with `per_speaker` clips of `hours` each, and one
    reserved speaker and one clip without a transcript that `align` never sends. `also` adds a language per entry,
    with that many hours per clip.
    """
    rows = [
        (f"{lang}/s{s}/c{i}", source, lang, f"{lang}-s{s}", "train", "p.mp3", 0.0, h * 3600, "CC0", "text", False, None)
        for lang, h in {"de": hours, **(also or {})}.items()
        for s in range(speakers)
        for i in range(per_speaker)
    ]
    rows += [
        ("r/c0", source, "de", "r", "train", "p.mp3", 0.0, 99 * 3600.0, "CC0", "text", True, None),
        ("n/c0", source, "de", "n", "train", "p.mp3", 0.0, 99 * 3600.0, "CC0", None, False, None),
    ]
    schema = [f.name for f in dataclasses.fields(Clip)]
    frame = pl.DataFrame(rows, schema=schema, orient="row")
    (work_dir(cfg) / "index").mkdir(parents=True, exist_ok=True)
    asyncio.run(write_parquet({work_dir(cfg) / f"index/{source}.parquet": frame.lazy()}))


def _calls(cfg: BuildConfig, *calls: tuple[float, float]) -> None:
    """A timing record with one run made of calls given as (audio hours, seconds)."""
    run = {
        "calls": [{"audio_hours": h, "wall_s": s} for h, s in calls],
        "machine": {"host": "ws", "cpu": "Ryzen"},
    }
    path = align.timing_path(cfg, "common-voice")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"runs": [run]}))


def test_the_projection_fits_the_fixed_and_per_hour_cost_and_applies_the_speaker_cap(mfa_cfg):
    # Three clips of 20 h per speaker: the 30 h cap of `align` keeps the first only, so 10 speakers send 200 h, not 600.
    _clip_index(mfa_cfg, per_speaker=3, hours=20.0)
    _calls(mfa_cfg, (1.0, 66.0), (3.0, 118.0))  # 40 s fixed plus 26 s per hour
    text = run_report(mfa_cfg).read_text()
    assert (
        "fitted over 2 `mfa align` calls from `work/test-build` on ws (Ryzen): 40 s fixed plus 26 s per audio hour"
        in text
    )
    # 200 h as 40 calls of 5 h at 40 + 26 * 5 = 170 s each is 6,800 s.
    assert (
        "the pool of 200.0 h (align's 30 h bound applied) as 40 calls of at most 5 h is 0.1 days, within the gate"
        in text
    )


def test_a_fit_with_no_fixed_cost_is_still_a_cost(mfa_cfg, monkeypatch):
    # A float fit hardly ever gives an exactly zero intercept, so the fit is given.
    _clip_index(mfa_cfg, per_speaker=3, hours=20.0)
    _calls(mfa_cfg, (1.0, 26.0), (3.0, 78.0))
    monkeypatch.setattr(report, "_fit", lambda calls: (0.0, 26.0))
    text = run_report(mfa_cfg).read_text()
    assert (
        "fitted over 2 `mfa align` calls from `work/test-build` on ws (Ryzen): 0 s fixed plus 26 s per audio hour"
        in text
    )
    assert "upper bound" not in text


def test_a_single_size_of_call_gives_an_upper_bound_and_never_a_bare_verdict(mfa_cfg):
    _clip_index(mfa_cfg, per_speaker=3, hours=20.0)
    _calls(mfa_cfg, (2.0, 3600.0), (2.0, 3600.0))
    text = run_report(mfa_cfg).read_text()
    assert "- alignment: upper bound of 4.2 days for the pool of 200.0 h (align's 30 h bound applied)" in text
    assert "within the gate even as an upper bound of 30 days" in text
    assert "all one size, so the fixed start cost of a call cannot be told from its cost per audio hour" in text
    _calls(mfa_cfg, (2.0, 36000.0))  # 0.2 h per hour: 41.7 days
    text = run_report(mfa_cfg).read_text()
    assert "upper bound of 41.7 days" in text
    assert "not decided against the gate by an upper bound of 30 days" in text


def test_a_fit_that_is_not_a_cost_says_so_and_not_that_the_calls_are_one_size(mfa_cfg):
    _clip_index(mfa_cfg, per_speaker=3, hours=20.0)
    _calls(mfa_cfg, (2.0, 10.0), (4.0, 100.0))  # a fixed part of -80 s and 45 s per hour
    text = run_report(mfa_cfg).read_text()
    assert "- alignment: upper bound of" in text
    assert "fit -80 s fixed plus 45 s per audio hour, which is not a cost, so the fixed start cost" in text
    assert "all one size" not in text


def test_the_pool_follows_the_languages_align_takes(mfa_cfg):
    held = dataclasses.replace(mfa_cfg, held_out={"it": "owner hold"})
    # Italian (held out) has longer clips, so it would be the largest language.
    _clip_index(held, per_speaker=3, hours=2.0, also={"it": 4.0})
    _calls(held, (1.0, 66.0), (3.0, 118.0))
    text = run_report(held).read_text()
    assert "the pool of 60.0 h (align's 30 h bound applied)" in text  # German alone: 10 speakers of 6 h
    assert "Step 6: `just dataset align --config test-build`" in text


def test_alignment_without_an_index_is_pending_even_with_a_timing_record(mfa_cfg):
    _calls(mfa_cfg, (1.0, 66.0), (3.0, 118.0))
    assert "- alignment: pending: no index to project over" in run_report(mfa_cfg).read_text()


def test_a_published_source_shows_its_state_and_its_measured_size(published):
    by_heading = sections(run_report(published).read_text())
    assert "- published: state complete, samples train 3, validation 1, test 1" in by_heading["swc"]
    assert "MB per hour of constructed audio (measured on the 4 finished tars, against" in by_heading["swc"]
    assert "pending: nothing is published" not in by_heading["ami"]


def test_a_published_set_is_verified(published):
    text = run_report(published).read_text()
    assert "- swc: state complete, samples 5" in text.split("## Published set (verify)")[1]
    assert re.search(r"^- samples per split: train \d+, validation \d+, test \d+$", text, re.M)
    assert "pending: nothing is published" not in text


def test_the_report_has_a_section_per_source_and_totals(data):
    cfg = make_build(data, as_is=True)
    text = run_report(cfg).read_text()
    assert [h for h in sections(text) if h in cfg.sources] == list(cfg.sources)
    assert "## Totals" in text
    assert "- ami: as-is only, nothing to build" in text
    assert "- swc: built 0%" in text


def test_a_run_over_some_sources_reports_only_those(data):
    cfg = make_build(data, as_is=True)
    by_heading = sections(run_report(cfg, ["ami"]).read_text())
    assert "ami" in by_heading
    assert not {"swc", "librivad"} & by_heading.keys()
    assert "- swc:" not in by_heading["Totals"]
    text = run_report(cfg, ["ami"]).read_text()
    assert "Sources: ami (of swc, ami, librivad); the totals cover these only." in text
    assert "Selected sources only (ami)" in by_heading["Totals"]
    whole = run_report(cfg).read_text()
    assert "Sources: all of the build (swc, ami, librivad)." in whole
    assert "Selected sources only" not in whole
    with pytest.raises(ValueError, match="has no source 'mls'"):
        run_report(cfg, ["mls"])


def test_a_source_without_a_plan_is_pending_while_the_others_are_reported(cfg):
    with_mls = dataclasses.replace(cfg, sources=("swc", "mls"))
    by_heading = sections(run_report(with_mls).read_text())
    assert "pending: no plan. Produced by `just dataset plan --config" in by_heading["mls"]
    assert "--source mls`" in by_heading["mls"]
    assert "- mls: no plan yet" in by_heading["Totals"]
    assert f"Projected {planned_gb(cfg):.1f} GB" in by_heading["Totals"]


def test_totals_sum_the_sources_projected_bytes(cfg):
    one = planned_gb(cfg)
    two = add_source(cfg, "mls")
    assert planned_gb(two) == pytest.approx(2 * one)
    text = run_report(two).read_text()
    assert f"Projected {planned_gb(two):.1f} GB" in text
    assert f"Projected {one:.1f} GB" not in text


def test_totals_hold_the_free_space_against_the_sum_and_not_each_source(cfg, monkeypatch):
    two = add_source(cfg, "mls")
    one = planned_gb(cfg, "swc")
    set_free(monkeypatch, (one + 50 + 1) * 1e9)  # room for one source and the margin, not for two
    by_heading = sections(run_report(two).read_text())
    assert "exceeds free space" in by_heading["Totals"]
    assert "fits." in sections(run_report(cfg).read_text())["Totals"]  # the same room is enough for one source


def test_built_hours_and_bytes_per_source_show_the_interim_mix(cfg):
    # Every row is 100 h: train 300 h in two shards of 200 and 100 h, validation and test 100 h each.
    both = add_source(add_source(cfg, "mls", 100), "swc", 100)
    for shard in SWC_SHARDS:
        finish(both, shard)
    for shard in ("mls/train/small/00001", "mls/validation/medium/00000", "mls/test/big/00000"):
        finish(both, shard)
    totals = sections(run_report(both).read_text())["Totals"]
    assert (
        "- swc: built 100% (train 300.00 of 300.00 h, 2.00 GB; validation 100.00 of 100.00 h, 1.00 GB; "
        "test 100.00 of 100.00 h, 1.00 GB)"
    ) in totals
    assert (
        "- mls: built 60% (train 100.00 of 300.00 h, 1.00 GB; validation 100.00 of 100.00 h, 1.00 GB; "
        "test 100.00 of 100.00 h, 1.00 GB)"
    ) in totals
    # Each source projects at the rate its own finished tars measured: swc 8 MB per hour and mls 10, so 4 GB and 5 GB
    # in all; mls has 200 h left to build.
    assert "Projected 9.0 GB, of which 7.0 GB is already built (7 finished shards" in totals
    assert "2.0 GB still to build" in totals


def test_a_shard_without_its_sidecar_is_not_counted_as_built(cfg):
    one = add_source(cfg, "swc", 100)
    finish(one, "swc/train/small/00000")
    (dataset_root(one) / "data/swc/train/small/00000.tar.sha256").unlink()
    assert "- swc: built 0%" in run_report(one).read_text()


def test_a_fully_built_source_reads_100_percent_although_construct_left_rows_out(cfg):
    # Every row is 100 h; swc/train/small/00000 has two rows and loses one, which construct may do up to 5% of a shard.
    one = add_source(cfg, "swc", 100)
    for shard in SWC_SHARDS:
        finish(one, shard, dropped=1 if shard == "swc/train/small/00000" else 0)
    text = run_report(one).read_text()
    assert "- swc: built 100% (train 300.00 of 300.00 h, 2.00 GB" in text
    assert "construct left out 1 row of the finished shards" in text
    assert "\n- construct left out 1 row of the finished shards (rows that failed to build)\n" in text
    assert "1 rows" not in text
    assert report._left_out(2) == "construct left out 2 rows of the finished shards"
    # The GB already built are the tars on disk: 4 GB, not planned minus left times a rate.
    assert "of which 4.0 GB is already built (4 finished shards" in text


@pytest.mark.parametrize(("built", "planned", "share"), [(299.99, 300.0, 99), (0.3, 0.1 + 0.2, 100)])
def test_the_built_share_rounds_down_and_absorbs_float_summation(built, planned, share):
    assert report._built_share(built, planned) == share


def test_fragments_with_more_rows_than_the_plan_are_called_stale_not_a_negative_count(cfg):
    one = add_source(cfg, "swc", 100)
    for shard in SWC_SHARDS:
        finish(one, shard)
    fragment = work_dir(one) / "fragments/swc/train/small/00000.parquet"
    extra = pl.DataFrame({"duration": [360000.0], "byte_offset": [0], "byte_length": [0]}, schema=_FRAGMENT)
    asyncio.run(write_parquet({fragment: pl.concat([asyncio.run(read_parquet(fragment)), extra]).lazy()}))
    text = run_report(one).read_text()
    assert "-1 row" not in text
    assert text.count("the fragments of the finished shards hold 1 row more than the plan: they are stale") == 2
    stale = "the fragments of the finished shards hold 1 row more than the plan: they are stale, delete the source's"
    assert f"\n- {stale} shards to rebuild\n" in text


def test_unpublished_sources_are_named_and_the_commands_follow_the_selection(data):
    cfg = make_build(data, as_is=True)
    construct.run_construct(cfg, workers=1)
    run_publish(cfg, ["swc"])
    block = sections(run_report(cfg, ["ami", "librivad"]).read_text())["Published set (verify)"]
    assert "pending: not published: ami, librivad." in block
    assert f"`just dataset publish --config {cfg.name} --source ami --source librivad`" in block
    assert f"`just dataset verify --config {cfg.name} --source ami --source librivad`" in block


def test_a_build_with_nothing_published_names_its_sources_and_asks_for_the_whole_build(data):
    cfg = make_build(data, as_is=True)
    block = sections(run_report(cfg).read_text())["Published set (verify)"]
    assert "pending: not published: swc, ami, librivad." in block
    assert f"`just dataset publish --config {cfg.name}`, then `just dataset verify --config {cfg.name}`" in block


def test_the_mfa_gate_projects_over_the_pools_of_every_source(cfg):
    both = dataclasses.replace(cfg, sources=("common-voice", "mls"))
    for source in both.sources:
        _clip_index(both, per_speaker=3, hours=20.0, source=source)
    _calls(both, (1.0, 66.0), (3.0, 118.0))
    text = run_report(both).read_text()
    # Each source sends 200 h under align's bound; 400 h as 80 calls of 5 h at 40 + 26 * 5 = 170 s is 13,600 s.
    assert (
        "the pool of 400.0 h (align's 30 h bound applied) as 80 calls of at most 5 h is 0.2 days, within the gate"
        in text
    )


def _verify_gives(monkeypatch, outcome) -> list:
    """`run_verify` as the report calls it raises `outcome` (a VerifyError) or returns it; the sources it was asked."""
    asked = []

    def stub(c, sources=None):
        asked.append(sources)
        if isinstance(outcome, VerifyError):
            raise outcome
        return outcome

    monkeypatch.setattr(report, "run_verify", stub)
    return asked


def _verify_block(cfg, sources=None) -> str:
    return sections(run_report(cfg, sources).read_text())["Published set (verify)"]


def test_the_verify_problems_are_grouped_by_kind_with_a_count_and_each_kind_is_cut(published, monkeypatch):
    many = [f"problem {i}" for i in range(verify._MAX_PER_KIND + 5)]
    kinds = ["swc: many"] * len(many) + ["ami: other"]
    _verify_gives(monkeypatch, VerifyError("many problems", [*many, "other"], kinds))
    block = _verify_block(published)
    assert f"- swc: many: {len(many)}\n" in block
    assert f"  - problem {verify._MAX_PER_KIND - 1}\n" in block
    assert f"  - problem {verify._MAX_PER_KIND}\n" not in block
    assert "  - ... and 5 more\n" in block
    assert "- ami: other: 1\n  - other\n" in block


NOTE = "common-voice: same ID in two languages across validation and test: 2"


def test_the_notes_are_in_the_report_of_a_verify_that_fails(published, monkeypatch):
    _verify_gives(monkeypatch, VerifyError("one problem", ["a problem"], ["swc: a kind"], [NOTE]))
    block = _verify_block(published)
    assert "- swc: a kind: 1\n  - a problem\n" in block
    assert f"- note: {NOTE}\n" in block


def test_the_common_voice_overlap_note_is_in_the_report_of_a_verify_that_passes(published, monkeypatch):
    _verify_gives(monkeypatch, VerifyReport({}, dict.fromkeys(SPLITS, 0), 0, 0, 0, [], [], [NOTE]))
    assert f"- {NOTE}\n" in _verify_block(published)


def test_a_verify_that_could_not_check_the_speakers_names_the_sources(published, monkeypatch):
    checked = VerifyReport({}, dict.fromkeys(SPLITS, 0), 0, 0, 0, [], [], [])
    _verify_gives(monkeypatch, checked)
    assert "Speaker disjointness" not in _verify_block(published)
    _verify_gives(monkeypatch, dataclasses.replace(checked, speakers_unchecked=["swc", "ami"]))
    assert "Speaker disjointness not checkable (no speaker IDs): swc, ami" in _verify_block(published).splitlines()


@pytest.mark.parametrize(
    ("error", "shown"),
    [
        (VerifyError("2 problems in /x:\nfirst\nsecond", ["first", "second"]), ["- first", "- second"]),
        (VerifyError("no manifest: run publish first"), ["- no manifest: run publish first"]),
    ],
)
def test_a_failed_verify_lists_its_problems(published, monkeypatch, error, shown):
    asked = _verify_gives(monkeypatch, error)
    block = _verify_block(published, ["swc"])
    assert asked == [["swc"]]
    assert "**verify failed**" in block
    assert all(line in block for line in shown)
