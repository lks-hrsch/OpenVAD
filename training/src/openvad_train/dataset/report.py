# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Stage `report`: the Markdown the owner reads at the checkpoint before any full-scale run (spec, "Delivery order").

Written to `work/<config>/report.md`, one section per source and a totals section, from what the other stages left
behind: each source's plan, the fragments and tars of `construct` (built hours and bytes, so a source that is not
published still shows its progress), its publish manifest, the align outputs and hand-check report, and the timing
records of `construct` and `align`. The totals sum the sources against the share's free space and project the MFA
gate over the summed pools. An input that does not exist yet prints `pending:` with the command or person that
produces it; the report never fails for want of one, and a figure is either measured or pending, never inferred.

The quality bar and the MFA figures of a source come from the build's own work dir (`work/openvad-<name>`) and are
pending until it has an align manifest or a timing record for the source. The hand check is the build's own: every
hand-labelled clip of the store scored against the build's words tables (`handcheck-score`), pending until the owner
has labelled the clips and the score has run.
"""

import argparse
import asyncio
import inspect
import json
import math
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl

from openvad_train.dataset import align, construct, mix, packet_loss
from openvad_train.dataset.config import (
    ALIGN_SPEAKER_CAP_HOURS,
    CONFIGS,
    FULL,
    OWNER_BAR,
    BuildConfig,
    QualityBar,
    add_source_argument,
    dataset_root,
    resolve_sources,
    work_dir,
)
from openvad_train.dataset.construct import _SPACE_MARGIN_BYTES, _is_finished
from openvad_train.dataset.handcheck import (
    bar_figures,
    drift_line,
    handcheck_dir,
    pool_hours,
)
from openvad_train.dataset.index import SOURCES
from openvad_train.dataset.mix import MIN_WORD_DBFS, TRANSIENT_KINDS
from openvad_train.dataset.narrowband import _P_ALAW
from openvad_train.dataset.noise import _WHAM_SPLITS, fit_lpc
from openvad_train.dataset.parquet_io import read_parquet, read_parquets
from openvad_train.dataset.plan import MIN_CLIP_N
from openvad_train.dataset.publish import SPLITS
from openvad_train.dataset.schema import Clip
from openvad_train.dataset.verify import VerifyError, listing, run_verify
from openvad_train.raw import read_manifest, write_text_atomic
from openvad_train.sources.callhome import adapter as callhome
from openvad_train.sources.swc.adapter import SWC_MAX_LABELLED_GAP_MS, SWC_MAX_WORD_MS


# The throughput gate of the spec: alignment alone for the full run.
MFA_GATE_DAYS = 30.0


def _bar_in_force(cfg: BuildConfig) -> tuple[QualityBar, bool]:
    """The bar a report judges by and whether it is only a proposal: the build's own when it has one (the full
    configuration), else the owner's bar `OWNER_BAR` (the slice).
    """
    return (OWNER_BAR, True) if cfg.quality_bar is None else (cfg.quality_bar, False)


def _placeholders(cfg: BuildConfig) -> dict[str, tuple[str, str]]:
    """Every placeholder, proposal and owner ruling the report lists, as key to (value, one-line reason); the reason
    says which. A value is read from where it lives; where it lives only in the spec, the reason says so.
    """
    shares = ", ".join(f"{c} {s:.3f}" for c, s in cfg.condition_shares.items())
    spec = "lives only in the spec, Proposals to check"
    bar, proposed = _bar_in_force(cfg)
    return {
        # Proposals to check, items 1 to 16.
        "condition_shares": (shares, "item 1: the 70% after clean and competing talker split evenly over 9 categories"),
        "wham_tt_city_test": (
            f"WHAM! {_WHAM_SPLITS['test']} is City in the test split",
            "item 2: `tt` as test City noise is proposed in ADR 0018, and it never trains (noise.py)",
        ),
        # Item 3, which names the stored codec shares, p_narrow and every chain probability.
        "codec_shares": (str(cfg.codec_shares), "item 3: a placeholder until the gateway log query"),
        "p_narrow": (str(cfg.p_narrow), "item 3: a placeholder, the share of wide samples narrowed at train time"),
        "room_p": (str(cfg.room_p), "item 3: a placeholder chain probability"),
        "handset_p": (str(cfg.handset_p), "item 3: a placeholder chain probability"),
        "agc_p": (str(cfg.agc_p), "item 3: a placeholder chain probability"),
        "clip_p": (str(cfg.clip_p), "item 3: a placeholder chain probability"),
        "suppression_p": (str(cfg.suppression_p), "item 3: a placeholder chain probability"),
        "transient_p": (str(cfg.transient_p), "item 3: a placeholder chain probability"),
        "p_alaw": (str(_P_ALAW), "ADR 0021: a placeholder until the gateway log query has run"),
        "p_lossless": (
            str(packet_loss._P_LOSSLESS),
            "ADR 0021: the share of samples without packet loss at train time, after Skype and video measurements",
        ),
        "loss_rates": (
            ", ".join(f"{r:.0%}: {s}" for r, s in zip(packet_loss._RATES, packet_loss._RATE_SHARES, strict=True)),
            "ADR 0021: a design choice with the shares of the lossy samples (owner, 2026-12-22)",
        ),
        "loss_bursts": (
            ", ".join(f"{r:.0%}: {short} or {long}" for r, (short, long) in packet_loss._bursts().items()),
            "ADR 0021: mean bursts in packets, fitted to the 2022 PLC Challenge training traces (packet_loss_fit.py)",
        ),
        "p_short_burst": (
            str(packet_loss._P_SHORT_BURST),
            "ADR 0021: a placeholder, the share of lossy samples with short bursts; no measurement was found",
        ),
        "callhome_16khz": (
            f"16 kHz file, band {callhome.BAND}",
            "item 4: CallHome stays at 16 kHz with its 8 kHz content (sources/callhome/adapter.py)",
        ),
        "baseline_snr_wada_only": (
            mix.wada_snr.__name__,
            "item 5: the Common Voice baseline uses WADA-SNR alone (owner, 2026-12-01; mix.py)",
        ),
        "dtx_cng_deferred": (
            "deferred",
            f"item 6: DTX and CNG wait for per-frame flags unverified through ffmpeg; {spec}",
        ),
        "reserved_speakers": (
            f"{cfg.reserved_share} reserved, {cfg.babble_min_speakers} speakers to borrow",
            "item 7: the reserved share and the speaker threshold for borrowing babble from other languages",
        ),
        "transient_kinds": (
            ", ".join(TRANSIENT_KINDS),
            "item 8: typing and handling noise are left out (docs/project/spec/dataset-construction.md"
            "#acoustic-mix-augmented-sources), so only these kinds remain (mix.py)",
        ),
        "babble_talkers": (
            f"{cfg.babble_talkers} talkers, LPC order {inspect.signature(fit_lpc).parameters['order'].default}",
            "item 9: babble and SSN follow the LibriVAD paper, arXiv 2512.17281 (config.py, noise.py)",
        ),
        "scafe_downsampled": (
            "48 kHz-only scenes downsampled to 16 kHz with ffmpeg",
            "item 10: SCAFE exists only at 48 kHz, so it is downsampled and Street has three scenes"
            " (sources/demand/fetch.py)",
        ),
        "large_prefix_comparison": (
            "pending",
            f"item 11: compare a shorter rank prefix of Big with the full one before headline results; {spec}",
        ),
        "wada_snr_informational": ("informational", f"item 12: WADA-SNR saturates; correction at most 0.11 dB; {spec}"),
        "swc_gap_masking": (
            f"gap {SWC_MAX_LABELLED_GAP_MS} ms, word {SWC_MAX_WORD_MS} ms",
            "item 13: SWC masks an inner gap and a word over these lengths (sources/swc/adapter.py)",
        ),
        "silent_word_floor": (
            f"{MIN_WORD_DBFS} dBFS",
            "item 14: a clip with less RMS over the word union, or a talker span, fails (mix.py)",
        ),
        "swc_alignment_quality": ("open", f"item 15: whether SWC needs a per-article quality bar like MFA's; {spec}"),
        "padding_and_chunks": (
            f"dither {cfg.dither_dbfs[0]} to {cfg.dither_dbfs[1]} dBFS, chunks of at most {cfg.max_chunk_speech_s} s "
            f"speech padded to {cfg.chunk_total_s[0]} to {cfg.chunk_total_s[1]} s",
            "item 16: clean padding is Gaussian dither, and MLS and SWC are cut at word gaps longer than G "
            "(config.py, cutting.py)",
        ),
        # The bar is the owner's where the configuration sets one, else a provisional proposal.
        "bar_max_failure_rate": (
            str(bar.max_failure_rate),
            "provisional: the configuration sets no bar, so this is the owner's bar (`OWNER_BAR`)"
            if proposed
            else "set by the owner (2026-11-27) in the configuration's quality bar",
        ),
        # Owner ruling.
        "competing_tir_coverage": (
            f"TIR {cfg.competing_tir_db} dB, coverage {cfg.competing_coverage}",
            "owner, 2026-11-10: TIR is measured over the covered samples, coverage over the whole sample",
        ),
    }


PLACEHOLDER_KEYS = tuple(_placeholders(FULL))


def _choice(cfg: BuildConfig) -> str:
    """The `--config` choice that names `cfg`, for the commands the report prints."""
    return next((key for key, known in CONFIGS.items() if known.name == cfg.name), cfg.name)


def _pending(what: str, producer: str) -> str:
    return f"pending: {what}. Produced by {producer}."


def _read(path: Path, columns: list[str]) -> pl.DataFrame:
    return asyncio.run(read_parquet(path, columns))


def _free_bytes(path: Path) -> int:
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def _runs(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["runs"] if path.is_file() else []


# ---------------------------------------------------------------------------------------------------- plan and built


class _Figures(NamedTuple):
    """What one source's plan holds and what `construct` has produced of it, so a source that is not published still
    shows its progress. Built is shard-based: the planned hours of the shards that are finished (fragment, tar and
    sidecar), so a fully built source reads 100% although `construct` may leave out up to 5% of a shard's rows (these
    are counted in `dropped`, from the fragments). Built bytes are the tars on disk.
    """

    manifest: dict
    plan: pl.DataFrame
    rate: float  # MB per audio hour: the finished tars if any, else the config's
    rate_note: str
    planned: dict[str, float]  # augmented hours per split
    built: dict[str, float]  # planned hours of the finished shards per split
    built_bytes: dict[str, int]  # bytes of the finished tars per split
    finished: int
    dropped: int  # rows of the finished shards that `construct` left out, planned minus in the fragments
    left_hours: float  # augmented hours in the shards not finished


def _figures(cfg: BuildConfig, source: str) -> _Figures | None:
    plan_dir = work_dir(cfg) / "plan"
    manifest_path, plan_path = plan_dir / f"{source}.manifest.json", plan_dir / f"{source}.parquet"
    if not (manifest_path.is_file() and plan_path.is_file()):
        return None
    plan = _read(plan_path, ["split", "condition", "duration", "treatment", "shard"])
    augmented = plan.filter(pl.col("treatment") == "augmented")
    data, fragments = dataset_root(cfg) / "data", work_dir(cfg) / "fragments"
    shards = augmented["shard"].unique().sort().to_list()
    done = [s for s in shards if _is_finished(data / f"{s}.tar", fragments / f"{s}.parquet")]
    built: dict[str, float] = dict.fromkeys(SPLITS, 0.0)
    built_bytes: dict[str, int] = dict.fromkeys(SPLITS, 0)
    finished = pl.col("shard").is_in(pl.Series(done, dtype=pl.String).implode())
    for shard in done:
        split = shard.split("/")[1]  # shards are `<source>/<split>/<tier>/<n>`
        built_bytes[split] += (data / f"{shard}.tar").stat().st_size
    finished_rows = augmented.filter(finished)
    for split, hours in finished_rows.group_by("split").agg(pl.col("duration").sum() / 3600).iter_rows():
        built[split] = hours
    frames = asyncio.run(read_parquets([fragments / f"{s}.parquet" for s in done], ["duration"]))
    dropped = finished_rows.height - sum(f.height for f in frames)
    planned = {s: float(augmented.filter(pl.col("split") == s)["duration"].sum()) / 3600 for s in SPLITS}
    left = augmented.filter(~finished)
    if hours := sum(built.values()):
        rate = sum(built_bytes.values()) / 1e6 / hours
        note = f"measured on the {len(done)} finished tars, against {cfg.flac_mb_per_hour} in the config"
    else:
        rate, note = cfg.flac_mb_per_hour, "the config figure, measured on the slice"
    return _Figures(
        json.loads(manifest_path.read_text(encoding="utf-8")),
        plan,
        rate,
        note,
        planned,
        built,
        built_bytes,
        len(done),
        dropped,
        float(left["duration"].sum()) / 3600,
    )


def _plan_lines(f: _Figures) -> list[str]:
    m = f.manifest
    table = (
        f.plan.group_by("split", "condition")
        .agg(
            samples=pl.len(),
            hours=pl.col("duration").sum() / 3600,
            stored_hours=pl.col("duration").filter(pl.col("treatment") == "augmented").sum() / 3600,
        )
        .sort("split", "condition")
    )
    lines = [
        (
            f"- plan_version: {m.get('plan_version')}, global_seed: {m.get('global_seed')}, "
            f"max_samples: {m.get('max_samples')}"
        ),
        (
            f"- stored size at {f.rate:.1f} MB per hour of constructed audio ({f.rate_note}); the GB column counts "
            "`augmented` rows only, because as-is sources store nothing"
            if any(f.planned.values())
            else "- as-is rows only: nothing is stored, so there is no size to project"
        ),
        "",
        "| split | condition | samples | hours | GB |",
        "| :-- | :-- | --: | --: | --: |",
        *(
            f"| {r['split']} | {r['condition']} | {r['samples']} | {r['hours']:.2f} "
            f"| {r['stored_hours'] * f.rate * 1e6 / 1e9:.2f} |"
            for r in table.iter_rows(named=True)
        ),
    ]
    if any(f.planned.values()):
        lines += [
            "",
            "| split | planned h | built h (finished shards) | built | built GB |",
            "| :-- | --: | --: | --: | --: |",
            *(
                f"| {s} | {f.planned[s]:.2f} | {f.built[s]:.2f} | {_built_share(f.built[s], f.planned[s])}% "
                f"| {f.built_bytes[s] / 1e9:.2f} |"
                for s in SPLITS
                if f.planned[s]
            ),
        ]
        if f.dropped:
            lines += ["", f"- {_left_out(f.dropped)}" + (" (rows that failed to build)" if f.dropped > 0 else "")]
    return lines


def _held_out_lines(f: _Figures) -> list[str]:
    """The languages the plan left out of the source as an owner hold, with the reason and how many clips that was;
    nothing for a source that lost no clip to it (each plan manifest carries the holds of its own source,
    `BuildConfig.held_for`, as-is sources too).
    """
    held, clips = f.manifest.get("held_out_languages"), f.manifest.get("held_out_language")
    if not held or not clips:
        return []
    named = "; ".join(f"{lang} ({why})" for lang, why in sorted(held.items()))
    note = f.manifest.get("held_out_note")
    return ["", f"- held out ({clips} clips left out of the plan): {named}"] + (
        [f"  Note: {note}, as babble, SSN and competing talkers for other languages."] if note else []
    )


def _short_clips_lines(f: _Figures) -> list[str]:
    """The clips the plan left out for being under `MIN_CLIP_N` samples at 16 kHz, a reason of their own; nothing for
    a source that lost none.
    """
    n = f.manifest.get("short_clips", 0)
    return [] if not n else ["", f"- too short ({n} clips under {MIN_CLIP_N} samples at 16 kHz left out of the plan)"]


def _rows(n: int) -> str:
    return f"{n} row" + ("" if n == 1 else "s")


def _left_out(dropped: int) -> str:
    """What the rows of the finished shards, planned minus in their fragments, say. A negative count is not rows
    `construct` left out: the fragments hold more than the plan, so they are from another plan, which `construct`
    refuses (`PlanMismatch`) until the source's shards are deleted.
    """
    if dropped < 0:
        return (
            f"the fragments of the finished shards hold {_rows(-dropped)} more than the plan: they are stale, delete "
            "the source's shards to rebuild"
        )
    return f"construct left out {_rows(dropped)} of the finished shards"


def _built_share(built: float, planned: float) -> int:
    """Whole percent, rounded down so that only a finished source reads 100; the epsilon absorbs float summation."""
    return math.floor(100 * built / planned + 1e-6)


def _built_line(source: str, f: _Figures | None) -> str:
    if f is None:
        return f"- {source}: no plan yet"
    if not any(f.planned.values()):
        return f"- {source}: as-is only, nothing to build"
    parts = "; ".join(
        f"{s} {f.built[s]:.2f} of {f.planned[s]:.2f} h, {f.built_bytes[s] / 1e9:.2f} GB" for s in SPLITS if f.planned[s]
    )
    left_out = f"; {_left_out(f.dropped)}" if f.dropped else ""
    return f"- {source}: built {_built_share(sum(f.built.values()), sum(f.planned.values()))}% ({parts}{left_out})"


def _space_lines(cfg: BuildConfig, figures: dict[str, _Figures]) -> list[str]:
    """The sums over the sources against the share's free space, which all of them use."""
    total = sum(sum(f.planned.values()) * f.rate * 1e6 for f in figures.values())
    left = sum(f.left_hours * f.rate * 1e6 for f in figures.values())
    built = sum(sum(f.built_bytes.values()) for f in figures.values())
    done = sum(f.finished for f in figures.values())
    free = _free_bytes(dataset_root(cfg))
    return [
        f"Projected {total / 1e9:.1f} GB, of which {built / 1e9:.1f} GB is already built ({done} "
        f"finished shards, and free space has lost it); {left / 1e9:.1f} GB still to build plus the "
        f"{_SPACE_MARGIN_BYTES / 1e9:.0f} GB margin against {free / 1e9:.1f} GB free: "
        + (
            f"**exceeds free space** by {(left + _SPACE_MARGIN_BYTES - free) / 1e9:.1f} GB."
            if left + _SPACE_MARGIN_BYTES > free
            else "fits."
        )
    ]


def _published(cfg: BuildConfig, source: str) -> str:
    path = dataset_root(cfg) / "manifests" / f"{source}.json"
    if not path.is_file():
        choice = _choice(cfg)
        return _pending(
            "nothing is published",
            f"`just dataset publish --config {choice} --source {source}`, then "
            f"`just dataset verify --config {choice} --source {source}`",
        )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    samples = ", ".join(f"{split} {manifest.get('samples', {}).get(split, 0)}" for split in SPLITS)
    return f"state {manifest.get('state')}, samples {samples}"


# ---------------------------------------------------------------------------------------------------- verify


def _verify(cfg: BuildConfig, names: Sequence[str], sources: Sequence[str] | None) -> list[str]:
    """`run_verify` over the published sources among `names`; with no selection (`sources` None) it also checks the
    shared manifest and README.
    """
    root = dataset_root(cfg)
    published = [n for n in names if (root / "manifests" / f"{n}.json").is_file()]
    if not published:
        flags = "" if sources is None else "".join(f" --source {n}" for n in names)
        choice = _choice(cfg)
        return [
            _pending(
                f"not published: {', '.join(names)}",
                f"`just dataset publish --config {choice}{flags}`, then `just dataset verify --config {choice}{flags}`",
            )
        ]
    try:
        report = run_verify(cfg, None if sources is None else published)
    except VerifyError as e:
        # A refusal before any check is one problem, its message, in a kind of its own.
        return [
            "**verify failed**",
            "",
            *(line for head, shown in listing(e.groups) for line in (f"- {head}", *(f"  - {p}" for p in shown))),
            *(f"- note: {n}" for n in e.notes),
        ]
    samples = {s: sum(g["samples"] for g in report.groups if g["source"] == s) for s in report.state}
    lines = [
        *(f"- {s}: state {state}, samples {samples[s]}" for s, state in report.state.items()),
        f"- samples per split: {', '.join(f'{split} {report.samples[split]}' for split in SPLITS)}",
        f"- {report.tars_hashed} tars hashed, {report.constructed_decoded} constructed and "
        f"{report.as_is_decoded} as-is rows decoded (verify re-decodes every constructed row, so it costs as much as "
        "its own run)",
        "",
        "| source | split | samples | speech ratio | labels | condition shares |",
        "| :-- | :-- | --: | --: | --: | :-- |",
    ]
    for g in report.groups:
        shares = ", ".join(f"{c} {s:.2f}" for c, s in g["condition_shares"].items())
        lines.append(
            f"| {g['source']} | {g['split']} | {g['samples']} | {g['speech_ratio']:.3f} "
            f"| {g['label_speech_ratio']:.3f} | {shares} |"
        )
    if report.speakers_unchecked:
        lines.append(f"\nSpeaker disjointness not checkable (no speaker IDs): {', '.join(report.speakers_unchecked)}")
    if report.notes:
        lines += ["", "Found, and not a problem:", "", *(f"- {n}" for n in report.notes)]
    return lines


# ---------------------------------------------------------------------------------------------------- quality bar


def _num(value: float | None, spec: str) -> str:
    """`n/a` for the share `handcheck` leaves None when nothing is there to divide."""
    return "n/a" if value is None else format(value, spec)


def _pool_hours(base: Path, source: str) -> dict[str, float]:
    """Train hours of the index per language, reserved speakers left out (shown, judged by nothing)."""
    path = base / "index" / f"{source}.parquet"
    if not path.is_file():
        return {}
    return pool_hours(_read(path, ["language", "split", "reserved", "duration_s"]))


class _Bar(NamedTuple):
    lines: list[str]
    judged: bool  # False without an align manifest


def _quality_bar(cfg: BuildConfig, source: str, f: _Figures | None) -> _Bar:
    """The per-language table of one MFA source, from the `align` manifest in the build's words tables, and the plan's
    own record of which languages it dropped.
    """
    base = work_dir(cfg)
    manifest = read_manifest(base / "words" / source)
    if not (manifest and "languages" in manifest):
        pending = _pending("no align table", f"`just dataset align --config {_choice(cfg)} --source {source}`")
        return _Bar([pending], False)
    pool = _pool_hours(base, source)
    bar, proposed = _bar_in_force(cfg)
    lines = [
        f"Read from `work/{base.name}`. {'Provisional bar' if proposed else 'Quality bar of the build'}: failure at "
        f"most {_num(bar.max_failure_rate, '.0%')} of the clips sent to MFA; the fixed-rule drops are shown, "
        "not judged (owner, 2026-11-21).",
        "",
        "| language | sent | failure rate | fixed-rule drops | pool h | verdict |",
        "| :-- | --: | --: | --: | --: | :-- |",
    ]
    for language, s in sorted(manifest["languages"].items()):
        figures = bar_figures(s)
        calibration = s["calibration"] or {}
        if figures.calibrated:
            sent_cell = str(figures.sent)
        else:
            sent_cell = (
                f"{figures.sent} (calibration run; {calibration.get('passing_fixed_rules', 0)} passed the fixed rules)"
            )
        passed = figures.calibrated and bar.passes(figures.failure_rate)
        hours = pool.get(language)
        verdict = "keep" if passed else "drop"
        note = "" if figures.calibrated else " (did not calibrate)"
        lines.append(
            f"| {language} | {sent_cell} | {figures.failure_rate:.1%} | {figures.drop_share:.1%} "
            f"| {'unknown' if hours is None else f'{hours:.1f}'} | {verdict}{note} |"
        )
    return _Bar([*lines, "", _plan_rule(f)], True)


def _plan_rule(f: _Figures | None) -> str:
    """What the plan did with the bar: its manifest records the thresholds and the languages it left out."""
    if f is None:
        return "Failure rule in the plan: pending, no plan."
    m = f.manifest
    if m.get("failure_rule") != "applied":
        return f"Failure rule in the plan: {m.get('failure_rule', 'not recorded')}."
    bar = m.get("quality_bar") or {}
    return (
        "Failure rule in the plan: applied with the bar "
        f"(failure rate at most {_num(bar.get('max_failure_rate'), '.0%')}); dropped: "
        f"{', '.join(m.get('failed_languages', [])) or 'none'}; did not calibrate: "
        f"{', '.join(m.get('uncalibrated_languages', [])) or 'none'}."
    )


def _hand_check(cfg: BuildConfig) -> list[str]:
    """The score of the hand-labelled clips against the build's words tables from `report.json` of
    `handcheck_dir(cfg)`, or what is pending. The span of the clips drawn for the build comes from its `key.json`.
    """
    where, config = handcheck_dir(cfg), _choice(cfg)
    producer = f"the owner labelling the clips in Praat, then `just dataset handcheck-score --config {config}`"
    key = where / "key.json"
    names = sorted(json.loads(key.read_text(encoding="utf-8"))["files"]) if key.is_file() else []
    path = where / "report.json"
    if not path.is_file():
        span = f" ({len(names)} clips, {names[0]} to {names[-1]})" if names else ""
        return [_pending(f"the owner has not labelled the hand-check clips{span}", producer)]
    report = json.loads(path.read_text(encoding="utf-8"))
    left_out = report.get("left_out", {})
    unscored = f"{sum(left_out.values())} clips" + (
        f" ({', '.join(f'{lang} {n}' for lang, n in sorted(left_out.items()))})" if left_out else ""
    )
    if not report["clips"]:
        if not left_out:
            return [_pending(f"all {report['empty_textgrids']} hand-check TextGrids are still empty", producer)]
        parts = ([f"{report['empty_textgrids']} TextGrids are still empty"] if report["empty_textgrids"] else []) + [
            f"{unscored} are not in the words tables of this build"
        ]
        return [_pending(f"no hand-check clip is scored: {' and '.join(parts)}", producer)]
    lines = [
        f"- {report['clips']} clips scored, {report['empty_textgrids']} still empty; gap {report['gap_ms']} ms",
        f"- unscored, not in the words tables of this build: {unscored}",
        *([f"- {line}"] if (line := drift_line(report.get("drift"))) else []),
        "",
        "| scope | clips | frame agreement | onsets within 20 / 50 ms | offsets within 20 / 50 ms |",
        "| :-- | --: | --: | :-- | :-- |",
    ]
    for scope, r in (("all", report), *sorted(report["per_language"].items())):
        within = [
            f"{_num(r[k]['within_20_ms'], '.2f')} / {_num(r[k]['within_50_ms'], '.2f')}" for k in ("onsets", "offsets")
        ]
        lines.append(f"| {scope} | {r['clips']} | {_num(r['frame_agreement'], '.3f')} | {within[0]} | {within[1]} |")
    return lines


# ---------------------------------------------------------------------------------------------------- throughput


def _rate(runs: list[dict]) -> float | None:
    """Audio hours per wall-clock hour over every recorded run, or None without a run."""
    wall = sum(r["wall_s"] for r in runs)
    return sum(r["audio_hours"] for r in runs) / (wall / 3600) if wall > 0 else None


def _construction(runs: list[dict], hours: float | None, command: str, plan_command: str) -> str:
    """The measured rate of `runs` and the days `hours` of augmented audio take at it; None hours: no plan."""
    if (rate := _rate(runs)) is None:
        return _pending("no construct run has recorded its time", command)
    if hours is None:
        return _pending("no plan to project over", plan_command)
    workers = sorted({r["workers"] for r in runs})
    return (
        f"{rate:.1f} audio h per wall-clock hour measured over {len(runs)} run(s) with {workers} workers; the plan's "
        f"{hours:.1f} augmented h is {hours / rate / 24:.2f} days"
    )


# The pool is what `align` sends to MFA, which is bounded by its own cap and not by the build's speaker cap.
_ALIGN_BOUND = f"align's {ALIGN_SPEAKER_CAP_HOURS:g} h bound applied"


def _mfa_pool(cfg: BuildConfig, names: Sequence[str]) -> float | str:
    """The hours of the pool of the MFA sources among `names` of the build's index, counted with `align`'s own
    selection (no held-out language); else the command that is missing.
    """
    hours = 0.0
    for name in (n for n in names if SOURCES[n].MFA_ALIGNED):
        path = work_dir(cfg) / "index" / f"{name}.parquet"
        if not path.is_file():
            return f"`just dataset index --config {_choice(cfg)}`"
        kept = align.aligned_languages(cfg, name, _read(path, ["language"])["language"].unique())
        # The common-voice index has about 13M clips, which `align._read_index` would hold as `Clip`s next to the MFA
        # runs: read the four columns the pool uses, the clips `align` takes (`_is_aligned`) only, a language at a time.
        index = asyncio.run(
            read_parquet(
                path,
                ["clip_id", "language", "speaker", "duration_s"],
                where=pl.col("language").is_in(sorted(kept)) & ~pl.col("reserved") & pl.col("transcript").is_not_null(),
            )
        )
        for language in sorted(kept):
            # The fields the pool does not use are placeholders; a transcript only has to be there.
            group = [
                Clip(
                    clip_id=r["clip_id"],
                    source=name,
                    language=language,
                    speaker=r["speaker"],
                    split="train",
                    path="",
                    offset_s=0.0,
                    duration_s=r["duration_s"],
                    licence="",
                    transcript="",
                )
                for r in index.filter(pl.col("language") == language).iter_rows(named=True)
            ]
            hours += sum(c.duration_s for c in align.first_round(align.speaker_groups(group))) / 3600
    return hours


def _align_command(cfg: BuildConfig, source: str | None = None) -> str:
    """What to run for the align figure."""
    return f"`just dataset align --config {_choice(cfg)}" + (f" --source {source}`" if source else "`")


def _fit(calls: list[dict]) -> tuple[float, float] | None:
    """(fixed s, s per audio hour) by least squares over the calls, or None if the calls are all one size. The fit
    may not be a cost (a negative fixed part or a non-positive slope): `_alignment` rejects it.
    """
    hours = np.array([c["audio_hours"] for c in calls])
    if np.ptp(hours) < 1e-9:
        return None
    per_hour, fixed = np.polyfit(hours, [c["wall_s"] for c in calls], 1)
    return float(fixed), float(per_hour)


def _source_alignment(cfg: BuildConfig, source: str) -> str:
    calls = [c for r in _runs(align.timing_path(cfg, source)) for c in r.get("calls", [])]
    if not calls:
        return _pending("no align run has recorded its calls", _align_command(cfg, source))
    hours, wall = sum(c["audio_hours"] for c in calls), sum(c["wall_s"] for c in calls)
    return (
        f"{len(calls)} `mfa align` call(s) from `work/{work_dir(cfg).name}` took {wall / 3600:.1f} h for "
        f"{hours:.1f} audio h, {hours / (wall / 3600):.1f} audio h per wall-clock hour"
    )


def _alignment(cfg: BuildConfig, names: Sequence[str]) -> str:
    """The MFA gate: the cost of a call fitted over every call of the selected sources, projected over their summed
    pools.
    """
    mfa = [n for n in names if SOURCES[n].MFA_ALIGNED]
    if not mfa:
        return "not applicable, no source of this build is aligned by MFA"
    runs = [r for n in mfa for r in _runs(align.timing_path(cfg, n))]
    calls = [c for r in runs for c in r.get("calls", [])]
    pool = _mfa_pool(cfg, mfa)
    if not calls:
        return _pending("no align run has recorded its calls", _align_command(cfg))
    if isinstance(pool, str):
        return _pending("no index to project over", pool)
    machines = sorted({f"{r['machine']['host']} ({r['machine']['cpu']})" for r in runs})
    origin = f"from `work/{work_dir(cfg).name}` on {', '.join(machines)}"
    batch = align.BATCH_HOURS
    fit = _fit(calls)
    if fit and fit[0] >= 0 and fit[1] > 0:
        fixed, per_hour = fit
        full, rest = divmod(pool, batch)
        seconds = full * (fixed + per_hour * batch) + ((fixed + per_hour * rest) if rest > 1e-9 else 0.0)
        days = seconds / 86400
        return (
            f"fitted over {len(calls)} `mfa align` calls {origin}: {fixed:.0f} s fixed plus {per_hour:.0f} s per audio "
            f"hour; the pool of {pool:.1f} h ({_ALIGN_BOUND}) as {int(full) + (rest > 1e-9)} calls of at "
            f"most {batch:g} h is {days:.1f} days, {'within' if days <= MFA_GATE_DAYS else 'over'} the gate of "
            f"{MFA_GATE_DAYS:.0f} days. Step 6: {_align_command(cfg)}"
        )
    why = (
        "are all one size"
        if fit is None
        else f"fit {fit[0]:.0f} s fixed plus {fit[1]:.0f} s per audio hour, which is not a cost"
    )
    largest = max(calls, key=lambda c: c["audio_hours"])
    rate = largest["audio_hours"] / (largest["wall_s"] / 3600)
    days = pool / rate / 24
    verdict = (
        "within the gate even as an upper bound"
        if days <= MFA_GATE_DAYS
        else "not decided against the gate by an upper bound"
    )
    return (
        f"upper bound of {days:.1f} days for the pool of {pool:.1f} h ({_ALIGN_BOUND}), {verdict} of "
        f"{MFA_GATE_DAYS:.0f} days: {len(calls)} `mfa align` call(s) {origin} {why}, so the fixed start cost of a "
        f"call cannot be told from its cost per audio hour, and the largest call's {rate:.1f} audio h per "
        f"wall-clock hour includes it. Step 6: {_align_command(cfg)}"
    )


# ---------------------------------------------------------------------------------------------------- the stage


def _section(cfg: BuildConfig, source: str, f: _Figures | None, bar: _Bar | None) -> list[str]:
    """One source: its plan and built figures, throughput, publication and, for an MFA source, the quality bar."""
    choice = _choice(cfg)
    flag = f"--config {choice} --source {source}"
    lines = ["", f"## {source}", ""]
    if f is None:
        lines.append(_pending("no plan", f"`just dataset plan {flag}`"))
    else:
        lines += _plan_lines(f)
        lines += _held_out_lines(f)
        lines += _short_clips_lines(f)
    hours = None if f is None else sum(f.planned.values())
    construction = (
        "not applicable, the source is as-is and nothing is built"
        if hours == 0
        else _construction(
            _runs(construct.timing_path(cfg, source)),
            hours,
            f"`just dataset construct {flag}`",
            f"`just dataset plan {flag}`",
        )
    )
    lines += ["", f"- construction: {construction}"]
    if bar is not None:
        lines.append(f"- alignment: {_source_alignment(cfg, source)}")
    lines.append(f"- published: {_published(cfg, source)}")
    if bar is not None:
        lines += ["", "### Quality bar", "", *bar.lines]
    return lines


def _totals(
    cfg: BuildConfig, names: tuple[str, ...], figures: dict[str, _Figures | None], bars: dict[str, _Bar]
) -> list[str]:
    """The sums over the selected sources: size against free space, the built mix, throughput and the MFA gate."""
    planned = {n: f for n, f in figures.items() if f is not None}
    choice = _choice(cfg)
    space = _space_lines(cfg, planned) if planned else [_pending("no plan", f"`just dataset plan --config {choice}`")]
    construction = _construction(
        [r for n in names for r in _runs(construct.timing_path(cfg, n))],
        sum(sum(f.planned.values()) for f in planned.values()) if planned else None,
        f"`just dataset construct --config {choice}`",
        f"`just dataset plan --config {choice}`",
    )
    # What the plans dropped, not what the current align manifest would drop: a plan keeps its own record.
    dropped = [f"{n} {lang}" for n, f in planned.items() for lang in f.manifest.get("failed_languages", [])]
    unplanned = [n for n in bars if n not in planned]
    unjudged = [n for n, b in bars.items() if not b.judged]
    return [
        "",
        "## Totals",
        "",
        *(
            [f"Selected sources only ({', '.join(names)}): the sums leave out the rest of the build.", ""]
            if names != cfg.sources
            else []
        ),
        "### Projected size and free space",
        "",
        *space,
        "",
        "### Built so far",
        "",
        "Finished shards (fragment and tar on the share) against the plan, per source and split: each dataset keeps "
        "what it reached when the share fills.",
        "",
        *(_built_line(n, figures[n]) for n in names),
        "",
        "### Throughput",
        "",
        f"- construction: {construction}",
        f"- alignment: {_alignment(cfg, names)}",
        "",
        "### Dropped languages",
        "",
        f"Dropped by the failure rule: {', '.join(dropped) or 'none'}.",
        *([f"No plan to read it from: {', '.join(unplanned)}."] if unplanned else []),
        *([f"No align table to judge: {', '.join(unjudged)}."] if unjudged else []),
    ]


def _selection(cfg: BuildConfig, names: Sequence[str]) -> str:
    """The sources this report covers, so that a subset that overwrites `report.md` says so."""
    if tuple(names) == cfg.sources:
        return f"Sources: all of the build ({', '.join(names)})."
    return f"Sources: {', '.join(names)} (of {', '.join(cfg.sources)}); the totals cover these only."


def run_report(cfg: BuildConfig, sources: Sequence[str] | None = None) -> Path:
    """Write `work/<name>/report.md`, one section per source of `sources` (default: every source of `cfg`) and the
    totals over them, and return its path.
    """
    names = resolve_sources(cfg, sources)
    figures = {n: _figures(cfg, n) for n in names}
    bars = {n: _quality_bar(cfg, n, figures[n]) for n in names if SOURCES[n].MFA_ALIGNED}
    rows = "\n".join(f"| `{key}` | {value} | {reason} |" for key, (value, reason) in _placeholders(cfg).items())
    text = "\n".join(
        [
            f"# Checkpoint report: {cfg.name}",
            "",
            _selection(cfg, names),
            *(line for n in names for line in _section(cfg, n, figures[n], bars.get(n))),
            *_totals(cfg, names, figures, bars),
            "",
            "## Published set (verify)",
            "",
            *_verify(cfg, names, sources),
            "",
            "## Hand check",
            "",
            *_hand_check(cfg),
            "",
            "## Placeholders, proposals and owner rulings",
            "",
            "| key | value | reason |",
            "| :-- | :-- | :-- |",
            rows,
            "",
        ]
    )
    out = work_dir(cfg) / "report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(out, text)
    return out


def main(args: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="dataset report", description=__doc__)
    parser.add_argument("--config", choices=tuple(CONFIGS), required=True)
    add_source_argument(parser)
    ns = parser.parse_args(args)
    print(run_report(CONFIGS[ns.config], ns.source))
