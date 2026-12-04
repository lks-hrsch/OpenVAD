# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The `ready-compare` stage: how the ready-made VoxCommunis TextGrids differ from our own MFA labels.

The owner ruled (Q39, 2026-11-21) that a ready-made TextGrid becomes the source of truth only if it is hand labelled or
more accurate than our MFA output; otherwise MFA stays and the owner gets this report. Nothing here changes a label: the
stage only reads the archives that `fetch voxcommunis` keeps, the hand labels in the store (`handcheck.manual_dir`) and
the words tables of a build, and writes `ready-report.json` and `ready-report.md` into `handcheck_dir` of the build.

Both parts use the metric of ADR 0025 through the functions of the hand check: the word intervals of each side get the
gap rule with the G of the build (an empty or `<eps>` interval is silence, a clitic pair is joined), are rasterised on
the 10 ms grid with the clip's mask, and are compared frame by frame, with the onsets and offsets paired and counted
within 20 and 50 ms.

- Accuracy: for each hand-labelled Common Voice clip of a language with an archive that the archive covers and the
  words tables of the build hold, the frame agreement of the VoxCommunis labels with the hand label and that of our MFA
  labels with it. The paired difference (VoxCommunis minus ours) is the pooled agreement difference with a 95% bootstrap
  interval over clips, per language and pooled. A language with few hand clips has a wide interval, which is the point.
- Agreement: for each language with an archive and words tables, the frame agreement and the boundary offsets between
  our MFA labels and the VoxCommunis ones on a seeded, deterministic sample of the clips both hold. No hand label is
  needed. A language is flagged below the 90% of the hand check or with a median boundary offset beyond 30 ms.

Where our model for a language is the VoxCommunis acoustic model itself (`model` is `same` in the report), the two label
sets come from one model and differ only in how it was run (all speakers and every lexicon word there, our batches per
speaker and our fallback for unknown words here): the figure then says little about the model.
"""

import argparse
import hashlib
import json
import re
import zipfile
import zlib
from collections import Counter
from collections.abc import Sequence

import numpy as np
import polars as pl

from openvad_train.dataset.align import WORDS_SCHEMA, _read_tables, read_alignment_text
from openvad_train.dataset.config import CONFIGS, BuildConfig, work_dir
from openvad_train.dataset.handcheck import (
    PASS_FRAME_AGREEMENT,
    _clip_counts,
    _labels,
    _scored_clips,
    _summary,
    _users,
    consensus,
    handcheck_dir,
    write_report,
)
from openvad_train.dataset.labels import SAMPLES_PER_MS, apply_gap_rule, rasterise
from openvad_train.dataset.models import load_models
from openvad_train.raw import raw_digest, raw_dir, read_manifest, write_text_atomic
from openvad_train.sources.voxcommunis.fetch import VOXCOMMUNIS_ARCHIVES, archive_path


SOURCE = "common-voice"  # the only source VoxCommunis labels
# Clips per language in the agreement part: the standard error of a frame agreement over this many clips is far below
# a tenth of a point, and the run reads at most this many members of each archive from the share.
PER_LANGUAGE = 500
SAMPLE_SEED = "ready-compare"
BOOTSTRAP_RESAMPLES = 5000
BOOTSTRAP_SEED = 0
FLAG_OFFSET_MS = 30  # a median first onset or last offset farther than this from ours is flagged
_COLUMNS = ["clip_id", "speech_ms", "mask_ms", "metrics"]
_TEXTGRID_NAME = re.compile(r"_textgrids?\d+")


class _Archive:
    """One VoxCommunis archive, read member by member without unpacking it."""

    def __init__(self, language: str):
        self._zip = zipfile.ZipFile(archive_path(language))
        self._members = {
            n.rsplit("/", 1)[-1].removesuffix(".TextGrid"): n for n in self._zip.namelist() if n.endswith(".TextGrid")
        }
        self.unreadable: list[str] = []

    def __enter__(self) -> "_Archive":
        return self

    def __exit__(self, *_: object) -> None:
        self._zip.close()

    def __contains__(self, clip_id: str) -> bool:
        return clip_id in self._members

    def speech_ms(self, clip_id: str) -> list[tuple[int, int]] | None:
        """The word intervals of a clip before the gap rule; None, noted in `unreadable`, if the member is damaged."""
        try:
            text = self._zip.read(self._members[clip_id]).decode("utf-8")
            return read_alignment_text(text, clip_id, {}).speech_ms
        # A UnicodeDecodeError is a ValueError; zipfile lets a zlib.error of a damaged deflate stream out as itself.
        except (ValueError, zipfile.BadZipFile, zlib.error):
            self.unreadable.append(clip_id)
            return None


def _same_model(cfg: BuildConfig, language: str) -> str:
    """`same` if the acoustic model that aligned the words tables of `cfg` for `language` is the one that made the
    archive. The model is the one the align manifest records, not the current `mfa_models.tsv`, which may name another
    since the tables were made; only a build with no model there falls back to the tsv, and the answer says `(tsv)`.
    """
    entry = ((read_manifest(work_dir(cfg) / "words" / SOURCE) or {}).get("languages") or {}).get(language) or {}
    acoustic = ((entry.get("models") or {}).get("acoustic") or {}).get("name")
    from_tsv = acoustic is None
    if from_tsv:
        spec = load_models().get(language)
        acoustic = spec.acoustic if spec is not None else None
    archive_model = _TEXTGRID_NAME.sub("", VOXCOMMUNIS_ARCHIVES[language])
    return ("same" if acoustic == archive_model else "other") + (" (tsv)" if from_tsv else "")


def paired_difference(rows: Sequence[tuple[int, int, int]]) -> dict | None:
    """From one (frames, agreeing frames of VoxCommunis, agreeing frames of ours) per clip: the pooled agreement of
    VoxCommunis minus ours, its 95% bootstrap interval over clips (`BOOTSTRAP_RESAMPLES` seeded resamples of the clips,
    None below two clips) and how many clips each side wins. None if no clip has a frame.
    """
    kept = [r for r in rows if r[0] > 0]
    if not kept:
        return None
    frames, ready, ours = np.array(kept, dtype=np.int64).T
    interval = None
    if len(kept) > 1:
        picks = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(kept), (BOOTSTRAP_RESAMPLES, len(kept)))
        boot = (ready[picks].sum(axis=1) - ours[picks].sum(axis=1)) / frames[picks].sum(axis=1)
        interval = [float(x) for x in np.percentile(boot, [2.5, 97.5])]
    return {
        "clips": len(kept),
        "difference": float((ready.sum() - ours.sum()) / frames.sum()),
        "ci95": interval,
        "ready_better": int((ready > ours).sum()),
        "ours_better": int((ready < ours).sum()),
        "equal": int((ready == ours).sum()),
    }


# ---------------------------------------------------------------------------------------------------- accuracy


def accuracy(cfg: BuildConfig) -> dict:
    """Both label sets against the hand labels, as the first part of the module docstring says. The clips are those
    that `handcheck-score` scores for `cfg`, with our labels from the same place, so the figures for ours are the ones
    of that report.
    """
    left_out: Counter = Counter()
    clips = _scored_clips(cfg, left_out)
    users = _users()
    labelled = {name: labels for name in clips if (labels := _labels(users, name))}
    by_language: dict[str, list[str]] = {}
    no_ready_set: Counter = Counter()
    for name in labelled:
        f = clips[name]
        if f["source"] == SOURCE and f["language"] in VOXCOMMUNIS_ARCHIVES:
            by_language.setdefault(f["language"], []).append(name)
        else:
            no_ready_set[f"{f['source']}/{f['language']}"] += 1
    gap_ms = cfg.gap_ms
    per_language, pooled_rows = {}, []
    pooled_ready: Counter = Counter()
    pooled_ours: Counter = Counter()
    for language, names in sorted(by_language.items()):
        counts_ready: Counter = Counter()
        counts_ours: Counter = Counter()
        rows, missing = [], 0
        with _Archive(language) as archive:
            for name in names:
                f = clips[name]
                if f["clip_id"] not in archive:
                    missing += 1
                    continue
                if (ready := archive.speech_ms(f["clip_id"])) is None:
                    continue
                n_samples, mask = f["n_samples"], [(a, b) for a, b in f["mask_ms"]]
                runs = {u: apply_gap_rule(speech, gap_ms) for u, (speech, _) in labelled[name].items()}
                masks = {u: rasterise(r, [], n_samples) for u, r in runs.items()}
                hand, hand_runs = consensus(runs, masks, gap_ms, n_samples)
                ready_runs = apply_gap_rule(ready, gap_ms)
                our_runs = apply_gap_rule([(a, b) for a, b in f["speech_ms"]], gap_ms)
                # One mask for both, so that the two are compared over the same frames.
                c_ready, _ = _clip_counts(
                    name, language, rasterise(ready_runs, mask, n_samples), hand, hand_runs, ready_runs
                )
                c_ours, _ = _clip_counts(
                    name, language, rasterise(our_runs, mask, n_samples), hand, hand_runs, our_runs
                )
                counts_ready.update(c_ready)
                counts_ours.update(c_ours)
                rows.append((c_ready["frames"], c_ready["agree"], c_ours["agree"]))
        pooled_ready.update(counts_ready)
        pooled_ours.update(counts_ours)
        pooled_rows += rows
        per_language[language] = {
            "model": _same_model(cfg, language),
            "hand_labelled": len(names),
            "not_in_archive": missing,
            "unreadable": len(archive.unreadable),
            "ready": _summary(counts_ready),
            "ours": _summary(counts_ours),
            "paired": paired_difference(rows),
        }
    return {
        "left_out": dict(sorted(left_out.items())),
        "no_ready_set": dict(sorted(no_ready_set.items())),
        "per_language": per_language,
        "all": {
            "ready": _summary(pooled_ready),
            "ours": _summary(pooled_ours),
            "paired": paired_difference(pooled_rows),
        },
    }


# ---------------------------------------------------------------------------------------------------- agreement


def _words_frame(cfg: BuildConfig, language: str) -> pl.DataFrame:
    paths = sorted((work_dir(cfg) / "words" / SOURCE / language).glob("*.parquet"))
    return _read_tables(paths, WORDS_SCHEMA, _COLUMNS)


def _sample(language: str, clip_ids: Sequence[str], size: int) -> list[str]:
    """`size` of the clips (all of them if `size` is 0), by the SHA-256 of the seed, language and clip id, so the draw
    is a function of the clips and nothing else.
    """
    ordered = sorted(clip_ids, key=lambda c: hashlib.sha256(f"{SAMPLE_SEED}/{language}/{c}".encode()).digest())
    return ordered[:size] if size else ordered


def _median(values: list[int]) -> float | None:
    return float(np.median(values)) if values else None


def _agreement_record(c: Counter, firsts: list[int], lasts: list[int]) -> dict:
    s = _summary(c)
    return {
        "compared": s["clips"],
        "frames": s["frames"],
        "frame_agreement": s["frame_agreement"],
        **{f"{kind}_within_{w}_ms": s[kind][f"within_{w}_ms"] for kind in ("onsets", "offsets") for w in (20, 50)},
        # Signed, VoxCommunis minus ours, after the gap rule; a clip where one side has no speech has no offset.
        "median_first_onset_ms": _median(firsts),
        "median_last_offset_ms": _median(lasts),
        "offset_clips": len(firsts),
    }


def _flags(record: dict) -> list[str]:
    flags = []
    if record["frame_agreement"] is not None and record["frame_agreement"] < PASS_FRAME_AGREEMENT:
        flags.append(f"frame agreement below {PASS_FRAME_AGREEMENT:.0%}")
    for key, what in (("median_first_onset_ms", "first onset"), ("median_last_offset_ms", "last offset")):
        if record[key] is not None and abs(record[key]) > FLAG_OFFSET_MS:
            flags.append(f"median {what} offset beyond {FLAG_OFFSET_MS} ms")
    return flags


def agreement(cfg: BuildConfig, languages: Sequence[str], per_language: int = PER_LANGUAGE) -> dict:
    """Our MFA labels against the VoxCommunis ones for each of `languages` that has words tables in `cfg`, on at most
    `per_language` clips of the words tables that the archive also holds (all of them for 0). A language with no words
    table is in `no_words_tables`.
    """
    gap_ms = cfg.gap_ms
    results, no_words = {}, []
    pooled: Counter = Counter()
    pooled_firsts: list[int] = []
    pooled_lasts: list[int] = []
    for language in languages:
        frame = _words_frame(cfg, language)
        if frame.is_empty():
            no_words.append(language)
            continue
        counts: Counter = Counter()
        firsts: list[int] = []
        lasts: list[int] = []
        with _Archive(language) as archive:
            held = [c for c in frame["clip_id"].to_list() if c in archive]
            chosen = _sample(language, held, per_language)
            for row in frame.filter(pl.col("clip_id").is_in(chosen)).iter_rows(named=True):
                if (ready := archive.speech_ms(row["clip_id"])) is None:
                    continue
                # The table has the length rounded to the ms (`metrics.duration_ms`), so the last frame may differ by
                # one from the exact `n_samples`; both sides of a clip share the grid, so no figure is biased.
                n_samples = json.loads(row["metrics"])["duration_ms"] * SAMPLES_PER_MS
                mask = [(w["start"], w["end"]) for w in row["mask_ms"]]
                our_runs = apply_gap_rule([(w["start"], w["end"]) for w in row["speech_ms"]], gap_ms)
                ready_runs = apply_gap_rule(ready, gap_ms)
                c, _ = _clip_counts(
                    row["clip_id"],
                    language,
                    rasterise(our_runs, mask, n_samples),
                    rasterise(ready_runs, mask, n_samples),
                    ready_runs,
                    our_runs,
                )
                counts.update(c)
                if ready_runs and our_runs:
                    firsts.append(ready_runs[0][0] - our_runs[0][0])
                    lasts.append(ready_runs[-1][1] - our_runs[-1][1])
        record = _agreement_record(counts, firsts, lasts)
        results[language] = {
            "model": _same_model(cfg, language),
            "in_tables": frame.height,
            "not_in_archive": frame.height - len(held),
            "unreadable": len(archive.unreadable),
            **record,
            "flags": _flags(record),
        }
        pooled.update(counts)
        pooled_firsts += firsts
        pooled_lasts += lasts
    return {
        "per_language": results,
        "pooled": _agreement_record(pooled, pooled_firsts, pooled_lasts),
        "flagged": [lang for lang, r in results.items() if r["flags"]],
        "no_words_tables": no_words,
    }


# ---------------------------------------------------------------------------------------------------- report


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.2f}%"


def _signed(x: float | None, unit: str = " pp") -> str:
    return "n/a" if x is None else f"{100 * x:+.2f}{unit}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
        *("| " + " | ".join(r) + " |" for r in rows),
    ]


def _accuracy_row(label: str, model: str, hand_labelled: int | None, r: dict) -> list[str]:
    paired = r["paired"]
    interval = paired["ci95"] if paired else None
    return [
        label,
        model,
        str(r["ready"]["clips"]) + ("" if hand_labelled is None else f" of {hand_labelled}"),
        str(r["ready"]["frames"]),
        _pct(r["ready"]["frame_agreement"]),
        _pct(r["ours"]["frame_agreement"]),
        _signed(paired["difference"]) if paired else "n/a",
        f"{_signed(interval[0], '')} to {_signed(interval[1], '')}" if interval else "n/a",
        f"{paired['ready_better']} / {paired['ours_better']} / {paired['equal']}" if paired else "n/a",
        f"{_pct(r['ready']['onsets']['within_50_ms'])} / {_pct(r['ours']['onsets']['within_50_ms'])}",
        f"{_pct(r['ready']['offsets']['within_50_ms'])} / {_pct(r['ours']['offsets']['within_50_ms'])}",
    ]


def _ms(x: float | None) -> str:
    return "n/a" if x is None else f"{x:+.0f}"


def _agreement_row(label: str, model: str, r: dict) -> list[str]:
    return [
        label,
        model,
        str(r["compared"]),
        str(r.get("not_in_archive", "")),
        str(r.get("unreadable", "")),
        _pct(r["frame_agreement"]),
        f"{_pct(r['onsets_within_20_ms'])} / {_pct(r['onsets_within_50_ms'])}",
        f"{_pct(r['offsets_within_20_ms'])} / {_pct(r['offsets_within_50_ms'])}",
        _ms(r["median_first_onset_ms"]),
        _ms(r["median_last_offset_ms"]),
        "; ".join(r.get("flags", [])),
    ]


def report_markdown(report: dict) -> str:
    acc, agr = report["accuracy"], report["agreement"]
    lines = [
        f"# Ready-made TextGrids against our MFA labels (build `{report['config']}`)",
        "",
        "Read only: nothing here changes a label (owner ruling Q39, 2026-11-21: a ready-made TextGrid replaces MFA "
        "only if it is hand labelled or more accurate than our MFA output). The metric is that of ADR 0025: both "
        f"sides get the gap rule with G = {report['gap_ms']} ms and are compared on the 10 ms grid; an onset or "
        "offset with no partner within the window is a miss. VoxCommunis revision "
        f"`{report['voxcommunis']['revision']}`, archives `tree_sha256` `{report['voxcommunis']['tree_sha256']}`. "
        "Where `model` is `same`, our model for the language is the one that made the archive, so the two label sets "
        "differ only in how the model was run. Our model is the one in the align manifest of the build; `(tsv)` marks "
        "a language whose manifest has none, taken from the current `mfa_models.tsv`.",
        "",
        "## Accuracy against the hand labels",
        "",
        "Hand-labelled Common Voice clips that the archive of their language covers and our words tables hold. "
        "Difference: VoxCommunis minus ours in percentage points of pooled frame agreement, with the 95% "
        f"bootstrap interval over clips ({BOOTSTRAP_RESAMPLES} seeded resamples). Better: clips VoxCommunis wins, "
        "ours wins, tie. Within 50 ms: onsets and offsets, VoxCommunis / ours.",
        "",
        *_table(
            [
                "Language",
                "Model",
                "Clips",
                "Frames",
                "VoxCommunis",
                "Ours",
                "Difference",
                "95% interval",
                "Better",
                "Onsets 50 ms",
                "Offsets 50 ms",
            ],
            [
                *(_accuracy_row(lang, r["model"], r["hand_labelled"], r) for lang, r in acc["per_language"].items()),
                _accuracy_row("**All**", "", None, acc["all"]),
            ],
        ),
        "",
    ]
    if lost := {k: v for k, v in acc["per_language"].items() if v["not_in_archive"] or v["unreadable"]}:
        lines += [
            "Hand clips without a usable archive member: "
            + ", ".join(f"{k} {v['not_in_archive']} missing, {v['unreadable']} unreadable" for k, v in lost.items())
            + ".",
            "",
        ]
    if acc["no_ready_set"]:
        lines += [
            f"{sum(acc['no_ready_set'].values())} labelled clips have no VoxCommunis set (source/language): "
            + ", ".join(f"{k} {v}" for k, v in acc["no_ready_set"].items())
            + ".",
            "",
        ]
    if acc["left_out"]:
        lines += [f"Left out, not in the words tables of `{report['config']}`: {json.dumps(acc['left_out'])}.", ""]
    lines += [
        "## Agreement on the languages with words tables",
        "",
        f"Our words tables against the archive, on at most {report['per_language_sample'] or 'all'} clips per "
        "language that both hold (seeded by clip id, so a rerun draws the same ones). Offsets are signed, "
        "VoxCommunis minus ours, in ms. Frame agreement and boundary shares are of the pooled frames and boundaries "
        "of the sample; boundaries within 20 / 50 ms. The words tables hold only the clips that passed our drop "
        "rules, so this part says nothing about the clips we dropped. Unreadable: archive members that could not be "
        "read, left out of the figures.",
        "",
        *_table(
            [
                "Language",
                "Model",
                "Compared",
                "Not in archive",
                "Unreadable",
                "Frame agreement",
                "Onsets 20 / 50 ms",
                "Offsets 20 / 50 ms",
                "Median first onset",
                "Median last offset",
                "Flags",
            ],
            [
                *(_agreement_row(lang, r["model"], r) for lang, r in agr["per_language"].items()),
                _agreement_row("**Pooled**", "", agr["pooled"]),
            ],
        ),
        "",
    ]
    if agr["flagged"]:
        lines += [f"For the owner: {', '.join(agr['flagged'])}.", ""]
    if agr["no_words_tables"]:
        lines += [f"No words table in `{report['config']}` yet: {', '.join(agr['no_words_tables'])}.", ""]
    return "\n".join(lines)


def run_ready_compare(
    cfg: BuildConfig,
    per_language: int = PER_LANGUAGE,
    languages: Sequence[str] | None = None,
) -> dict:
    """Both parts, written to `ready-report.json` (a different earlier one is kept as `ready-report.<date>.json`) and
    `ready-report.md` in `handcheck_dir(cfg)`. `languages` limits the agreement part (default: every archive).
    """
    root = raw_dir("voxcommunis")
    digest = raw_digest(root)  # FileNotFoundError, ValueError: the fetch has not finished
    if unknown := sorted(set(languages or ()) - VOXCOMMUNIS_ARCHIVES.keys()):
        raise ValueError(f"no VoxCommunis archive for {', '.join(unknown)}")
    report = {
        "config": cfg.name,
        "gap_ms": cfg.gap_ms,
        "per_language_sample": per_language,
        "sample_seed": SAMPLE_SEED,
        "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED, "interval": 0.95},
        "voxcommunis": {"revision": (read_manifest(root) or {}).get("revision"), "tree_sha256": digest},
        "accuracy": accuracy(cfg),
        "agreement": agreement(cfg, sorted(languages or VOXCOMMUNIS_ARCHIVES), per_language),
    }
    write_report(cfg, report, "ready-report")
    path = handcheck_dir(cfg) / "ready-report.md"
    write_text_atomic(path, report_markdown(report))
    return report


def main(args: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="dataset ready-compare", description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--config", choices=tuple(CONFIGS), required=True)
    parser.add_argument(
        "--per-language",
        type=int,
        default=PER_LANGUAGE,
        help=f"clips per language in the agreement part (default {PER_LANGUAGE}, 0 for every clip both hold)",
    )
    parser.add_argument("--languages", help="comma-separated codes for the agreement part (default: every archive)")
    ns = parser.parse_args(args)
    if ns.per_language < 0:
        parser.error("--per-language must be 0 or more")
    cfg = CONFIGS[ns.config]
    report = run_ready_compare(cfg, ns.per_language, ns.languages.split(",") if ns.languages else None)
    print(report_markdown(report))
    print(f"wrote {handcheck_dir(cfg) / 'ready-report.json'} and {handcheck_dir(cfg) / 'ready-report.md'}")
