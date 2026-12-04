# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The Small and Medium tiers (ADR 0028 and ADR 0029, owner 2026-11-27): which samples of the build are in each.

Pure: the input is a table with one row per sample (`SIZES_COLUMNS`: `split` is the one after the re-split, `source_n`
the 16 kHz samples of source audio kept, `duration` the seconds of the sample), the output the flags of every row and a
report. No I/O and no randomness beyond the ranks. The unit is a row, not a clip, because a long clip cut into several
rows (a CallHome call, an SWC article) cannot meet an evaluation target whole. Every row is in Big, which has no flag.
"""

import hashlib
import itertools
from collections.abc import Mapping

import polars as pl

from openvad_train.dataset.config import (
    RESPLIT_SHARES,
    TIER_EVAL_DIVISOR,
    TIER_MIN_KEPT_HOURS,
    TIER_SOURCES,
    TIER_TRAIN_SAMPLE_HOURS,
    TIERS,
)
from openvad_train.dataset.labels import SAMPLE_RATE


SIZES_COLUMNS = ("sample_id", "source", "language", "speaker", "clip_id", "split", "rank", "source_n", "duration")

# Each row's hours are rounded to whole microseconds and summed as integers, so no total depends on the row order.
_US_PER_HOUR = 3.6e9
_CELL = ["language", "source", "split"]
_FLAGS = [f"in_{tier}" for tier in TIERS]


def water_fill(available: Mapping[str, int], target: int) -> dict[str, int]:
    """Shares `target` evenly over the keys of `available`: a key with no more than its share takes all it has, and the
    rest is shared again over the others.
    """
    quota: dict[str, int] = {}
    left, waiting = target, dict(available)
    while waiting:
        share = left // len(waiting)
        short = {key: have for key, have in waiting.items() if have <= share}
        if not short:
            return quota | dict.fromkeys(waiting, share)
        quota |= short
        left -= sum(short.values())
        waiting = {key: have for key, have in waiting.items() if key not in short}
    return quota


def content_unit(source: pl.Expr, clip_id: pl.Expr) -> pl.Expr:
    """What the rows of a speaker repeat. LibriVAD mixes one utterance (the last `/` segment of its clip id) with many
    noises; for every other source it is the clip, which may be cut into several rows.
    """
    return pl.when(source == "librivad").then(clip_id.str.extract(r"([^/]+)$")).otherwise(clip_id)


def tiers_digest(flags: pl.DataFrame) -> str:
    """The SHA-256 of `flags` (`select_tiers`'s first result) in `sample_id` order: a line of the sample id and each
    tier's flag, separated by NUL, which no id holds, for each row.
    """
    digest = hashlib.sha256()
    line = pl.concat_str("sample_id", *(pl.col(flag).cast(pl.String) for flag in _FLAGS), separator="\0")
    for part in flags.sort("sample_id").iter_slices(1_000_000):
        digest.update(("".join(f"{text}\n" for text in part.select(line).to_series())).encode())
    return digest.hexdigest()


def _in_taking_order(rows: pl.DataFrame) -> pl.DataFrame:
    """`rows` sorted into the order a tier takes them in each (language, source, split), with `taken_us`, the sample
    time up to and including the row. A speaker's rows rotate over its units before one repeats, and the speakers take
    turns in the order of their first rank. `sample_id` only breaks a tie of ranks.
    """
    speaker = [*_CELL, "speaker"]
    unit = [*speaker, "unit"]
    return (
        rows.sort("rank", "sample_id")
        .with_columns(unit_turn=pl.int_range(pl.len()).over(unit), unit_first=pl.col("rank").min().over(unit))
        .sort("unit_turn", "unit_first", "rank", "sample_id")
        .with_columns(turn=pl.int_range(pl.len()).over(speaker), first=pl.col("rank").min().over(speaker))
        .sort(*_CELL, "turn", "first", "rank", "sample_id")
        .with_columns(taken_us=pl.col("sample_us").cum_sum().over(_CELL))
    )


def _quotas(rows: pl.DataFrame, languages: list[str]) -> list[dict]:
    """The quota and target of every tier, language, split and candidate source, in microseconds."""
    available: dict[tuple[str, str], dict[str, int]] = {}
    for language, source, split, us in rows.group_by(_CELL).agg(pl.col("sample_us").sum()).iter_rows():
        if source in TIER_SOURCES.get(language, (source,)):
            available.setdefault((language, split), {})[source] = us
    quotas: list[dict] = []
    for tier in TIERS:
        for language in languages:
            for split in RESPLIT_SHARES:
                hours = TIER_TRAIN_SAMPLE_HOURS[tier] / (1 if split == "train" else TIER_EVAL_DIVISOR)
                target = round(hours * _US_PER_HOUR)
                quotas += [
                    {"tier": tier, "language": language, "source": source, "split": split}
                    | {"quota_us": quota, "target_us": target}
                    for source, quota in water_fill(available.get((language, split), {}), target).items()
                ]
    return sorted(quotas, key=lambda q: (TIERS.index(q["tier"]), q["language"], q["source"], q["split"]))


def select_tiers(sizes: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """`sample_id`, `in_small` and `in_medium` of every row of `sizes` (sorted by `sample_id`) and a report.

    The tiers hold the languages with more than `TIER_MIN_KEPT_HOURS` kept hours over every row. Per tier, language and
    split, the sources with rows there (those of `TIER_SOURCES` for a language it names) share the target of sample
    hours (`water_fill`), and each takes the longest prefix of its `_in_taking_order` that its quota holds. A row
    without a speaker counts its clip as the speaker.
    """
    source = pl.col("source").cast(pl.String)
    rows = _in_taking_order(
        sizes.select(
            "sample_id",
            source,
            pl.col("language").cast(pl.String),
            pl.col("split").cast(pl.String),
            pl.coalesce("speaker", "clip_id").alias("speaker"),
            content_unit(source, pl.col("clip_id")).alias("unit"),
            "rank",
            kept_us=(pl.col("source_n") / SAMPLE_RATE * 1e6).round().cast(pl.Int64),
            sample_us=(pl.col("duration") * 1e6).round().cast(pl.Int64),
        )
    )
    kept = rows.group_by("language").agg(pl.col("kept_us").sum())
    bar_us = round(TIER_MIN_KEPT_HOURS * _US_PER_HOUR)
    languages = sorted(kept.filter(pl.col("kept_us") > bar_us)["language"])
    quotas = _quotas(rows, languages)
    found: dict[tuple, dict] = {}
    for tier in TIERS:
        quota = pl.DataFrame(
            [q for q in quotas if q["tier"] == tier],
            schema={**dict.fromkeys(_CELL, pl.String), "quota_us": pl.Int64},
        )
        rows = (
            rows.join(quota, on=_CELL, how="left")
            .with_columns((pl.col("taken_us") <= pl.col("quota_us")).fill_null(False).alias(f"in_{tier}"))
            .drop("quota_us")
        )
        taken = (
            rows.filter(f"in_{tier}")
            .group_by(_CELL)
            .agg(
                rows=pl.len(),
                kept_us=pl.col("kept_us").sum(),
                sample_us=pl.col("sample_us").sum(),
                speakers=pl.col("speaker").n_unique(),
            )
        )
        found |= {(tier, r["language"], r["source"], r["split"]): r for r in taken.iter_rows(named=True)}
    flags = rows.select("sample_id", *_FLAGS).sort("sample_id")
    for smaller, larger in itertools.pairwise(_FLAGS):
        assert flags.filter(pl.col(smaller) & ~pl.col(larger)).is_empty(), f"a row is {smaller} and not {larger}"

    entries: list[dict] = []
    for q in quotas:
        cell = (q["tier"], q["language"], q["source"], q["split"])
        got = found.get(cell, {"rows": 0, "kept_us": 0, "sample_us": 0, "speakers": 0})
        entries.append(
            {
                "tier": q["tier"],
                "language": q["language"],
                "source": q["source"],
                "split": q["split"],
                "rows": got["rows"],
                "kept_h": round(got["kept_us"] / _US_PER_HOUR, 3),
                "sample_h": round(got["sample_us"] / _US_PER_HOUR, 3),
                "speakers": got["speakers"],
                "quota_h": round(q["quota_us"] / _US_PER_HOUR, 3),
                "target_h": round(q["target_us"] / _US_PER_HOUR, 3),
            }
        )
    report = {
        "tiers_sha256": tiers_digest(flags),
        "tiers": list(TIERS),
        "train_sample_hours": dict(TIER_TRAIN_SAMPLE_HOURS),
        "eval_divisor": TIER_EVAL_DIVISOR,
        "min_kept_hours": TIER_MIN_KEPT_HOURS,
        "sources": {language: list(sources) for language, sources in TIER_SOURCES.items()},
        "languages": languages,
        "excluded_languages": sorted(set(rows["language"]) - set(languages)),
        "rows": entries,
    }
    return flags, report
