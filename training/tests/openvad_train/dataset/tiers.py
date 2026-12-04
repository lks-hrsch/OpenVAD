# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import hashlib
import json

import numpy as np
import polars as pl

from openvad_train.dataset.tiers import SIZES_COLUMNS, _in_taking_order, select_tiers, water_fill


CV, FLEURS, LIBRIVAD = "common-voice", "fleurs", "librivad"
# One kept hour: the default of `_rows`, so that any language of 11 rows passes the 10 h bar.
HOUR_N = 16000 * 3600


def _sizes(rows: list[tuple]) -> pl.DataFrame:
    """A sizes table of `rows`, each a tuple in the order of `SIZES_COLUMNS`."""
    schema = dict.fromkeys(SIZES_COLUMNS, pl.String) | {"rank": pl.UInt64, "source_n": pl.Int64, "duration": pl.Float64}
    return pl.DataFrame(rows, schema=schema, orient="row")


def _rows(
    source: str,
    language: str,
    split: str,
    n: int,
    *,
    duration: float = 36.0,
    source_n: int = HOUR_N,
    speaker: str | None = "speaker",
    rank0: int = 0,
    name: str = "clip",
) -> list[tuple]:
    """`n` rows of one source, language and split: row i has rank `rank0 + i` and a clip of its own."""
    clips = [f"{source}-{language}-{split}-{name}-{i}" for i in range(n)]
    return [
        (f"{clip}/0", source, language, speaker, clip, split, rank0 + i, source_n, duration)
        for i, clip in enumerate(clips)
    ]


def _select(rows: list[tuple]) -> tuple[pl.DataFrame, dict]:
    """The rows with their flags beside them, and the report."""
    sizes = _sizes(rows)
    flags, report = select_tiers(sizes)
    assert flags.columns == ["sample_id", "in_small", "in_medium"]
    assert flags["sample_id"].to_list() == sorted(sizes["sample_id"])
    return sizes.join(flags, on="sample_id"), report


def _hours(selected: pl.DataFrame, flag: str, **where: str) -> float:
    taken = selected.filter(pl.col(flag), *(pl.col(k) == v for k, v in where.items()))
    return float(taken["duration"].sum()) / 3600


def test_water_fill_equal_and_short():
    assert water_fill({"cv": 100, "fleurs": 30}, 100) == {"cv": 70, "fleurs": 30}
    assert water_fill({"a": 50, "b": 50}, 60) == {"a": 30, "b": 30}
    assert water_fill({}, 10) == {}
    assert water_fill({"a": 5}, 10) == {"a": 5}


def test_language_bar():
    n = 576_000  # 36 s: 1000 rows are exactly 10 h
    selected, report = _select(
        _rows(CV, "de", "train", 1000, source_n=n)
        + _rows(CV, "fr", "train", 1000, source_n=n)
        + _rows(CV, "fr", "train", 1, source_n=57_600, rank0=1000, name="extra")  # 3.6 s more: 10.001 h
    )
    assert report["languages"] == ["fr"]
    assert report["excluded_languages"] == ["de"]
    excluded = selected.filter(pl.col("language") == "de")
    assert not excluded["in_small"].any()
    assert not excluded["in_medium"].any()
    assert selected.filter(pl.col("language") == "fr")["in_small"].any()


def test_targets_per_split():
    selected, report = _select(
        _rows(CV, "de", "train", 1100) + _rows(CV, "de", "validation", 200) + _rows(CV, "de", "test", 200)
    )
    row = 36 / 3600
    assert 2.0 - row <= _hours(selected, "in_small", split="train") <= 2.0
    for split in ("validation", "test"):
        assert 0.25 - row <= _hours(selected, "in_small", split=split) <= 0.25
    assert 10.0 - 0.01 <= _hours(selected, "in_medium", split="train") <= 10.0
    assert json.loads(json.dumps(report)) == report
    assert report["tiers"] == ["small", "medium"]
    assert report["train_sample_hours"] == {"small": 2.0, "medium": 10.0}
    assert (report["eval_divisor"], report["min_kept_hours"], report["sources"]) == (8, 10.0, {"en": ["librivad"]})
    assert [(e["tier"], e["split"]) for e in report["rows"]] == [
        (tier, split) for tier in ("small", "medium") for split in ("test", "train", "validation")
    ]
    assert report["rows"][1] == {
        "tier": "small",
        "language": "de",
        "source": CV,
        "split": "train",
        "rows": 200,
        "kept_h": 200.0,
        "sample_h": 2.0,
        "speakers": 1,
        "quota_h": 2.0,
        "target_h": 2.0,
    }


def test_sources_share_evenly():
    selected, _ = _select(_rows(CV, "de", "train", 500) + _rows(FLEURS, "de", "train", 500))
    for source in (CV, FLEURS):
        assert 1.0 - 36 / 3600 <= _hours(selected, "in_small", source=source) <= 1.0


def test_short_source_fills_from_the_others():
    selected, _ = _select(_rows(CV, "de", "train", 500) + _rows(FLEURS, "de", "train", 40))
    assert _hours(selected, "in_small", source=FLEURS) == 0.4
    assert 1.6 - 36 / 3600 <= _hours(selected, "in_small", source=CV) <= 1.6


def test_english_takes_librivad_only():
    selected, report = _select(_rows(LIBRIVAD, "en", "train", 500) + _rows(CV, "en", "train", 500))
    assert not selected.filter(pl.col("source") == CV).select(pl.any_horizontal("in_small", "in_medium").any()).item()
    assert _hours(selected, "in_small", source=LIBRIVAD) == 2.0
    assert {e["source"] for e in report["rows"]} == {LIBRIVAD}


def test_round_robin_over_speakers():
    # 240 s rows: the 2 h of Small train fit 30. By rank alone the first speaker would give them all.
    rows = [
        row
        for s in range(10)
        for row in _rows(CV, "de", "train", 50, duration=240.0, speaker=f"s{s}", rank0=100 * s, name=f"s{s}")
    ]
    selected, _ = _select(rows)
    per_speaker = selected.filter("in_small").group_by("speaker").len()
    assert per_speaker.height == 10
    assert per_speaker["len"].to_list() == [3] * 10


def test_rotates_units_within_speaker():
    # 2400 s rows: Small train fits 3. By rank alone they would be three mixtures of the first utterance.
    rows = []
    for u, utterance in enumerate(("19-198-0000", "19-198-0001", "19-198-0002")):
        for m, noise in enumerate(("Babble_noise", "SSN_noise", "City_noise", "Office_noise")):
            clip = f"LibriSpeech/train-clean-100/{noise}/5/{utterance}"
            rows.append((clip, LIBRIVAD, "en", "19", clip, "train", 10 * u + m, HOUR_N, 2400.0))
    selected, _ = _select(rows)
    chosen = sorted(selected.filter("in_small")["clip_id"])
    assert sorted(clip.rsplit("/", 1)[1] for clip in chosen) == ["19-198-0000", "19-198-0001", "19-198-0002"]


def test_a_speakers_units_are_taken_unit_first():
    # One speaker, unit A at ranks 1 and 10, unit B at ranks 2 and 5: every unit gives its first row before any gives
    # its second, and the units keep the order of their first rank. By rank alone B5 would come before A10.
    rows = pl.DataFrame(
        {
            "sample_id": ["A10", "B5", "A1", "B2"],
            "language": "en",
            "source": CV,
            "split": "train",
            "speaker": "s",
            "unit": ["A", "B", "A", "B"],
            "rank": [10, 5, 1, 2],
            "sample_us": 1,
        }
    )
    assert _in_taking_order(rows)["sample_id"].to_list() == ["A1", "B2", "A10", "B5"]


def test_speakerless_rows_count_their_clip():
    # 1800 s rows: Small train fits 4. A clip without a speaker takes one turn of its own beside speaker "a".
    selected, report = _select(
        _rows(FLEURS, "de", "train", 6, duration=1800.0, speaker="a", name="named")
        + _rows(FLEURS, "de", "train", 6, duration=1800.0, speaker=None, rank0=10, name="free")
    )
    assert sorted(selected.filter("in_small")["rank"]) == [0, 10, 11, 12]
    small = next(e for e in report["rows"] if e["tier"] == "small")
    assert (small["rows"], small["speakers"]) == (4, 4)


def test_nested():
    rng = np.random.default_rng(0)
    n = 2000
    rows = [
        (
            f"id-{i:04}",
            str(rng.choice([CV, FLEURS, "mls"])),
            str(rng.choice(["de", "fr", "it"])),
            f"s{rng.integers(20)}",
            f"clip-{rng.integers(500)}",
            str(rng.choice(["train", "validation", "test"])),
            i,
            HOUR_N,
            float(rng.uniform(100, 600)),
        )
        for i in rng.permutation(n).tolist()
    ]
    selected, _ = _select(rows)
    assert selected.filter(pl.col("in_small") & ~pl.col("in_medium")).is_empty()
    assert 0 < selected["in_small"].sum() < selected["in_medium"].sum() < n


def test_missing_split_is_not_an_error():
    # 1 h of 36 s rows, and one row of 2 h: its source's Small quota of 1 h holds no row.
    selected, report = _select(_rows(CV, "de", "train", 100) + _rows(FLEURS, "de", "train", 1, duration=7200.0))
    assert selected["in_small"].any()
    assert [(e["tier"], e["source"], e["split"], e["rows"]) for e in report["rows"]] == [
        ("small", CV, "train", 100),
        ("small", FLEURS, "train", 0),
        ("medium", CV, "train", 100),
        ("medium", FLEURS, "train", 1),
    ]
    empty = report["rows"][1]
    assert (empty["sample_h"], empty["kept_h"], empty["speakers"], empty["quota_h"]) == (0.0, 0.0, 0, 1.0)


def test_deterministic():
    rows = [
        row
        for split in ("train", "validation", "test")
        for source in (CV, FLEURS)
        for row in _rows(source, "de", split, 300)
    ]
    flags, report = select_tiers(_sizes(rows))
    # Another row order, categorical columns and a column the selection does not read, as a wider sizes table has them.
    shuffled = (
        _sizes(rows)
        .sample(fraction=1.0, shuffle=True, seed=1)
        .cast({"source": pl.Categorical, "language": pl.Categorical, "split": pl.Categorical})
        .with_columns(unit=pl.lit("unread"))
    )
    again, again_report = select_tiers(shuffled)
    assert again.equals(flags)
    assert again_report == report
    lines = "".join(
        f"{sample}\0{str(small).lower()}\0{str(medium).lower()}\n" for sample, small, medium in flags.iter_rows()
    )
    assert report["tiers_sha256"] == hashlib.sha256(lines.encode()).hexdigest()


def golden_rows() -> list[tuple]:
    """About 1750 rows over four languages and the three splits without NumPy: a clip cut into three rows of one
    speaker (so a speaker holds several rows of one unit, as in the cut sources), rows without a speaker, a language
    under the 10 h bar, English from two sources, and rows of 36.0000007 s, whose sample time (36000000.7
    microseconds) rounds up to 36000001 and so decides how many fit a quota of whole hours. Every row has a sample id of
    its own. The rows come in a fixed scrambled order, so a missing sort cannot hide behind the order of the ranks.
    """
    cells = [
        # language, source, split, rows, duration in seconds, kept samples
        ("de", CV, "train", 300, 36.0000007, HOUR_N),
        ("de", CV, "validation", 60, 36.0000007, HOUR_N),
        ("de", CV, "test", 60, 36.0000007, HOUR_N),
        ("de", FLEURS, "train", 200, 41.3, HOUR_N),
        ("de", FLEURS, "validation", 30, 41.3, HOUR_N),
        ("de", FLEURS, "test", 30, 41.3, HOUR_N),
        ("fr", CV, "train", 400, 123.4567891, HOUR_N),
        ("fr", CV, "validation", 40, 123.4567891, HOUR_N),
        ("fr", CV, "test", 40, 123.4567891, HOUR_N),
        ("fr", "mls", "train", 150, 600.0, HOUR_N),
        ("en", LIBRIVAD, "train", 240, 77.7, HOUR_N),
        ("en", LIBRIVAD, "validation", 24, 77.7, HOUR_N),
        ("en", LIBRIVAD, "test", 24, 77.7, HOUR_N),
        ("en", CV, "train", 100, 36.0, HOUR_N),
        ("it", CV, "train", 50, 36.0, 16000 * 60),  # 50 min kept: under the bar
    ]
    rows = []
    for number, (language, source, split, n, duration, source_n) in enumerate(cells):
        for i in range(n):
            speaker = None if i % 7 == 6 else f"{source}-{language}-s{(i // 3 * 5) % 11}"
            clip = f"{source}-{language}-{split}-c{i // 3}"
            if source == LIBRIVAD:
                noise = ("Babble", "SSN", "City", "Office")[i % 4]
                clip = f"LibriSpeech/{split}-clean-100/{noise}_noise/5/19-198-{i // 4:04}"
            rank = (i * 7919 + number * 104729) % 1_000_003 // 5000  # 200 values: a row ties with others
            rows.append((f"{clip}/{i}", source, language, speaker, clip, split, rank, source_n, duration))
    return sorted(rows, key=lambda row: hashlib.blake2b(row[0].encode()).digest())


def test_the_flags_and_the_report_of_a_mixed_table_are_those_of_this_commit():
    # A digest of the flags and of every figure of the report, so a reordered tie-break or a changed rounding fails
    # here though each of the other tests holds its own invariant. It has no dependency but polars; a deliberate change
    # of the rule or of the tier constants regenerates it.
    sizes = _sizes(golden_rows())
    assert sizes["sample_id"].n_unique() == sizes.height
    flags, report = select_tiers(sizes)
    assert report["languages"] == ["de", "en", "fr"]
    assert report["excluded_languages"] == ["it"]
    assert 100 < flags["in_small"].sum() < flags["in_medium"].sum() < flags.height
    assert report["tiers_sha256"] == "a9b6bf5d42f7220ba16b30338c45af028fe5610444aa694b81466ce3129d53c8"
    assert (
        hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
        == "a0c81f72363492dfced3a7eec1612b6fad5bd28803bf204ca198c5e4d800f665"
    )
