# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import hashlib
import json
from itertools import count

import polars as pl
import pytest

from openvad_train.dataset.resplit import (
    NO_TALKER_DONOR,
    OTHER_LANGUAGE,
    OVERSHOOTS_DESTINATION,
    OVERSHOOTS_SOURCE,
    RESERVED_SPEAKER,
    moves_digest,
    resplit,
)
from openvad_train.dataset.schema import rank


CV = "common-voice"


def table(*groups: list[tuple]) -> pl.DataFrame:
    """Rows of (source, language, speaker, split, hours, unit); a unit left out is the speaker's own."""
    rows = [g if len(g) == 6 else (*g, g[2]) for group in groups for g in group]
    return pl.DataFrame(
        rows,
        schema={
            "source": pl.String,
            "language": pl.String,
            "speaker": pl.String,
            "split": pl.String,
            "sample_h": pl.Float64,
            "unit": pl.String,
        },
        orient="row",
    )


def speakers(
    n: int, split: str, prefix: str, hours: float = 1.0, language: str = "ca", source: str = CV
) -> list[tuple]:
    return [(source, language, f"{prefix}{i}", split, hours, f"{prefix}{i}") for i in range(n)]


def after(report: dict, language: str) -> dict[str, float]:
    return report["languages"][language]["after_h"]


def ahead_of(others: list[str], prefix: str, source: str = CV) -> str:
    """A unit name of `prefix` in `source` that is tried before every one of the common-voice units `others`."""
    floor = min(rank(f"resplit:{CV}:{o}") for o in others)
    return next(n for n in (f"{prefix}{i}" for i in count()) if rank(f"resplit:{source}:{n}") < floor)


def applied(sizes: pl.DataFrame, moves: dict[tuple[str, str], str]) -> dict[str, dict[str, float]]:
    """The hours of every language and split once `moves` are applied to the input rows, whatever the report says."""
    hours: dict[str, dict[str, float]] = {}
    for source, language, unit, split, h in sizes.select("source", "language", "unit", "split", "sample_h").iter_rows():
        by_split = hours.setdefault(language, dict.fromkeys(("train", "validation", "test"), 0.0))
        by_split[moves.get((source, unit or "")) or split] += h  # a fixed row has no unit and never moves
    return hours


def test_a_language_of_97_1_1_comes_to_80_10_10():
    sizes = table(speakers(194, "train", "t"), speakers(3, "validation", "v"), speakers(3, "test", "e"))
    moves, report = resplit(sizes)
    assert after(report, "ca") == {"train": 160.0, "validation": 20.0, "test": 20.0}
    assert report["languages"]["ca"]["before_h"] == {"train": 194.0, "validation": 3.0, "test": 3.0}
    assert set(moves.values()) == {"validation", "test"}
    assert all(speaker.startswith("t") for _, speaker in moves)  # only train speakers had room to give
    assert report["languages"]["ca"]["target_h"] == {"train": 160.0, "validation": 20.0, "test": 20.0}
    assert report["languages"]["ca"]["moved_h"] == 34.0
    assert report["languages"]["ca"]["units_moved"] == 34
    # The units that move are the lowest salted ranks of the language, whichever split they come from.
    first = sorted((rank(f"resplit:{CV}:t{i}"), f"t{i}") for i in range(194))[:34]
    assert {speaker for _, speaker in moves} == {name for _, name in first}


def test_a_language_of_38_23_39_moves_validation_and_test_into_train():
    sizes = table(
        speakers(38, "train", "t", language="bg"),
        speakers(23, "validation", "v", language="bg"),
        speakers(39, "test", "e", language="bg"),
    )
    moves, report = resplit(sizes)
    assert after(report, "bg") == {"train": 80.0, "validation": 10.0, "test": 10.0}
    assert set(moves.values()) == {"train"}
    assert len(moves) == 42
    assert report["units"] == {
        "total": 100,
        "moved": 42,
        "mixed_split_not_moved": 0,
        "multi_language": {"total": 0, "moved": 0, "blocked_by_another_language": 0},
    }


def test_fixed_rows_count_towards_the_shares_and_never_move():
    fixed = [("fleurs", "xx", None, "train", 10.0, None), ("voices", "xx", "p", "train", 5.0, None)]
    sizes = table(
        fixed,
        speakers(60, "train", "t", language="xx"),
        speakers(15, "validation", "v", language="xx"),
        speakers(15, "test", "e", language="xx"),
    )
    moves, report = resplit(sizes)
    assert {source for source, _ in moves} == {CV}
    assert set(moves.values()) == {"train"}
    # 105 h: the targets are 84, 10.5 and 10.5, and whole hours stop 0.5 h over in validation and test.
    assert report["languages"]["xx"]["before_h"] == {"train": 75.0, "validation": 15.0, "test": 15.0}
    assert after(report, "xx") == {"train": 83.0, "validation": 11.0, "test": 11.0}


def test_a_unit_that_would_overshoot_a_target_stays():
    # A 8 h speaker does not fit the 5 h deficit of validation or test; the 1 h speakers fill them up to the target.
    others = [f"t{i}" for i in range(82)]
    big = ahead_of(others, "big")
    sizes = table(
        [(CV, "ca", big, "train", 8.0, big)],
        speakers(82, "train", "t"),
        speakers(5, "validation", "v"),
        speakers(5, "test", "e"),
    )
    moves, report = resplit(sizes)
    assert (CV, big) not in moves
    assert after(report, "ca") == {"train": 80.0, "validation": 10.0, "test": 10.0}
    assert report["refusals"] == {OVERSHOOTS_DESTINATION: 1}
    # A 5 h speaker would fit the deficits, but a move out of a split 2 h over would leave it 3 h under its target.
    others = [f"t{i}" for i in range(77)]
    five = ahead_of(others, "five")
    sizes = table(
        [(CV, "ca", five, "train", 5.0, five)],
        speakers(77, "train", "t"),
        speakers(9, "validation", "v"),
        speakers(9, "test", "e"),
    )
    moves, report = resplit(sizes)
    assert (CV, five) not in moves
    assert after(report, "ca") == {"train": 80.0, "validation": 10.0, "test": 10.0}
    assert report["refusals"] == {OVERSHOOTS_SOURCE: 1}


def test_the_moves_do_not_depend_on_the_order_of_the_rows():
    sizes = table(speakers(60, "train", "t"), speakers(3, "validation", "v"), speakers(3, "test", "e"))
    first = resplit(sizes)
    assert first == resplit(sizes.sample(fraction=1.0, shuffle=True, seed=3))
    assert first == resplit(sizes.reverse())


def test_a_unit_in_two_languages_moves_in_both_or_not_at_all():
    # `n` has 3 h in each of two languages that are all train; `m` has 5 h in a language that is mostly train and in
    # one that is already under its train target, so it cannot leave train there. Both are tried first.
    others = [f"ta{i}" for i in range(92)] + [f"tc{i}" for i in range(97)] + [f"tb{i}" for i in range(15)]
    n, m = ahead_of(others, "n"), ahead_of(others, "m")
    shared = [(CV, "a", n, "train", 3.0, n), (CV, "c", n, "train", 3.0, n)]
    stuck = [(CV, "a", m, "train", 5.0, m), (CV, "b", m, "train", 5.0, m)]
    sizes = table(
        shared,
        stuck,
        speakers(92, "train", "ta", language="a"),
        speakers(97, "train", "tc", language="c"),
        speakers(15, "train", "tb", language="b"),
        speakers(40, "validation", "vb", language="b"),
        speakers(40, "test", "eb", language="b"),
    )
    moves, report = resplit(sizes)
    assert moves[(CV, n)] == "validation"  # a tie of the deficits goes to the first split of the shares
    assert (CV, m) not in moves
    assert report["units"]["multi_language"] == {"total": 2, "moved": 1, "blocked_by_another_language": 1}
    assert report["refusals"][OTHER_LANGUAGE] == 1
    for language in ("a", "c"):
        assert after(report, language) == {"train": 80.0, "validation": 10.0, "test": 10.0}
        # `n` is booked in both of its languages: 3 h of the 20 h that left train, among 18 units.
        assert report["languages"][language]["moved_h"] == 20.0
        assert report["languages"][language]["units_moved"] == 18
    # The report agrees with the result of the moves on the input rows, which no unit books alone.
    for language, by_split in applied(sizes, moves).items():
        assert after(report, language) == by_split


@pytest.mark.parametrize(
    ("other", "u_h", "moves"),
    [
        ((90, 5, 5), 6, False),  # the destination has 5 h of room for 6 h; the source has 10 h to give
        ((82, 5, 13), 3, False),  # the destination has 5 h of room for 3 h; the source is 2 h over its target
        ((85, 5, 10), 5, True),  # 5 h of room in the destination and 5 h over in the source: a fit is inclusive
    ],
    ids=["destination", "source", "exact"],
)
def test_a_unit_leaves_a_split_in_its_other_language_only_where_that_language_has_room_on_both_sides(other, u_h, moves):
    # `u` has 1 h in "a", where it fits at once, and `u_h` hours in "b", which is judged before "b" has moved anything.
    train, validation, test = other
    singles = [
        *speakers(87, "train", "ta", language="a"),
        *speakers(6, "validation", "va", language="a"),
        *speakers(6, "test", "ea", language="a"),
        *speakers(train - u_h, "train", "tb", language="b"),
        *speakers(validation, "validation", "vb", language="b"),
        *speakers(test, "test", "eb", language="b"),
    ]
    u = ahead_of([row[5] for row in singles], "u")
    sizes = table(singles, [(CV, "a", u, "train", 1.0, u), (CV, "b", u, "train", float(u_h), u)])
    result, _ = resplit(sizes)
    assert ((CV, u) in result) is moves
    if moves:
        assert result[(CV, u)] == "validation"


def test_a_unit_that_every_destination_refuses_carries_the_reason_of_the_best_one():
    # `u` has 1 h in "a" and in "b". In "a" validation and test tie, so validation is the best destination and a source
    # that draws no talkers there refuses it; test is refused because "b" is far over its test target.
    u = ahead_of([f"t{i}" for i in range(99)], "u", source="other")
    sizes = table(
        [("other", "a", u, "train", 1.0, u), ("other", "b", u, "train", 1.0, u)],
        speakers(99, "train", "t", language="a"),
        speakers(99, "test", "e", language="b"),
    )
    moves, report = resplit(sizes, talker_ok=lambda source, split: not (source == "other" and split == "validation"))
    assert ("other", u) not in moves
    assert report["refusals"] == {NO_TALKER_DONOR: 1}
    assert after(report, "a") == {"train": 80.0, "validation": 10.0, "test": 10.0}


def test_a_merged_unit_is_tried_at_the_rank_of_its_smallest_session_name():
    # ES2008 and ES2009 share p2; a lone session whose rank lies between theirs competes with them for a 5 h slot.
    lo, hi = "ES2008", "ES2009"
    assert rank(f"resplit:ami:{lo}") < rank(f"resplit:ami:{hi}")
    lone = next(
        n
        for n in (f"IS{i}" for i in count())
        if rank(f"resplit:ami:{lo}") < rank(f"resplit:ami:{n}") < rank(f"resplit:ami:{hi}")
    )
    rows = [("ami", "en", p, "train", 1.0, name) for name, who in _SESSIONS.items() for p in who]
    sizes = table(rows, [("ami", "en", "q", "train", 4.0, lone), ("voices", "en", None, "train", 32.0, None)])
    moves, _ = resplit(sizes, shares={"train": 0.875, "validation": 0.125})
    assert moves == {("ami", lo): "validation", ("ami", hi): "validation"}


def test_a_merged_unit_is_tried_at_the_rank_of_its_smallest_name_though_another_session_ranks_lower():
    # ES2002 and ES2003 share p2 and the smaller name has the larger rank, so a lone session ranked between them is
    # tried first and takes the 5 h slot.
    lo, hi = "ES2002", "ES2003"
    assert rank(f"resplit:ami:{lo}") > rank(f"resplit:ami:{hi}")
    lone = next(
        n
        for n in (f"IS{i}" for i in count())
        if rank(f"resplit:ami:{hi}") < rank(f"resplit:ami:{n}") < rank(f"resplit:ami:{lo}")
    )
    rows = [
        ("ami", "en", p, "train", 1.0, name) for name, who in {lo: ("p1", "p2"), hi: ("p2", "p3")}.items() for p in who
    ]
    sizes = table(rows, [("ami", "en", "q", "train", 4.0, lone), ("voices", "en", None, "train", 32.0, None)])
    moves, _ = resplit(sizes, shares={"train": 0.875, "validation": 0.125})
    assert moves == {("ami", lone): "validation"}


def test_a_clip_without_a_speaker_never_moves():
    nobody = [("voxpopuli", "de", None, "train", 50.0, None)]
    sizes = table(nobody, speakers(50, "train", "t", language="de", source="voxpopuli"))
    moves, report = resplit(sizes)
    assert len(moves) == 20
    assert all(speaker.startswith("t") for _, speaker in moves)
    assert after(report, "de") == {"train": 80.0, "validation": 10.0, "test": 10.0}


def test_ami_sessions_that_share_a_participant_move_together_or_not_at_all():
    sessions = [("ami", "en", p, "train", 2.0, name) for name, who in _SESSIONS.items() for p in who]
    sizes = table(sessions, [("voices", "en", None, "train", 32.0, None)])
    # 40 h: deficits of 4 h each. A session is 4 h, which would fit, but p2 is in both, so they are 8 h together.
    moves, report = resplit(sizes)
    assert moves == {}
    assert report["refusals"] == {OVERSHOOTS_DESTINATION: 1}
    assert report["units"]["total"] == 1
    # With room for both they move to one split, and no participant is left in two.
    moves, _ = resplit(sizes, shares={"train": 0.2, "validation": 0.4, "test": 0.4})
    assert moves == {("ami", "ES2008"): "validation", ("ami", "ES2009"): "validation"}


_SESSIONS = {"ES2008": ("p1", "p2"), "ES2009": ("p2", "p3")}


def test_a_unit_in_more_than_one_split_stays():
    mixed = [(CV, "ca", "x", "train", 3.0, "x"), (CV, "ca", "x", "validation", 3.0, "x")]
    sizes = table(mixed, speakers(94, "train", "t"), speakers(1, "validation", "v"), speakers(1, "test", "e"))
    moves, report = resplit(sizes)
    assert (CV, "x") not in moves
    assert report["units"]["mixed_split_not_moved"] == 1


def test_a_speaker_reserved_in_any_split_never_moves():
    # An ID that is a talker in validation (of another language) must not become a train foreground speaker, and one
    # that is a talker in test must not leave validation: the ten units tried first are pinned this way.
    sizes = table(
        speakers(38, "train", "t", language="bg"),
        speakers(23, "validation", "v", language="bg"),
        speakers(39, "test", "e", language="bg"),
    )
    by_rank = lambda prefix, n: sorted((f"{prefix}{i}" for i in range(n)), key=lambda x: rank(f"resplit:{CV}:{x}"))  # noqa: E731
    in_test, in_validation = by_rank("e", 39)[:5], by_rank("v", 23)[:5]
    reserved = {(CV, x, "validation") for x in in_test} | {(CV, x, "test") for x in in_validation}
    moves, report = resplit(sizes, reserved=reserved)
    assert not {(CV, x) for x in in_test + in_validation} & set(moves)
    assert set(moves.values()) == {"train"}
    assert after(report, "bg") == {"train": 80.0, "validation": 10.0, "test": 10.0}
    assert report["refusals"] == {RESERVED_SPEAKER: 10}


def test_a_speaker_reserved_in_the_destination_does_not_move_there():
    sizes = table(speakers(100, "train", "t"))
    first = min((rank(f"resplit:{CV}:t{i}"), f"t{i}") for i in range(100))[1]
    for splits in ({"validation"}, {"validation", "test"}):
        moves, report = resplit(sizes, reserved={(CV, first, s) for s in splits})
        assert (CV, first) not in moves
        assert report["refusals"] == {RESERVED_SPEAKER: 1}
        assert after(report, "ca") == {"train": 80.0, "validation": 10.0, "test": 10.0}


def test_a_source_that_cannot_draw_talkers_in_a_split_does_not_move_there():
    sizes = table(speakers(100, "train", "t"))
    first = min((rank(f"resplit:{CV}:t{i}"), f"t{i}") for i in range(100))[1]
    # Validation and test have the same deficit, so validation is the best destination of the first unit: it falls back.
    moves, report = resplit(sizes, talker_ok=lambda source, split: split != "validation")
    assert moves[(CV, first)] == "test"
    assert set(moves.values()) == {"test"}
    assert after(report, "ca") == {"train": 90.0, "validation": 0.0, "test": 10.0}
    # The units left once test is full; the 10 that fell back count 0.
    assert report["refusals"] == {NO_TALKER_DONOR: 90}


def test_a_language_of_one_speaker_moves_nothing():
    moves, report = resplit(table([(CV, "ca", "only", "train", 100.0, "only")]))
    assert moves == {}
    assert report["refusals"] == {OVERSHOOTS_SOURCE: 1}
    assert after(report, "ca")["train"] == 100.0


def test_the_report_is_json():
    sizes = table(speakers(50, "train", "t"), speakers(1, "validation", "v"))
    report = resplit(sizes)[1]
    assert json.loads(json.dumps(report)) == report
    assert json.dumps(report) == json.dumps(resplit(sizes)[1])


def test_the_moves_have_a_digest_that_follows_them_and_not_the_row_order():
    sizes = table(speakers(60, "train", "t"), speakers(3, "validation", "v"), speakers(3, "test", "e"))
    moves, report = resplit(sizes)
    listing = json.dumps(sorted([source, unit, split] for (source, unit), split in moves.items()))
    assert report["resplit_sha256"] == moves_digest(moves) == hashlib.sha256(listing.encode()).hexdigest()
    assert resplit(sizes.reverse())[1]["resplit_sha256"] == report["resplit_sha256"]
    other, other_report = resplit(sizes, shares={"train": 0.7, "validation": 0.15, "test": 0.15})
    assert other != moves
    assert other_report["resplit_sha256"] != report["resplit_sha256"]
    assert resplit(table(speakers(1, "train", "t")))[1]["resplit_sha256"] == moves_digest({})


def golden_sizes() -> pl.DataFrame:
    """A table with every kind of unit: speakers of four languages in two sources with hours that are not whole
    microseconds, one speaker in two languages, AMI sessions that share participants, and fixed rows.
    """
    rows = []
    for language, source, n in (("ca", CV, 90), ("de", CV, 70), ("bg", CV, 50), ("de", "mls", 60), ("fr", "mls", 40)):
        for i in range(n):
            split = ("train", "train", "train", "train", "validation", "test")[(i * 7) % 6] if i % 9 else "train"
            split = "train" if language == "fr" and i > 3 else split  # French is all train: it gives to both others
            rows.append((source, language, f"{language}{i}", split, 0.31 + ((i * 37) % 23) / 17, f"{language}{i}"))
    # `x` speaks two languages, so it moves in both or in neither.
    rows += [(CV, "ca", "x", "train", 2.0 / 3, "x"), (CV, "de", "x", "train", 1.0 / 7, "x")]
    sessions = {f"ES{i}": (f"p{i}", f"p{i + 1}") for i in range(0, 40, 2)} | {
        f"IS{i}": (f"q{i}", f"p{i}") for i in range(6)
    }
    rows += [
        ("ami", "en", p, "train" if i % 5 else "validation", 0.7 + i / 11, name)
        for i, (name, who) in enumerate(sessions.items())
        for p in who
    ]
    rows += [("fleurs", "ca", None, "train", 12.3456789, None), ("voices", "de", "p", "validation", 5.5, None)]
    return table(rows)


def test_the_moves_and_the_report_of_a_mixed_table_are_those_of_this_commit():
    # The digests pin the moves and every figure of the report, so a reordered tie-break or a changed rounding fails
    # here though each of the other tests holds its own invariant. They have no dependency but polars and the salted
    # ranks of `schema.rank`; a deliberate change of the rule regenerates them.
    sizes = golden_sizes()
    reserved = {(CV, "ca3", "validation"), (CV, "de5", "test"), (CV, "bg7", "train"), (CV, "ca41", "train")}
    moves, report = resplit(
        sizes, reserved=reserved, talker_ok=lambda source, split: (source, split) != ("mls", "test")
    )
    assert set(moves.values()) == {"train", "validation", "test"}
    assert {source for source, _ in moves} == {CV, "mls", "ami"}
    assert report["units"]["multi_language"]["total"] == 1
    assert {RESERVED_SPEAKER, NO_TALKER_DONOR, OVERSHOOTS_SOURCE, OVERSHOOTS_DESTINATION} == set(report["refusals"])
    assert moves_digest(moves) == "83b14d8d2919701af52c8ec8f24f61a4925966f186e0171cb834a96801d4d29a"
    assert (
        hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
        == "14854ecad90f6f53e76efae7da4468902c027a0e40b3764119ad4af6c965cd1c"
    )


@pytest.mark.parametrize(
    ("hours", "splits", "moved"),
    [
        (
            [5 / 3, 1.0, 1 / 7, 2.0, 2 / 3, 3 / 7, 1 / 9, 3 / 7, 1 / 7, 1 / 3, 1 / 7],
            ["train"] * 10 + ["test"],
            {"train2": "test", "train5": "validation", "train6": "test", "train8": "test"},
        ),
        (
            [1 / 7, 1 / 9, 3 / 7, 5 / 3, 2 / 3, 5 / 3, 5 / 3, 1.0, 0.3, 0.3, 1 / 7, 3 / 7],
            ["train"] * 10 + ["validation"] * 2,
            {"train0": "test", "train2": "test", "train1": "validation"},
        ),
        (
            [1 / 9, 1.0, 3 / 7, 1 / 9, 1 / 7, 1 / 3, 1 / 9, 1 / 7],
            ["train"] * 5 + ["validation"] * 2 + ["test"],
            {},
        ),
    ],
    ids=["a", "b", "c"],
)
def test_hours_that_are_not_whole_microseconds_are_rounded_to_the_nearest_one_before_they_are_compared(
    hours, splits, moved
):
    # Found by search: on each table a rounding down instead of to the nearest microsecond moves other units, at one
    # of the two sums that round (the hours of a unit, the hours of a language), or none where these tables move some.
    # The units are named by split and count, as the search named them: the salted rank of a name orders the units.
    names = [f"{split}{splits[:i].count(split)}" for i, split in enumerate(splits)]
    rows = [("cv", "zz", name, split, h, name) for name, split, h in zip(names, splits, hours, strict=True)]
    assert resplit(table(rows))[0] == {("cv", unit): split for unit, split in moved.items()}
