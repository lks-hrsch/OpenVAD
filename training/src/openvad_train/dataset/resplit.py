# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The per-language re-split (ADR 0018, "Splits", owner 2026-11-24): move whole speakers (AMI: sessions, CallHome:
calls) between splits until each language is about 80/10/10 of its sample hours, counted over every row of the build.

Pure: the input is the clip sizes table of `plan.clip_sizes` (this module reads `source`, `language`, `speaker`,
`split`, `unit` and `sample_h`), the output the new split of every unit that moves and a report. No I/O and no
randomness beyond the salted rank that orders the units.
"""

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Mapping

import polars as pl

from openvad_train.dataset.config import RESPLIT_SHARES
from openvad_train.dataset.schema import rank


# Hours are summed as whole microseconds, so a total does not depend on the order of the rows.
_US_PER_HOUR = 3.6e9
_MICRO = (pl.col("sample_h") * _US_PER_HOUR).round().cast(pl.Int64)

OVERSHOOTS_SOURCE = "overshoots_source"
OVERSHOOTS_DESTINATION = "overshoots_destination"
RESERVED_SPEAKER = "reserved_speaker"
NO_TALKER_DONOR = "no_talker_donor"
OTHER_LANGUAGE = "other_language"


def moves_digest(moves: Mapping[tuple[str, str], str]) -> str:
    """The SHA-256 of the moves as a sorted JSON list of [source, unit, split], so a plan can say which re-split it
    was made under and a later stage can tell that another source was planned under a different one.
    """
    listing = sorted([source, unit, split] for (source, unit), split in moves.items())
    return hashlib.sha256(json.dumps(listing).encode()).hexdigest()


class _Unit:
    """What moves together: a source's unit (a speaker, a call) or, for AMI, the sessions that share a participant."""

    def __init__(self, source: str, name: str):
        self.source, self.name = source, name
        self.members = [name]
        self.hours: dict[str, int] = {}  # language to sample microseconds
        self.splits: set[str] = set()
        self.speakers: set[str] = set()
        self.moved = False
        self.reserved = False  # a speaker of it is reserved in some split
        self.refusal: str | None = None

    @property
    def split(self) -> str:
        (split,) = self.splits
        return split


def _roots(
    units: Mapping[tuple[str, str], _Unit], pairs: Collection[tuple[str, str, str]]
) -> dict[tuple[str, str], tuple[str, str]]:
    """Union-find over the units: the units of one source that share a speaker are one, named by the smallest."""
    parent = {key: key for key in units}

    def find(key: tuple[str, str]) -> tuple[str, str]:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    first: dict[tuple[str, str], tuple[str, str]] = {}
    for source, unit, speaker in sorted(pairs):
        a, b = find(first.setdefault((source, speaker), (source, unit))), find((source, unit))
        if a != b:
            parent[max(a, b)] = min(a, b)
    return {key: find(key) for key in units}


def _units(sizes: pl.DataFrame) -> list[_Unit]:
    """The units of the movable rows in the order they are tried: by the salted rank of their name."""
    movable = sizes.filter(pl.col("unit").is_not_null())
    singles: dict[tuple[str, str], _Unit] = {}
    for source, unit, language, split, us in (
        movable.group_by("source", "unit", "language", "split").agg(us=_MICRO.sum()).iter_rows()
    ):
        one = singles.setdefault((source, unit), _Unit(source, unit))
        one.hours[language] = us
        one.splits.add(split)
    pairs = movable.filter(pl.col("speaker").is_not_null()).select("source", "unit", "speaker").unique()
    speakers = list(pairs.iter_rows())
    roots = _roots(singles, speakers)
    joined = {root: _Unit(*root) for root in set(roots.values())}
    for key, one in singles.items():
        root = joined[roots[key]]
        if key != roots[key]:
            root.members.append(key[1])
        for language, us in one.hours.items():
            root.hours[language] = root.hours.get(language, 0) + us
        root.splits |= one.splits
    for source, unit, speaker in speakers:
        joined[roots[source, unit]].speakers.add(speaker)
    return sorted(joined.values(), key=lambda u: (rank(f"resplit:{u.source}:{u.name}"), u.source, u.name))


def resplit(
    sizes: pl.DataFrame,
    reserved: Collection[tuple[str, str, str]] = (),
    talker_ok: Callable[[str, str], bool] = lambda source, split: True,
    shares: Mapping[str, float] = RESPLIT_SHARES,
) -> tuple[dict[tuple[str, str], str], dict]:
    """The moves and the report that bring each language to `shares` of its sample hours.

    `sizes` has one row per clip with samples. A row with a `unit` is movable, one without (a fixed source, a clip
    without a speaker) is not, and both count towards the hours.
    `reserved` holds (source, speaker, split) of every reserved clip, and `talker_ok(source, split)` says whether the
    source can draw its talkers in that split.

    Each language, in sorted order, takes its units, in the order of their salted rank, that lie wholly in one split
    and are in a split above its target hours. A unit goes to the split below its target with the largest deficit
    (ties in the order of `shares`) in which it fits, and only if it overshoots no target on either side, in every
    language it has clips in, since a unit moves in all its languages or in none. A unit whose speaker is reserved
    in any split never moves: a talker of one split must not be the foreground speaker of another. A destination
    that the source cannot draw talkers in, or that overshoots in another language of the unit, is refused and the
    unit falls back to the next destination that fits, in the same order; it is refused only if none is left. A
    refused unit is tried again at the next of its languages.

    Returns `{(source, unit): new split}` for the units that move (AMI: each session) and the report, which has the
    `moves_digest` of the moves as `resplit_sha256`. The report's `refusals` count the units that did not move by the
    reason of their last refusal: the destination with the largest deficit for a unit that found none, so a unit that
    fell back is not counted.
    """
    before: dict[str, dict[str, int]] = defaultdict(lambda: dict.fromkeys(shares, 0))
    for language, split, us in sizes.group_by("language", "split").agg(us=_MICRO.sum()).iter_rows():
        before[language][split] = us
    hours = {language: dict(by_split) for language, by_split in before.items()}
    target = {language: {s: shares[s] * sum(by_split.values()) for s in shares} for language, by_split in hours.items()}
    units = _units(sizes)
    reserved = set(reserved)
    for unit in units:
        unit.reserved = any((unit.source, speaker, split) in reserved for speaker in unit.speakers for split in shares)
    moved_hours: Counter = Counter()
    moved_units: Counter = Counter()

    def refusal(unit: _Unit, source_split: str, destination: str) -> str | None:
        if not talker_ok(unit.source, destination):
            return NO_TALKER_DONOR
        for other, us in unit.hours.items():
            if (
                us > target[other][destination] - hours[other][destination]
                or us > hours[other][source_split] - target[other][source_split]
            ):
                return OTHER_LANGUAGE
        return None

    of_language: dict[str, list[_Unit]] = defaultdict(list)
    for unit in units:
        for language in unit.hours:
            of_language[language].append(unit)
    for language in sorted(hours):
        for unit in of_language[language]:
            if unit.moved or len(unit.splits) != 1:
                continue
            split, us = unit.split, unit.hours[language]
            if hours[language][split] <= target[language][split]:
                continue
            if unit.reserved:
                unit.refusal = RESERVED_SPEAKER
                continue
            if us > hours[language][split] - target[language][split]:
                unit.refusal = OVERSHOOTS_SOURCE
                continue
            deficit = {d: target[language][d] - hours[language][d] for d in shares if d != split}
            # `sorted` is stable and `deficit` follows `shares`, so a tie keeps the order of `shares`.
            fits = sorted((d for d in deficit if us <= deficit[d]), key=lambda d: -deficit[d])
            if not fits:
                unit.refusal = OVERSHOOTS_DESTINATION
                continue
            reasons = []
            for destination in fits:
                if (why := refusal(unit, split, destination)) is None:
                    break
                reasons.append(why)
            else:
                unit.refusal = reasons[0]  # the reason of the best destination
                continue
            for other, amount in unit.hours.items():
                hours[other][split] -= amount
                hours[other][destination] += amount
                moved_hours[other] += amount
                moved_units[other] += 1
            unit.splits, unit.moved, unit.refusal = {destination}, True, None

    moves = {(u.source, member): u.split for u in units if u.moved for member in u.members}
    multi = [u for u in units if len(u.hours) > 1]
    report = {
        "resplit_sha256": moves_digest(moves),
        "shares": dict(shares),
        "languages": {
            language: {
                "target_h": {s: round(target[language][s] / _US_PER_HOUR, 3) for s in shares},
                "before_h": {s: round(before[language][s] / _US_PER_HOUR, 3) for s in shares},
                "after_h": {s: round(hours[language][s] / _US_PER_HOUR, 3) for s in shares},
                "moved_h": round(moved_hours[language] / _US_PER_HOUR, 3),
                "units_moved": moved_units[language],
            }
            for language in sorted(hours)
        },
        "units": {
            "total": len(units),
            "moved": sum(u.moved for u in units),
            "mixed_split_not_moved": sum(len(u.splits) > 1 for u in units),
            "multi_language": {
                "total": len(multi),
                "moved": sum(u.moved for u in multi),
                "blocked_by_another_language": sum(u.refusal == OTHER_LANGUAGE for u in multi),
            },
        },
        "refusals": dict(sorted(Counter(u.refusal for u in units if u.refusal is not None).items())),
    }
    return moves, report
