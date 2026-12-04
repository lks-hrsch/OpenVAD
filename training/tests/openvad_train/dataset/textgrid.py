# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import pytest

from align_support import FIXTURES
from openvad_train.dataset.textgrid import parse_textgrid


def test_a_real_textgrid_parses_to_both_tiers():
    tiers = parse_textgrid((FIXTURES / "u000002.TextGrid").read_text(encoding="utf-8"))
    assert set(tiers) == {"words", "phones"}
    assert tiers["words"][1] == (0.03, 0.23, "wir")
    assert tiers["phones"][2] == (0.06, 0.14, "i\u02d0")


def test_a_short_format_textgrid_is_refused():
    with pytest.raises(ValueError, match="long format"):
        parse_textgrid('"ooTextFile"\n"TextGrid"\n0\n1\n<exists>\n')


def _speech_tier(*cells: str, size: int | None = None) -> str:
    """A one-tier TextGrid whose `cells` are the raw `text = ...` values (quotes and line breaks included)."""
    lines = ['class = "IntervalTier"', 'name = "speech"', f"intervals: size = {len(cells) if size is None else size}"]
    for i, cell in enumerate(cells):
        lines += [f"intervals [{i + 1}]:", f"xmin = {i}", f"xmax = {i + 1}", f"text = {cell}"]
    return "\n".join(lines) + "\n"


def test_a_label_that_spans_lines_is_one_interval_with_its_text():
    tiers = parse_textgrid(_speech_tier('"first\nxmin = 9\nsecond ""quoted"""', '""', '"two\nlines"  '))
    # A blank after the closing quote is ignored.
    assert tiers["speech"] == [(0.0, 1.0, 'first\nxmin = 9\nsecond "quoted"'), (1.0, 2.0, ""), (2.0, 3.0, "two\nlines")]


@pytest.mark.parametrize(("size", "read"), [(3, 2), (1, 2)], ids=["fewer-than-it-says", "more-than-it-says"])
def test_a_tier_whose_intervals_differ_in_number_from_its_size_line_is_refused(size, read):
    with pytest.raises(ValueError, match=f"says {size} intervals but {read} were read"):
        parse_textgrid(_speech_tier('""', '"speech"', size=size))


def test_a_tier_cut_before_its_size_line_is_refused():
    text = (FIXTURES / "u000002.TextGrid").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="tier 'phones' has no `intervals: size` line"):
        parse_textgrid(text[: text.index('name = "phones"')] + 'name = "phones"\n')


@pytest.mark.parametrize("cell", ['"speech\nmore', '"speech" more'], ids=["no-closing-quote", "text-after-the-quote"])
def test_a_label_that_is_never_closed_is_refused(cell):
    with pytest.raises(ValueError, match="never closed"):
        parse_textgrid(_speech_tier(cell))


def _real_grid() -> str:
    return (FIXTURES / "u000002.TextGrid").read_text(encoding="utf-8")


def test_a_point_tier_between_the_interval_tiers_is_skipped():
    points = "\n".join(
        [
            "    item [2]:",
            '        class = "TextTier"',
            '        name = "points"',
            "        xmin = 0",
            "        xmax = 2.299437",
            "        points: size = 1",
            "        points [1]:",
            "            number = 1.0",
            '            mark = "x"',
            "",
        ]
    )
    tiers = parse_textgrid(_real_grid().replace("    item [2]:\n", points + "    item [3]:\n"))
    assert set(tiers) == {"words", "phones"}
    assert len(tiers["words"]) == 7


@pytest.mark.parametrize(
    ("interval", "bound"),
    [(1, "xmin = 0.0"), (1, "xmax = 0.03"), (2, "xmax = 0.23")],
    ids=["first-xmin", "first-xmax", "later-xmax"],
)
def test_an_interval_missing_a_bound_is_not_read_and_the_size_check_refuses_the_tier(interval, bound):
    # The first interval of a tier follows the tier's own xmin and xmax lines, which it must not inherit.
    text = _real_grid()
    start = text.index(f"intervals [{interval}]:")
    damaged = text[:start] + text[start:].replace(f"            {bound}\n", "", 1)
    with pytest.raises(ValueError, match="says 7 intervals but 6 were read"):
        parse_textgrid(damaged)
