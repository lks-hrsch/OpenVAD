# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

from itertools import accumulate, pairwise

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from openvad_train.dataset.cutting import Chunk, cut_long, rebase, split_over
from openvad_train.dataset.labels import apply_gap_rule
from openvad_train.dataset.schema import Timing
from synthetic_support import words


PROPERTY = settings(derandomize=True, database=None, deadline=None, max_examples=500)


def word_lists(
    gaps: st.SearchStrategy[int], lengths: st.SearchStrategy[int]
) -> st.SearchStrategy[list[tuple[int, int]]]:
    """One to 30 words in order that never overlap; the first gap is the silence before the first word."""

    def lay_out(pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
        ends = list(accumulate(gap + length for gap, length in pairs))
        return [(end - length, end) for end, (_, length) in zip(ends, pairs, strict=True)]

    return st.lists(st.tuples(gaps, lengths), min_size=1, max_size=30).map(lay_out)


# Both sides of G = 200 ms, of the 1 s floor and of the 6.6 s budget.
CUT_LONG_WORDS = word_lists(
    st.sampled_from([0, 199, 200, 201]) | st.integers(0, 25_000),
    st.sampled_from([999, 1000, 6599, 6600, 6601]) | st.integers(1, 2000),
)
# Both sides of the 30 s limit, where a first word or silence of that length puts an edge.
SPLIT_OVER_WORDS = word_lists(
    st.sampled_from([0, 199, 200, 201, 29_999, 30_000, 30_001]) | st.integers(0, 90_000),
    st.sampled_from([29_999, 30_000, 30_001]) | st.integers(1, 40_000),
)
TAILS = st.none() | st.sampled_from([0, 499, 500, 501, 999, 1000]) | st.integers(0, 90_000)


def timing(speech, mask=()) -> Timing:
    return Timing("c", "word", list(speech), list(mask), None, "t")


def fifteen_second_timing() -> Timing:
    return timing(words(30))


def speech_in(chunk: Chunk, t: Timing) -> int:
    return sum(e - s for s, e in rebase(apply_gap_rule(t.speech_ms, 0), chunk.start_ms, chunk.end_ms))


def test_cut_long_keeps_speech_under_limit():
    t = fifteen_second_timing()
    chunks = cut_long(t)
    assert len(chunks) == 3
    assert all(speech_in(c, t) <= 6600 for c in chunks)


def test_cut_only_at_gaps_over_g():
    t = fifteen_second_timing()
    chunks = cut_long(t)
    for left, right in pairwise(chunks):
        before = max(e for _, e in t.speech_ms if e <= right.start_ms)
        after = min(s for s, _ in t.speech_ms if s >= left.end_ms)
        assert after - before > 200


def test_a_gap_of_exactly_g_is_split_only_by_the_budget_and_one_ms_more_is_a_pause_cut():
    # A budget split shares its midpoint; a cut at a pause leaves the rest of the gap out.
    inside_a_stretch = cut_long(timing(words(30, gap=200)))
    assert len(inside_a_stretch) == 3
    assert all(left.end_ms == right.start_ms for left, right in pairwise(inside_a_stretch))
    at_pauses = cut_long(timing(words(30, gap=201)))
    assert len(at_pauses) == 3
    assert all(left.end_ms + 1 == right.start_ms for left, right in pairwise(at_pauses))


def test_a_word_longer_than_the_limit_stays_one_chunk():
    assert cut_long(timing([(1000, 9000)])) == [Chunk(900, 9100)]


def test_a_run_over_the_limit_is_split_by_the_budget_and_its_neighbours_stay_apart():
    long_run = words(20, gap=100, first=10_000)
    t = timing([(8000, 8500), *long_run, (30_000, 30_500)])
    # 13 words of 500 ms fit the budget, and the 3500 ms left are over the 1 s floor.
    assert [speech_in(c, t) for c in cut_long(t)] == [500, 6500, 3500, 500]


def test_a_budget_cut_sits_at_the_midpoint_of_the_gap_without_a_margin():
    t = timing(words(14, gap=100, first=1000))
    # 14 words overflow by one, whose 500 ms are under the floor, so the cut moves to even the two pieces.
    assert cut_long(t) == [Chunk(900, 1000 + 7 * 600 - 50), Chunk(1000 + 7 * 600 - 50, 1000 + 13 * 600 + 500 + 100)]


@pytest.mark.parametrize(
    ("n_words", "speech"),
    [
        pytest.param(15, [6500, 1000], id="a-last-piece-of-a-second-keeps-the-greedy-cut"),
        pytest.param(14, [3500, 3500], id="a-last-piece-under-a-second-is-evened-with-the-one-before"),
        pytest.param(27, [6500, 3500, 3500], id="only-the-last-two-pieces-are-evened"),
    ],
)
def test_the_last_piece_is_evened_only_under_a_second(n_words, speech):
    t = timing(words(n_words, gap=100))
    assert [speech_in(c, t) for c in cut_long(t)] == speech


def test_words_touching_with_no_gap_are_split_between_them():
    t = timing(words(30, gap=0))
    chunks = cut_long(t)
    assert [speech_in(c, t) for c in chunks] == [6500, 6500, 2000]
    assert all(left.end_ms == right.start_ms for left, right in pairwise(chunks))
    # The cut lands on the boundary of two words, so neither is shortened.
    assert all(c.start_ms == 900 or any(s == c.start_ms for s, _ in t.speech_ms) for c in chunks)


@pytest.mark.parametrize("gap", [0, 1, 37, 100, 199, 200])
def test_a_budget_split_puts_every_word_whole_in_exactly_one_chunk(gap):
    t = timing(words(60, length=317, gap=gap))
    chunks = cut_long(t)
    assert all(left.end_ms <= right.start_ms for left, right in pairwise(chunks))
    for s, e in t.speech_ms:
        assert sum(c.start_ms <= s and e <= c.end_ms for c in chunks) == 1
    assert all(speech_in(c, t) <= 6600 for c in chunks)


def test_a_single_word_over_the_limit_inside_a_run_stays_whole():
    t = timing([(1000, 1500), (1600, 9600), (9700, 11_000)])
    assert [speech_in(c, t) for c in cut_long(t)] == [500, 8000, 1300]


def test_chunks_cover_every_word_whole_and_do_not_overlap():
    t = timing(words(100, length=333, gap=250, first=40))
    chunks = cut_long(t)
    assert sum(speech_in(c, t) for c in chunks) == 100 * 333
    assert chunks[0].start_ms == 0  # 40 ms before the first word: the margin stops at the clip start
    assert all(left.end_ms <= right.start_ms for left, right in pairwise(chunks))


def test_chunk_edges_keep_half_of_g_of_the_pause_around_the_speech():
    chunks = cut_long(fifteen_second_timing())
    assert chunks[0] == Chunk(900, 1000 + 12 * 800 + 500 + 100)
    assert chunks[1].start_ms == 1000 + 13 * 800 - 100


def test_a_long_pause_cuts_even_when_the_speech_budget_is_left():
    t = timing([(0, 1000), (26_000, 27_000)])
    chunks = cut_long(t)
    assert [speech_in(c, t) for c in chunks] == [1000, 1000]
    assert all(c.end_ms - c.start_ms <= 20_000 for c in chunks)


def test_a_pause_inside_the_span_limit_does_not_cut():
    assert len(cut_long(timing([(0, 1000), (10_000, 11_000)]))) == 1


def test_a_clip_without_speech_has_no_chunks():
    assert cut_long(timing([], [(0, 5000)])) == []


def test_unsorted_and_overlapping_words_count_once():
    t = timing([(5000, 5500), (1000, 2000), (1500, 2500)])
    chunks = cut_long(t)
    assert chunks == [Chunk(900, 5600)]
    assert speech_in(chunks[0], t) == 2000


def words_in(chunk: Chunk, speech: list[tuple[int, int]]) -> list[tuple[int, int]]:
    return [(s, e) for s, e in speech if chunk.start_ms <= s and e <= chunk.end_ms]


@PROPERTY
@given(CUT_LONG_WORDS)
def test_cut_long_chunks_are_disjoint_and_hold_every_word_whole_with_half_of_g_or_a_shared_cut_beside_it(speech):
    chunks = cut_long(timing(speech))
    held = [words_in(c, speech) for c in chunks]
    assert all(held)
    assert [w for inside in held for w in inside] == speech
    assert all(left.end_ms <= right.start_ms for left, right in pairwise(chunks))
    edges = [max(0, speech[0][0] - 100)]
    for left, right in pairwise(held):
        last, first = left[-1][1], right[0][0]
        # Only a budget cut falls into a gap of up to G; both chunks end at its midpoint.
        edges += [(last + first) // 2] * 2 if first - last <= 200 else [last + 100, first - 100]
    assert [edge for c in chunks for edge in c] == [*edges, speech[-1][1] + 100]


@PROPERTY
@given(CUT_LONG_WORDS)
def test_cut_long_puts_at_most_the_budget_of_speech_in_a_chunk_of_several_words(speech):
    for chunk in cut_long(timing(speech)):
        held = words_in(chunk, speech)
        assert len(held) == 1 or sum(e - s for s, e in held) <= 6600


@pytest.mark.parametrize(
    ("speech", "edges"),
    [
        pytest.param([(1000, 4300), (5000, 8300)], [(900, 8400)], id="runs-of-6.6-s-of-speech-are-one-chunk"),
        pytest.param([(1000, 4300), (5000, 8301)], [(900, 4400), (4900, 8401)], id="runs-of-one-ms-more-are-two"),
        pytest.param(
            [(0, 3300), (3400, 6700), (6800, 8000)],
            [(0, 6750), (6750, 8100)],
            id="words-of-6.6-s-of-speech-are-one-piece",
        ),
        pytest.param(
            [(0, 3300), (3400, 6701), (6800, 8000)], [(0, 3350), (3350, 8100)], id="words-of-one-ms-more-are-two"
        ),
        pytest.param([(1000, 2000), (19_800, 20_800)], [(900, 20_900)], id="a-span-of-20-s-is-one-chunk"),
        pytest.param(
            [(1000, 2000), (19_801, 20_801)], [(900, 2100), (19_701, 20_901)], id="a-span-of-one-ms-more-is-two"
        ),
    ],
)
def test_cut_long_fills_a_chunk_up_to_exactly_its_limits(speech, edges):
    assert cut_long(timing(speech)) == [Chunk(*edge) for edge in edges]


def test_rebase_cuts_at_the_bounds_and_counts_from_the_start():
    assert rebase([(0, 100), (150, 250), (400, 500)], 100, 200) == [(50, 100)]
    assert rebase([(90, 110)], 100, 200) == [(0, 10)]


def test_split_over_keeps_a_clip_under_the_limit_whole_up_to_its_last_word():
    assert split_over(timing(words(30, gap=500, first=2000)), max_s=60.0) == [Chunk(0, 2000 + 29 * 1000 + 500)]


def test_split_over_tiles_the_timeline_with_chunks_within_the_limit_and_whole_words():
    t = timing(words(150, length=400, gap=300, first=500))  # 105 s
    chunks = split_over(t)
    assert chunks[0].start_ms == 0
    assert chunks[-1].end_ms == t.speech_ms[-1][1]
    assert all(left.end_ms == right.start_ms for left, right in pairwise(chunks))
    assert all(c.end_ms - c.start_ms <= 30_000 for c in chunks)
    for s, e in t.speech_ms:
        assert sum(c.start_ms <= s and e <= c.end_ms for c in chunks) == 1


def test_split_over_cuts_at_the_midpoint_of_the_longest_gap_in_the_second_half_of_the_window():
    # Gaps of 2 s at 11 s (first half), 1 s at 20.5 s and 1.5 s at 25.75 s: the last is the longest in the late half.
    t = timing([(0, 10_000), (12_000, 20_000), (21_000, 25_000), (26_500, 35_000)])
    assert split_over(t) == [Chunk(0, 25_750), Chunk(25_750, 35_000)]


def test_split_over_falls_back_to_the_first_half_when_the_second_has_no_gap():
    t = timing([(0, 5000), (6000, 35_000), (35_001, 40_000)])
    assert split_over(t)[0] == Chunk(0, 5500)


def test_split_over_runs_on_to_the_next_gap_when_none_lies_within_the_limit():
    t = timing([(0, 34_000), (35_000, 36_000)])
    assert split_over(t) == [Chunk(0, 34_500), Chunk(34_500, 36_000)]


def test_split_over_leaves_a_single_long_word_whole_and_a_timing_without_speech_empty():
    assert split_over(timing([(1000, 50_000)])) == [Chunk(0, 50_000)]
    assert split_over(timing([], [(0, 5000)])) == []


def test_split_over_cuts_inside_a_pause_longer_than_the_limit():
    t = timing([(0, 1000), (100_000, 101_000)])
    chunks = split_over(t)
    assert all(c.end_ms - c.start_ms <= 30_000 for c in chunks)
    assert chunks[0].start_ms == 0
    assert chunks[-1].end_ms == 101_000
    assert all(left.end_ms == right.start_ms for left, right in pairwise(chunks))
    assert sum(c.start_ms <= 1000 <= c.end_ms for c in chunks) == 1  # the first word is whole in one chunk
    assert sum(c.start_ms <= 100_000 and c.end_ms >= 101_000 for c in chunks) == 1


def test_split_over_cuts_the_silence_before_the_first_word_and_after_the_last_to_end_ms():
    t = timing([(80_000, 81_000), (82_000, 83_000)])
    chunks = split_over(t, end_ms=200_000)
    assert chunks[0].start_ms == 0
    assert chunks[-1].end_ms == 200_000
    assert all(c.end_ms - c.start_ms <= 30_000 for c in chunks)
    assert all(left.end_ms == right.start_ms for left, right in pairwise(chunks))
    # Without an end the timeline stops at the last word, as before.
    assert split_over(t)[-1].end_ms == 83_000


def test_split_over_keeps_a_short_silence_at_the_ends_in_the_chunk_beside_it():
    t = timing([(1000, 40_000)])
    assert split_over(t, end_ms=41_000) == [Chunk(0, 41_000)]


def test_split_over_prefers_a_gap_to_the_inside_of_a_pause():
    t = timing([(0, 10_000), (12_000, 20_000), (21_000, 25_000), (80_000, 81_000)])
    assert split_over(t)[0] == Chunk(0, 20_500)  # the longest gap in the late half, not 30 s into the pause


def test_split_over_takes_at_most_half_a_second_of_a_long_pause_after_a_word_over_the_limit():
    t = timing([(0, 30_500), (90_000, 91_000)])
    assert split_over(t)[0] == Chunk(0, 31_000)  # the word crosses 30 s, so the cut is 500 ms into the pause after it


def test_split_over_does_not_leave_a_last_piece_under_one_second():
    t = timing([(0, 1000)])
    assert split_over(t, end_ms=30_001) == [Chunk(0, 30_001)]
    assert split_over(t, end_ms=60_005) == [Chunk(0, 30_000), Chunk(30_000, 60_005)]
    assert split_over(t, end_ms=60_999) == [Chunk(0, 30_000), Chunk(30_000, 60_999)]
    assert split_over(t, end_ms=61_000)[-1] == Chunk(60_000, 61_000)


@pytest.mark.parametrize(
    ("speech", "end_ms", "edges"),
    [
        pytest.param(
            [(0, 30_500)], 200_000, [0, *range(31_000, 181_001, 30_000), 200_000], id="the-last-word-crosses-the-limit"
        ),
        pytest.param([(0, 30_000)], 200_000, [*range(0, 180_001, 30_000), 200_000], id="a-silence-starts-at-the-limit"),
        pytest.param([(30_000, 40_000)], None, [0, 30_000, 40_000], id="a-silence-ends-at-the-limit"),
    ],
)
def test_split_over_keeps_the_limit_at_the_edges_of_a_silence(speech, end_ms, edges):
    assert split_over(timing(speech), end_ms=end_ms) == [Chunk(s, e) for s, e in pairwise(edges)]


def test_split_over_keeps_a_clip_of_exactly_the_limit_whole():
    speech = [(0, 10_000), (20_000, 25_000)]
    assert split_over(timing(speech), end_ms=30_000) == [Chunk(0, 30_000)]
    assert split_over(timing(speech), end_ms=30_001) == [Chunk(0, 15_000), Chunk(15_000, 30_001)]


@PROPERTY
@given(SPLIT_OVER_WORDS, TAILS)
def test_split_over_tiles_the_timeline_and_holds_every_word_whole(speech, tail):
    end = speech[-1][1] + (tail or 0)
    chunks = split_over(timing(speech), end_ms=None if tail is None else end)
    assert all(c.start_ms < c.end_ms for c in chunks)
    assert [c.start_ms for c in chunks] == [0, *(c.end_ms for c in chunks[:-1])]
    assert chunks[-1].end_ms == end
    assert [w for c in chunks for w in words_in(c, speech)] == speech


@PROPERTY
@given(SPLIT_OVER_WORDS, TAILS)
def test_split_over_passes_the_limit_only_for_a_word_across_it_or_a_last_piece_under_a_second(speech, tail):
    chunks = split_over(timing(speech), end_ms=None if tail is None else speech[-1][1] + tail)
    for chunk in chunks:
        limit = chunk.start_ms + 30_000
        latest = next((e + 500 for s, e in speech if s < limit < e), limit)
        assert chunk.end_ms <= latest + (999 if chunk is chunks[-1] else 0)
