# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import threading
from collections import defaultdict
from random import Random

import numpy as np
import pytest
import soundfile as sf

from ffmpeg_support import require_tool
from openvad_train.sources.swc import adapter as swc
from swc_support import add_article, make_swc_tree


@pytest.fixture
def swc_tree(tmp_path):
    return make_swc_tree(tmp_path)


def test_one_clip_per_aligned_article(swc_tree):
    clips = {c.clip_id: c for c in swc.clips(swc_tree)}
    assert sorted(clips) == ["dutch/Eee", "english/Aaa", "english/Bbb", "german/Ccc", "german/Ddd"]
    c = clips["english/Aaa"]
    assert (c.source, c.language, c.licence, c.offset_s, c.duration_s) == ("swc", "en", "CC BY-SA", 0.0, 2.0)
    assert c.path == "datasets/raw/swc/english/Aaa/audio.ogg"


# (audio file reader, article reader) of real articles that are one person; the forms are the corpus's.
SAME_PERSON = [
    [("[[User:Vikarino|Vikarino]]", "Vikarino"), ("Sarah Oltmanns", "Vikarino")],
    [("[[User:Mnntoino|Mnntoino]]", "[[Benutzer:mnntoino]]"), ("[[User:Mnntoino|Mnntoino]]", "mnntoino")],
    [("", "[[Denis Apel|Benutzer:Denis_Apel]]"), ("[[Denis Apel|Benutzer:Denis Apel]]", None)],
    [("Martin Schlederer (Sprecher)", "Martin Schlederer"), ("Reader: Martin Schlederer", "Martin Schlederer")],
    [("Blanki_Ostfalen", "Blanki Ostfalen"), ("[[User:Blanki Ostfalen|Blanki Ostfalen]]", "Blanki Ostfalen")],
    [("Spoken by:  Hi878  Sound editing by:  London Rook", None), ("Hi878", None)],
    [("SpeakThings:Mellerbeck", None), ("[[User:Mellerbeck|Mellerbeck]]", None)],
]


def test_reader_is_in_exactly_one_split(tmp_path):
    names = {}
    for i, group in enumerate(SAME_PERSON):
        for j, (audio, article) in enumerate(group):
            add_article(tmp_path, "german", f"g{i}_{j}", audio, article_reader=article)
            names[f"german/g{i}_{j}"] = i
    add_article(tmp_path, "german", "alone", "Verlagsgruppe Random House")
    by_person = defaultdict(set)
    for c in swc.clips(tmp_path):
        if c.clip_id in names:
            by_person[names[c.clip_id]].add((c.speaker, c.split))
    assert all(len(pairs) == 1 for pairs in by_person.values()), dict(by_person)
    assert len({next(iter(pairs))[0] for pairs in by_person.values()}) == len(SAME_PERSON)


def test_different_people_stay_apart(tmp_path):
    add_article(tmp_path, "german", "a", "Alice", article_reader="Alice")
    add_article(tmp_path, "german", "b", "Bob")
    assert len({c.speaker for c in swc.clips(tmp_path)}) == 2


def test_reader_forms_merge(swc_tree):
    speakers = {c.clip_id: c.speaker for c in swc.clips(swc_tree)}
    assert speakers["english/Aaa"] == speakers["english/Bbb"] == "jcb"
    assert speakers["german/Ddd"] == speakers["dutch/Eee"] == "zed q"
    assert speakers["german/Ccc"] == "zed q"


def readerless_hours(raw, languages=None):
    """The `readerless` report entry of one `clips` run."""
    report: dict = {}
    list(swc.clips(raw, languages, report))
    return report["readerless"]


# Words of 3.6 s are 0.001 h each (a longer one is masked, not speech), so the hours below are exact thousandths.
ONE_MILLI_HOUR = [(0, 3600)]
TWO_MILLI_HOURS = [(0, 3600), (5000, 8600)]


def test_an_article_without_a_reader_is_left_out_and_counted_by_articles_and_hours(tmp_path):
    # A one-part English article of 0.001 h and a two-part German one of 0.002 h (one article, not two), beside an
    # article that has a reader.
    add_article(tmp_path, "english", "Anon", None, words=ONE_MILLI_HOUR, seconds=5.0, boilerplate=False)
    add_article(tmp_path, "german", "Anon2", "", parts=(5.0, 5.0), words=TWO_MILLI_HOURS, boilerplate=False)
    add_article(tmp_path, "german", "Kept", "Alice")
    report: dict = {}
    clips = list(swc.clips(tmp_path, report=report))
    assert [c.clip_id for c in clips] == ["german/Kept"]
    assert report["readerless"] == {"articles": 2, "hours": pytest.approx(0.003)}
    assert report["eight_khz"] == []


def thirty_german_readers(tmp_path):
    """Thirty one-article readers of 1 to 10 aligned seconds each, from a fixed seed."""
    random = Random(0)
    for i in range(30):
        words = [(0, round(random.uniform(1, 10) * 1000))]
        add_article(tmp_path, "german", f"a{i:02}", f"reader{i}", words=words, seconds=20.0)
    return {c.clip_id: (c.speaker, c.split) for c in swc.clips(tmp_path)}


def test_the_readers_splits_do_not_move_when_articles_without_a_reader_are_left_out(tmp_path):
    # Reader hours never counted these articles, so the readers' splits are what they were with the articles gone.
    before = thirty_german_readers(tmp_path)
    for i in range(10):
        add_article(tmp_path, "german", f"anon{i}", None, words=[(0, 4500)], seconds=20.0)
    assert {c.clip_id: (c.speaker, c.split) for c in swc.clips(tmp_path)} == before


def test_the_count_of_a_slice_names_only_the_languages_asked_for(tmp_path):
    add_article(tmp_path, "german", "Anon", None, words=ONE_MILLI_HOUR, seconds=10.0)
    add_article(tmp_path, "english", "Anon", None, words=TWO_MILLI_HOURS, seconds=10.0)
    add_article(tmp_path, "english", "Anon2", None, words=TWO_MILLI_HOURS, seconds=10.0)
    assert readerless_hours(tmp_path, {"de"}) == {"articles": 1, "hours": pytest.approx(0.001)}
    assert readerless_hours(tmp_path, {"en"}) == {"articles": 2, "hours": pytest.approx(0.004)}
    assert readerless_hours(tmp_path) == {"articles": 3, "hours": pytest.approx(0.005)}


def test_nothing_is_counted_when_every_article_has_a_reader(swc_tree):
    assert readerless_hours(swc_tree) == {"articles": 0, "hours": 0.0}


def test_an_8_khz_article_without_a_reader_counts_as_without_a_reader_only(tmp_path):
    add_article(tmp_path, "german", "Low", None, rate=8000)
    add_article(tmp_path, "german", "LowKept", "Alice", rate=8000)
    report: dict = {}
    assert list(swc.clips(tmp_path, report=report)) == []
    assert report["eight_khz"] == ["german/LowKept"]
    assert report["readerless"]["articles"] == 1


@pytest.mark.parametrize(
    ("raw", "name"),
    [
        ("[[User:Zanimum|Nicholas Moreau]]", "zanimum"),
        ("user at projectJcbwikipedianl", "jcb"),
        ("original uploaderAfrocatzwikipediaen", "afrocatz"),
        ("User at projectTdxiangwikipediaen.", "tdxiang"),
        ("user at projectWouter Druwéwikipedianl<br/>\n(original textnobold=11=Wouter)", "wouter druwé"),
        ("Original uploader was [[:nl:User:Jcb|Jcb]] at [http://nl.wikipedia.org nl.wikipedia]", "jcb"),
        ("[[:en:User:Alexkillby|Alexkillby]] ([[:en:User talk:Alexkillby|talk]])", "alexkillby"),
        ("[[User:Jcb|Jcb]] and [[User:VR-Land|VR-Land]]", "jcb"),
        ("[[w:en:User:CaptainComedy|James Avestruz]]", "captaincomedy"),
        ("Author assumed[[User:Kander|Kander]]", "kander"),
        ("[[Denis Apel|Benutzer:Denis Apel]]", "denis apel"),
        ("[[Die.keimzelle]]", "die.keimzelle"),
        ("[[Benutzer:mnntoino]]", "mnntoino"),
        ("Simon Jäckel [[Benutzer:Ahdar-Ruafo]]", "ahdar-ruafo"),
        ("Spoken by:  Hi878  Sound editing by:  London Rook", "hi878"),
        ("SpeakThings:Mellerbeck", "mellerbeck"),
        (":nl:Paus", "paus"),
        ("Synon~commonswiki", "synon"),
        ("S_Whistler", "s whistler"),
        ("Verlagsgruppe Random House", "verlagsgruppe random house"),
        ("", None),
        (None, None),
    ],
)
def test_reader_name_rules(raw, name):
    assert swc.reader_name(raw) == name


def test_article_readers_take_both_fields():
    info = {"article_parsed": {"reader": "Blik"}, "audio_file_parsed": {"reader": "[[User:Blik|Blik]]"}}
    assert swc.article_readers(info) == {"blik"}
    assert swc.article_readers({"article_parsed": {"reader": "A"}, "audio_file_parsed": {"reader": "B"}}) == {"a", "b"}
    assert swc.article_readers({"article_parsed": {"reader": None}, "audio_file_parsed": None}) == set()


def test_merge_readers_joins_connected_components_to_the_first_name():
    merged = swc.merge_readers([{"b", "c"}, {"c", "d"}, {"x"}, {"a", "d"}])
    assert merged == {"a": "a", "b": "a", "c": "a", "d": "a", "x": "x"}


def de(hours: dict[str, float]) -> dict[str, dict[str, float]]:
    return {reader: {"de": h} for reader, h in hours.items()}


def test_split_assignment_follows_aligned_hours_not_reader_count():
    hours = {f"r{i}": 0.25 for i in range(40)} | {"big": 20.0, "bigger": 40.0}
    got = swc.assign_splits(de(hours))
    assert got["bigger"] == "train"  # over the cap
    placed = {s: sum(min(hours[r], swc.SPEAKER_CAP_HOURS) for r in hours if got[r] == s) for s in swc.SPLIT_SHARES}
    total = sum(placed.values())
    assert placed["validation"] / total == pytest.approx(0.1, abs=0.04)
    assert placed["test"] / total == pytest.approx(0.1, abs=0.04)


def test_equal_readers_split_8_1_1():
    got = swc.assign_splits(de({f"r{i}": 2.0 for i in range(10)}))
    assert sorted(got.values()) == ["test"] + ["train"] * 8 + ["validation"]


def test_a_small_language_with_one_dominant_reader_still_has_validation_and_test():
    got = swc.assign_splits(de({"jcb": 66.1} | {f"r{i}": 1.0 for i in range(20)}))
    assert got["jcb"] == "train"
    assert {"validation", "test"} <= set(got.values())


def test_assign_splits_is_deterministic_and_independent_of_input_order():
    hours = {f"r{i}": 0.5 + i % 7 for i in range(60)}
    assert swc.assign_splits(de(hours)) == swc.assign_splits(de(dict(reversed(hours.items()))))
    assert swc.assign_splits({}) == {}


def test_readers_in_both_languages_split_8_1_1_in_each(tmp_path):
    for i in range(10):
        add_article(tmp_path, "german", f"d{i}", f"reader{i}")
        add_article(tmp_path, "english", f"e{i}", f"reader{i}")
    by_language = defaultdict(lambda: defaultdict(int))
    for c in swc.clips(tmp_path):
        by_language[c.language][c.split] += 1
    assert by_language["de"] == by_language["en"] == {"train": 8, "validation": 1, "test": 1}


def test_only_gaps_beside_unaligned_tokens_are_masked(swc_tree):
    t = next(swc.timings(swc_tree, swc.clips(swc_tree)))
    assert (t.clip_id, t.kind) == ("english/Aaa", "word")
    assert t.speech_ms == [(100, 300), (450, 600), (700, 800)]
    # The intro leads, the outro trails and the ignored block counts for nothing; 600 to 700 has no unaligned token.
    assert t.mask_ms == [(0, 100), (300, 450), (800, 2000)]


def test_duration_falls_back_to_ffprobe_for_files_libsndfile_cannot_open(swc_tree, monkeypatch):
    require_tool("ffprobe")

    def refuse(_):
        raise sf.LibsndfileError(1, "unimplemented format")

    monkeypatch.setattr(swc.sf, "info", refuse)
    duration, rate = swc.audio_header(swc_tree / "english/Aaa/audio.ogg")
    assert (duration, rate) == (pytest.approx(2.0, abs=0.05), 16000)
    add_article(swc_tree, "english", "Low", None, rate=8000)
    assert swc.audio_header(swc_tree / "english/Low/audio.ogg")[1] == 8000


def test_never_aligned_clip_edges_are_masked_without_unaligned_tokens(tmp_path):
    add_article(tmp_path, "german", "Edges", "Alice", words=[(100, 300), (400, 500)], boilerplate=False)
    t = next(swc.timings(tmp_path, swc.clips(tmp_path)))
    assert t.speech_ms == [(100, 300), (400, 500)]
    assert t.mask_ms == [(0, 100), (500, 2000)]


def test_a_clip_without_an_aligned_word_is_masked_whole(tmp_path):
    add_article(tmp_path, "german", "Empty", "Alice", words=[None, None])
    t = next(swc.timings(tmp_path, swc.clips(tmp_path)))
    assert (t.speech_ms, t.mask_ms) == ([], [(0, 2000)])


def word_timing(tmp_path, words, seconds=30.0):
    add_article(tmp_path, "german", "Gaps", "Alice", words=words, boilerplate=False, seconds=seconds)
    return next(swc.timings(tmp_path, swc.clips(tmp_path)))


@pytest.mark.parametrize(
    ("words", "speech", "mask"),
    [
        pytest.param(  # an inner gap of two seconds is masked and a shorter one is not
            [(100, 300), (2300, 2500), (4499, 4600)],
            [(100, 300), (2300, 2500), (4499, 4600)],
            [(0, 100), (300, 2300), (4600, 30000)],
            id="inner-gap",
        ),
        pytest.param(  # a word of five seconds stays and a longer one becomes a mask, over the gaps beside it too
            [(100, 5100), (5200, 10_201), (10_300, 10_400)],
            [(100, 5100), (10_300, 10_400)],
            [(0, 100), (5100, 10_300), (5200, 10_201), (10_400, 30000)],
            id="over-long-word",
        ),
        pytest.param(  # an over-long first or last word falls inside the edge masks
            [(100, 6000), (6100, 6200), (6300, 12_000)],
            [(6100, 6200)],
            [(0, 6100), (100, 6000), (6200, 30000), (6300, 12_000)],
            id="over-long-edge-words",
        ),
        pytest.param([(100, 6000)], [], [(0, 30000)], id="only-over-long-words"),
    ],
)
def test_word_timing_masks_long_gaps_and_over_long_words(tmp_path, words, speech, mask):
    t = word_timing(tmp_path, words)
    assert (t.speech_ms, t.mask_ms) == (speech, mask)


def test_a_slice_and_the_full_build_give_every_reader_the_same_split(tmp_path):
    # Hours that differ per language: split on the German hours alone, 10 of these 30 readers would move.
    random = Random(0)
    for i in range(30):
        for language in ("german", "english"):
            words = [(0, round(random.uniform(1, 10) * 1000))]
            add_article(tmp_path, language, f"{language[:2]}{i}", f"reader{i}", words=words, seconds=20.0)
    full = {c.clip_id: (c.speaker, c.split) for c in swc.clips(tmp_path)}
    sliced = {c.clip_id: (c.speaker, c.split) for c in swc.clips(tmp_path, {"de"})}
    assert sliced
    assert {k: v for k, v in full.items() if k.startswith("german/")} == sliced
    assert {c.language for c in swc.clips(tmp_path, {"de"})} == {"de"}


def test_a_multi_part_article_gives_one_clip_per_part_with_rebased_words(tmp_path):
    # Word times run over the concatenation of the parts (1.0 s then 1.5 s); the word 900 to 1300 crosses the boundary.
    words = [(100, 300), (900, 1300), (1500, 1800)]
    add_article(tmp_path, "german", "Multi", "Alice", parts=(1.0, 1.5), words=words, boilerplate=False)
    got = list(swc.clips(tmp_path))
    assert [(c.clip_id, c.path, c.duration_s) for c in got] == [
        ("german/Multi#1", "datasets/raw/swc/german/Multi/audio1.ogg", 1.0),
        ("german/Multi#2", "datasets/raw/swc/german/Multi/audio2.ogg", 1.5),
    ]
    first, second = swc.timings(tmp_path, got)
    assert (first.speech_ms, first.mask_ms) == ([(100, 300), (900, 1000)], [(0, 100)])
    assert (second.speech_ms, second.mask_ms) == ([(0, 300), (500, 800)], [(800, 1500)])


def clear_caches():
    swc._headers.cache_clear()
    swc._ends.cache_clear()


def set_rate(path, rate):
    """Rewrite an article's audio file at another sample rate; the length stays the same."""
    seconds = sf.info(path).duration
    sf.write(path, np.zeros(int(rate * seconds)), rate, format="OGG", subtype="VORBIS")
    clear_caches()


def test_an_8_khz_article_is_left_out_and_reported_and_the_splits_stay(tmp_path):
    # Splits come from every article's hours, the 8 kHz ones included, so the other clips keep their reader and split.
    before = thirty_german_readers(tmp_path)
    low = [f"german/a{i:02}" for i in (3, 11, 12, 20, 29)]
    for clip_id in low:
        set_rate(tmp_path / clip_id / "audio.ogg", 8000)
    report: dict = {}
    after = {c.clip_id: (c.speaker, c.split) for c in swc.clips(tmp_path, report=report)}
    assert report["eight_khz"] == low
    assert after == {k: v for k, v in before.items() if k not in low}
    assert len(after) == 25


def test_the_report_of_a_slice_names_only_the_languages_asked_for(tmp_path):
    add_article(tmp_path, "german", "Low", "Alice", rate=8000)
    add_article(tmp_path, "english", "Low", "Bob", rate=8000)
    report: dict = {}
    assert list(swc.clips(tmp_path, {"de"}, report)) == []
    assert report["eight_khz"] == ["german/Low"]


def test_other_rates_are_still_read_and_nothing_is_reported_for_them(tmp_path):
    add_article(tmp_path, "german", "Mid", "Alice", rate=11025)
    add_article(tmp_path, "german", "Full", "Bob")
    report: dict = {}
    assert [c.clip_id for c in swc.clips(tmp_path, report=report)] == ["german/Full", "german/Mid"]
    assert report["eight_khz"] == []


@pytest.mark.parametrize("dropped", [1, 2])
def test_an_8_khz_part_of_a_multi_part_article_is_left_out_and_the_other_keeps_its_split_and_timings(tmp_path, dropped):
    # The dropped part still counts in the article's timeline, so a second part keeps its rebased words.
    words = [(100, 300), (900, 1300), (1500, 1800)]
    add_article(tmp_path, "german", "Multi", "Alice", parts=(1.0, 1.5), words=words, boilerplate=False)
    both = list(swc.clips(tmp_path))
    set_rate(tmp_path / f"german/Multi/audio{dropped}.ogg", 8000)
    report: dict = {}
    got = list(swc.clips(tmp_path, report=report))
    kept = 2 - dropped  # the index in `both` of the part that stays
    assert [c.clip_id for c in got] == [f"german/Multi#{kept + 1}"]
    assert report["eight_khz"] == [f"german/Multi#{dropped}"]
    assert (got[0].speaker, got[0].split) == (both[kept].speaker, both[kept].split)
    # The absolute values are pinned in test_a_multi_part_article_gives_one_clip_per_part_with_rebased_words.
    assert list(swc.timings(tmp_path, got)) == [list(swc.timings(tmp_path, both))[kept]]


# A padded part: real audio first, then digital silence to the header's length (the 21 reserved-talker files of one
# SWC reader are padded to 300 s grids). Vorbis blocks smear the edge by about one block, 0.13 s at 16 kHz.
EDGE_S = 0.2


def test_a_part_padded_with_digital_silence_ends_where_its_audio_does(tmp_path):
    add_article(tmp_path, "english", "Padded", "Alice", seconds=30.0, tails={"audio.ogg": 22.0})
    (clip,) = swc.clips(tmp_path)
    assert clip.duration_s == pytest.approx(8.0, abs=EDGE_S)
    assert clip.duration_s < swc.audio_header(tmp_path / "english/Padded/audio.ogg")[0] == pytest.approx(30.0, abs=0.05)


def test_a_silent_tail_longer_than_one_scan_block_is_found_in_several_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(swc, "_TAIL_SCAN_S", 4.0)
    add_article(tmp_path, "english", "Padded", "Alice", seconds=30.0, tails={"audio.ogg": 22.0})
    assert next(swc.clips(tmp_path)).duration_s == pytest.approx(8.0, abs=EDGE_S)


@pytest.mark.parametrize(
    "article",
    [
        pytest.param({"tails": {"audio.ogg": 0.0}}, id="no-silent-tail"),
        # A part that merely ends in a short stretch of zeros is indexed as before; only a tail the probe covers goes.
        pytest.param({"tails": {"audio.ogg": 3.0}}, id="silence-shorter-than-the-probe"),
        pytest.param({}, id="silent-throughout"),
    ],
)
def test_a_part_without_a_tail_the_probe_covers_keeps_the_header_length(tmp_path, article):
    add_article(tmp_path, "english", "Plain", "Alice", seconds=12.0, **article)
    (clip,) = swc.clips(tmp_path)
    assert clip.duration_s == swc.audio_header(tmp_path / "english/Plain/audio.ogg")[0]


def test_a_part_libsndfile_cannot_read_keeps_the_header_length(tmp_path, monkeypatch):
    add_article(tmp_path, "english", "Padded", "Alice", seconds=30.0, tails={"audio.ogg": 22.0})

    def refuse(*_):
        raise sf.LibsndfileError(1, "unimplemented format")

    monkeypatch.setattr(swc.sf, "SoundFile", refuse)
    assert next(swc.clips(tmp_path)).duration_s == pytest.approx(30.0, abs=0.05)


def test_padding_shortens_a_clip_and_leaves_every_word_time_alone(tmp_path):
    # The words run over the concatenation of the header lengths (12 s, then 3 s), so part 2 starts at 12 s whatever
    # part 1 holds after its audio; only the clip's length changes.
    words = [(100, 300), (900, 1300), (12_500, 12_800)]
    padded, plain = tmp_path / "padded", tmp_path / "plain"
    add_article(padded, "german", "Multi", "Alice", parts=(12.0, 3.0), words=words, tails={"audio1.ogg": 8.0})
    add_article(plain, "german", "Multi", "Alice", parts=(12.0, 3.0), words=words)
    got, ref = list(swc.clips(padded)), list(swc.clips(plain))
    assert [c.duration_s for c in ref] == [12.0, 3.0]
    assert got[0].duration_s == pytest.approx(4.0, abs=EDGE_S)
    assert got[1].duration_s == 3.0
    assert list(swc.timings(padded, got)) == list(swc.timings(plain, ref))
    first, second = swc.timings(padded, got)
    assert (first.speech_ms, second.speech_ms) == ([(100, 300), (900, 1300)], [(500, 800)])


def test_an_8_khz_part_beside_a_padded_part_is_left_out_and_the_padded_part_is_still_cut(tmp_path):
    add_article(tmp_path, "german", "Multi", "Alice", parts=(12.0, 12.0), tails={"audio1.ogg": 8.0})
    set_rate(tmp_path / "german/Multi/audio2.ogg", 8000)
    report: dict = {}
    (clip,) = swc.clips(tmp_path, report=report)
    assert clip.clip_id == "german/Multi#1"
    assert clip.duration_s == pytest.approx(4.0, abs=EDGE_S)
    assert report["eight_khz"] == ["german/Multi#2"]


def test_parts_are_ordered_by_number_not_by_name(tmp_path):
    add_article(tmp_path, "german", "Ten", "Alice", parts=(0.2,) * 10)
    assert [c.clip_id.split("#")[1] for c in swc.clips(tmp_path)] == [str(i) for i in range(1, 11)]


def test_an_aligned_article_without_audio_is_an_error(tmp_path):
    add_article(tmp_path, "german", "Lost", "Alice")
    (tmp_path / "german/Lost/audio.ogg").unlink()
    with pytest.raises(FileNotFoundError, match="without audio"):
        list(swc.clips(tmp_path))


def overlapping_header_reads(monkeypatch) -> list[int]:
    """Hold the first header read until a second one starts, so that reads in parallel overlap however slowly the
    machine runs them, and record how many ran at once; the list ends up holding the maximum.
    """
    real, running, most, lock = swc.audio_header, [0], [0], threading.Lock()
    overlapped, first = threading.Event(), threading.Lock()

    def held(audio):
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
            if running[0] > 1:
                overlapped.set()
        if first.acquire(blocking=False):
            overlapped.wait(timeout=30)  # a serial read never overlaps: the caller's `most` check fails, no hang
        try:
            return real(audio)
        finally:
            with lock:
                running[0] -= 1

    monkeypatch.setattr(swc, "audio_header", held)
    return most


def eight_articles(tmp_path):
    for i in range(8):
        add_article(tmp_path, "german", f"a{i}", f"reader{i}")
    return tmp_path


def test_clips_read_the_articles_over_threads_and_give_what_a_serial_read_gives(tmp_path, monkeypatch):
    raw = eight_articles(tmp_path)
    serial = list(swc.clips(raw))
    clear_caches()
    most = overlapping_header_reads(monkeypatch)
    assert list(swc.clips(raw)) == serial
    assert most[0] > 1


def test_timings_read_the_articles_over_threads_and_give_what_a_serial_read_gives(tmp_path, monkeypatch):
    raw = eight_articles(tmp_path)
    got = list(swc.clips(raw))
    serial = list(swc.timings(raw, got))
    clear_caches()
    most = overlapping_header_reads(monkeypatch)
    assert list(swc.timings(raw, got)) == serial
    assert most[0] > 1


def test_an_error_comes_from_the_first_broken_article_in_order(tmp_path, monkeypatch):
    raw = eight_articles(tmp_path)
    for i in (2, 5):
        (raw / f"german/a{i}/audio.ogg").unlink()
    overlapping_header_reads(monkeypatch)
    with pytest.raises(FileNotFoundError, match=r"german/a2: an aligned article without audio"):
        list(swc.clips(raw))


def test_a_reader_of_two_languages_gets_one_split(tmp_path):
    # Twelve readers, each in German and English with different aligned hours per language, so placing each
    # language on its own would send some of them to different splits.
    for i in range(12):
        reader = f"reader{i}"
        add_article(tmp_path, "german", f"d{i}", reader, words=[(0, 1000 * (1 + i % 5))], seconds=10.0)
        add_article(tmp_path, "english", f"e{i}", reader, words=[(0, 1000 * (1 + (i * 3) % 7))], seconds=10.0)
    splits = defaultdict(set)
    for c in swc.clips(tmp_path):
        splits[c.speaker].add(c.split)
    assert len(splits) == 12
    assert all(len(s) == 1 for s in splits.values()), dict(splits)


def test_a_bilingual_reader_counts_in_every_language_and_goes_to_train_over_the_cap_in_total():
    # r3 reads 9 h in total, over the 8 h cap, though neither of its languages alone is; without the cap it
    # would go to validation.
    over_cap = {"r0": {"de": 3.0, "en": 4.0}, "r1": {"en": 3.0}, "r2": {"en": 1.0}, "r3": {"de": 4.0, "en": 5.0}}
    assert swc.assign_splits(over_cap)["r3"] == "train"
    singles = {f"de{i}": {"de": 1.0} for i in range(3)} | {f"en{i}": {"en": 1.0} for i in range(3)}
    hours = {"mixed": {"de": 1.0, "en": 5.0}} | singles
    with_german = swc.assign_splits(hours)
    english_only = swc.assign_splits(hours | {"mixed": {"en": 5.0}})
    # mixed's German hour moves de0 from train to validation
    assert (with_german["de0"], english_only["de0"]) == ("validation", "train")


def test_a_reader_is_placed_by_its_largest_language():
    # r1 reads 2 h in English, its largest language, where r0's 6 h already fill train; by its smallest language
    # (German, 0.5 h) it would go to train.
    got = swc.assign_splits({"r0": {"de": 1.0, "en": 6.0}, "r1": {"de": 0.5, "en": 2.0}})
    assert got["r1"] == "validation"


def test_ordinary_readers_keep_each_languages_shares_near_80_10_10():
    hours = {f"de{i}": {"de": 1.0 + i % 4} for i in range(80)}
    hours |= {f"en{i}": {"en": 1.0 + i % 3} for i in range(80)}
    hours |= {f"both{i}": {"de": 1.0 + i % 2, "en": 1.0 + i % 3} for i in range(20)}
    got = swc.assign_splits(hours)
    for language in ("de", "en"):
        per_split = defaultdict(float)
        for reader, by_language in hours.items():
            if language in by_language:
                per_split[got[reader]] += by_language[language]
        total = sum(per_split.values())
        assert per_split["train"] / total == pytest.approx(0.8, abs=0.06)
        assert per_split["validation"] / total == pytest.approx(0.1, abs=0.05)
        assert per_split["test"] / total == pytest.approx(0.1, abs=0.05)
