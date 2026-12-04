# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import pytest

from as_is_support import make_ami_tree, write_noise
from openvad_train.sources.ami import adapter as ami


@pytest.fixture
def ami_tree(tmp_path):
    return make_ami_tree(tmp_path / "datasets/raw/ami")


def split_of(raw, meeting):
    (split,) = {c.split for c in ami.clips(raw) if c.clip_id.startswith(meeting)}
    return split


def one_timing(raw, meeting="ES2002a", channel=0):
    clip = next(c for c in ami.clips(raw) if c.clip_id == f"{meeting}.Headset-{channel}")
    (timing,) = ami.timings(raw, [clip])
    return timing


def test_only_spoken_words_are_speech(ami_tree):
    # Punctuation, vocal sounds (laughter), disfluency markers, a backwards interval and a word without times are not.
    t = one_timing(ami_tree)
    assert (t.speech_ms, t.mask_ms, t.kind) == ([(1000, 1500), (4000, 4500)], [], "word")


def test_ami_splits_follow_partition(ami_tree):
    assert split_of(ami_tree, "ES2002a") == "train"
    assert split_of(ami_tree, "ES2011a") == "validation"
    assert split_of(ami_tree, "ES2004a") == "test"


def test_a_headset_the_fetch_listed_as_missing_gives_no_clip(ami_tree):
    ids = {c.clip_id for c in ami.clips(ami_tree)}
    assert "ES2002a.Headset-0" in ids
    assert "ES2002a.Headset-1" not in ids


def test_ami_clip_fields(ami_tree):
    c = next(c for c in ami.clips(ami_tree) if c.clip_id == "ES2011a.Headset-1")
    assert (c.source, c.language, c.speaker, c.licence, c.offset_s, c.duration_s, c.transcript) == (
        "ami",
        "en",
        "FEE004",
        "CC BY-NC-SA 2.0 (OpenSLR 16 copy; Edinburgh states CC BY 4.0)",
        0.0,
        6.0,
        None,
    )
    assert c.path == "datasets/raw/ami/audio/ES2011a/ES2011a.Headset-1.wav"


def test_each_headset_is_labelled_by_its_wearer_not_by_the_other_participants(ami_tree):
    first, second = one_timing(ami_tree, "ES2011a", 0), one_timing(ami_tree, "ES2011a", 1)
    assert first.speech_ms == [(1000, 1500), (4000, 4500)]
    assert second.speech_ms == [(11000, 11500), (14000, 14500)]


def test_a_meeting_outside_the_partition_gives_no_clip(ami_tree):
    # ES2001 is in no split; its headset is on disk and listed in meetings.xml.
    meetings = ami_tree / "annotations/corpusResources/meetings.xml"
    extra = '<meeting observation="ES2001a"><speaker channel="0" nxt_agent="A" global_name="MIO007"/></meeting>'
    meetings.write_text(meetings.read_text().replace("</nite:root>", extra + "</nite:root>"))
    write_noise(ami_tree / "audio/ES2001a/ES2001a.Headset-0.wav", 1.0)
    assert not any(c.clip_id.startswith("ES2001a") for c in ami.clips(ami_tree))
    assert len(list(ami.clips(ami_tree))) == 5


def test_clips_come_in_meeting_and_channel_order_whatever_the_order_of_meetings_xml(ami_tree):
    meetings = (ami_tree / "annotations/corpusResources/meetings.xml").read_text()
    assert meetings.index("ES2011a") < meetings.index("ES2004a")  # the fixture is out of order, or this means nothing
    assert [c.clip_id for c in ami.clips(ami_tree)] == [
        "ES2002a.Headset-0",
        "ES2004a.Headset-0",
        "ES2004a.Headset-1",
        "ES2011a.Headset-0",
        "ES2011a.Headset-1",
    ]


@pytest.mark.parametrize(
    ("words", "speech"),
    [
        pytest.param([(1.5, 2.0), (1.0, 1.6)], [(1000, 2000)], id="overlapping-words-out-of-order-are-one-run"),
        pytest.param([(1.0, 1.0), (2.0, 2.5)], [(2000, 2500)], id="a-zero-length-word-is-not-speech"),
        pytest.param([(1.005, 1.505)], [(1005, 1505)], id="a-time-is-rounded-to-the-millisecond"),
    ],
)
def test_the_words_of_a_participant_are_sorted_merged_and_rounded_to_the_millisecond(ami_tree, words, speech):
    elements = "".join(f'<w starttime="{s}" endtime="{e}">word</w>' for s, e in words)
    (ami_tree / "annotations/words/ES2002a.A.words.xml").write_text(f"<words>{elements}</words>")
    assert one_timing(ami_tree).speech_ms == speech


def test_ami_is_english_only_and_a_subset_keeps_the_splits(ami_tree):
    full = {c.clip_id: c.split for c in ami.clips(ami_tree)}
    assert {c.clip_id: c.split for c in ami.clips(ami_tree, {"en"})} == full
    assert list(ami.clips(ami_tree, {"de"})) == []
