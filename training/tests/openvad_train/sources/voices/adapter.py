# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

from collections import defaultdict

import numpy as np
import pytest
import soundfile as sf

from as_is_support import (
    DEV_CLEAN_SPEAKERS,
    TRAIN_100_SPEAKERS,
    TRAIN_360_SPEAKERS,
    VOICES_DELAY_SAMPLES,
    VOICES_WORDS_MS,
    make_voices_tree,
    noise,
)
from openvad_train.sources.voices import adapter as voices


@pytest.fixture
def voices_tree(tmp_path):
    return make_voices_tree(tmp_path / "datasets/raw/voices")


def test_voices_speaker_rules(voices_tree):
    clips = list(voices.clips(voices_tree))
    assert not any(c.speaker in DEV_CLEAN_SPEAKERS for c in clips)
    assert {c.split for c in clips if c.speaker in TRAIN_100_SPEAKERS} == {"train"}
    assert {c.speaker for c in clips} == TRAIN_100_SPEAKERS | TRAIN_360_SPEAKERS


def test_the_train_clean_360_speakers_are_split_by_speaker_into_all_three_splits(voices_tree):
    by = defaultdict(set)
    for c in voices.clips(voices_tree):
        by[c.speaker].add(c.split)
    assert all(len(splits) == 1 for splits in by.values())  # also the speaker re-recorded in the devkit's test folder
    assert {next(iter(by[s])) for s in TRAIN_360_SPEAKERS} == {"train", "validation", "test"}


def test_voices_distractors_are_not_used(voices_tree):
    assert not any("distractor" in c.path for c in voices.clips(voices_tree))
    assert len(list(voices.clips(voices_tree))) == len(TRAIN_100_SPEAKERS) + len(TRAIN_360_SPEAKERS) + 1


def test_voices_clip_fields_and_the_whole_recording(voices_tree):
    c = next(c for c in voices.clips(voices_tree) if c.speaker == "0083")
    assert (c.source, c.language, c.licence, c.offset_s, c.duration_s, c.transcript) == (
        "voices",
        "en",
        "CC BY 4.0",
        0.0,
        3.0,
        None,
    )
    assert c.path.startswith("datasets/raw/voices/VOiCES_devkit/distant-16k/speech/train/rm1/musi/sp0083/")


def test_a_slice_and_the_full_build_give_every_clip_the_same_split(voices_tree):
    full = {c.clip_id: c.split for c in voices.clips(voices_tree)}
    assert {c.clip_id: c.split for c in voices.clips(voices_tree, {"en"})} == full
    assert list(voices.clips(voices_tree, {"de"})) == []


def test_a_speaker_from_a_set_without_a_rule_is_refused(voices_tree):
    table = voices_tree / "VOiCES_devkit/references/Lab41-SRI-VOiCES-speaker-gender-dataset.tbl"
    table.write_text(table.read_text().replace("0083 F train-clean-100", "0083 F test-clean"))
    with pytest.raises(ValueError, match="no rule"):
        list(voices.clips(voices_tree))


def test_the_lag_is_that_of_the_recording_behind_its_source_in_either_direction_under_noise():
    source = noise(2.0, seed=1)
    for lag in (0, VOICES_DELAY_SAMPLES, 1000, -300):
        delayed = np.roll(source, lag) * 0.3 + noise(2.0, seed=2) * 0.05
        assert voices._lag_samples(delayed, source, 16000) == lag


def test_a_lag_of_three_eighths_of_a_second_is_found_and_one_beyond_the_window_is_not():
    source = noise(2.0, seed=1)
    assert voices._lag_samples(np.roll(source, 6000), source, 16000) == 6000  # 0.375 s
    assert abs(voices._lag_samples(np.roll(source, 12000), source, 16000)) <= voices.MAX_DELAY_S * 16000  # 0.75 s


@pytest.mark.parametrize("source_too", [False, True], ids=["source-at-16-khz", "source-at-8-khz-too"])
def test_a_recording_that_is_not_at_16_khz_or_not_at_the_rate_of_its_source_is_refused(voices_tree, source_too):
    # A speaker `clips` keeps: the tree also holds dev-clean speakers, whose recordings are never read.
    recordings = sorted((voices_tree / "VOiCES_devkit/distant-16k/speech/train").rglob("*.wav"))
    recording = next(r for r in recordings if "-sp0083-" in r.name)
    sf.write(recording, noise(1.0), 8000)
    if source_too:
        (source,) = (voices_tree / "VOiCES_devkit/source-16k/train/sp0083").glob("*.wav")
        sf.write(source, noise(1.0), 8000)
    with pytest.raises(ValueError, match="Hz"):
        list(voices.clips(voices_tree))


def test_the_words_of_the_source_alignment_are_shifted_by_the_measured_delay(voices_tree):
    clips = [c for c in voices.clips(voices_tree) if c.speaker == "0083"]
    (t,) = voices.timings(voices_tree, clips)
    shift = VOICES_DELAY_SAMPLES // 16
    assert (t.clip_id, t.kind, t.mask_ms) == (clips[0].clip_id, "word", [])
    assert t.speech_ms == [(VOICES_WORDS_MS[0] + shift, VOICES_WORDS_MS[1] + shift)]


def test_a_word_shifted_past_the_recording_is_cut_to_it(voices_tree):
    grid = voices_tree.parent / "librispeech-alignments/train-clean-100/83/9000/83-9000-0001.TextGrid"
    grid.write_text(
        grid.read_text().replace('xmax = 1.5\n            text = "word"', 'xmax = 2.995\n            text = "word"')
    )
    clip = next(c for c in voices.clips(voices_tree) if c.speaker == "0083")
    (t,) = voices.timings(voices_tree, [clip])
    assert t.speech_ms == [(510, 3000)]


@pytest.mark.parametrize(
    ("lag", "shift_ms"),
    [
        pytest.param(24, 2, id="1.5-ms-is-not-truncated"),
        pytest.param(8, 0, id="0.5-ms-goes-to-the-even-neighbour-not-up"),
        pytest.param(40, 2, id="2.5-ms-goes-to-the-even-neighbour-not-up"),
    ],
)
def test_a_delay_is_rounded_to_the_millisecond_not_truncated(voices_tree, monkeypatch, lag, shift_ms):
    clips = [c for c in voices.clips(voices_tree) if c.speaker == "0083"]
    monkeypatch.setattr(voices, "_lags_samples", lambda _raw, cs: {c.clip_id: lag for c in cs})
    (t,) = voices.timings(voices_tree, clips)
    assert t.speech_ms == [(VOICES_WORDS_MS[0] + shift_ms, VOICES_WORDS_MS[1] + shift_ms)]


@pytest.mark.parametrize(
    ("words", "speech"),
    [
        pytest.param(
            [(1.0, 2.0, "b"), (0.5, 1.5, "a")], [(510, 2010)], id="overlapping-words-out-of-order-are-one-run"
        ),
        pytest.param([(0.5, 0.5, "a"), (1.0, 2.0, "b")], [(1010, 2010)], id="a-zero-length-word-is-not-speech"),
    ],
)
def test_the_shifted_words_are_sorted_and_merged_and_an_empty_word_is_dropped(voices_tree, words, speech):
    grid = voices_tree.parent / "librispeech-alignments/train-clean-100/83/9000/83-9000-0001.TextGrid"
    lines = ['class = "IntervalTier"', 'name = "words"', f"intervals: size = {len(words)}"]
    for i, (start, end, text) in enumerate(words, 1):
        lines += [f"intervals [{i}]:", f"xmin = {start}", f"xmax = {end}", f'text = "{text}"']
    grid.write_text("\n".join(lines) + "\n")
    clip = next(c for c in voices.clips(voices_tree) if c.speaker == "0083")
    (t,) = voices.timings(voices_tree, [clip])
    assert t.speech_ms == speech


def _recording(tree, speaker="0083"):
    return next(c for c in voices.clips(tree) if c.speaker == speaker)


def _edit_table(tree, edit):
    table = tree / "VOiCES_devkit/references/time_values.csv"
    table.write_text(edit(table.read_text()))


@pytest.mark.parametrize(
    ("edit", "kept", "report"),
    [
        pytest.param(lambda t, n: t.replace(f"{n},-160.0", f"{n},-100.0"), False, (1, 0), id="lag-disagrees"),
        pytest.param(lambda t, n: t.replace(f"{n},-160.0", f"{n},-170.0"), True, (0, 0), id="within-a-millisecond"),
        pytest.param(lambda t, n: t.replace(f"{n},-160.0", f"{n},-176.0"), True, (0, 0), id="exactly-a-millisecond"),
        pytest.param(lambda t, n: t.replace(f"{n},-160.0", f"{n},-177.0"), False, (1, 0), id="a-sample-over"),
        pytest.param(lambda t, n: "".join(x for x in t.splitlines(True) if n not in x), False, (0, 1), id="not-listed"),
    ],
)
def test_a_recording_is_dropped_and_counted_unless_the_devkit_table_gives_its_lag(voices_tree, edit, kept, report):
    name = _recording(voices_tree).path.removeprefix("datasets/raw/voices/VOiCES_devkit/")
    _edit_table(voices_tree, lambda text: edit(text, name))
    counts: dict = {}
    clips = list(voices.clips(voices_tree, None, counts))
    assert any(c.path.endswith(name) for c in clips) == kept
    assert counts == {"delay_disagrees_with_devkit": report[0], "no_devkit_delay": report[1]}
    assert len(clips) == len(TRAIN_100_SPEAKERS) + len(TRAIN_360_SPEAKERS) + 1 - (not kept)


def test_a_name_that_is_not_a_recording_is_a_value_error(voices_tree):
    clip = voices.Clip("x", "voices", "en", "1", "train", "datasets/raw/voices/x.wav", 0.0, 1.0, "l", None)
    with pytest.raises(ValueError, match="not a VOiCES recording name"):
        list(voices.timings(voices_tree, [clip]))
