# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import asyncio
import csv
import dataclasses
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import unicodedata
import zipfile
from collections import Counter
from collections.abc import Collection, Mapping
from concurrent.futures import CancelledError
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import soundfile as sf

from align_support import FIXTURES, Killed, install, make_clip, textgrid
from mfa_source_support import make_sc_tree
from openvad_train.dataset import align, handcheck, index, lexicon
from openvad_train.dataset.align import (
    DropRules,
    MfaFailedError,
    StateMismatchError,
    ToolsNotBuiltError,
    check_tools,
    has_numeral,
    make_batches,
    prepare_transcript,
    read_alignment,
    read_alignment_text,
    run_align,
)
from openvad_train.dataset.codecs import DecodeError, MissingCodec
from openvad_train.dataset.config import SLICE, work_dir
from openvad_train.dataset.models import OPENVAD_G2P_VERSION, load_models
from openvad_train.dataset.parquet_io import read_parquet, write_parquet
from openvad_train.dataset.schema import Clip, Timing, rank
from openvad_train.raw import cache_dir, take_share_lock
from openvad_train.sources.speechcommands import adapter as speechcommands


# The reason of a held pair: the suffix `HELD_OUT_PAIRS` gives, without a rate.
HELD_REASON = "failure rate over the 1% bar on a calibration sample (2026-11-21)"


# ---------------------------------------------------------------------------------------------------- transcripts


def test_empty_or_digit_transcripts_drop_with_reason():
    assert prepare_transcript("...", "en") is None
    assert prepare_transcript("12 34", "en") is None
    assert "<unk>" in (prepare_transcript("i have 12 dogs", "en") or "")


def test_edge_punctuation_goes_and_inner_apostrophes_stay():
    assert prepare_transcript('  "Don\'t," she said -- (twice)!', "en") == "Don't she said twice"
    assert prepare_transcript("3rd place, 4.5 km", "en") == "<unk> place <unk> km"


def test_thai_tone_and_vowel_marks_at_the_end_of_a_word_stay():
    assert (
        prepare_transcript("\u0e17\u0e35\u0e48\u0e19\u0e35\u0e48 \u0e14\u0e35", "th")
        == "\u0e17\u0e35\u0e48\u0e19\u0e35\u0e48 \u0e14\u0e35"
    )


def test_text_that_is_not_precomposed_is_composed_and_keeps_its_accents():
    assert prepare_transcript("re\u0301sume\u0301 u\u0308ber.", "de") == "r\u00e9sum\u00e9 \u00fcber"
    assert prepare_transcript("\u00ab r\u00e9sum\u00e9 \u00bb \u20ac5 \u2014 ok", "fr") == "r\u00e9sum\u00e9 <unk> ok"


def test_format_characters_at_a_word_edge_go_and_a_lone_combining_mark_is_no_word():
    assert prepare_transcript("\ufeffhallo welt\u200b", "de") == "hallo welt"  # byte order mark, zero-width space
    assert prepare_transcript("\u200fhallo\u200e \u200b", "ar") == "hallo"  # direction marks, a lone zero-width space
    assert prepare_transcript("hallo \u0301 welt", "de") == "hallo welt"
    assert prepare_transcript("\u0301 \u200b", "de") is None
    assert prepare_transcript("zero\u200bwidth", "de") == "zero\u200bwidth"  # inside a word it stays


def test_chinese_and_japanese_digit_runs_become_unk_inside_a_token():
    assert prepare_transcript("我有12只狗", "zh") == "我有 <unk> 只狗"
    assert prepare_transcript("12", "ja") is None


def test_cantonese_han_characters_are_one_word_each_and_other_tokens_stay_whole():
    """The HKCantonese lexicon has one entry per Han character (owner, 2026-11-20, Q24), and MFA has no Cantonese
    tokeniser, so the transcript is split here."""
    assert prepare_transcript("我哋去 Hong Kong 飲茶。", "yue") == "我 哋 去 Hong Kong 飲 茶"
    assert prepare_transcript("AI好\uff0cok-la!", "yue") == "AI 好 ok-la"  # a full-width comma
    assert prepare_transcript("\U00020000字", "yue") == "\U00020000 字"  # an Extension B character is Han too
    assert prepare_transcript("我哋去", "zh-TW") == "我哋去"  # MFA's own tokeniser segments Mandarin


# MFA 3.4.4 NFKC-folds the `.lab`, and its Japanese tokeniser keeps a lone `)` as a word with no reading.
L, R = "\uff08", "\uff09"  # full-width parentheses


def test_japanese_run_of_closing_brackets_collapses_to_its_first():
    assert prepare_transcript(f"あ{L}い{R}{R}う", "ja") == f"あ{L}い{R}う"
    assert prepare_transcript(f"あ(い){R}])う", "ja") == "あ(い)う"  # mixed widths: the first closer stays as written
    assert prepare_transcript("あ\uff3bい\uff3d\uff5d\uff1eう", "ja") == "あ\uff3bい\uff3dう"
    assert (
        prepare_transcript(f"あ{L}い{R}{R}", "ja") == f"あ{L}い"
    )  # at the token edge: the collapsed closer is stripped


def test_japanese_collapse_covers_every_character_that_nfkc_folds_to_a_closer():
    closers = [c for c in map(chr, range(sys.maxunicode + 1)) if unicodedata.normalize("NFKC", c) in tuple(")]}>")]
    assert len(closers) >= 16
    for c in closers:
        assert prepare_transcript(f"あ{c}{c}う", "ja") == f"あ{c}う"


def test_japanese_text_without_a_closer_run_and_other_languages_are_unchanged():
    assert prepare_transcript(f"あ{L}い{R}う{L}え{R}お、か", "ja") == f"あ{L}い{R}う{L}え{R}お、か"
    assert prepare_transcript("a(b))c", "en") == "a(b))c"
    assert prepare_transcript(f"我{L}你{R}{R}们", "zh") == f"我{L}你{R}{R}们"


@pytest.mark.parametrize(
    "text",
    [
        "opened in 1932",
        "3rd place",
        "\u20ac5",
        "\u0e1b\u0e35 \u0e52\u0e55\u0e56\u0e59",  # Thai digits
        "\u0e43\u0e19\u0e1b\u0e352020\u0e40\u0e02\u0e32\u0e44\u0e1b",  # Thai text, no spaces, a number inside it
        "\u0661\u0669\u0663\u0662",  # Arabic-Indic digits
        "\uff11\uff12",  # full-width digits
        "H\u2082O",  # a subscript digit
        "\u2460",  # a circled digit
    ],
)
def test_every_unicode_digit_makes_a_numeral(text):
    assert has_numeral(text)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "aa bb",
        "...",
        "\u00bd",  # a fraction is no digit
        "\u216b",  # the Roman numeral character
        "XII",  # Latin letters are words, so a Roman numeral in them cannot be told from one
        "\u4e00\u4e8c\u4e09",  # CJK numerals are ordinary Mandarin and Japanese words
    ],
)
def test_other_numeric_characters_are_no_numerals(text):
    assert not has_numeral(text)


# ---------------------------------------------------------------------------------------------------- the tools


def _fake_tree(root: Path, commit: str | None = "g93411fc0d") -> None:
    (root / "tools/kaldi/dist/bin").mkdir(parents=True)
    (root / "tools/mfa/.venv/bin").mkdir(parents=True)
    (root / "tools/mfa/.venv/bin/mfa").write_text("")
    version = root / "tools/montreal-forced-aligner/montreal_forced_aligner/_version.py"
    version.parent.mkdir(parents=True)
    version.write_text(f"__version__ = version = '3.4.3'\n__commit_id__ = commit_id = {commit!r}\n")


def test_tools_must_be_built(tmp_path):
    with pytest.raises(ToolsNotBuiltError, match="just build-mfa"):
        check_tools(tmp_path)


def test_tools_must_be_built_from_the_pinned_commit(tmp_path, monkeypatch):
    _fake_tree(tmp_path)
    monkeypatch.setattr(align, "_gitlink", lambda root: "93411fc0df3bc770dfd34c4282dc136fdf6e8dcb")
    assert check_tools(tmp_path) == align.Tools(tmp_path, "3.4.3", "93411fc0df3bc770dfd34c4282dc136fdf6e8dcb")
    monkeypatch.setattr(align, "_gitlink", lambda root: "1111111" + "0" * 33)
    with pytest.raises(ToolsNotBuiltError, match=r"93411fc0d.*just build-mfa"):
        check_tools(tmp_path)


def test_a_build_without_a_commit_is_refused(tmp_path, monkeypatch):
    _fake_tree(tmp_path, commit=None)
    monkeypatch.setattr(align, "_gitlink", lambda root: "93411fc0df3bc770dfd34c4282dc136fdf6e8dcb")
    with pytest.raises(ToolsNotBuiltError, match="no version or commit"):
        check_tools(tmp_path)


def test_run_align_stops_before_any_batch_if_the_tools_are_wrong(monkeypatch):
    monkeypatch.setattr(align, "_gitlink", lambda root: "1" * 40)
    monkeypatch.setattr(align, "_run_mfa", lambda *_: pytest.fail("a batch ran"))
    with pytest.raises(ToolsNotBuiltError, match="just build-mfa"):
        run_align(SLICE, None)


def _mfa_logs(tmp_path, **logs: str) -> None:
    """A corpus database and alignment logs; ids 1-1 and 3-2 are files u0000000 and u0000001."""
    corpus = tmp_path / "corpus"
    (corpus / "alignment/log").mkdir(parents=True)
    with closing(sqlite3.connect(corpus / "corpus.db")) as con, con:
        con.execute("CREATE TABLE file (id INTEGER, name TEXT)")
        con.execute("CREATE TABLE utterance (id INTEGER, file_id INTEGER, speaker_id INTEGER)")
        con.executemany("INSERT INTO file VALUES (?, ?)", [(1, "u0000000"), (2, "u0000001")])
        con.executemany("INSERT INTO utterance VALUES (?, ?, ?)", [(1, 1, 1), (2, 2, 3)])
    for name, text in logs.items():
        (corpus / "alignment/log" / name.replace("_", ".", 1).replace("_", ".")).write_text(text)


START = "2026-11-07 22:02:05,400 - kalpy.align - 6208811008 - 1 - DEBUG - Aligning with /root/final.mdl\n"
LINE = "2026-11-07 22:02:05,469 - kalpy.align - 6208811008 - 1 - DEBUG - {} {}\n"


def test_retried_clips_come_from_the_debug_log_through_the_database(tmp_path):
    _mfa_logs(tmp_path, align_1_log=START + LINE.format("Retried", "1-1") + LINE.format("Processing", "3-2"))
    assert align._retried(tmp_path, "corpus") == {"u0000000"}


def test_only_the_pass_whose_alignment_is_written_counts(tmp_path):
    # Retried only under the speaker-independent model: the written fMLLR alignment did not need it.
    _mfa_logs(
        tmp_path,
        align_1_log=START + LINE.format("Retried", "1-1"),
        align_1_fmllr_log=START + LINE.format("Retried", "3-2"),
    )
    assert align._retried(tmp_path, "corpus") == {"u0000001"}


def test_a_log_without_kalpys_start_message_is_an_error_not_an_empty_set(tmp_path):
    _mfa_logs(tmp_path, align_1_fmllr_log=START, align_2_fmllr_log=LINE.format("Retired", "1-1"))
    with pytest.raises(MfaFailedError, match=r"align.2.fmllr.log.*retries cannot be read"):
        align._retried(tmp_path, "corpus")


def test_mfas_own_aligning_with_model_line_does_not_satisfy_the_canary(tmp_path):
    mfa_line = "2026-11-07 22:02:05,300 - kalpy.align - 6208811008 - 1 - DEBUG - Aligning with model: /root/final.mdl\n"
    _mfa_logs(tmp_path, align_1_fmllr_log=mfa_line + LINE.format("Retried", "1-1"))
    with pytest.raises(MfaFailedError, match=r"align.1.fmllr.log.*retries cannot be read"):
        align._retried(tmp_path, "corpus")
    log_file = tmp_path / "corpus/alignment/log/align.1.fmllr.log"
    log_file.write_text(mfa_line + START + LINE.format("Retried", "1-1"))
    assert align._retried(tmp_path, "corpus") == {"u0000000"}


def test_an_unknown_utterance_or_missing_logs_are_errors(tmp_path):
    _mfa_logs(tmp_path, align_1_log=START + LINE.format("Retried", "9-9"))
    with pytest.raises(MfaFailedError, match="does not know"):
        align._retried(tmp_path, "corpus")
    (tmp_path / "corpus/alignment/log/align.1.log").unlink()
    with pytest.raises(MfaFailedError, match="cannot tell retried clips"):
        align._retried(tmp_path, "corpus")


# ---------------------------------------------------------------------------------------------------- real MFA output


def test_real_mfa_output_gives_word_intervals_in_ms_and_the_oov_share():
    csv_row = next(csv.DictReader((FIXTURES / "alignment_analysis.csv").open(newline="")))
    t = read_alignment(FIXTURES / "u000002.TextGrid", {"loglik": float(csv_row["overall_log_likelihood"])}, "prov")
    assert (t.clip_id, t.kind, t.mask_ms, t.provenance) == ("u000002", "word", [], "prov")
    # Silence is no speech; `<unk>` (a word MFA could not look up, `spn` in the phones tier) is, and 1.32 s long.
    assert t.speech_ms == [(30, 230), (230, 490), (490, 1810), (1970, 2120)]
    m = t.metrics or {}
    assert (m["n_words"], m["oov_words"], m["oov_share"]) == (4, 1, 0.25)
    assert (m["n_phones"], m["max_word_ms"], m["max_phone_ms"], m["first_word_ms"]) == (14, 1320, 1320, 30)
    assert m["max_phone_ms_without_spn"] == 120  # the `spn` of the unknown word is the 1320 ms phone
    assert m["rate"] == pytest.approx(14 / 1.93)
    assert m["loglik"] == pytest.approx(-59.8957625679)


def test_a_blank_analysis_row_is_what_a_failed_clip_looks_like():
    rows = {r["file"]: r for r in csv.DictReader((FIXTURES / "alignment_analysis.csv").open(newline=""))}
    assert rows["u000003"]["overall_log_likelihood"] == ""
    assert not (FIXTURES / "u000003.TextGrid").exists()
    assert align._metrics_of(rows["u000002"], 2299, retried=False)["max_running_short_interval"] == 0


def _no_cleanup(cleaned: str) -> str:
    """The TextGrid MFA writes with `--no_textgrid_cleanup` for what it wrote by default: the empty labels of the
    silence between words are `<eps>` in the words tier and `sil` in the phones tier."""
    words, phones = cleaned.split('name = "phones"')
    words, phones = words.replace('text = ""', 'text = "<eps>"'), phones.replace('text = ""', 'text = "sil"')
    return words + 'name = "phones"' + phones


def test_the_silence_a_textgrid_without_cleanup_names_is_no_speech_either(tmp_path):
    cleaned = (FIXTURES / "u000002.TextGrid").read_text(encoding="utf-8")
    raw = tmp_path / "u000002.TextGrid"
    raw.write_text(_no_cleanup(cleaned), encoding="utf-8")
    assert 'text = "<eps>"' in raw.read_text(encoding="utf-8")
    assert 'text = "sil"' in raw.read_text(encoding="utf-8")
    assert read_alignment(raw, {"loglik": -1.0}, "prov") == read_alignment(
        FIXTURES / "u000002.TextGrid", {"loglik": -1.0}, "prov"
    )


def test_sil_is_a_word_in_the_words_tier_and_silence_in_the_phones_tier(tmp_path):
    """`sil` is a word of the French, Turkish and Polish dictionaries, so it is speech where it is a word; `<eps>` is
    the silence of the words tier and `sil` that of the phones tier."""
    path = tmp_path / "u1.TextGrid"
    path.write_text(textgrid([(0.2, 0.4, "sil"), (0.5, 0.7, "<eps>"), (0.8, 0.9, "a")], 1.0), encoding="utf-8")
    t = read_alignment(path, {})
    assert t.speech_ms == [(200, 400), (800, 900)]
    assert (t.metrics or {})["n_words"] == 2
    # a phone `sil` between words is no phone: the three phones of the words and the silence around them leave 3
    assert (t.metrics or {})["n_phones"] == 3


def test_the_text_of_a_textgrid_reads_as_the_file_does_under_the_name_it_is_given(tmp_path):
    text = textgrid([(0.2, 0.4, "l'"), (0.41, 0.7, "homme")], 1.0)
    path = tmp_path / "member.TextGrid"
    path.write_text(text, encoding="utf-8")
    by_text = read_alignment_text(text, "member", {"loglik": -1.0}, "prov")
    assert by_text == read_alignment(path, {"loglik": -1.0}, "prov")
    assert (by_text.clip_id, by_text.speech_ms) == ("member", [(200, 700)])  # the clitic parts are joined


def test_a_clip_whose_words_are_all_out_of_vocabulary_is_speech_made_of_one_spn_phone(tmp_path):
    """MFA's default cleanup drops `spn` where a model types it as silence (a position-dependent model without a
    `phone_mapping`, Portuguese among them), which left such a clip a word and no phone and shifted the words of every
    later file of the batch."""
    path = tmp_path / "u1.TextGrid"
    path.write_text(textgrid([(0.3, 1.1, "<unk>")], 1.5), encoding="utf-8")
    t = read_alignment(path, {})
    assert t.speech_ms == [(300, 1100)]
    m = t.metrics or {}
    assert (m["n_words"], m["n_phones"], m["oov_words"], m["oov_share"]) == (1, 1, 1, 1.0)


@pytest.mark.parametrize(
    ("words", "speech"),
    [
        ([(0.2, 0.3, "l'"), (0.3, 0.6, "homme")], [(200, 600)]),
        ([(0.2, 0.3, "l'"), (0.31, 0.6, "homme")], [(200, 600)]),  # 10 ms apart
        ([(0.2, 0.3, "d"), (0.31, 0.6, "'homme")], [(200, 600)]),  # the marker at the start of the second part
        ([(0.2, 0.3, "l'"), (0.32, 0.6, "homme")], [(200, 300), (320, 600)]),  # 20 ms is no longer close
        ([(0.2, 0.3, "le"), (0.31, 0.6, "homme")], [(200, 300), (310, 600)]),  # no marker, no merge
        ([(0.2, 0.3, "l'"), (0.3, 0.45, "<eps>"), (0.45, 0.6, "homme")], [(200, 300), (450, 600)]),  # a pause
        ([(0.2, 0.3, "l'"), (0.3, 0.4, "a'"), (0.4, 0.6, "b")], [(200, 600)]),  # a chain of three
    ],
)
def test_clitic_parts_less_than_20_ms_apart_are_one_word_as_mfas_cleanup_made_them(tmp_path, words, speech):
    path = tmp_path / "u1.TextGrid"
    path.write_text(textgrid(words, 1.0), encoding="utf-8")
    assert read_alignment(path, {}).speech_ms == speech


def test_clitic_parts_count_as_one_word(tmp_path):
    path = tmp_path / "u1.TextGrid"
    path.write_text(textgrid([(0.2, 0.3, "l'"), (0.3, 0.6, "homme"), (0.7, 0.9, "est")], 1.0), encoding="utf-8")
    m = read_alignment(path, {}).metrics or {}
    assert (m["n_words"], m["max_word_ms"]) == (2, 400)


# ---------------------------------------------------------------------------------------------------- drop rules


def timing(words, duration=1000, rate=3.0, loglik=-50.0, max_phone=100, retried=False) -> Timing:
    metrics = {"duration_ms": duration, "rate": rate, "loglik": loglik, "max_phone_ms": max_phone, "retried": retried}
    return Timing("c", "word", list(words), [], metrics, "")


def rules(source="x") -> DropRules:
    return DropRules(source, loglik_floor=-60.0, rate_median=3.0, rate_mad=1.0)


@pytest.mark.parametrize(
    ("clip_timing", "dropped"),
    [
        pytest.param({"words": [(0, 1600)]}, "word_too_long", id="word-over-1.5-s"),
        pytest.param({"words": [(100, 1600)]}, None, id="word-of-1.5-s"),
        pytest.param({"words": [(100, 1601)]}, "word_too_long", id="word-of-1501-ms"),
        pytest.param({"words": [(100, 900)], "max_phone": 501}, "phone_too_long", id="phone-over-0.5-s"),
        pytest.param({"words": [(100, 900)], "max_phone": 500}, None, id="phone-of-0.5-s"),
        pytest.param({"words": [(10, 500)]}, "starts_too_early", id="first-word-within-20-ms"),
        pytest.param({"words": [(19, 500)]}, "starts_too_early", id="first-word-at-19-ms"),
        pytest.param({"words": [(20, 500)]}, None, id="first-word-at-20-ms"),
        pytest.param({"words": [(0, 100)], "duration": 1000}, "low_coverage", id="low-coverage"),
        pytest.param({"words": [(100, 299)], "duration": 1000}, "low_coverage", id="coverage-of-19.9-percent"),
        pytest.param({"words": [(100, 300)], "duration": 1000}, None, id="coverage-of-20-percent"),
        pytest.param({"words": []}, "low_coverage", id="no-words-no-coverage"),
    ],
)
def test_a_fixed_rule_drops_at_its_boundary(clip_timing, dropped):
    assert rules().apply(timing(**clip_timing)) == dropped


SCALED_BY_TWO = DropRules("x", loglik_floor=-60.0, rate_median=0.0, rate_mad=1.0, mad_scale=2.0)  # the limit is 6.0


@pytest.mark.parametrize(
    ("drop_rules", "rate", "dropped"),
    [
        # the default scale is 1.4826, so the limit is 3 * 1.4826 * 1.0 = 4.4478 from the median 3.0
        (rules(), 7.5, "rate_outlier"),
        (rules(), -1.5, "rate_outlier"),
        (rules(), 7.4, None),
        (SCALED_BY_TWO, 6.0, None),  # exactly at the limit stays
        (SCALED_BY_TWO, -6.0, None),
        (SCALED_BY_TWO, 6.001, "rate_outlier"),
        (SCALED_BY_TWO, -6.001, "rate_outlier"),
    ],
)
def test_the_rate_rule_drops_only_beyond_three_scaled_deviations_of_the_median(drop_rules, rate, dropped):
    assert drop_rules.apply(timing(words=[(100, 500)], rate=rate)) == dropped


def test_a_clean_population_loses_well_under_one_percent_to_the_rate_rule():
    rates = np.random.default_rng(0).normal(12.0, 2.0, 20_000)
    batch = [timing([(100, 500)], rate=float(r)) for r in rates]
    fitted = DropRules.fit(batch, "x")
    dropped = sum(fitted.apply(t) == "rate_outlier" for t in batch)
    assert dropped / len(batch) < 0.005  # 0.27% expected; the unscaled deviation gave 4.3%
    assert fitted.mad_scale == 1.4826


def test_rule_low_loglik_and_the_wider_beam_drop():
    assert rules().apply(timing(words=[(100, 500)], loglik=-60.1)) == "low_loglik"
    assert rules().apply(timing(words=[(100, 500)], loglik=-60.0)) is None
    assert rules().apply(timing(words=[(100, 500)], retried=True)) == "needs_wider_beam"


def test_speech_commands_is_exempt_from_rate_and_onset():
    exempt = rules(source="speech-commands")
    assert exempt.apply(timing(words=[(10, 500)], rate=100.0)) is None
    assert rules().apply(timing(words=[(10, 500)], rate=100.0)) == "starts_too_early"
    assert exempt.apply(timing(words=[(10, 1700)])) == "word_too_long"


def test_voxpopuli_is_exempt_from_the_onset_rule_only():
    # Its clips start at the upstream VAD onset, so a first word at 0 ms is speech at frame 0 (owner, 2026-11-13).
    voxpopuli = rules(source="voxpopuli")
    assert voxpopuli.apply(timing(words=[(0, 500)])) is None
    assert rules().apply(timing(words=[(0, 500)])) == "starts_too_early"
    # The speaking rate and the other fixed rules still apply.
    assert voxpopuli.apply(timing(words=[(0, 500)], rate=100.0)) == "rate_outlier"
    assert voxpopuli.apply(timing(words=[(0, 1700)])) == "word_too_long"


def test_a_rule_that_could_not_be_fitted_is_skipped():
    unfitted = DropRules("x", None, None, None)
    assert unfitted.apply(timing(words=[(100, 500)], rate=1000.0, loglik=-1e9)) is None
    constant = DropRules("x", None, 3.0, 0.0)  # all rates equal: a spread of 0 would drop any other rate
    assert constant.apply(timing(words=[(100, 500)], rate=3.5)) is None


def test_fit_takes_the_5th_percentile_and_the_median_and_mad_of_the_rate():
    batch = [timing([(100, 500)], loglik=-50.0 - i, rate=2.0 + i % 3) for i in range(21)]
    fitted = DropRules.fit(batch, "x")
    assert fitted.loglik_floor == pytest.approx(np.quantile([-50.0 - i for i in range(21)], 0.05))
    assert (fitted.rate_median, fitted.rate_mad) == (3.0, 1.0)
    assert DropRules.fit([], "x") == DropRules("x", None, None, None)


def test_thresholds_are_frozen_after_the_calibration_batch(tmp_path):
    r = DropRules.fit([timing([(100, 500)], loglik=-50.0 - i) for i in range(10)], "common-voice", {"clips": 10})
    r.save(tmp_path / "sub/r.json")
    loaded = DropRules.load(tmp_path / "sub/r.json")
    assert loaded == r
    assert loaded.calibration == {"clips": 10}
    assert json.loads((tmp_path / "sub/r.json").read_text())["mad_scale"] == 1.4826
    assert loaded.loglik_floor == r.loglik_floor
    assert not list(tmp_path.rglob("*.tmp"))


# ---------------------------------------------------------------------------------------------------- batches


def clip(i, speaker, duration_s=100.0) -> Clip:
    return Clip(f"c{i}", "x", "de", speaker, "train", f"datasets/raw/x/c{i}.wav", 0.0, duration_s, "CC0", "a")


def many_clips():
    return [clip(i, f"s{i % 7}") for i in range(60)]


def test_speaker_stays_in_one_batch():
    seen = {}
    for i, b in enumerate(make_batches(many_clips(), 0.1)):
        for c in b:
            assert seen.setdefault(c.speaker, i) == i
    assert len(set(seen.values())) > 1


def test_batches_are_in_rank_order_and_do_not_depend_on_input_order():
    clips = many_clips()
    batches = list(make_batches(clips, 0.2))
    assert [[c.clip_id for c in b] for b in batches] == [
        [c.clip_id for c in b] for b in make_batches(reversed(clips), 0.2)
    ]
    first_ranks = [min(rank(c.clip_id) for c in b) for b in batches]
    assert first_ranks == sorted(first_ranks)
    for b in batches:  # within a speaker, rank order
        for speaker in {x.speaker for x in b}:
            mine = [rank(x.clip_id) for x in b if x.speaker == speaker]
            assert mine == sorted(mine)


def test_a_speaker_over_the_target_is_kept_whole_and_the_batch_is_a_target():
    clips = [clip(i, "big", 3600.0) for i in range(5)] + [clip(10 + i, f"s{i}", 600.0) for i in range(6)]
    batches = list(make_batches(clips, 1.0))
    assert sum(len(b) for b in batches) == 11
    big = next(b for b in batches if any(c.speaker == "big" for c in b))
    assert len([c for c in big if c.speaker == "big"]) == 5
    assert all(sum(c.duration_s for c in b) <= 3600 for b in batches if b is not big)


def test_clips_without_a_speaker_are_units_of_their_own():
    clips = [clip(i, None, 1800.0) for i in range(6)]
    assert [len(b) for b in make_batches(clips, 1.0)] == [2, 2, 2]


# ---------------------------------------------------------------------------------------------------- the stage


@pytest.fixture
def stage(monkeypatch, tmp_path):
    root = tmp_path / "data"
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(root))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(align, "BATCH_HOURS", 1.0 / 3600)  # one speaker per batch
    monkeypatch.setattr(align, "MIN_CALIBRATION_CLIPS", 1)
    fake = install(monkeypatch)
    cfg = dataclasses.replace(SLICE, name="align-test", sources=("fake",), languages=None)
    monkeypatch.setitem(index.SOURCES, "fake", SimpleNamespace(MFA_ALIGNED=True, clips=lambda raw, languages: iter(())))
    return SimpleNamespace(root=root, cfg=cfg, tmp=tmp_path / "tmp", **vars(fake))


def write_index(
    stage, clips: list[Clip], reserved: Collection[tuple[str, str, str]] = (), source: str = "fake"
) -> None:
    out = work_dir(stage.cfg) / "index"
    out.mkdir(parents=True, exist_ok=True)
    clips = [dataclasses.replace(c, source=source) for c in clips]
    asyncio.run(write_parquet({out / f"{source}.parquet": index._frame(clips, set(reserved))}))


def tables(stage, source: str = "fake") -> dict:
    """Everything the stage wrote that a later stage reads, as plain Python."""
    base = work_dir(stage.cfg)
    words = {
        p.relative_to(base).as_posix(): asyncio.run(read_parquet(p)).to_dicts()
        for p in sorted((base / "words").glob("*/*/*.parquet"))
    }
    dropped = asyncio.run(read_parquet(base / "words" / source / "dropped.parquet")).to_dicts()
    return {"words": words, "dropped": dropped}


def reasons(stage) -> dict[str, str]:
    return {r["clip_id"]: r["reason"] for r in tables(stage)["dropped"]}


def batch_calls(stage) -> list[list[str]]:
    """The MFA runs after the calibration run, which comes first."""
    return stage.fake.calls[1:]


def state_text(stage) -> str:
    """The resumable state of `de` as stored, to compare byte for byte."""
    return (work_dir(stage.cfg) / "words/fake/de/state.json").read_text()


def manifest(stage, source: str = "fake") -> dict:
    return json.loads((work_dir(stage.cfg) / f"words/{source}/manifest.json").read_text())


def align_round(stage, clips: list[Clip], language: str = "de"):
    """One `_align_round` over models that are only paths: the fake MFA reads none of them."""
    return align._align_round(clips, language, stage.tools, align.Models(Path("a.zip"), Path("d.dict"), None, {}), "p")


def speakers_clips(stage, n=4, per=2, **kw) -> list[Clip]:
    return [make_clip(stage.root, f"s{s}/c{i}", f"s{s}", **kw) for s in range(n) for i in range(per)]


def test_run_align_writes_one_table_per_batch_and_drops_none_when_all_is_well(stage):
    clips = speakers_clips(stage)
    write_index(stage, clips)
    run_align(stage.cfg, languages=["de"])
    t = tables(stage)
    assert len(t["words"]) == 4
    assert len(batch_calls(stage)) == 4
    assert len(stage.fake.calls[0]) == len(clips)  # the calibration run, before any label batch
    rows = [r for rows in t["words"].values() for r in rows]
    assert sorted(r["clip_id"] for r in rows) == sorted(c.clip_id for c in clips)
    assert t["dropped"] == []
    first = rows[0]
    assert first["kind"] == "word"
    assert first["mask_ms"] == []
    assert first["speech_ms"][0]["start"] == 200
    prov = json.loads(first["provenance"])
    assert prov["aligner"] == "mfa"
    assert prov["version"] == "3.4.3"
    assert prov["commit"] == "a" * 40
    assert prov["models"]["acoustic"]["release"] == "3.0.0"
    assert json.loads(first["metrics"])["duration_ms"] == 1500
    assert stage.fetched == ["de"]


def test_the_run_records_the_time_spent_in_mfa_and_the_audio_it_was_sent(stage):
    write_index(stage, speakers_clips(stage))  # 8 clips of 1.5 s, in the calibration run and again in the batches
    run_align(stage.cfg, languages=["de"])
    (run,) = json.loads(align.timing_path(stage.cfg, "fake").read_text())["runs"]
    assert run["audio_hours"] == pytest.approx(16 * 1.5 / 3600)
    assert run["wall_s"] >= 0
    calls = run["calls"]  # the calibration call, then one per batch
    assert len(calls) == 1 + len(batch_calls(stage))
    assert calls[0]["audio_hours"] == pytest.approx(8 * 1.5 / 3600)
    assert sum(c["audio_hours"] for c in calls) == pytest.approx(run["audio_hours"])
    assert sum(c["wall_s"] for c in calls) == pytest.approx(run["wall_s"])
    assert set(run["machine"]) == {"host", "cpu"}
    assert all(run["machine"].values())
    run_align(stage.cfg, languages=["de"])  # nothing left to send: no second record
    assert len(json.loads(align.timing_path(stage.cfg, "fake").read_text())["runs"]) == 1


def test_a_held_out_language_is_not_aligned_and_naming_it_is_refused(stage):
    stage.cfg = dataclasses.replace(stage.cfg, held_out={"it": "owner hold: waits for a new model"})
    write_index(stage, speakers_clips(stage, n=2, per=1, language="it") + speakers_clips(stage, n=2, per=1))
    with pytest.raises(ValueError, match="it is held out of align-test: owner hold"):
        run_align(stage.cfg, languages=["it"])
    assert stage.fake.calls == []
    run_align(stage.cfg)  # every language of the index, none of them Italian
    assert set(manifest(stage)["languages"]) == {"de"}


def test_a_build_that_names_a_release_is_never_aligned_again(stage):
    stage.cfg = dataclasses.replace(stage.cfg, alignment_release="f" * 64)
    write_index(stage, speakers_clips(stage, n=2, per=1))
    with pytest.raises(ValueError, match=r"alignment_release.*frozen"):
        run_align(stage.cfg, languages=["de"])
    assert stage.fake.calls == []
    assert not (work_dir(stage.cfg) / "words").exists()


def test_finished_batch_is_skipped(stage):
    write_index(stage, speakers_clips(stage))
    run_align(stage.cfg, languages=["de"])
    first = tables(stage)
    run_align(stage.cfg, languages=["de"])
    assert len(stage.fake.calls) == 1 + 4 == 1 + len(first["words"])  # the calibration is not repeated
    assert tables(stage) == first


def test_a_clip_with_an_offset_gets_times_relative_to_the_clip_not_the_file(stage):
    # The file has speech at 1.5 to 2.5 s; the clip starts at 1.0 s, so its speech starts at 0.5 s.
    c = make_clip(stage.root, "a/c0", "a", "aa bb", burst=(1.5, 2.5), total=4.0, offset=1.0, duration=2.0)
    write_index(stage, [c])
    run_align(stage.cfg, languages=["de"])
    (row,) = next(iter(tables(stage)["words"].values()))
    starts = [w["start"] for w in row["speech_ms"]]
    assert 490 <= starts[0] <= 510, f"times are relative to the file, not the clip: {starts}"
    assert json.loads(row["metrics"])["duration_ms"] == 2000


def test_a_clip_that_does_not_decode_is_dropped_before_mfa_and_the_batch_goes_on(stage):
    clips = [make_clip(stage.root, "a/bad", "a", corrupt=True, total=1.5), make_clip(stage.root, "a/ok", "a")]
    write_index(stage, clips)
    run_align(stage.cfg, languages=["de"])
    assert reasons(stage) == {"a/bad": "decode_failed"}
    assert stage.fake.calls == [["aa bb cc"]] * 2  # the calibration run and the batch; the corrupt file is in neither
    (row,) = tables(stage)["dropped"]
    error = json.loads(row["metrics"])["error"]  # the reason is stored, not only logged
    assert "datasets/raw/fake/a_bad.wav" in error  # relative to the data root, as the table is published
    assert str(stage.root) not in error


def _no_table_written(stage, language: str = "de") -> None:
    words = work_dir(stage.cfg) / "words/fake" / language
    assert not list(words.glob("*.parquet"))
    assert not list(words.glob("dropped/*.parquet"))
    assert not (words / "calibration.json").exists()
    assert not (words / "rules.json").exists()
    assert not list(stage.tmp.iterdir())
    assert not list(cache_dir().glob("align-*"))


@pytest.mark.parametrize("damage", ["missing", "no_permission"])
def test_a_round_of_unreadable_files_aborts_and_writes_no_table(stage, damage):
    if damage == "no_permission" and os.geteuid() == 0:
        pytest.skip("root opens any file")
    clips = [make_clip(stage.root, f"a/c{i}", "a") for i in range(3)]
    path = stage.root / clips[1].path
    write_index(stage, clips)
    if damage == "missing":
        path.unlink()  # a half-copied staging tree or a lost local copy
    else:
        path.chmod(0)  # an ACL the lane's user does not pass
    with pytest.raises(FileNotFoundError if damage == "missing" else PermissionError, match=r"a_c1\.wav"):
        run_align(stage.cfg, languages=["de"])
    assert stage.fake.calls == []  # MFA never ran
    _no_table_written(stage)


def _ranked_speaker(stage, n: int, corrupt_last: int) -> list[Clip]:
    """One speaker's `n` clips in rank order, the last `corrupt_last` of them damaged."""
    ids = sorted((f"a/c{i}" for i in range(n)), key=rank)
    return [make_clip(stage.root, c, "a", corrupt=k >= n - corrupt_last) for k, c in enumerate(ids)]


def test_a_round_with_more_damaged_clips_than_the_limit_aborts_and_writes_no_batch_table(stage):
    # 13 clips: the calibration takes the first 10 by rank, all good; the batch round has 3 damaged, over max(2, 1%).
    write_index(stage, _ranked_speaker(stage, 13, 3))
    with pytest.raises(align.DecodeFailuresError, match="3 of 13 clips did not decode"):
        run_align(stage.cfg, languages=["de"])
    words = work_dir(stage.cfg) / "words/fake/de"
    assert (words / "rules.json").is_file()  # the calibration was clean
    assert len(stage.fake.calls) == 1  # and the batch never reached MFA
    assert not list(words.glob("*.parquet"))
    assert not list(words.glob("dropped/*.parquet"))
    assert not list(stage.tmp.iterdir())


def test_a_calibration_run_over_the_decode_limit_writes_no_calibration_json(stage, monkeypatch):
    monkeypatch.setattr(align, "MIN_CALIBRATION_CLIPS", 50)  # a clean run would record too_few_to_calibrate for good
    write_index(stage, _ranked_speaker(stage, 5, 3))
    with pytest.raises(align.DecodeFailuresError, match="3 of 5 clips did not decode"):
        run_align(stage.cfg, languages=["de"])
    assert stage.fake.calls == []
    _no_table_written(stage)


def _decodes_failing(monkeypatch, failing: set[str]) -> None:
    def decode(clip, path):
        if clip.clip_id in failing:
            raise DecodeError(f"{clip.clip_id}: damaged")
        path.touch()
        return 16000

    monkeypatch.setattr(align, "_decode_to_wav", decode)


@pytest.mark.parametrize(("clips", "failing", "aborts"), [(5, 2, False), (5, 3, True), (300, 3, False), (300, 4, True)])
def test_a_round_aborts_above_two_damaged_clips_or_one_percent_whichever_is_more(
    stage, monkeypatch, clips, failing, aborts
):
    base = make_clip(stage.root, "a/c0", "a")
    round_ = [dataclasses.replace(base, clip_id=f"a/c{i}") for i in range(clips)]
    _decodes_failing(monkeypatch, {c.clip_id for c in round_[:failing]})
    if aborts:
        with pytest.raises(align.DecodeFailuresError, match=f"{failing} of {clips} clips"):
            align._decode_round(round_, "de")
        assert not list(stage.tmp.iterdir())
    else:
        staged = align._decode_round(round_, "de")
        assert [d.reason for d in staged.drops] == ["decode_failed"] * failing
        staged.tmp.cleanup()


def test_a_batch_whose_rounds_add_up_to_more_damaged_clips_than_the_limit_writes_no_table(stage, tmp_path):
    batch = [make_clip(stage.root, f"a/c{i}", "a") for i in range(5)]
    words_dir = tmp_path / "words"

    def run(chunk):  # each call under the round limit, as refill rounds can be; together over it
        return [], [align.Drop(c.clip_id, align.DropReason.DECODE_FAILED, {"error": "x"}) for c in chunk]

    rules = DropRules("fake", None, None, None)
    with pytest.raises(align.DecodeFailuresError, match="5 of 5 clips did not decode"):
        align._align_batch(batch, align.speaker_groups(batch), "00000", "fake", "de", words_dir, rules, run)
    assert not words_dir.exists()


def test_a_clip_that_decodes_to_the_wrong_length_is_dropped(stage):
    short = make_clip(stage.root, "a/short", "a", total=1.5, duration=1.3)
    past_end = make_clip(stage.root, "a/past_end", "a", total=1.5, duration=2.0)
    write_index(stage, [short, past_end, make_clip(stage.root, "a/ok", "a")])
    run_align(stage.cfg, languages=["de"])
    assert reasons(stage) == {"a/past_end": "decode_failed"}


def test_a_clip_without_a_usable_transcript_is_dropped_with_its_reason(stage):
    write_index(stage, [make_clip(stage.root, "a/c0", "a", "..."), make_clip(stage.root, "a/c1", "a")])
    run_align(stage.cfg, languages=["de"])
    assert reasons(stage) == {"a/c0": "no_transcript"}


def test_a_clip_with_a_numeral_never_reaches_mfa_and_is_dropped_with_its_own_reason(stage):
    texts = ["aa bb", "opened in 1932", "12", "12 ...", "..."]  # the last has no numeral and no word
    write_index(stage, [make_clip(stage.root, f"a/c{i}", "a", t) for i, t in enumerate(texts)])
    run_align(stage.cfg, languages=["de"])
    assert reasons(stage) == {"a/c1": "numeral", "a/c2": "numeral", "a/c3": "numeral", "a/c4": "no_transcript"}
    assert stage.fake.calls == [["aa bb"]] * 2  # the calibration run and the batch
    assert "numeral" in handcheck.BEFORE_MFA
    summary = manifest(stage)["languages"]["de"]
    assert summary["dropped"] == {"no_transcript": 1, "numeral": 3}
    assert (summary["kept"], summary["over_cap_not_aligned"]) == (1, 0)


def test_a_number_inside_unspaced_thai_text_is_a_numeral_not_a_silent_none(stage):
    thai = "\u0e43\u0e19\u0e1b\u0e352020\u0e40\u0e02\u0e32\u0e44\u0e1b\u0e01\u0e23\u0e38\u0e07\u0e40\u0e17\u0e1e"
    assert prepare_transcript(thai, "th") is None  # one token with a digit: this alone would read as no_transcript
    clips = [make_clip(stage.root, "a/c0", "a", thai, language="th"), make_clip(stage.root, "a/c1", "a", language="th")]
    timings, drops = align_round(stage, clips, "th")
    assert drops == [align.Drop("a/c0", align.DropReason.NUMERAL, None)]
    assert [t.clip_id for t in timings] == ["a/c1"]


def test_a_numeral_clip_is_not_decoded_so_a_damaged_file_is_a_numeral_not_a_decode_failure(stage):
    clips = [
        make_clip(stage.root, "a/c0", "a", "aa 12", corrupt=True),
        make_clip(stage.root, "a/c1", "a", "aa", corrupt=True),
        make_clip(stage.root, "a/c2", "a"),
    ]
    timings, drops = align_round(stage, clips)
    assert [d[:2] for d in drops] == [("a/c0", "numeral"), ("a/c1", "decode_failed")]
    assert drops[0].metrics is None
    assert "a_c1.wav" in (drops[1].metrics or {})["error"]
    assert [t.clip_id for t in timings] == ["a/c2"]


def test_a_numeral_changes_neither_the_batches_nor_the_state_of_a_finished_run(stage):
    plain = speakers_clips(stage)
    write_index(stage, plain)
    run_align(stage.cfg, languages=["de"])
    state = state_text(stage)
    calls = len(stage.fake.calls)
    numerals = [dataclasses.replace(c, transcript="aa 12") if c.speaker == "s1" else c for c in plain]
    write_index(stage, numerals)
    run_align(stage.cfg, languages=["de"])  # no StateMismatchError: the batches and the calibration are the same
    assert state_text(stage) == state
    assert len(stage.fake.calls) == calls  # every batch is finished


COUNTS = (
    "index_clips",
    "reserved_not_aligned",
    "no_transcript_not_aligned",
    "kept",
    "over_cap_not_aligned",
)


def identity(stage, language: str) -> dict:
    """What a language's resumable files hold: the batch and calibration digests of `state.json` and the index counts
    of the manifest. A live run resumes from the first, and a different digest raises `StateMismatchError`.
    """
    state = json.loads((work_dir(stage.cfg) / f"words/fake/{language}/state.json").read_text())
    summary = manifest(stage)["languages"][language]
    return {"batches": state["batches"], "calibration": state["calibration"]} | {k: summary[k] for k in COUNTS}


def mixed_index(stage, languages: dict[str, int]) -> list[Clip]:
    """Per language (and its number of speakers) three clips a speaker, two speakerless clips, a speaker `<language>r`
    to reserve and a clip without a transcript, in an order that is not the rank order. Each clip has a word of its
    own, so the lexicon built from a selection of the clips shows which clips were selected.
    """
    clips = []
    for language, speakers in languages.items():
        ids = [(f"{language}/s{s}/c{i}", f"{language}s{s}") for s in range(speakers) for i in range(3)]
        ids += [(f"{language}/loose{i}", None) for i in range(2)] + [(f"{language}/r0", f"{language}r")]
        for n, (clip_id, speaker) in enumerate(ids):
            word = "a" * (1 + n % 4) + "b" * (1 + n // 4 % 4)
            clips.append(make_clip(stage.root, clip_id, speaker, word, language=language))
        clips.append(make_clip(stage.root, f"{language}/n0", f"{language}n", transcript=None, language=language))
    return clips[::-1]


def test_the_index_is_read_a_language_at_a_time_and_a_repeated_string_is_held_once(stage):
    write_index(stage, mixed_index(stage, {"de": 2, "fr": 2}))
    base = work_dir(stage.cfg)
    everything = align._read_index(base, "fake")
    de = align._read_index(base, "fake", "de")
    assert align._index_languages(base, "fake") == {"de", "fr"}
    assert de == [c for c in everything if c.language == "de"]  # the same clips in file order, with every field
    first, second, _ = (c for c in de if c.speaker == "des0")
    assert first.speaker is second.speaker
    assert first.language is second.language
    assert first.source is second.source


def test_the_index_can_be_read_for_listed_clips_only(stage):
    write_index(stage, mixed_index(stage, {"de": 2, "fr": 2}))
    base = work_dir(stage.cfg)
    everything = align._read_index(base, "fake")
    wanted = {everything[0].clip_id, everything[3].clip_id, "fake/absent"}
    assert align._read_index(base, "fake", clip_ids=wanted) == [c for c in everything if c.clip_id in wanted]
    de = align._read_index(base, "fake", "de")
    assert align._read_index(base, "fake", "de", clip_ids=[everything[0].clip_id, de[0].clip_id]) == [
        c for c in de if c.clip_id in {everything[0].clip_id, de[0].clip_id}
    ]
    assert align._read_index(base, "fake", clip_ids=[]) == []


# Taken from the code before the index was read a language at a time; a change here makes a live run raise
# `StateMismatchError` on the state it resumes from.
STAGE_IDENTITY = {
    "de": {
        "batches": [
            "fc7972b0ef59199b41c8c2be3895888f",
            "db53280b35c92c4e8cf27c512c57546c",
            "a93b7280b54a23ecca58ede075474f89",
            "b278f69b2aa35b4869f1e2b30946afb7",
            "b399a401e3bb3328f15e8fdee802dffa",
            "14e2b7a13ccab13e5aacba63d6781048",
            "88a3fe9c7068fa3a509ae2da5360e7d9",
        ],
        "calibration": [10, 1000, 1, "d971822a2bc4dc63b2db3248f613817c"],
        "index_clips": 19,
        "kept": 17,
        "no_transcript_not_aligned": 1,
        "over_cap_not_aligned": 0,
        "reserved_not_aligned": 1,
    },
    "fr": {
        "batches": [
            "0daf406a6dbbc2f88ff509f9c270b149",
            "e04b36ddbb6372a1b5e20cdc4ca4c776",
            "3d82404ac1accba83c28be266f2ba01f",
            "cf08ee8a98520798ba28845506c15f95",
            "f6fb8f09141cbaee3de9d616e2ed5a2f",
        ],
        "calibration": [10, 1000, 1, "a1eeb2896e826f25ad17df3e51400a67"],
        "index_clips": 13,
        "kept": 11,
        "no_transcript_not_aligned": 1,
        "over_cap_not_aligned": 0,
        "reserved_not_aligned": 1,
    },
}


def test_the_digests_and_counts_a_run_leaves_are_those_of_the_clips_it_read(stage):
    write_index(
        stage, mixed_index(stage, {"de": 5, "fr": 3}), reserved={("train", "de", "der"), ("train", "fr", "frr")}
    )
    run_align(stage.cfg)
    assert {lang: identity(stage, lang) for lang in ("de", "fr")} == STAGE_IDENTITY


def test_a_numeral_clip_leaves_room_under_the_cap_like_any_clip_that_is_not_aligned(stage, monkeypatch):
    monkeypatch.setattr(align, "ALIGN_SPEAKER_CAP_HOURS", 4.5 / 3600)  # 4.5 s: three 1.5 s clips
    plain = [make_clip(stage.root, f"a/c{i}", "a", f"w{'x' * i}") for i in range(6)]
    order = align._by_rank(plain)
    clips = [dataclasses.replace(c, transcript="aa 12") if c is order[0] else c for c in plain]
    write_index(stage, clips)
    run_align(stage.cfg, languages=["de"])
    kept = sorted(r["clip_id"] for rows in tables(stage)["words"].values() for r in rows)
    assert kept == sorted(c.clip_id for c in order[1:4])
    assert reasons(stage) == {order[0].clip_id: "numeral"}
    assert [len(call) for call in batch_calls(stage)] == [2, 1]  # the numeral clip is not sent; a fourth fills in
    assert manifest(stage)["languages"]["de"]["over_cap_not_aligned"] == 2


def test_the_calibration_does_not_align_or_count_a_clip_that_never_reaches_mfa(stage):
    speakers = [make_clip(stage.root, f"s{i}/c0", f"s{i}", "aa") for i in range(5)]
    speakers.append(make_clip(stage.root, "f/c0", "f", "FAIL"))  # sent, and MFA fails it
    before_mfa = [
        make_clip(stage.root, "n0/c0", "n0", "aa 12"),
        make_clip(stage.root, "n1/c0", "n1", "aa 34"),
        make_clip(stage.root, "e0/c0", "e0", "..."),
        make_clip(stage.root, "d0/c0", "d0", corrupt=True),
    ]
    write_index(stage, speakers + before_mfa)
    run_align(stage.cfg, languages=["de"])
    assert stage.fake.calls[0] == ["FAIL"] + ["aa"] * 5  # the calibration run: no numeral, empty or damaged clip
    cal = manifest(stage)["languages"]["de"]["calibration"]
    assert (cal["clips"], cal["sent"], cal["numeral"], cal["decode_failed"]) == (10, 6, 2, 1)
    assert (cal["aligned"], cal["passing_fixed_rules"], cal["fixed_rule_drops"]) == (5, 5, {})
    assert cal["digest"] == align._digest(c.clip_id for c in align._by_rank(speakers + before_mfa))  # still taken


def test_exit_0_without_a_textgrid_or_with_a_blank_row_is_no_alignment(stage):
    clips = [make_clip(stage.root, f"a/c{i}", "a", text) for i, text in enumerate(["aa FAIL", "aa BLANK", "aa bb"])]
    write_index(stage, clips)
    run_align(stage.cfg, languages=["de"])
    assert reasons(stage) == {"a/c0": "no_alignment", "a/c1": "no_alignment"}
    kept = next(iter(tables(stage)["words"].values()))
    assert [r["clip_id"] for r in kept] == ["a/c2"]


def test_every_clip_ends_as_one_row_or_one_drop(stage):
    texts = ["aa bb", "FAIL", "BLANK", "12", "aa RETRY", "aa bb LOW"]
    clips = [make_clip(stage.root, f"a/c{i}", "a", t) for i, t in enumerate(texts)] + [
        make_clip(stage.root, "a/bad", "a", corrupt=True)
    ]
    write_index(stage, clips)
    run_align(stage.cfg, languages=["de"])
    t = tables(stage)
    kept = [r["clip_id"] for rows in t["words"].values() for r in rows]
    dropped = [r["clip_id"] for r in t["dropped"]]
    assert sorted(kept + dropped) == sorted(c.clip_id for c in clips)
    assert len(set(kept + dropped)) == len(clips)
    assert reasons(stage)["a/c4"] == "needs_wider_beam"
    assert [c for c, r in reasons(stage).items() if r == "needs_wider_beam"] == [
        "a/c4"
    ]  # no mark leaks to another clip
    assert reasons(stage)["a/c5"] == "low_loglik"
    assert json.loads(next(r for r in t["dropped"] if r["clip_id"] == "a/c4")["metrics"])["retried"] is True


def test_a_log_likelihood_without_a_textgrid_is_a_truncated_export_and_fails_the_batch(stage):
    """MFA 3.4.3 can end an export early with exit 0, and the files it did write may carry the words of the wrong clip.
    A clip it could not align has a blank analysis row; one with a log-likelihood must have a TextGrid."""
    clips = [make_clip(stage.root, f"a/c{i}", "a", t) for i, t in enumerate(["aa bb", "aa LOST", "aa FAIL", "aa LOST"])]
    with pytest.raises(MfaFailedError, match=r"no TextGrid.*\['a/c1', 'a/c3'\]"):
        align_round(stage, clips)
    assert not list(stage.tmp.iterdir())


def test_the_truncated_export_message_names_the_clips_up_to_five_and_counts_all(stage):
    clips = [make_clip(stage.root, f"a/c{i}", "a", "aa LOST") for i in range(7)]
    with pytest.raises(MfaFailedError, match=r"analysed 7 clips.*\['a/c0', 'a/c1', 'a/c2', 'a/c3', 'a/c4'\]$"):
        align_round(stage, clips)


def test_a_truncated_export_leaves_no_table_and_no_drop_behind(stage):
    write_index(stage, speakers_clips(stage, n=1, per=3, transcript="aa LOST"))
    with pytest.raises(MfaFailedError, match="no TextGrid"):
        run_align(stage.cfg, languages=["de"])
    assert not list((work_dir(stage.cfg) / "words").glob("*/*/*.parquet"))


def test_exit_0_without_an_analysis_file_makes_every_clip_no_alignment_and_still_reconciles(stage):
    clips = speakers_clips(stage, n=1)
    stage.fake.no_csv = True
    timings, drops = align_round(stage, clips)
    assert timings == []
    assert sorted(drops) == sorted(align.Drop(c.clip_id, align.DropReason.NO_ALIGNMENT, None) for c in clips)


def _decode_out_of_order(monkeypatch, slow: str, others: int, fail: Mapping[str, Exception]) -> list[str]:
    """Make `decode_16k` hold the clip whose file name starts with `slow` until the `others` other decodes have ended.

    A clip in `fail` raises its exception instead of decoding. Returns the file names in the order the decodes ended,
    so a test can see that the slow clip really was the last.
    """
    real, ended, lock, everyone_else = align.decode_16k, [], threading.Lock(), threading.Event()

    def decode(path, offset_s, duration_s):
        name = Path(path).name
        if name.startswith(slow):
            assert everyone_else.wait(10), "the other decodes never ended: the clips were not decoded in parallel"
        try:
            if name in fail:
                raise fail[name]
            return real(path, offset_s, duration_s)
        finally:
            with lock:
                ended.append(name)
                if len(ended) == others:
                    everyone_else.set()

    monkeypatch.setattr(align, "decode_16k", decode)
    return ended


def test_decodes_that_end_out_of_order_leave_stems_folders_and_drops_in_clip_order(stage, monkeypatch):
    clips = [
        make_clip(stage.root, "a/c0", "a", total=1.5),  # decodes last
        make_clip(stage.root, "b/c1", "b", total=1.6),  # fails, and its speaker must not take a folder number
        make_clip(stage.root, "n/c2", "n", "...", total=1.7),  # no transcript, between two decode failures
        make_clip(stage.root, "c/c3", "c", total=1.8),
        make_clip(stage.root, "b/c4", "b", total=1.9),  # fails
        make_clip(stage.root, "a/c5", "a", total=2.0),
    ]
    fail = {"b_c1.wav": DecodeError("one"), "b_c4.wav": DecodeError("four")}
    ended = _decode_out_of_order(monkeypatch, "a_c0", 4, fail)  # every clip but the slow one and "n/c2"
    corpora = []

    def spy(tools, models, corpus, out, mfa_root):
        corpora.append(sorted(p.relative_to(corpus).as_posix() for p in corpus.rglob("*") if p.is_file()))
        assert sorted(p.name for p in corpus.iterdir()) == ["s0", "s1"]  # the staging folder is not in it
        for wav in corpus.rglob("*.wav"):
            assert sf.info(wav).frames == round(clips[int(wav.stem[1:])].duration_s * 16000)
        stage.fake(tools, models, corpus, out, mfa_root)

    monkeypatch.setattr(align, "_run_mfa", spy)
    timings, drops = align_round(stage, clips)
    assert ended[-1] == "a_c0.wav"
    assert drops == [
        align.Drop("b/c1", align.DropReason.DECODE_FAILED, {"error": "one"}),
        align.Drop("n/c2", align.DropReason.NO_TRANSCRIPT, None),
        align.Drop("b/c4", align.DropReason.DECODE_FAILED, {"error": "four"}),
    ]
    assert [t.clip_id for t in timings] == ["a/c0", "c/c3", "a/c5"]
    assert corpora == [
        [
            "s0/u0000000.lab",
            "s0/u0000000.wav",
            "s0/u0000005.lab",
            "s0/u0000005.wav",
            "s1/u0000003.lab",
            "s1/u0000003.wav",
        ]
    ]


def test_the_first_failing_clip_in_clip_order_wins_even_when_a_later_one_fails_sooner(stage, monkeypatch):
    clips = [make_clip(stage.root, f"s{i}/c{i}", f"s{i}", total=1.5 + i / 10) for i in range(4)]
    fail = {"s0_c0.wav": MissingCodec("first"), "s2_c2.wav": ValueError("later")}
    _decode_out_of_order(monkeypatch, "s0_c0", 3, fail)
    with pytest.raises(MissingCodec, match="first"):
        align_round(stage, clips)
    assert not list(stage.tmp.iterdir())


def test_a_textgrid_for_a_file_it_was_not_given_fails_the_batch(stage):
    write_index(stage, speakers_clips(stage, n=1))
    stage.fake.extra_textgrid = True
    with pytest.raises(MfaFailedError, match="files it was not given"):
        run_align(stage.cfg, languages=["de"])
    assert not list((work_dir(stage.cfg) / "words").glob("*/*/*.parquet"))


def test_a_failing_mfa_leaves_the_batch_unfinished_and_no_temp_copy(stage):
    write_index(stage, speakers_clips(stage))
    stage.fake.kill_at = 3  # the calibration and two batches ran
    with pytest.raises(Killed):
        run_align(stage.cfg, languages=["de"])
    assert not list(stage.tmp.iterdir())
    assert len(list((work_dir(stage.cfg) / "words/fake/de").glob("*.parquet"))) == 2


def test_clips_without_a_transcript_never_reach_mfa_and_are_counted(stage):
    spoken = speakers_clips(stage, n=2)
    noise = [dataclasses.replace(make_clip(stage.root, "noise/n0", None), transcript=None)]
    write_index(stage, spoken + noise)
    run_align(stage.cfg, languages=["de"])
    t = tables(stage)
    assert {r["clip_id"] for rows in t["words"].values() for r in rows} == {c.clip_id for c in spoken}
    assert t["dropped"] == []
    assert all("noise/n0" not in call for calls in stage.fake.calls for call in calls)
    assert sum(len(call) for call in stage.fake.calls) == 2 * len(spoken)  # the calibration run and the batches
    summary = manifest(stage)["languages"]["de"]
    assert (summary["index_clips"], summary["kept"], summary["no_transcript_not_aligned"]) == (5, 4, 1)
    assert summary["over_cap_not_aligned"] == 0


def test_speech_commands_background_noise_never_reaches_mfa(stage):
    raw = stage.root / "datasets/raw/speech-commands"
    make_sc_tree(raw)
    clips = list(speechcommands.clips(raw))
    assert any(c.transcript is None for c in clips)
    cfg = dataclasses.replace(stage.cfg, sources=("speech-commands",))
    out = work_dir(cfg) / "index"
    out.mkdir(parents=True, exist_ok=True)
    asyncio.run(write_parquet({out / "speech-commands.parquet": index._frame(clips, set())}))
    run_align(cfg, languages=["en"])
    sent = [text for call in stage.fake.calls for text in call]
    assert sent
    assert set(sent) <= {"yes", "no"}  # the labels of the spoken clips, never the noise file
    kept = {r["clip_id"] for t in tables(stage, "speech-commands")["words"].values() for r in t}
    assert kept == {c.clip_id for c in clips if c.transcript is not None}


def test_reserved_speakers_are_never_aligned(stage):
    clips = speakers_clips(stage, n=3)
    write_index(stage, clips, reserved={("train", "de", "s1")})
    clips = [dataclasses.replace(c, reserved=c.speaker == "s1") for c in clips]
    run_align(stage.cfg, languages=["de"])
    done = {r["clip_id"] for rows in tables(stage)["words"].values() for r in rows}
    assert done == {c.clip_id for c in clips if c.speaker != "s1"}
    assert sum(len(call) for call in batch_calls(stage)) == 4


def test_languages_are_chosen_and_each_gets_its_own_models_and_tables(stage):
    clips = [
        *speakers_clips(stage, n=2, language="de"),
        make_clip(stage.root, "f/c0", "f", language="fr"),
        make_clip(stage.root, "f/c1", "f", language="fr"),
    ]
    write_index(stage, clips)
    run_align(stage.cfg, languages=["fr"])
    assert stage.fetched == ["fr"]
    assert set(tables(stage)["words"]) == {"words/fake/fr/00000.parquet"}
    run_align(stage.cfg, None)
    assert stage.fetched == ["fr", "de", "fr"]
    assert len(stage.fake.calls) == 2 + 3  # fr is finished, de is calibrated and runs two batches
    assert {k.split("/")[2] for k in tables(stage)["words"]} == {"de", "fr"}


def test_an_unknown_language_fails_before_any_batch(stage):
    write_index(stage, [make_clip(stage.root, "a/c0", "a", language="xx")])
    with pytest.raises(ValueError, match="no row for language 'xx'"):
        run_align(stage.cfg, languages=["xx"])
    assert stage.fake.calls == []
    assert stage.fetched == []


def test_every_missing_external_model_is_named_before_any_language_is_aligned(stage):
    clips = [make_clip(stage.root, f"{lang}/c0", lang, language=lang) for lang in ("de", "be", "rw")]
    write_index(stage, clips)
    with pytest.raises(FileNotFoundError) as error:
        run_align(stage.cfg)
    message = str(error.value)
    for what in ("acoustic rw_epi_acoustic17", "acoustic be_xpf_acoustic17", "dictionary be_xpf_lexicon17"):
        assert what in message
    assert "german_mfa" not in message  # German is in mfa-models and is downloaded when its turn comes
    assert stage.fetched == []
    assert stage.fake.calls == []


def test_a_missing_trained_g2p_is_named_with_the_command_that_trains_it(stage):
    write_index(stage, [make_clip(stage.root, "et/c0", "et", language="et")])
    with pytest.raises(FileNotFoundError) as error:
        run_align(stage.cfg)
    message = str(error.value)
    assert f"g2p et_openvad {OPENVAD_G2P_VERSION}" in message
    assert f"just dataset train-g2p --config {stage.cfg.name} --language et" in message  # the run's configuration
    assert f"g2p et_openvad {OPENVAD_G2P_VERSION}: place it in" not in message
    assert stage.fake.calls == []


def test_a_source_labelled_without_mfa_is_left_alone(stage, monkeypatch):
    monkeypatch.setitem(index.SOURCES, "fake", SimpleNamespace(MFA_ALIGNED=False, clips=None, timings=None))
    run_align(stage.cfg, None)
    assert stage.fake.calls == []


def _two_sources(stage, monkeypatch) -> None:
    monkeypatch.setitem(
        index.SOURCES, "fake2", SimpleNamespace(MFA_ALIGNED=True, clips=lambda raw, languages: iter(()))
    )
    stage.cfg = dataclasses.replace(stage.cfg, sources=("fake", "fake2"))
    write_index(stage, speakers_clips(stage, n=2))
    write_index(stage, speakers_clips(stage, n=2), source="fake2")


def test_align_of_one_source_writes_its_manifest_dropped_table_and_timing_only(stage, monkeypatch):
    _two_sources(stage, monkeypatch)
    run_align(stage.cfg, ["fake"])
    words = work_dir(stage.cfg) / "words"
    assert {p.name for p in (words / "fake").iterdir()} == {
        "manifest.json",
        "dropped.parquet",
        "align-timing.json",
        "de",
    }
    assert not (words / "fake2").exists()
    run_align(stage.cfg, ["fake2"])
    assert {p.name for p in (words / "fake2").iterdir()} >= {"manifest.json", "dropped.parquet", "align-timing.json"}
    assert len(json.loads(align.timing_path(stage.cfg, "fake2").read_text())["runs"]) == 1


def test_without_a_source_every_mfa_source_is_aligned_one_after_another(stage, monkeypatch):
    _two_sources(stage, monkeypatch)
    run_align(stage.cfg)
    for source in ("fake", "fake2"):
        assert manifest(stage, source)["source"] == source


def test_the_source_manifest_records_the_aligner_and_the_models(stage):
    write_index(stage, speakers_clips(stage, n=1))
    run_align(stage.cfg, languages=["de"])
    m = manifest(stage)
    assert m["stage"] == "align"
    assert m["config"] == stage.cfg.name
    assert m["aligner"] == {"mfa": "3.4.3", "commit": "a" * 40}
    acoustic = m["languages"]["de"]["models"]["acoustic"]
    assert (acoustic["name"], acoustic["release"]) == ("german_mfa", "3.0.0")
    assert m["languages"]["de"]["aligners"] == [{"commit": "a" * 40, "first_batch": 0, "mfa": "3.4.3"}]


def test_the_manifest_names_the_mfa_of_each_language_from_its_state_not_of_the_last_run(stage, monkeypatch):
    write_index(stage, speakers_clips(stage))
    run_align(stage.cfg, languages=["de"])
    use_mfa(monkeypatch, "3.4.4", "b" * 40)
    run_align(stage.cfg, languages=["de"])  # nothing left to align: every batch of `de` is from 3.4.3
    m = manifest(stage)
    assert m["aligner"] == {"mfa": "3.4.4", "commit": "b" * 40}  # the last run's own, as before
    assert m["languages"]["de"]["aligners"] == [{"commit": "a" * 40, "first_batch": 0, "mfa": "3.4.3"}]


def test_the_manifest_lists_the_provenance_and_each_switch_of_a_language(stage, monkeypatch):
    interrupted_run(stage)
    use_mfa(monkeypatch, "3.4.4", "b" * 40)
    run_align(stage.cfg, languages=["de"])
    assert manifest(stage)["languages"]["de"]["aligners"] == [
        {"commit": "a" * 40, "first_batch": 0, "mfa": "3.4.3"},
        {"commit": "b" * 40, "first_batch": 2, "mfa": "3.4.4"},
    ]


def test_a_source_without_mfa_alignment_is_refused_by_name(stage, monkeypatch):
    monkeypatch.setitem(index.SOURCES, "fake", SimpleNamespace(MFA_ALIGNED=False, clips=None, timings=None))
    with pytest.raises(ValueError, match="'fake' is not labelled by MFA"):
        run_align(stage.cfg, ["fake"])
    with pytest.raises(ValueError, match="has no source 'nope'"):
        run_align(stage.cfg, ["nope"])
    assert stage.fake.calls == []


ELSEWHERE = "host=elsewhere pid=7"


def hold(stage, *parts: str) -> Path:
    """The lock `align-<build>-<parts>` as another host holds it."""
    cache_dir().mkdir(parents=True, exist_ok=True)
    path = cache_dir() / f"align-{stage.cfg.name}-{'-'.join(parts)}.fetching"
    path.write_text(ELSEWHERE)
    return path


def two_languages(stage) -> None:
    write_index(stage, [*speakers_clips(stage, n=2, language="de"), *speakers_clips(stage, n=2, language="fr")])


def left_by_an_earlier_run(stage, manifest_: dict) -> None:
    """The manifest of `fake` as an earlier run wrote it, before this run starts."""
    path = work_dir(stage.cfg) / "words/fake/manifest.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(manifest_))


def test_a_language_held_by_another_host_is_skipped_and_the_others_are_aligned(stage, caplog):
    two_languages(stage)
    held = hold(stage, "fake", "de")
    with caplog.at_level("WARNING"):
        run_align(stage.cfg, None)
    assert stage.fetched == ["fr"]
    assert set(manifest(stage)["languages"]) == {"fr"}
    assert {k.split("/")[2] for k in tables(stage)["words"]} == {"fr"}
    assert "fake/de: held by host elsewhere, pid 7" in caplog.text
    assert str(held) in caplog.text
    assert held.read_text() == ELSEWHERE  # the skipping run left the other run's lock alone
    assert [p.name for p in cache_dir().glob("align-*")] == [held.name]  # and released its own


def test_a_language_held_by_a_live_process_of_this_host_is_skipped_too(stage):
    two_languages(stage)
    cache_dir().mkdir(parents=True)
    held = take_share_lock(f"align-{stage.cfg.name}-fake-fr")
    run_align(stage.cfg, ["fake"])
    assert stage.fetched == ["de"]
    assert set(manifest(stage)["languages"]) == {"de"}
    assert held.is_file()


def test_align_exits_3_after_its_other_work_when_it_left_a_language_to_another_run(stage, monkeypatch, caplog):
    monkeypatch.setitem(align.CONFIGS, "test", stage.cfg)
    two_languages(stage)
    hold(stage, "fake", "de")
    with caplog.at_level("WARNING"), pytest.raises(SystemExit) as raised:
        align.main(["--config", "test"])
    assert raised.value.code == 3
    assert set(manifest(stage)["languages"]) == {"fr"}  # the other language and the manifest merge came first
    assert "fake/de (host elsewhere, pid 7)" in caplog.records[-1].getMessage()
    cache_dir().joinpath(f"align-{stage.cfg.name}-fake-de.fetching").unlink()
    align.main(["--config", "test"])  # nothing left to another run: a plain return, exit 0
    assert set(manifest(stage)["languages"]) == {"de", "fr"}


def test_a_run_whose_languages_are_all_held_leaves_the_manifest_as_it_was(stage):
    two_languages(stage)
    run_align(stage.cfg, languages=["de"])
    path = work_dir(stage.cfg) / "words/fake/manifest.json"
    before = path.read_bytes()
    stage.fetched.clear()
    hold(stage, "fake", "de")
    run_align(stage.cfg, languages=["de"])
    assert stage.fetched == []
    assert path.read_bytes() == before


def test_a_run_whose_languages_are_all_held_writes_nothing(stage):
    two_languages(stage)
    for language in ("de", "fr"):
        hold(stage, "fake", language)
    run_align(stage.cfg, None)
    assert stage.fake.calls == []
    assert not (work_dir(stage.cfg) / "words/fake").exists()


def test_a_language_held_in_one_source_does_not_hold_the_same_language_of_another(stage, monkeypatch):
    _two_sources(stage, monkeypatch)
    hold(stage, "fake", "de")
    run_align(stage.cfg, None)
    assert not (work_dir(stage.cfg) / "words/fake").exists()
    other = manifest(stage, "fake2")
    assert set(other["languages"]) == {"de"}


def test_the_language_and_source_locks_are_released_after_a_run_and_after_a_failure(stage):
    write_index(stage, speakers_clips(stage, n=1))
    stage.fake.kill_at = 0  # the calibration run dies
    with pytest.raises(Killed):
        run_align(stage.cfg, ["fake"])
    assert not list(cache_dir().glob("align-*"))
    stage.fake.kill_at = None
    run_align(stage.cfg, ["fake"])
    assert not list(cache_dir().glob("align-*"))


def test_two_partial_runs_leave_one_manifest_that_judges_both_languages(stage):
    two_languages(stage)
    run_align(stage.cfg, languages=["de"])
    de = manifest(stage)["languages"]["de"]
    run_align(stage.cfg, languages=["fr"])
    m = manifest(stage)
    assert set(m["languages"]) == {"de", "fr"}
    assert m["languages"]["de"] == de  # the second run did not look at `de`
    assert m["languages"]["fr"]["kept"] == 4
    assert not list((work_dir(stage.cfg) / "words/fake").glob(".*"))  # no temporary file is left behind


def test_two_hosts_running_the_same_command_split_the_languages_between_them(stage):
    two_languages(stage)
    de = hold(stage, "fake", "de")
    run_align(stage.cfg, None)  # the other host is busy with `de`
    de.unlink()
    run_align(stage.cfg, None)  # it is done: this host finds `fr` aligned and takes `de`
    assert stage.fetched == ["fr", "de", "fr"]
    assert set(manifest(stage)["languages"]) == {"de", "fr"}


def test_a_run_replaces_the_entries_of_its_languages_and_keeps_the_others(stage):
    two_languages(stage)
    left_by_an_earlier_run(
        stage,
        {
            "languages": {"de": {"kept": -1}, "fr": {"kept": -2}},
            "skipped_languages": {"ca": "written by an older run, which skipped languages until 2026-11-20"},
            "model_overrides": {"de": "old@1", "fr": "other@2"},
        },
    )
    run_align(stage.cfg, languages=["de"])
    m = manifest(stage)
    assert m["languages"]["fr"] == {"kept": -2}
    assert m["languages"]["de"]["kept"] == 4
    assert "skipped_languages" not in m  # the key of an older manifest is read past and not written again
    assert "model_overrides" not in m  # the key of an older manifest is read past and not written again
    assert m["aligner"] == {"mfa": "3.4.3", "commit": "a" * 40}


def test_a_source_lock_held_at_the_start_stops_the_run_before_it_aligns_anything(stage, monkeypatch):
    write_index(stage, speakers_clips(stage, n=1))
    held = hold(stage, "fake")  # a lane of the older code, which holds this name for its whole run
    monkeypatch.setattr(align, "SOURCE_LOCK_WAIT_S", 0.0)
    with pytest.raises(SystemExit, match=r"held by host elsewhere, pid 7") as raised:
        run_align(stage.cfg, languages=["de"])
    assert str(held) in str(raised.value)
    assert "before the per-language locks" in str(raised.value)
    assert (stage.fake.calls, stage.fetched) == ([], [])
    assert not (work_dir(stage.cfg) / "words").exists()
    assert [p.name for p in cache_dir().glob("align-*")] == [held.name]


def test_a_source_lock_held_at_the_start_is_waited_for_before_anything_is_aligned(stage, monkeypatch):
    write_index(stage, speakers_clips(stage, n=1))
    held = hold(stage, "fake")
    monkeypatch.setattr(align, "SOURCE_LOCK_POLL_S", 0.001)
    real, polls = align.try_share_lock, []

    def releasing(name):
        got = real(name)
        if name == f"align-{stage.cfg.name}-fake" and got[1] is not None:
            polls.append(len(stage.fake.calls))
            if len(polls) == 2:
                held.unlink()  # the holder is done after two polls
        return got

    monkeypatch.setattr(align, "try_share_lock", releasing)
    run_align(stage.cfg, languages=["de"])
    assert polls == [0, 0]  # the run waited with nothing aligned yet, and then went on
    assert manifest(stage)["languages"]["de"]["kept"] == 2
    assert not list(cache_dir().glob("align-*"))


def writer_arrives_while_aligning(stage, monkeypatch, release_after: int | None) -> list[int]:
    """Make another run take the source lock as soon as this one has locked `de`, and release it after that many
    polls of this run (never for None). Returns the MFA calls made at each poll.
    """
    monkeypatch.setattr(align, "SOURCE_LOCK_POLL_S", 0.001)
    real, polls = align.try_share_lock, []

    def busy(name):
        got = real(name)
        if name == f"align-{stage.cfg.name}-fake-de" and got[1] is None:
            hold(stage, "fake")
        elif name == f"align-{stage.cfg.name}-fake" and got[1] is not None:
            polls.append(len(stage.fake.calls))
            if len(polls) == release_after:
                got[0].unlink()
        return got

    monkeypatch.setattr(align, "try_share_lock", busy)
    return polls


def test_the_source_lock_waits_for_a_short_holder_when_the_run_writes(stage, monkeypatch):
    write_index(stage, speakers_clips(stage, n=1))
    polls = writer_arrives_while_aligning(stage, monkeypatch, release_after=2)
    run_align(stage.cfg, languages=["de"])
    assert polls
    assert all(calls == len(stage.fake.calls) for calls in polls)  # it waited after aligning, with nothing left to do
    assert manifest(stage)["languages"]["de"]["kept"] == 2
    assert (work_dir(stage.cfg) / "words/fake/dropped.parquet").is_file()
    assert not list(cache_dir().glob("align-*"))


def test_the_source_lock_times_out_naming_its_holder_and_keeps_the_words(stage, monkeypatch):
    write_index(stage, speakers_clips(stage, n=1))
    writer_arrives_while_aligning(stage, monkeypatch, release_after=None)
    monkeypatch.setattr(align, "SOURCE_LOCK_WAIT_S", 0.0)
    with pytest.raises(SystemExit, match=r"held by host elsewhere, pid 7") as raised:
        run_align(stage.cfg, languages=["de"])
    held = cache_dir() / f"align-{stage.cfg.name}-fake.fetching"
    assert str(held) in str(raised.value)
    assert held.read_text() == ELSEWHERE
    assert len(list((work_dir(stage.cfg) / "words/fake/de").glob("0*.parquet"))) == 1  # the next run finds it done
    assert not (work_dir(stage.cfg) / "words/fake/manifest.json").exists()
    assert [p.name for p in cache_dir().glob("align-*")] == [held.name]


def test_a_held_source_lock_does_not_mask_the_error_that_stopped_the_run(stage, monkeypatch):
    write_index(stage, speakers_clips(stage))
    writer_arrives_while_aligning(stage, monkeypatch, release_after=None)
    monkeypatch.setattr(align, "SOURCE_LOCK_WAIT_S", 0.0)
    stage.fake.kill_at = 3  # the calibration and two batches ran: MFA dies while the source lock is held elsewhere
    with pytest.raises(Killed):
        run_align(stage.cfg, languages=["de"])
    assert not (work_dir(stage.cfg) / "words/fake/manifest.json").exists()


def test_a_run_that_fails_in_its_second_language_leaves_the_manifest_as_it_was(stage):
    two_languages(stage)
    run_align(stage.cfg, languages=["de"])
    path = work_dir(stage.cfg) / "words/fake/manifest.json"
    before = path.read_bytes()
    stage.fake.kill_at = len(stage.fake.calls)  # `de` is done and runs no MFA: the calibration of `fr` dies
    with pytest.raises(Killed):
        run_align(stage.cfg, None)
    assert path.read_bytes() == before
    assert set(json.loads(before)["languages"]) == {"de"}
    assert not list(cache_dir().glob("align-*"))


def test_a_run_names_every_language_it_left_to_other_runs_in_a_last_warning(stage, caplog):
    two_languages(stage)
    with caplog.at_level("WARNING"):
        run_align(stage.cfg, None)
    assert not caplog.records  # nothing was held
    for language in ("de", "fr"):
        hold(stage, "fake", language)
    with caplog.at_level("WARNING"):
        run_align(stage.cfg, None)
    last = caplog.records[-1].getMessage()
    assert "not aligned by this run" in last
    assert "fake/de (host elsewhere, pid 7)" in last
    assert "fake/fr (host elsewhere, pid 7)" in last


def test_a_held_out_pair_is_not_aligned_in_its_source_but_is_in_the_others(stage, monkeypatch):
    _two_sources(stage, monkeypatch)
    stage.cfg = dataclasses.replace(stage.cfg, held_out_pairs={"fake/de": HELD_REASON})
    run_align(stage.cfg)
    words = work_dir(stage.cfg) / "words"
    assert not (words / "fake").exists()
    assert set(manifest(stage, "fake2")["languages"]) == {"de"}


def test_naming_a_language_held_for_every_chosen_source_is_refused_but_one_held_for_some_is_not(stage, monkeypatch):
    _two_sources(stage, monkeypatch)
    stage.cfg = dataclasses.replace(stage.cfg, held_out_pairs={"fake/de": HELD_REASON})
    with pytest.raises(ValueError, match=f"de is held out of align-test: {re.escape(HELD_REASON)}"):
        run_align(stage.cfg, ["fake"], languages=["de"])
    assert stage.fake.calls == []
    run_align(stage.cfg, languages=["de"])  # the pair holds `de` in `fake` only, so `fake2` still aligns it
    words = work_dir(stage.cfg) / "words"
    assert not (words / "fake").exists()
    assert set(manifest(stage, "fake2")["languages"]) == {"de"}


def test_naming_a_language_that_a_hold_keeps_out_of_the_only_sources_that_have_it_is_refused(stage, monkeypatch):
    # `de` is held in `fake`, the only source of the choice that has it: `fake2` has French only.
    _two_sources(stage, monkeypatch)
    write_index(stage, speakers_clips(stage, n=2, language="fr"), source="fake2")
    stage.cfg = dataclasses.replace(stage.cfg, held_out_pairs={"fake/de": HELD_REASON})
    with pytest.raises(ValueError, match=rf"de is held out of fake \({re.escape(HELD_REASON)}\) and no other chosen"):
        run_align(stage.cfg, languages=["de"])
    assert stage.fake.calls == []
    run_align(stage.cfg, languages=["fr"])  # a language some source has unheld is aligned, in that source only
    assert set(manifest(stage, "fake2")["languages"]) == {"fr"}


def test_a_name_in_no_index_is_narrowed_away_with_a_warning_as_a_runner_with_one_list_for_every_source_needs(
    stage, monkeypatch, caplog
):
    _two_sources(stage, monkeypatch)
    write_index(stage, speakers_clips(stage, n=2, language="fr"), source="fake2")
    # `es` is in no index; a hold on it in a source that lacks it keeps nothing out
    stage.cfg = dataclasses.replace(stage.cfg, held_out_pairs={"fake/es": "owner hold"})
    with caplog.at_level("WARNING"):
        run_align(stage.cfg, languages=["es"])
    assert "es has no clip in the index of fake, fake2: nothing to align for it" in caplog.text
    assert stage.fake.calls == []
    caplog.clear()
    run_align(stage.cfg, languages=["es", "fr"])  # the rest of the list is aligned
    assert caplog.text.count("es has no clip in the index") == 1
    assert "fr has no clip" not in caplog.text
    assert set(manifest(stage, "fake2")["languages"]) == {"fr"}
    assert not (work_dir(stage.cfg) / "words/fake").exists()


@pytest.mark.parametrize(
    ("hold_of", "left"),
    [
        ({"held_out": {"fr": "owner hold"}}, {"de"}),
        ({"held_out_pairs": {"fake/fr": "owner hold"}}, {"de"}),
        ({"held_out_pairs": {"other/fr": "owner hold"}}, {"de", "fr"}),  # a pair of another source keeps nothing out
    ],
)
def test_a_held_out_language_or_pair_leaves_the_manifest_of_its_source_when_it_is_next_written(stage, hold_of, left):
    two_languages(stage)
    left_by_an_earlier_run(stage, {"languages": {"de": {"kept": -1}, "fr": {"kept": -2}}})
    stage.cfg = dataclasses.replace(stage.cfg, **hold_of)
    run_align(stage.cfg, languages=["de"])
    assert set(manifest(stage)["languages"]) == left


def test_aligning_one_source_leaves_the_words_of_another_untouched(stage, monkeypatch):
    _two_sources(stage, monkeypatch)
    words = work_dir(stage.cfg) / "words"
    run_align(stage.cfg, ["fake"])
    before = {p: p.read_bytes() for p in sorted((words / "fake").rglob("*")) if p.is_file()}
    assert {p.name for p in before} >= {"manifest.json", "dropped.parquet", "align-timing.json", "00000.parquet"}
    run_align(stage.cfg, ["fake2"])
    assert {p: p.read_bytes() for p in sorted((words / "fake").rglob("*")) if p.is_file()} == before


@pytest.mark.parametrize("failing", [0, 5])
def test_the_cap_aligns_a_speaker_only_while_room_is_left_and_refills_drops(stage, monkeypatch, failing):
    monkeypatch.setattr(align, "ALIGN_SPEAKER_CAP_HOURS", 4.5 / 3600)  # 4.5 s: three 1.5 s clips
    plain = [make_clip(stage.root, f"a/c{i}", "a", f"w{'x' * i}") for i in range(6)]
    order = align._by_rank(plain)
    clips = [dataclasses.replace(c, transcript="FAIL") if c is order[failing] else c for c in plain]
    write_index(stage, clips)
    run_align(stage.cfg, languages=["de"])
    kept = sorted(r["clip_id"] for rows in tables(stage)["words"].values() for r in rows)
    texts = {c.clip_id: c.transcript for c in clips}
    if failing == 0:  # the first clip fails, so a fourth is aligned to fill its place
        assert [len(call) for call in batch_calls(stage)] == [3, 1]
        assert kept == sorted(c.clip_id for c in order[1:4])
        assert reasons(stage) == {order[0].clip_id: "no_alignment"}
    else:  # the failing clip is past the cap, so it is never aligned or even looked at
        assert [len(call) for call in batch_calls(stage)] == [3]
        assert kept == sorted(c.clip_id for c in order[:3])
        assert texts[order[5].clip_id] == "FAIL"
        assert reasons(stage) == {}
    summary = manifest(stage)["languages"]["de"]
    assert summary["kept"] == 3
    assert summary["index_clips"] == 6
    assert summary["kept"] + sum(summary["dropped"].values()) + summary["over_cap_not_aligned"] == 6


def test_clips_without_a_speaker_are_aligned_once_each_over_several_batches_each_as_its_own_speaker(stage):
    clips = [make_clip(stage.root, f"n/c{i}", None) for i in range(5)]
    write_index(stage, clips)
    run_align(stage.cfg, languages=["de"])
    t = tables(stage)
    kept = [r["clip_id"] for rows in t["words"].values() for r in rows]
    assert sorted(kept) == sorted(c.clip_id for c in clips)
    assert len(t["words"]) == 5
    assert [len(call) for call in batch_calls(stage)] == [1] * 5
    assert manifest(stage)["languages"]["de"]["over_cap_not_aligned"] == 0


def test_every_clip_id_is_in_exactly_one_file_when_speakers_and_loose_clips_mix(stage):
    clips = [
        *speakers_clips(stage, n=3),
        *(make_clip(stage.root, f"n/c{i}", None, "FAIL" if i == 2 else "aa") for i in range(4)),
    ]
    write_index(stage, clips)
    run_align(stage.cfg, languages=["de"])
    t = tables(stage)
    seen = [r["clip_id"] for rows in t["words"].values() for r in rows] + [r["clip_id"] for r in t["dropped"]]
    assert sorted(seen) == sorted(c.clip_id for c in clips)
    assert manifest(stage)["languages"]["de"]["over_cap_not_aligned"] == 0


def test_loose_clips_in_one_run_do_not_share_an_mfa_speaker(stage, monkeypatch):
    monkeypatch.setattr(align, "BATCH_HOURS", 100.0 / 3600)
    folders = []

    def spy(tools, models, corpus, out, mfa_root):
        folders.append(sorted(p.name for p in corpus.iterdir()))
        stage.fake(tools, models, corpus, out, mfa_root)

    monkeypatch.setattr(align, "_run_mfa", spy)
    write_index(
        stage, [*(make_clip(stage.root, f"n/c{i}", None) for i in range(3)), make_clip(stage.root, "a/c0", "a")]
    )
    run_align(stage.cfg, languages=["de"])
    assert folders == [["s0", "s1", "s2", "s3"]] * 2  # the calibration run and the batch


def test_clips_without_a_speaker_are_not_capped(stage, monkeypatch):
    monkeypatch.setattr(align, "ALIGN_SPEAKER_CAP_HOURS", 1.5 / 3600)
    monkeypatch.setattr(align, "BATCH_HOURS", 100 / 3600)
    write_index(stage, [make_clip(stage.root, f"n/c{i}", None) for i in range(5)])
    run_align(stage.cfg, languages=["de"])
    assert sum(len(rows) for rows in tables(stage)["words"].values()) == 5


def test_the_batch_composition_is_checked_on_a_rerun(stage, monkeypatch):
    write_index(stage, speakers_clips(stage))
    run_align(stage.cfg, languages=["de"])
    monkeypatch.setattr(align, "BATCH_HOURS", 100 / 3600)
    with pytest.raises(StateMismatchError, match="delete it to start over"):
        run_align(stage.cfg, languages=["de"])


def use_mfa(monkeypatch, version: str, commit: str) -> None:
    monkeypatch.setattr(align, "check_tools", lambda: align.Tools(Path("."), version, commit))


def words_state(stage) -> dict:
    return json.loads(state_text(stage))


def interrupted_run(stage) -> dict:
    """A language aligned in four batches by the fake's MFA 3.4.3, of which the last two are then deleted: the state
    an interrupted run leaves. Returns the state it wrote.
    """
    write_index(stage, speakers_clips(stage))
    run_align(stage.cfg, languages=["de"])
    for batch in ("00002", "00003"):
        (work_dir(stage.cfg) / f"words/fake/de/{batch}.parquet").unlink()
    return words_state(stage)


def test_a_new_mfa_version_resumes_and_records_the_first_batch_it_aligns(stage, monkeypatch):
    before = interrupted_run(stage)
    use_mfa(monkeypatch, "3.4.4", "b" * 40)
    run_align(stage.cfg, languages=["de"])
    after = words_state(stage)
    assert after.pop("mfa_switches") == [
        {"commit": "b" * 40, "first_batch": 2, "rules_frozen": True, "version": "3.4.4"}
    ]
    assert after == before  # the original provenance stays readable, with the 3.4.3 of the first two batches
    versions = [json.loads(rows[0]["provenance"])["version"] for rows in tables(stage)["words"].values()]
    assert versions == ["3.4.3", "3.4.3", "3.4.4", "3.4.4"]  # per batch, in batch order
    assert len(batch_calls(stage)) == 4 + 2


@pytest.mark.parametrize("frozen", [True, False])
def test_a_switch_at_the_first_batch_says_whether_the_earlier_version_fitted_the_rules(stage, monkeypatch, frozen):
    interrupted_run(stage)
    words = work_dir(stage.cfg) / "words/fake/de"
    for name in ("00000.parquet", "00001.parquet") + (() if frozen else ("rules.json",)):
        (words / name).unlink()
    use_mfa(monkeypatch, "3.4.4", "b" * 40)
    run_align(stage.cfg, languages=["de"])  # without `rules.json` the calibration runs again, on the new version
    assert [(s["first_batch"], s["rules_frozen"]) for s in words_state(stage)["mfa_switches"]] == [(0, frozen)]


def test_a_second_resume_on_the_same_mfa_version_adds_no_switch(stage, monkeypatch):
    interrupted_run(stage)
    use_mfa(monkeypatch, "3.4.4", "b" * 40)
    run_align(stage.cfg, languages=["de"])
    (work_dir(stage.cfg) / "words/fake/de/00003.parquet").unlink()
    state = state_text(stage)
    run_align(stage.cfg, languages=["de"])
    assert state_text(stage) == state


def test_going_back_to_the_first_mfa_version_is_a_switch_too(stage, monkeypatch):
    interrupted_run(stage)
    use_mfa(monkeypatch, "3.4.4", "b" * 40)
    run_align(stage.cfg, languages=["de"])
    (work_dir(stage.cfg) / "words/fake/de/00003.parquet").unlink()
    use_mfa(monkeypatch, "3.4.3", "a" * 40)
    run_align(stage.cfg, languages=["de"])
    assert [(s["version"], s["first_batch"]) for s in words_state(stage)["mfa_switches"]] == [
        ("3.4.4", 2),
        ("3.4.3", 3),
    ]


def test_a_new_mfa_version_does_not_touch_a_language_with_every_batch_finished(stage, monkeypatch):
    write_index(stage, speakers_clips(stage))
    run_align(stage.cfg, languages=["de"])
    state = state_text(stage)
    calls = len(stage.fake.calls)
    use_mfa(monkeypatch, "3.4.4", "b" * 40)
    run_align(stage.cfg, languages=["de"])  # no StateMismatchError, and nothing for the new version to align
    assert state_text(stage) == state
    assert len(stage.fake.calls) == calls


def test_a_state_an_earlier_run_wrote_with_a_null_clip_limit_still_resumes(stage):
    interrupted_run(stage)
    assert "max_clips" not in words_state(stage)
    path = work_dir(stage.cfg) / "words/fake/de/state.json"
    path.write_text(json.dumps(words_state(stage) | {"max_clips": None}))  # what the runs before the limit removal left
    run_align(stage.cfg, languages=["de"])  # no StateMismatchError
    assert len(tables(stage)["words"]) == 4


def test_a_new_mfa_version_with_other_batches_is_refused_and_leaves_the_state(stage, monkeypatch):
    interrupted_run(stage)
    state = state_text(stage)
    use_mfa(monkeypatch, "3.4.4", "b" * 40)
    monkeypatch.setattr(align, "BATCH_HOURS", 100 / 3600)
    with pytest.raises(StateMismatchError, match="delete it to start over"):
        run_align(stage.cfg, languages=["de"])
    assert state_text(stage) == state


def test_a_new_mfa_version_with_another_model_is_refused_and_leaves_the_state(stage, monkeypatch):
    interrupted_run(stage)
    state = state_text(stage)
    use_mfa(monkeypatch, "3.4.4", "b" * 40)
    info = {"acoustic": {"name": "m", "release": "1", "version": "x", "sha256": "1"}}  # the fake's own has sha256 "0"
    monkeypatch.setattr(
        align, "fetch_models", lambda _tools, _spec: align.Models(Path("a.zip"), Path("d.dict"), None, info)
    )
    with pytest.raises(StateMismatchError, match="delete it to start over"):
        run_align(stage.cfg, languages=["de"])
    assert state_text(stage) == state


def test_a_language_with_too_few_calibration_clips_is_not_aligned_and_says_so(stage, monkeypatch):
    monkeypatch.setattr(align, "MIN_CALIBRATION_CLIPS", 50)
    write_index(stage, speakers_clips(stage, n=5, per=2))
    run_align(stage.cfg, languages=["de"])
    words = work_dir(stage.cfg) / "words/fake/de"
    assert len(stage.fake.calls) == 1
    assert not list(words.glob("*.parquet"))
    assert not (words / "rules.json").exists()
    assert not list(stage.tmp.iterdir())  # the first batch was read ahead during the calibration
    summary = manifest(stage)["languages"]["de"]
    cal = summary["calibration"]
    assert cal["outcome"] == "too_few_to_calibrate"
    assert (cal["clips"], cal["aligned"], cal["min_aligned"]) == (10, 10, 50)
    assert (summary["kept"], summary["not_aligned_too_few_to_calibrate"], summary["over_cap_not_aligned"]) == (0, 10, 0)
    run_align(stage.cfg, languages=["de"])
    assert len(stage.fake.calls) == 1  # the outcome is reproduced, not recomputed


def test_clips_that_fail_to_align_do_not_count_toward_the_calibration_minimum(stage, monkeypatch):
    monkeypatch.setattr(align, "MIN_CALIBRATION_CLIPS", 3)
    write_index(stage, [make_clip(stage.root, f"s{i}/c0", f"s{i}", "FAIL" if i < 2 else "aa") for i in range(4)])
    run_align(stage.cfg, languages=["de"])
    assert not (work_dir(stage.cfg) / "words/fake/de/rules.json").exists()
    summary = manifest(stage)["languages"]["de"]
    assert (summary["calibration"]["clips"], summary["calibration"]["aligned"]) == (4, 2)


def test_calibration_clips_that_the_fixed_rules_drop_do_not_move_the_floor_or_count_toward_the_minimum(
    stage, monkeypatch
):
    speakers = [make_clip(stage.root, f"s{i}/c0", f"s{i}", "aa") for i in range(6)]
    retried = [make_clip(stage.root, f"r{i}/c0", f"r{i}", "aa RETRY LOWER") for i in range(3)]  # -95, needs the beam

    def floor_of(clips: list[Clip]) -> dict:
        shutil.rmtree(work_dir(stage.cfg), ignore_errors=True)
        write_index(stage, clips)
        run_align(stage.cfg, languages=["de"])
        return json.loads((work_dir(stage.cfg) / "words/fake/de/rules.json").read_text())

    plain, mixed = floor_of(speakers), floor_of(speakers + retried)
    assert plain["loglik_floor"] == mixed["loglik_floor"] == -50.0
    cal = mixed["calibration"]
    assert (cal["aligned"], cal["passing_fixed_rules"], cal["fixed_rule_drops"]) == (9, 6, {"needs_wider_beam": 3})
    assert reasons(stage) == {c.clip_id: "needs_wider_beam" for c in retried}
    monkeypatch.setattr(align, "MIN_CALIBRATION_CLIPS", 7)  # 9 aligned, but only 6 pass
    shutil.rmtree(work_dir(stage.cfg))
    write_index(stage, speakers + retried)
    run_align(stage.cfg, languages=["de"])
    outcome = manifest(stage)["languages"]["de"]
    assert outcome["calibration"]["outcome"] == "too_few_to_calibrate"
    assert (outcome["calibration"]["aligned"], outcome["calibration"]["passing_fixed_rules"]) == (9, 6)


def test_a_kill_during_the_calibration_leaves_nothing_behind(stage):
    write_index(stage, speakers_clips(stage))
    stage.fake.kill_at = 0
    with pytest.raises(Killed):
        run_align(stage.cfg, languages=["de"])
    words = work_dir(stage.cfg) / "words/fake/de"
    assert not (words / "rules.json").exists()
    assert not (words / "calibration.json").exists()
    stage.fake.kill_at = None
    run_align(stage.cfg, languages=["de"])
    assert len(tables(stage)["words"]) == 4


def prolific_speaker_corpus(stage, n_big=12, others=6, per=2) -> list[Clip]:
    """One speaker owns the lowest ranks, which makes its whole-speaker batch the first one."""
    ids = sorted((f"c{i}" for i in range(n_big + others * per)), key=rank)
    return [make_clip(stage.root, i, "big" if k < n_big else f"o{(k - n_big) % others}") for k, i in enumerate(ids)]


def test_the_calibration_batch_takes_many_speakers_even_when_one_owns_the_lowest_ranks(stage):
    clips = prolific_speaker_corpus(stage)
    first_label_batch = next(iter(make_batches(clips, 100.0 / 3600)))
    assert {c.speaker for c in first_label_batch} == {c.speaker for c in clips}  # one big batch
    chosen = align.calibration_clips(clips)
    per_speaker = Counter(c.speaker for c in chosen)
    assert per_speaker["big"] == align.CALIBRATION_PER_SPEAKER == 10
    assert len(per_speaker) == 7
    assert [rank(c.clip_id) for c in chosen] == sorted(rank(c.clip_id) for c in chosen)


def test_the_rules_do_not_change_when_clips_of_the_prolific_speaker_outside_the_calibration_change(stage):
    clips = prolific_speaker_corpus(stage)
    in_calibration = {c.clip_id for c in align.calibration_clips(clips)}
    outside = {c.clip_id for c in clips if c.speaker == "big" and c.clip_id not in in_calibration}
    inside = {c.clip_id for c in clips if c.speaker == "big" and c.clip_id in in_calibration}
    assert outside

    def rules_with(changed: set[str]) -> dict:
        shutil.rmtree(work_dir(stage.cfg), ignore_errors=True)
        write_index(
            stage, [dataclasses.replace(c, transcript="aa LOWER") if c.clip_id in changed else c for c in clips]
        )
        run_align(stage.cfg, languages=["de"])
        return json.loads((work_dir(stage.cfg) / "words/fake/de/rules.json").read_text())

    base = rules_with(set())
    assert rules_with(outside) == base
    assert rules_with(inside)["loglik_floor"] < base["loglik_floor"]  # the same test can see a change
    assert base["calibration"]["speakers"] == 7


def test_the_calibration_stops_at_the_clip_limit_and_a_clip_without_a_speaker_is_its_own_speaker(stage, monkeypatch):
    loose = [make_clip(stage.root, f"n/c{i}", None) for i in range(30)]
    assert len(align.calibration_clips(loose)) == 30  # more than the per-speaker limit, as each is a speaker
    monkeypatch.setattr(align, "CALIBRATION_MAX_CLIPS", 12)
    chosen = align.calibration_clips(loose)
    assert [c.clip_id for c in chosen] == [c.clip_id for c in align._by_rank(loose)][:12]


def test_the_manifest_records_the_calibration_and_the_fitted_rules(stage):
    clips = speakers_clips(stage)
    write_index(stage, clips)
    run_align(stage.cfg, languages=["de"])
    summary = manifest(stage)["languages"]["de"]
    cal = summary["calibration"]
    assert cal["outcome"] == "fitted"
    assert (cal["clips"], cal["speakers"], cal["aligned"]) == (8, 4, 8)
    assert (cal["passing_fixed_rules"], cal["fixed_rule_drops"]) == (8, {})
    assert cal["rank_cut"] == max(rank(c.clip_id) for c in clips)
    assert cal["digest"] == align._digest(c.clip_id for c in align._by_rank(clips))
    assert summary["rules"]["mad_scale"] == 1.4826
    assert "calibration" not in summary["rules"]


def test_dropped_parquet_is_the_union_of_the_per_batch_tables(stage):
    write_index(
        stage, [make_clip(stage.root, f"s{s}/c{i}", f"s{s}", t) for s in range(3) for i, t in enumerate(["aa", "FAIL"])]
    )
    run_align(stage.cfg, languages=["de"])
    per_batch = sorted((work_dir(stage.cfg) / "words/fake/de/dropped").glob("*.parquet"))
    assert len(per_batch) == 3
    union = asyncio.run(read_parquet(work_dir(stage.cfg) / "words/fake/dropped.parquet"))
    assert union.height == 3
    assert set(union["reason"]) == {"no_alignment"}
    assert union.schema == pl.Schema(align.DROPPED_SCHEMA)
    assert sorted(union["batch"]) == ["00000", "00001", "00002"]


# ---------------------------------------------------------------------------------------------------- resuming


def reference(stage, clips: list[Clip]) -> dict:
    """The tables of one uninterrupted run, after which the stage's work is deleted for the run under test."""
    write_index(stage, clips)
    run_align(stage.cfg, languages=["de"])
    result = tables(stage)
    shutil.rmtree(work_dir(stage.cfg))
    stage.fake.calls.clear()
    return result


def varied_clips(stage) -> list[Clip]:
    """Eight speakers with a clip each (one batch each), of every kind; the first batch is an ordinary clip."""
    texts = ["aa bb", "aa bb", "FAIL", "aa bb LOW", "aa", "aa bb cc LOW", "aa bb", "BLANK"]
    clips = [make_clip(stage.root, f"s{i}/c0", f"s{i}", t) for i, t in enumerate(texts)]
    first = next(iter(make_batches(clips, align.BATCH_HOURS)))[0]
    return [dataclasses.replace(c, transcript="aa bb") if c.clip_id == first.clip_id else c for c in clips]


def test_the_rules_are_fitted_on_the_calibration_batch_and_saved_before_the_first_label_batch(stage, monkeypatch):
    monkeypatch.setattr(align, "CALIBRATION_MAX_CLIPS", 2)
    clips = varied_clips(stage)
    calibration = {c.clip_id for c in align.calibration_clips(clips)}
    # Everything outside the calibration batch is much worse than anything inside it.
    clips = [dataclasses.replace(c, transcript="aa" if c.clip_id in calibration else "aa LOWER") for c in clips]
    write_index(stage, clips)
    stage.fake.kill_at = 1  # the first label batch
    with pytest.raises(Killed):
        run_align(stage.cfg, languages=["de"])
    rules_file = work_dir(stage.cfg) / "words/fake/de/rules.json"
    saved = rules_file.read_text()
    rules = json.loads(saved)
    assert rules["loglik_floor"] == -50.0
    assert rules["calibration"]["clips"] == 2
    stage.fake.kill_at = None
    run_align(stage.cfg, languages=["de"])
    assert rules_file.read_text() == saved
    assert len(stage.fake.calls) == 1 + 8  # not calibrated again
    assert set(reasons(stage).values()) == {"low_loglik"}
    assert set(reasons(stage)) == {c.clip_id for c in clips} - calibration


def test_a_kill_between_batches_resumes_to_the_uninterrupted_result(stage):
    clips = varied_clips(stage)
    expected = reference(stage, clips)
    write_index(stage, clips)
    stage.fake.kill_at = 4  # the calibration and three batches ran
    with pytest.raises(Killed):
        run_align(stage.cfg, languages=["de"])
    assert len(list((work_dir(stage.cfg) / "words/fake/de").glob("*.parquet"))) == 3
    # The drops of the finished batches survive the kill: `dropped.parquet` is built from them in a `finally`.
    assert len(reasons(stage)) == sum(
        len(asyncio.run(read_parquet(p))) for p in (work_dir(stage.cfg) / "words/fake/de/dropped").glob("*.parquet")
    )
    stage.fake.kill_at, calls_before = None, len(stage.fake.calls)
    run_align(stage.cfg, languages=["de"])
    assert len(stage.fake.calls) - calls_before == 5  # only the unfinished batches
    assert tables(stage) == expected


def test_a_kill_in_the_middle_of_a_batch_leaves_no_partial_table_and_resumes_the_same(stage, monkeypatch):
    clips = varied_clips(stage)
    expected = reference(stage, clips)
    write_index(stage, clips)
    real_write, writes = align.write_parquet, []

    async def dying(frames):
        writes.append(list(frames))
        if len(writes) == 3:  # the third batch: its drops are replaced, then the process dies before its words
            await real_write({next(iter(frames)): frames[next(iter(frames))]})
            raise Killed
        await real_write(frames)

    monkeypatch.setattr(align, "write_parquet", dying)
    with pytest.raises(Killed):
        run_align(stage.cfg, languages=["de"])
    words = work_dir(stage.cfg) / "words/fake/de"
    assert len(list(words.glob("*.parquet"))) == 2
    assert (words / "dropped/00002.parquet").exists()
    assert not list(work_dir(stage.cfg).rglob("*.tmp"))
    monkeypatch.setattr(align, "write_parquet", real_write)
    run_align(stage.cfg, languages=["de"])
    assert tables(stage) == expected


def test_a_drop_reason_is_written_as_its_text():
    """The tables and manifests on the share hold the reasons as plain text; the enum must write the same bytes."""
    reason = align.DropReason.NO_ALIGNMENT
    assert json.dumps({reason: [reason]}, sort_keys=True) == '{"no_alignment": ["no_alignment"]}'
    table = align._drop_table("fake", "de", "00000", [align.Drop("c0", reason, None)])
    assert table.collect_schema()["reason"] == pl.String
    assert table.collect()["reason"].to_list() == ["no_alignment"]


def test_dropped_parquet_holds_only_the_drops_of_finished_batches(stage):
    base = work_dir(stage.cfg)
    for batch, finished in (("00000", True), ("00001", False)):
        out = base / "words/fake/de"
        (out / "dropped").mkdir(parents=True, exist_ok=True)
        drops = align._drop_table("fake", "de", batch, [align.Drop(f"c{batch}", align.DropReason.NO_ALIGNMENT, None)])
        frames = {out / "dropped" / f"{batch}.parquet": drops}
        if finished:
            frames[out / f"{batch}.parquet"] = align._table([])
        asyncio.run(write_parquet(frames))
    assert align._build_dropped(base, "fake")["clip_id"].to_list() == ["c00000"]
    assert asyncio.run(read_parquet(base / "words/fake/dropped.parquet"))["batch"].to_list() == ["00000"]


def test_the_temp_copy_is_removed_after_a_run_and_a_failure(stage):
    write_index(stage, speakers_clips(stage, n=2))
    run_align(stage.cfg, languages=["de"])
    assert not list(stage.tmp.iterdir())
    stage.fake.extra_textgrid = True
    shutil.rmtree(work_dir(stage.cfg) / "words")
    with pytest.raises(MfaFailedError):
        run_align(stage.cfg, languages=["de"])
    assert not list(stage.tmp.iterdir())


def test_the_audio_and_transcripts_stay_on_local_temp(stage, monkeypatch):
    seen = []

    def spy(tools, models, corpus, out, mfa_root):
        seen.append(corpus)
        stage.fake(tools, models, corpus, out, mfa_root)

    monkeypatch.setattr(align, "_run_mfa", spy)
    write_index(stage, speakers_clips(stage, n=1))
    run_align(stage.cfg, languages=["de"])
    assert seen
    assert all(Path(tempfile.gettempdir()) in c.parents for c in seen)
    assert not list(stage.root.rglob("*.lab"))
    assert not list(stage.root.rglob("*.wav.tmp"))


# ---------------------------------------------------------------------------------------------------- read-ahead


def read_ahead_corpus(stage) -> list[Clip]:
    """Speakers and loose clips that share batches (in one the loose clip comes before a speaker in the batch and
    after it in the first round), a clip that does not decode, a numeral, and a speaker over the cap whose first clip
    fails to align, so that its refill is a round of its own.
    """
    speakers = [make_clip(stage.root, f"s{s}/c{i}", f"s{s}") for s in range(4) for i in range(2)]
    loose = [make_clip(stage.root, f"n/c{i}", None) for i in range(7)]
    big = [make_clip(stage.root, f"r/c{i}", "r") for i in range(6)]
    big = [dataclasses.replace(c, transcript="FAIL") if c is align._by_rank(big)[0] else c for c in big]
    odd = [make_clip(stage.root, "s0/bad", "s0", corrupt=True), make_clip(stage.root, "s3/num", "s3", "aa 12")]
    return [*speakers, *loose, *big, *odd]


def observe(stage, monkeypatch, *, at_mfa=None, slow_ahead: float = 0.0) -> SimpleNamespace:
    """Record a run: the corpus and the number of temp folders at each MFA run, each decoded round (its clip ids and
    whether it ran on the main thread, at its start and at its end, and what failed it), each clip decode and each
    table write. `at_mfa(n, seen)` runs when the n-th MFA run starts. A clip decoded while a round of another thread
    than the main one runs takes `slow_ahead` seconds.
    """
    seen = SimpleNamespace(corpora=[], dirs=[], rounds=[], done=[], failed=[], decodes=Counter(), writes=[], ahead=0)
    lock = threading.Lock()
    real_mfa, real_round, real_write = stage.fake, align._decode_round, align.write_parquet
    real_decode = align._decode_to_wav

    def mfa(tools, models, corpus, out, mfa_root):
        if at_mfa:
            at_mfa(len(seen.corpora), seen)
        listing = sorted(p.relative_to(corpus).as_posix() for p in corpus.glob("*/*") if p.is_file())
        seen.corpora.append((listing, sorted(lab.read_text() for lab in corpus.glob("*/*.lab"))))
        seen.dirs.append(len(list(stage.tmp.iterdir())))
        real_mfa(tools, models, corpus, out, mfa_root)

    def decode_round(clips, language, stop=None):
        ids, main = tuple(c.clip_id for c in clips), threading.current_thread() is threading.main_thread()
        with lock:
            seen.rounds.append((ids, main))
            seen.ahead += not main
        try:
            return real_round(clips, language, stop)
        except BaseException as e:
            seen.failed.append(type(e))
            raise
        finally:
            with lock:
                seen.done.append(ids)
                seen.ahead -= not main

    def decode(clip, path):
        with lock:
            seen.decodes[clip.clip_id] += 1
            slow = seen.ahead > 0
        if slow:
            time.sleep(slow_ahead)
        return real_decode(clip, path)

    async def write(frames):
        seen.writes.append([(p.parent.name, p.name) for p in frames])
        await real_write(frames)

    monkeypatch.setattr(align, "_run_mfa", mfa)
    monkeypatch.setattr(align, "_decode_round", decode_round)
    monkeypatch.setattr(align, "_decode_to_wav", decode)
    monkeypatch.setattr(align, "write_parquet", write)
    return seen


def wait_for(condition) -> None:
    while not condition():  # no deadline: a regression hangs the test
        time.sleep(0.005)


def test_a_run_that_reads_ahead_writes_what_a_serial_run_writes(stage, monkeypatch):
    monkeypatch.setattr(align, "ALIGN_SPEAKER_CAP_HOURS", 4.5 / 3600)  # three 1.5 s clips
    monkeypatch.setattr(align, "BATCH_HOURS", 6.0 / 3600)
    clips = read_ahead_corpus(stage)
    write_index(stage, clips)
    full = align.speaker_groups(clips)
    batches = list(make_batches(align.first_round(full), align.BATCH_HOURS))
    assert any(align._first_chunk(b, full) != b for b in batches), "the prediction is never other than the batch"

    with monkeypatch.context() as serial:
        # Without `start` nothing is read ahead, and every round decodes in place.
        serial.setattr(align._ReadAhead, "start", lambda self: None)
        before = observe(stage, serial)
        run_align(stage.cfg, languages=["de"])
    expected = tables(stage)
    state = {p.name: p.read_text() for p in (work_dir(stage.cfg) / "words/fake/de").glob("*.json")}
    assert sorted(state) == ["rules.json", "state.json"]
    shutil.rmtree(work_dir(stage.cfg))
    stage.fake.calls.clear()
    write_index(stage, clips)
    assert len(before.corpora) > 1 + len(batches), "no refill round"
    assert {"decode_failed", "numeral", "no_alignment"} <= {r["reason"] for r in expected["dropped"]}
    assert all(main for _, main in before.rounds)

    def next_round_decodes_while_mfa_runs(n, seen):
        if n == 1:  # the first label batch: the calibration read the first batch ahead, and this reads the second
            wait_for(lambda: len(seen.rounds) >= 3)  # the next batch is decoded while MFA runs

    after = observe(stage, monkeypatch, at_mfa=next_round_decodes_while_mfa_runs)
    run_align(stage.cfg, languages=["de"])

    assert tables(stage) == expected
    assert {p.name: p.read_text() for p in (work_dir(stage.cfg) / "words/fake/de").glob("*.json")} == state
    assert after.corpora == before.corpora  # per MFA run: the stems, the speaker folders and the transcripts
    assert after.writes == before.writes
    # No round was decoded twice: every prediction met the round `_walk` then asked for.
    assert after.decodes == before.decodes
    assert Counter(ids for ids, _ in after.rounds) == Counter(ids for ids, _ in before.rounds)
    assert [main for _, main in after.rounds].count(False) == len(batches)  # each batch, the first during calibration
    assert max(before.dirs) == 1
    assert max(after.dirs) <= 2  # the round MFA runs on and the one read ahead
    assert not list(stage.tmp.iterdir())


def test_a_failure_of_the_read_ahead_surfaces_when_its_batch_is_due(stage, monkeypatch):
    clips = speakers_clips(stage)
    write_index(stage, clips)
    full = align.speaker_groups(clips)
    third = align._first_chunk(list(make_batches(align.first_round(full), align.BATCH_HOURS))[2], full)[0]
    seen, lock, real = Counter(), threading.Lock(), align._decode_to_wav

    def decode(clip, path):
        with lock:
            seen[clip.clip_id] += 1
            second = clip.clip_id == third.clip_id and seen[clip.clip_id] == 2  # the calibration was the first
        if second:
            raise MissingCodec("ffmpeg is gone")
        return real(clip, path)

    monkeypatch.setattr(align, "_decode_to_wav", decode)
    with pytest.raises(MissingCodec):
        run_align(stage.cfg, languages=["de"])
    assert len(list((work_dir(stage.cfg) / "words/fake/de").glob("*.parquet"))) == 2  # the two batches before it
    assert len(stage.fake.calls) == 1 + 2
    assert not list(stage.tmp.iterdir())


def test_an_interrupt_while_waiting_for_the_read_ahead_leaves_its_folder_to_close(stage, monkeypatch):
    clip = make_clip(stage.root, "a/c0", "a")
    ahead = align._ReadAhead("de")
    ahead.next = [clip]
    ahead.start()
    assert ahead._pending is not None
    _, future = ahead._pending
    real, interrupts = future.result, [KeyboardInterrupt]

    def result(timeout=None):
        done = real(timeout)  # the interrupt arrives once the decode is done, before `take` has the round
        if interrupts:
            raise interrupts.pop()
        return done

    monkeypatch.setattr(future, "result", result)
    with pytest.raises(KeyboardInterrupt):
        ahead.take([clip])
    ahead.close()
    assert not list(stage.tmp.iterdir())


@pytest.mark.parametrize("state", ["decoding", "decoded"])
def test_an_interrupt_while_the_next_batch_is_read_ahead_leaves_no_temp_dir_and_the_run_resumes_the_same(
    stage, monkeypatch, state
):
    monkeypatch.setattr(align, "BATCH_HOURS", 3.0 / 3600)  # one speaker of two clips per batch
    clips = speakers_clips(stage, n=6)
    expected = reference(stage, clips)
    write_index(stage, clips)

    def interrupt(n, seen):
        if n == 2:  # the second label batch, with the third read ahead
            wait_for(lambda: sum(not main for _, main in seen.rounds) == 3)  # the third batch is read ahead
            if state == "decoding":  # every clip of it has begun (calibration decoded each once) and takes 0.3 s
                third = [ids for ids, main in seen.rounds if not main][2]
                wait_for(lambda: all(seen.decodes[c] == 2 for c in third))
            else:
                wait_for(lambda: len(seen.done) == len(seen.rounds))
            raise KeyboardInterrupt

    with monkeypatch.context() as m:
        seen = observe(stage, m, at_mfa=interrupt, slow_ahead=0.3 if state == "decoding" else 0.0)
        with pytest.raises(KeyboardInterrupt):
            run_align(stage.cfg, languages=["de"])
    assert not list(stage.tmp.iterdir())
    assert seen.failed == ([CancelledError] if state == "decoding" else [])  # stopped between two clips, or done
    assert len(list((work_dir(stage.cfg) / "words/fake/de").glob("*.parquet"))) == 1  # only the first label batch
    run_align(stage.cfg, languages=["de"])
    assert tables(stage) == expected
    assert not list(stage.tmp.iterdir())


# ---------------------------------------------------------------------------------------------------- running mfa


def test_mfa_runs_as_just_mfa_does_with_its_own_root(monkeypatch, tmp_path):
    seen = {}

    def run(cmd, env, **kw):
        seen.update(cmd=cmd, env=env, kw=kw)
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(align.subprocess, "run", run)
    monkeypatch.setenv("VIRTUAL_ENV", "/root/venv")
    tools = align.Tools(Path("/repo"), "3.4.3", "a" * 40)
    align._mfa(tools, tmp_path / "root", "version")
    assert seen["cmd"] == ["uv", "run", "--project", "/repo/tools/mfa", "--no-sync", "mfa", "version"]
    assert seen["env"]["PATH"].startswith("/repo/tools/kaldi/dist/bin:")
    assert seen["env"]["MFA_ROOT_DIR"] == str(tmp_path / "root")
    assert "VIRTUAL_ENV" not in seen["env"]


def test_a_non_zero_exit_fails_loudly_with_the_end_of_the_output(monkeypatch):
    out = "\n".join(f"line {i}" for i in range(100))
    monkeypatch.setattr(align.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout=out))
    with pytest.raises(MfaFailedError, match=r"(?s)exited 1:.*line 99"):
        align._mfa(align.Tools(Path("/repo"), "3.4.3", "a" * 40), Path("/x"), "align", "corpus")


G2P_FIRST_EMPTY = "ValueError: min() iterable argument is empty"  # MFA's g2p/generator.py on an empty first result


def _runs(monkeypatch, *outputs: tuple[int, str], envs: list | None = None) -> list:
    """`subprocess.run` answers each call with the next (exit code, output); the list holds the calls made, and `envs`
    the environment of each.
    """
    calls, answers = [], iter(outputs)

    def run(cmd, **kw):
        calls.append(cmd)
        if envs is not None:
            envs.append(kw["env"])
        code, out = next(answers)
        return SimpleNamespace(returncode=code, stdout=out)

    monkeypatch.setattr(align.subprocess, "run", run)
    return calls


def _mfa_align() -> None:
    align._mfa(align.Tools(Path("/repo"), "3.4.4", "a" * 40), Path("/x"), "align", "corpus")


def test_an_empty_first_g2p_result_reruns_the_same_mfa_call_and_the_second_run_passes(monkeypatch, caplog):
    calls = _runs(monkeypatch, (1, f"Traceback\n{G2P_FIRST_EMPTY}"), (0, ""))
    with caplog.at_level("WARNING"):
        _mfa_align()
    assert len(calls) == 2
    assert calls[0] == calls[1]
    assert "attempt 2 of 3" in caplog.text


def test_three_empty_first_g2p_results_in_a_row_fail_with_the_end_of_the_output(monkeypatch):
    calls = _runs(monkeypatch, *[(1, f"Traceback\n{G2P_FIRST_EMPTY}")] * 4)
    with pytest.raises(MfaFailedError, match=r"(?s)exited 1:.*min\(\) iterable argument is empty"):
        _mfa_align()
    assert len(calls) == 3


def test_a_rerun_drops_the_pinned_hash_seed_so_the_word_order_of_the_g2p_can_change(monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")  # what the lanes set: MFA's set of OOV words would order the same way
    envs = []
    _runs(monkeypatch, (1, G2P_FIRST_EMPTY), (1, G2P_FIRST_EMPTY), (0, ""), envs=envs)
    _mfa_align()
    assert envs[0]["PYTHONHASHSEED"] == "0"
    assert "PYTHONHASHSEED" not in envs[1]
    assert "PYTHONHASHSEED" not in envs[2]
    assert envs[1]["MFA_ROOT_DIR"] == envs[0]["MFA_ROOT_DIR"]  # nothing else changes


def test_a_signature_before_the_last_25_lines_still_reruns(monkeypatch):
    long_output = "\n".join([G2P_FIRST_EMPTY, *(f"cleanup {i}" for i in range(40))])
    calls = _runs(monkeypatch, (1, long_output), (0, ""))
    _mfa_align()
    assert len(calls) == 2


def test_any_other_mfa_failure_is_not_rerun(monkeypatch):
    calls = _runs(monkeypatch, (1, "PronunciationG2PMismatchError"), (0, ""))
    with pytest.raises(MfaFailedError, match="PronunciationG2PMismatchError"):
        _mfa_align()
    assert len(calls) == 1


def test_a_different_error_on_the_rerun_is_not_rerun_again(monkeypatch):
    calls = _runs(monkeypatch, (1, G2P_FIRST_EMPTY), (1, "KaldiProcessingError"), (0, ""))
    with pytest.raises(MfaFailedError, match="KaldiProcessingError"):
        _mfa_align()
    assert len(calls) == 2


def _model_zip(path: Path, *names: str) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for name in names:
            z.writestr(name, "x")
    return path


def test_align_gets_the_cleaning_flag_the_models_and_the_g2p_only_where_there_is_one(monkeypatch, tmp_path):
    """MFA 3.4.3's default TextGrid cleanup drops the silence-typed phones of the phones tier and pairs the two tiers
    of a file by position, so a file whose only phone was dropped (`spn` in a position-dependent model without a
    `phone_mapping`) shifts the words of every later file of the batch onto the wrong clips. Without the cleanup nothing
    is dropped, and `read_alignment` skips the silence itself."""
    calls = []
    monkeypatch.setattr(align, "_mfa", lambda tools, root, *args: calls.append((root, args)))
    tools = align.Tools(Path("/repo"), "3.4.3", "a" * 40)
    acoustic = _model_zip(tmp_path / "am.zip", "am/", "am/final.mdl")
    with_g2p = align.Models(acoustic, Path("d.dict"), Path("g.zip"), {})
    align._run_mfa(tools, with_g2p, Path("corpus"), Path("out"), Path("root"))
    align._run_mfa(tools, with_g2p._replace(g2p=None), Path("corpus"), Path("out"), Path("root"))
    expected = (
        *("align", "--clean", "-v", "corpus", "d.dict", str(acoustic), "out", "--no_textgrid_cleanup"),
        *("--g2p_model_path", "g.zip"),
    )
    assert calls[0][1] == expected  # a zip without macOS entries goes to MFA as it is
    assert "--g2p_model_path" not in calls[1][1]
    assert "--use_g2p" not in calls[0][1]
    assert all("--no_textgrid_cleanup" in args and "--textgrid_cleanup" not in args for _, args in calls)


def test_a_model_zip_with_macos_entries_goes_to_mfa_as_a_copy_without_them(monkeypatch, tmp_path):
    """MFA looks for the model files in the zip's one top-level folder, and finds none when `__MACOSX/` is a second
    one (`kab_vxc_acoustic20`: `AcousticModelError: Could not find final.mdl`).
    """
    calls = []
    monkeypatch.setattr(align, "_mfa", lambda tools, root, *args: calls.append(args))
    acoustic = _model_zip(tmp_path / "kab.zip", "kab/", "__MACOSX/._kab", "kab/final.mdl", "kab/meta.json")
    before = acoustic.read_bytes()
    tools = align.Tools(Path("/repo"), "3.4.3", "a" * 40)
    align._run_mfa(tools, align.Models(acoustic, Path("d.dict"), None, {}), Path("corpus"), Path("out"), tmp_path / "r")
    sent = Path(calls[0][5])
    assert sent == tmp_path / "r" / "kab.zip"  # MFA names its folder after the stem, so the name stays
    with zipfile.ZipFile(sent) as z:
        assert z.namelist() == ["kab/", "kab/final.mdl", "kab/meta.json"]
        assert z.read("kab/final.mdl") == b"x"
    assert acoustic.read_bytes() == before  # the file the models' hash describes is never edited


def test_models_are_downloaded_by_version_once_and_their_versions_are_read_from_them(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path))
    downloads = []

    def fake_mfa(tools, root, *args):
        assert args[:2] == ("model", "download")
        assert args[-2] == "--version"
        kind, name, release = args[2], args[3], args[-1]
        downloads.append((kind, name, release))
        target = root / "pretrained_models" / kind
        target.mkdir(parents=True)
        if kind == "dictionary":
            (target / f"{name}.dict").write_text("a\t1\ta\n")
        else:
            with zipfile.ZipFile(target / f"{name}.zip", "w") as z:
                z.writestr(f"{name}/meta.json", json.dumps({"version": f"read-{kind}"}))

    monkeypatch.setattr(align, "_mfa", fake_mfa)
    tools = align.Tools(Path("/repo"), "3.4.3", "a" * 40)
    spec = load_models()["de"]
    models = align.fetch_models(tools, spec)
    assert downloads == [
        ("acoustic", "german_mfa", "3.0.0"),
        ("dictionary", "german_mfa", "3.0.0"),
        ("g2p", "german_mfa", "3.0.0"),
    ]
    assert models.dictionary is not None
    assert models.dictionary.name == "german_mfa.dict"
    assert models.acoustic.parent.parts[-2:] == ("german_mfa", "3.0.0")
    assert models.info["acoustic"]["version"] == "read-acoustic"
    assert models.info["acoustic"]["release"] == "3.0.0"
    assert models.info["dictionary"]["version"] is None
    assert len(models.info["dictionary"]["sha256"]) == 64
    assert not list((tmp_path / "models/mfa").glob(".download-*"))
    align.fetch_models(tools, spec)
    assert len(downloads) == 3
    assert "g2p" not in align.fetch_models(tools, load_models()["kk"]).info


def test_a_model_without_a_dictionary_is_fetched_alone(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path))
    placed = tmp_path / "models/mfa/acoustic/vx_model/rev1/vx_model.zip"
    placed.parent.mkdir(parents=True)
    with zipfile.ZipFile(placed, "w") as z:
        z.writestr("vx_model/meta.json", json.dumps({"version": "2.0.0"}))
    monkeypatch.setattr(align, "_mfa", lambda *a: pytest.fail("nothing to download"))
    spec = dataclasses.replace(load_models()["ca"], acoustic="vx_model", acoustic_version="rev1")
    models = align.fetch_models(align.Tools(Path("/repo"), "3.4.3", "a" * 40), spec)
    assert (models.acoustic, models.dictionary, models.g2p) == (placed, None, None)
    assert set(models.info) == {"acoustic"}


def test_an_external_model_is_found_where_it_was_placed_and_never_downloaded(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(align, "_mfa", lambda *a: pytest.fail("an external model is not in mfa-models"))
    tools = align.Tools(Path("/repo"), "3.4.3", "a" * 40)
    spec = load_models()["rw"]
    with pytest.raises(FileNotFoundError, match="place it in"):
        align.fetch_models(tools, spec)
    placed = tmp_path / "models/mfa/acoustic/rw_epi_acoustic17" / spec.acoustic_version / "rw_epi_acoustic17.zip"
    placed.parent.mkdir(parents=True)
    with zipfile.ZipFile(placed, "w") as z:
        z.writestr("rw_epi_acoustic17/meta.json", json.dumps({"version": "2.2.17"}))
    models = align.fetch_models(tools, spec)
    assert (models.acoustic, models.dictionary, models.g2p) == (placed, None, None)  # None: Epitran builds a lexicon
    assert models.info["acoustic"]["version"] == "2.2.17"


def test_a_dotfile_in_a_model_folder_is_never_the_model(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path))
    folder = tmp_path / "models/mfa/dictionary/ca_mfa/3.0.0"
    folder.mkdir(parents=True)
    for junk in (".DS_Store", "._ca_mfa.dict", ".nfs0001"):
        (folder / junk).write_text("junk")
    assert align._placed("dictionary", "ca_mfa", "3.0.0") is None
    (folder / "ca_mfa.dict").write_text("a a")
    assert align._placed("dictionary", "ca_mfa", "3.0.0") == folder / "ca_mfa.dict"


# ------------------------------------------------------------------------------------------ the lexicon of the clips


def fake_epitran(word: str) -> list[str]:
    return list(word)


@pytest.fixture
def epi(stage, monkeypatch):
    """The stage with an acoustic model on disk whose inventory is `a` and `b`, and a fetch that gives it no dictionary
    for a row without one; `seen` collects the dictionary text of every MFA run, and Epitran spells a word letter by
    letter.
    """
    acoustic = stage.root / "models/mfa/acoustic/ca_openvad/v1/ca_openvad.zip"  # the `external` row of `ca`, in place
    acoustic.parent.mkdir(parents=True)
    with zipfile.ZipFile(acoustic, "w") as z:
        z.writestr("ca_openvad/meta.json", json.dumps({"version": "2.0.0", "phones": ["a", "b"]}))

    def fetch(_tools, spec):
        stage.fetched.append((spec.language, spec.acoustic, spec.acoustic_version, spec.dictionary))
        info = {"acoustic": {"name": spec.acoustic, "release": spec.acoustic_version, "version": "2.0.0"}}
        return align.Models(acoustic, Path("d.dict") if spec.dictionary else None, None, info)

    stage.seen = []

    def run(tools, models, *rest):
        if models.dictionary.is_file():  # the built lexicon; a row's dictionary is a stand-in name
            stage.seen.append(models.dictionary.read_text(encoding="utf-8"))
        stage.fake(tools, models, *rest)

    monkeypatch.setattr(align, "fetch_models", fetch)
    monkeypatch.setattr(align, "_run_mfa", run)
    monkeypatch.setattr(lexicon, "_epitran", lambda language: fake_epitran)
    monkeypatch.setattr(lexicon, "epitran_release", lambda: "1.26.0")
    return stage


def test_a_row_without_a_dictionary_aligns_with_a_lexicon_built_from_the_clips(epi):
    spec = load_models()["ca"]  # `ca_openvad`, no dictionary and Epitran `cat-Latn`
    clips = [make_clip(epi.root, f"s{i}/c0", f"s{i}", t, language="ca") for i, t in enumerate(["Ab ba", "ab CC"])]
    write_index(epi, clips)
    run_align(epi.cfg, languages=["ca"])
    assert epi.fetched == [("ca", spec.acoustic, spec.acoustic_version, "")]
    # Lower-cased as MFA reads the corpus; `cc` has a phone outside the inventory and is left out.
    assert set(epi.seen) == {"ab\ta b\nba\tb a\n"}
    lexicon_file = work_dir(epi.cfg) / "words/fake/ca/lexicon.dict"
    assert lexicon_file.read_text(encoding="utf-8") == epi.seen[0]
    rows = [r for rows in tables(epi)["words"].values() for r in rows]
    models = json.loads(rows[0]["provenance"])["models"]
    assert models["dictionary"]["name"] == "epitran:cat-Latn"
    assert models["dictionary"]["release"] == "1.26.0"
    assert (models["dictionary"]["words"], models["dictionary"]["left_out"]) == (2, 1)
    assert len(models["dictionary"]["sha256"]) == 64
    state = json.loads((work_dir(epi.cfg) / "words/fake/ca/state.json").read_text())
    assert json.loads(state["provenance"])["models"] == models
    assert manifest(epi)["languages"]["ca"]["models"] == models
    assert "model_overrides" not in manifest(epi)


def test_a_row_with_a_dictionary_and_an_epitran_code_keeps_it_and_adds_the_words_it_lacks(epi, monkeypatch):
    spec = load_models()["nl"]  # `nl_epi_lexicon17` and Epitran `nld-Latn` (owner, 2026-11-13)
    shipped = epi.root / "models/mfa/dictionary" / spec.dictionary / spec.dictionary_version / "lexicon.txt"
    shipped.parent.mkdir(parents=True)
    shipped_text = "ab\tb a\nzz\ta"  # no final newline; `ab` is not what the fake Epitran would say
    shipped.write_text(shipped_text, encoding="utf-8")
    acoustic = epi.root / "models/mfa/acoustic" / spec.acoustic / spec.acoustic_version / "model.zip"
    acoustic.parent.mkdir(parents=True)
    with zipfile.ZipFile(acoustic, "w") as z:
        z.writestr("model/meta.json", json.dumps({"version": "2.2.17", "phones": ["a", "b"]}))
    info = {
        "acoustic": {"name": spec.acoustic, "release": spec.acoustic_version, "version": "2.2.17"},
        "dictionary": {
            "name": spec.dictionary,
            "release": spec.dictionary_version,
            "version": None,
            "sha256": "s" * 64,
        },
    }
    monkeypatch.setattr(align, "fetch_models", lambda _tools, _spec: align.Models(acoustic, shipped, None, info))
    clips = [make_clip(epi.root, f"s{i}/c0", f"s{i}", t, language="nl") for i, t in enumerate(["Ab ba", "ab CC"])]
    write_index(epi, clips)
    run_align(epi.cfg, languages=["nl"])
    # The shipped lines come first and win (`ab`); `ba` is built; `cc` has a phone outside the inventory: left out.
    text = "ab\tb a\nzz\ta\nba\tb a\n"
    assert set(epi.seen) == {text}
    assert (work_dir(epi.cfg) / "words/fake/nl/lexicon.dict").read_text(encoding="utf-8") == text
    assert shipped.read_text(encoding="utf-8") == shipped_text  # the placed file is never edited
    rows = [r for rows in tables(epi)["words"].values() for r in rows]
    dictionary = json.loads(rows[0]["provenance"])["models"]["dictionary"]
    assert dictionary == info["dictionary"] | {
        "epitran": {
            "name": "epitran:nld-Latn",
            "release": "1.26.0",
            "words": 1,
            "left_out": 1,
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
        }
    }


def test_a_refused_rerun_leaves_the_lexicon_the_state_describes_unchanged(epi):
    clips = [make_clip(epi.root, f"s{i}/c0", f"s{i}", t, language="ca") for i, t in enumerate(["ab", "ba", "aa"])]
    write_index(epi, clips[:2])
    run_align(epi.cfg, languages=["ca"])
    lexicon_file = work_dir(epi.cfg) / "words/fake/ca/lexicon.dict"
    before = lexicon_file.read_bytes()
    write_index(epi, clips)  # one more clip: other batches and another lexicon
    with pytest.raises(StateMismatchError):
        run_align(epi.cfg, languages=["ca"])
    assert lexicon_file.read_bytes() == before


@pytest.mark.parametrize(
    "meta",
    [
        "architecture: gmm-hmm\nphones:\n- a\ntrain_date: '2021'\nversion: 2.0.0b9\n",
        "architecture: gmm-hmm\r\nversion: 2.0.0b9\r\n",
    ],
    ids=["unix-line-ends", "windows-line-ends-give-the-bare-version"],
)
def test_the_version_is_read_from_meta_yaml(tmp_path, meta):
    # italian_cv 2.0.0 ships acoustic_model/meta.yaml and no meta.json; MFA 3.4.3 falls back to it as well.
    model = tmp_path / "italian_cv.zip"
    with zipfile.ZipFile(model, "w") as z:
        z.writestr("acoustic_model/meta.yaml", meta)
    assert align._model_version(model) == "2.0.0b9"


def test_a_mac_resource_fork_is_not_a_meta_file(tmp_path):
    model = tmp_path / "forked.zip"
    with zipfile.ZipFile(model, "w") as z:
        z.writestr("__MACOSX/m/._meta.json", "\x00binary")
        z.writestr("__MACOSX/m/._meta.yaml", "\x00binary")
        z.writestr("m/meta.json", json.dumps({"version": "2.2.17"}))
    assert align._model_version(model) == "2.2.17"


@pytest.mark.parametrize("names", [["readme.txt"], ["__MACOSX/m/._meta.json"]], ids=["no-meta", "only-a-resource-fork"])
def test_a_zip_without_either_meta_file_is_a_named_error(tmp_path, names):
    model = _model_zip(tmp_path / "not_a_model.zip", *names)
    with pytest.raises(ValueError, match=r"not_a_model\.zip has neither meta\.json nor meta\.yaml"):
        align._model_version(model)


# ------------------------------------------------------------------------------------------------ pronunciation chain


def _place(root: Path, kind: str, name: str, release: str, file: str, text: str = "x") -> Path:
    path = root / "models/mfa" / kind / name / release / file
    path.parent.mkdir(parents=True, exist_ok=True)
    if file.endswith(".zip"):
        with zipfile.ZipFile(path, "w") as z:
            z.writestr(f"{name}/meta.json", json.dumps({"version": "2.2.17", "phones": ["a", "b"]}))
    else:
        path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("language", "route"),
    [("bn", "epitran"), ("it", "epitran"), ("et", "trained"), ("cs", "official"), ("yue", "lexicon")],
)
def test_a_word_not_in_the_lexicon_goes_to_epitran_else_to_the_trained_or_official_g2p(
    epi, monkeypatch, language, route
):
    """Owner, 2026-11-20 (Q34): the shipped lexicon first, then Epitran where it fits the model, else a G2P model
    trained on the lexicon; an official row keeps its own G2P. Only one fallback runs per language."""
    spec = load_models()[language]
    acoustic = _place(epi.root, "acoustic", spec.acoustic, spec.acoustic_version, "model.zip")
    shipped = _place(epi.root, "dictionary", spec.dictionary, spec.dictionary_version, "lexicon.txt", "ab\tb a\n")
    g2p = _place(epi.root, "g2p", spec.g2p, spec.g2p_version, "g2p.zip") if spec.g2p and spec.g2p_version else None
    info = {"acoustic": {"name": spec.acoustic}, "dictionary": {"name": spec.dictionary}}
    monkeypatch.setattr(align, "fetch_models", lambda _tools, _spec: align.Models(acoustic, shipped, g2p, info))
    sent = []

    def run(tools, models, *rest):
        sent.append((models.dictionary.read_text(encoding="utf-8"), models.g2p))
        epi.fake(tools, models, *rest)

    monkeypatch.setattr(align, "_run_mfa", run)
    write_index(epi, [make_clip(epi.root, "s0/c0", "s0", "ab ba", language=language)])
    run_align(epi.cfg, languages=[language])
    if route == "epitran":
        assert set(sent) == {("ab\tb a\nba\tb a\n", None)}  # `ba` from the fake Epitran, appended
    elif route == "lexicon":
        assert set(sent) == {("ab\tb a\n", None)}  # Cantonese: the lexicon alone, `ba` becomes `spn`
    else:
        assert g2p is not None
        assert set(sent) == {("ab\tb a\n", g2p)}  # the shipped lexicon as it is, and MFA's G2P for `ba`
        assert spec.g2p == (f"{language}_openvad" if route == "trained" else "czech_mfa")


def _trained(monkeypatch, root: Path) -> list[tuple]:
    calls = []

    def fake_mfa(tools, mfa_root, *args):
        calls.append((mfa_root, args))
        out = Path(args[-1])
        with zipfile.ZipFile(out, "w") as z:
            z.writestr(f"{out.stem}/meta.json", json.dumps({"version": "3.4.4", "architecture": "pynini"}))
            z.writestr(f"{out.stem}/model.fst", "fst")

    monkeypatch.setattr(align, "_mfa", fake_mfa)
    monkeypatch.setattr(align, "check_tools", lambda: align.Tools(Path("/repo"), "3.4.4", "a" * 40))
    return calls


def test_train_g2p_trains_locally_on_the_placed_lexicon_alone_and_places_the_model_where_align_finds_it(
    monkeypatch, tmp_path
):
    """MFA's database and temporary files stay off the share: only the finished zip is copied there, through a
    `.partial` directory, so no half-written model is ever in place."""
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path / "share"))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "local"))
    (tmp_path / "local").mkdir()
    calls = _trained(monkeypatch, tmp_path)
    spec = load_models()["et"]
    lexicon_file = _place(
        tmp_path / "share", "dictionary", spec.dictionary, spec.dictionary_version, "et.txt", "ab\ta b\n"
    )
    path = align.train_g2p("et")
    assert path == tmp_path / "share/models/mfa/g2p/et_openvad" / OPENVAD_G2P_VERSION / "et_openvad.zip"
    ((mfa_root, args),) = calls
    assert args[:3] == ("train_g2p", "--clean", str(lexicon_file))
    assert mfa_root.is_relative_to(tmp_path / "local")  # MFA's root, database and output are local
    assert Path(args[-1]).is_relative_to(tmp_path / "local")
    assert not list((tmp_path / "share/models/mfa").rglob(".partial*"))
    assert sorted(p.name for p in path.parent.iterdir()) == ["et_openvad.zip"]  # no sidecar beside the model
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read("et_openvad/meta.json"))
        assert z.read("et_openvad/model.fst") == b"fst"
    assert (meta["version"], meta["architecture"]) == ("3.4.4", "pynini")  # MFA's own fields stay
    lexicon_sha = hashlib.sha256(lexicon_file.read_bytes()).hexdigest()
    assert meta["openvad"] == {"lexicon_sha256": lexicon_sha, "mfa_version": "3.4.4", "mfa_commit": "a" * 40}
    _place(tmp_path / "share", "acoustic", spec.acoustic, spec.acoustic_version, "am.zip")
    models = align.fetch_models(align.check_tools(), spec)
    assert models.g2p == path
    assert models.info["g2p"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert models.info["g2p"]["trained_on"] == meta["openvad"]  # in the provenance, beside the lexicon's own hash
    assert models.info["dictionary"]["sha256"] == lexicon_sha
    assert align.train_g2p("et") == path  # trained once: a placed model is kept
    assert len(calls) == 1
    lexicon_file.write_text("ab\ta a\n", encoding="utf-8")  # the placed lexicon changed after training
    with pytest.raises(ValueError, match="et_openvad was trained on another lexicon"):
        align.fetch_models(align.check_tools(), spec)


def test_train_g2p_refuses_without_the_lexicon_and_for_a_row_without_a_trained_g2p(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENVAD_DATA_DIR", str(tmp_path))
    calls = _trained(monkeypatch, tmp_path)
    with pytest.raises(FileNotFoundError, match=r"dictionary et_cvu_lexicon20 .*: place it in"):
        align.train_g2p("et")
    for language in ("bn", "cs", "de"):  # Epitran, an official G2P, an official G2P
        with pytest.raises(ValueError, match=f"{language}: its row names no G2P model trained by OpenVAD"):
            align.train_g2p(language)
    with pytest.raises(ValueError, match="ca: its row names no G2P model trained by OpenVAD"):
        align.train_g2p("ca")  # its own acoustic model and an Epitran lexicon
    assert calls == []


def test_the_train_g2p_stage_takes_a_config_and_a_language_and_refuses_a_held_out_one(monkeypatch):
    trained = []
    monkeypatch.setattr(align, "train_g2p", trained.append)
    held = dataclasses.replace(align.CONFIGS["full"], held_out={"ca": "owner hold"})
    monkeypatch.setitem(align.CONFIGS, "full", held)
    align.main_train_g2p(["--config", "full", "--language", "et"])
    assert trained == ["et"]
    with pytest.raises(ValueError, match="ca is held out of openvad-v1"):
        align.main_train_g2p(["--config", "full", "--language", "ca"])
    with pytest.raises(SystemExit):
        align.main_train_g2p(["--language", "et"])  # --config is required
    assert trained == ["et"]
    with pytest.raises(SystemExit):
        align.main(["--train-g2p", "et"])  # not an align flag


def test_a_shipped_key_in_nfd_is_known_to_an_nfc_word_and_is_written_composed(epi, monkeypatch):
    """`italian.dict` stores its accented keys decomposed, and `prepare_transcript` composes to NFC: the word must take
    the shipped pronunciation, not an Epitran one (review, 2026-11-20). MFA NFKC-folds a dictionary key when it reads
    it, so the composed key alone reaches the same word."""
    spec = load_models()["it"]
    shipped = _place(
        epi.root, "dictionary", spec.dictionary, spec.dictionary_version, "italian.dict", "ba\u0301\ta a\nab\tb a\n"
    )
    acoustic = epi.root / "models/mfa/acoustic" / spec.acoustic / spec.acoustic_version / "model.zip"
    acoustic.parent.mkdir(parents=True)
    with zipfile.ZipFile(acoustic, "w") as z:
        z.writestr("model/meta.json", json.dumps({"version": "2.2.17", "phones": ["a", "b", "\u00e1"]}))
    info = {"acoustic": {"name": spec.acoustic}, "dictionary": {"name": spec.dictionary, "sha256": "s" * 64}}
    monkeypatch.setattr(align, "fetch_models", lambda _tools, _spec: align.Models(acoustic, shipped, None, info))
    write_index(epi, [make_clip(epi.root, "s0/c0", "s0", "b\u00e1 ab ba", language="it")])
    run_align(epi.cfg, languages=["it"])
    # The NFD key is written composed with its shipped pronunciation; only `ba` comes from the fake Epitran.
    assert set(epi.seen) == {"b\u00e1\ta a\nab\tb a\nba\tb a\n"}


@pytest.mark.parametrize(
    "text",
    ["ab\tb a\nzz\ta", "ab\tb a\r\nzz\ta\r\n", "", "l'home\tl o m ə\n\ncançó  k ə n s o\n", "ab 0.9 b a\n"],
)
def test_an_nfc_stable_lexicon_is_written_byte_for_byte(text):
    """Dutch, Kinyarwanda and Catalan lexicons are already NFC, so their finished states keep the same lexicon."""
    assert align._nfc_keys(text) == text


def test_only_the_key_is_composed_and_the_rest_of_the_line_is_kept():
    assert align._nfc_keys("e\u0301te\u0301\t1.0 e\u0301 t e\n") == "\u00e9t\u00e9\t1.0 e\u0301 t e\n"


def test_a_clip_the_decode_half_lost_fails_the_round_instead_of_vanishing(stage, monkeypatch):
    clips = [make_clip(stage.root, f"a/c{i}", "a", "aa bb") for i in range(2)]
    staged = align._Staged(
        tempfile.TemporaryDirectory(), {}, [align.Drop("a/c0", align.DropReason.NUMERAL, None)]
    )  # a/c1 is nowhere
    monkeypatch.setattr(align, "_decode_round", lambda *_: staged)
    monkeypatch.setattr(align, "_run_mfa", lambda *_: pytest.fail("MFA ran"))
    with pytest.raises(MfaFailedError, match="2 clips went in but 1 came out as a row or a drop"):
        align_round(stage, clips)


def test_aligning_before_the_index_stage_names_the_index_stage(stage):
    with pytest.raises(FileNotFoundError, match=r"index/fake\.parquet does not exist: run the index stage first"):
        run_align(stage.cfg, languages=["de"])


def test_a_source_of_the_configuration_without_an_index_adapter_is_refused(stage):
    cfg = dataclasses.replace(stage.cfg, sources=("nosuch",))
    with pytest.raises(ValueError, match="no index adapter for source 'nosuch'"):
        run_align(cfg)


@pytest.mark.parametrize(
    "renames",
    [{"words": "speech"}, {"words": "A - words", "phones": "B - words"}],
    ids=["no_words_tier", "two_words_tiers"],
)
def test_a_textgrid_without_exactly_one_words_tier_is_refused(renames):
    text = textgrid([(0.1, 0.3, "aa")], 0.5)
    for old, new in renames.items():
        text = text.replace(f'name = "{old}"', f'name = "{new}"')
    with pytest.raises(ValueError, match="expected one 'words' tier, found"):
        read_alignment_text(text, "clip", {})


def test_a_meta_yaml_without_a_version_is_a_named_error(tmp_path):
    model = tmp_path / "no_version.zip"
    with zipfile.ZipFile(model, "w") as z:
        z.writestr("acoustic_model/meta.yaml", "architecture: gmm-hmm\nphones:\n- a\n")
    with pytest.raises(ValueError, match=r"no_version\.zip: acoustic_model/meta\.yaml has no version"):
        align._model_version(model)


def test_a_model_zip_without_meta_json_gets_no_fields_added_and_stays_as_it_was(tmp_path):
    model = tmp_path / "not_a_model.zip"
    with zipfile.ZipFile(model, "w") as z:
        z.writestr("readme.txt", "no meta")
    before = model.read_bytes()
    with pytest.raises(ValueError, match=r"not_a_model\.zip has no meta\.json: not an MFA model"):
        align._add_meta(model, {"openvad": {}})
    assert model.read_bytes() == before
    assert not list(tmp_path.glob(".*"))


def test_a_repository_git_cannot_read_gives_a_tools_error_that_quotes_git(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))  # tmp_path is not in a surrounding work tree
    with pytest.raises(
        ToolsNotBuiltError, match=rf"cannot read the pinned MFA commit from git in {re.escape(str(tmp_path))}: .+"
    ):
        align._gitlink(tmp_path)


def test_not_placed_points_openvad_acoustic_models_to_train_model():
    msg = align._not_placed("acoustic", "ca_openvad", "v1", "full")
    assert "just dataset train-model --config full --language ca" in msg
