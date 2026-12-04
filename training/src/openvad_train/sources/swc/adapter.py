# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Spoken Wikipedia Corpora 2.0: one clip per audio file of an article, word timings from `aligned.swc`.

Adapter contract: `MFA_ALIGNED`, `RESPLIT_UNIT`, `REPORTS`, `clips(raw, languages, report)` (language codes, None for
all) and, for sources that are not forced-aligned by MFA, `timings(raw, clips)`. `raw` is `datasets/raw/swc`.
"""

import contextlib
import json
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Collection, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf

from openvad_train.dataset.config import SPEAKER_CAP_HOURS
from openvad_train.dataset.cutting import rebase
from openvad_train.dataset.labels import apply_gap_rule
from openvad_train.dataset.schema import Clip, Split, Timing, rank
from openvad_train.sources.swc.fetch import audio_licence


SOURCE = "swc"
CUTTING = "cut_long"
RESPLIT_UNIT = "speaker"
MFA_ALIGNED = False
REPORTS = True
LANGUAGES = {"english": "en", "german": "de", "dutch": "nl"}
# Pointers are relative to $OPENVAD_DATA_DIR; `raw` itself is only the place to read from.
RAW_PREFIX = Path("datasets/raw/swc")
# Unmasked gaps can hold speech-level audio: of 30 sampled per length, 23 over 10 s, 5 at 5 to 10 s, 3 at 2 to 5 s and
# 2 at 1 to 2 s did. Words over 5 s are mostly not speech. Masking is safe: padding supplies ample non-speech.
SWC_MAX_LABELLED_GAP_MS = 2000
SWC_MAX_WORD_MS = 5000
# ADR 0009: an 8 kHz file would need upsampling with the OpenVAD resampler, which `decode_16k` does not do (the
# resampler serves the narrowband leg only), so such parts are left out.
EIGHT_KHZ = 8000

# Wiki prefixes of a reader field: `:nl:`, and a user namespace with optional language and project (`w:en:User:`).
_COLON_PREFIX = re.compile(r"^:(?:[a-z]{1,3}:)*", re.IGNORECASE)
_USER_NAMESPACE = re.compile(r"^(?:[a-z]{1,3}:)*(?:user|benutzer|gebruiker|speakthings):", re.IGNORECASE)
_HOME_WIKI = re.compile(r"~\w+wiki$", re.IGNORECASE)
_WIKI_LINK = re.compile(r"\[\[([^\]]+)\]\]")
_MANGLED = re.compile(r"(?:user at project|original uploader)(.+?)wikipedia[a-z]{2}", re.IGNORECASE)
_SPOKEN_BY = re.compile(r"spoken by:\s*(.+?)(?:\s+sound editing by:.*)?$", re.IGNORECASE | re.DOTALL)


def reader_name(raw: str | None) -> str | None:
    """One reader field with wiki-link forms and case merged: `[[User:Jcb|Jcb]]`, `[[Benutzer:Jcb]]`, `Jcb`,
    `jcb` and `user at projectJcbwikipedianl` are one name. The first link counts when there are several, and
    anything that is not a user form (a publisher, say) stays as written.
    """
    if not raw:
        return None
    text = raw
    if m := _SPOKEN_BY.search(text):
        text = m.group(1)
    if m := _WIKI_LINK.search(text):
        text = m.group(1).split("|")[0]
    elif m := _MANGLED.search(text):
        text = m.group(1)
    text = _HOME_WIKI.sub("", _USER_NAMESPACE.sub("", _COLON_PREFIX.sub("", text.strip())))
    return " ".join(text.replace("_", " ").split()).casefold() or None


def article_readers(info: dict) -> set[str]:
    """Every name an article's info.json gives its reader: the audio file's and the article's."""
    fields = ((info.get("audio_file_parsed") or {}).get("reader"), (info.get("article_parsed") or {}).get("reader"))
    return {name for field in fields if (name := reader_name(field))}


def merge_readers(articles: Iterable[set[str]]) -> dict[str, str]:
    """Canonical name per name: names that share an article are one person (connected components), and the
    alphabetically first name of a component stands for it.
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for names in articles:
        for other in names:
            parent[find(other)] = find(min(names))
    components: dict[str, set[str]] = {}
    for name in parent:
        components.setdefault(find(name), set()).add(name)
    return {name: min(members) for members in components.values() for name in members}


SPLIT_SHARES: dict[Split, float] = {"train": 0.8, "validation": 0.1, "test": 0.1}


def assign_splits(hours: dict[str, dict[str, float]]) -> dict[str, Split]:
    """80/10/10 by reader and by aligned hours (ADR 0018), from the aligned hours of each reader per language.

    Readers are walked once in rank order. Each goes to the split furthest below its target share in the reader's
    largest language (ties: the alphabetically first), so a reader of two languages has one split. The reader's
    hours, capped at `SPEAKER_CAP_HOURS` as the cap will leave them, are then added to every language it reads. A
    reader over the cap goes to train. Ties between splits go to the earlier one of `SPLIT_SHARES`.
    """
    placed: dict[str, dict[str, float]] = defaultdict(lambda: dict.fromkeys(SPLIT_SHARES, 0.0))
    assigned: dict[str, Split] = {}
    for reader in sorted(hours, key=lambda r: (rank(r), r)):
        per_language = hours[reader]
        total = sum(per_language.values())
        scale = min(1.0, SPEAKER_CAP_HOURS / total) if total else 1.0
        home = placed[max(sorted(per_language), key=lambda language: per_language[language])]
        target_total = sum(home.values()) + max(per_language.values()) * scale
        assigned[reader] = (
            "train"
            if total > SPEAKER_CAP_HOURS
            else max(SPLIT_SHARES, key=lambda s: SPLIT_SHARES[s] * target_total - home[s])
        )
        for language, h in per_language.items():
            placed[language][assigned[reader]] += h * scale
    return assigned


def audio_header(audio: Path) -> tuple[float, int]:
    """Length in seconds and sample rate from the file header. Some articles are Ogg with a Skeleton stream, which
    libsndfile cannot open.
    """
    try:
        info = sf.info(audio)
    except sf.LibsndfileError:
        if shutil.which("ffprobe") is None:
            raise
        out = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "format=duration:stream=sample_rate",
                "-of",
                "json",
                audio,
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        probe = json.loads(out)
        return float(probe["format"]["duration"]), int(probe["streams"][0]["sample_rate"])
    return info.duration, info.samplerate


# Some parts are padded with encoded digital silence after the real audio (21 reserved-talker files of one reader, one
# of 1,801 s with audio to 374 s). A part whose last `_TAIL_PROBE_S` are all zeros has such a tail; shorter stretches of
# zeros stay in the clip. A silent tail is walked back in blocks of `_TAIL_SCAN_S` to the last non-zero sample.
_TAIL_PROBE_S = 5.0
_TAIL_SCAN_S = 60.0


def audio_end(audio: Path, header_s: float) -> float:
    """Where the audio of a part ends: `header_s`, or the last non-zero sample when digital silence follows it.

    Digital silence is what `mix.read_span` rejects: samples that are exactly zero. Seeks and reads with soundfile
    (`decode_16k` verifies a long file by decoding all of it first), the last `_TAIL_PROBE_S` once and, only for a
    silent tail, blocks of `_TAIL_SCAN_S` before it, so a part costs one small read and a padded one a few more.
    A part that is silent throughout, or that libsndfile cannot open or read (an Ogg with a Skeleton stream, a
    damaged file), keeps `header_s`: an unreadable part fails when it is decoded, not when it is indexed.
    """
    try:
        with sf.SoundFile(audio) as f:
            frames, rate = f.frames, f.samplerate
            end, block = frames, round(_TAIL_PROBE_S * rate)
            while end > 0:
                start = max(0, end - block)
                f.seek(start)
                nonzero = np.flatnonzero(f.read(end - start, dtype="float32", always_2d=True).any(axis=1))
                if nonzero.size:
                    return header_s if end == frames else (start + int(nonzero[-1]) + 1) / rate
                end, block = start, round(_TAIL_SCAN_S * rate)
    except sf.LibsndfileError:
        pass
    return header_s


def _licence(folder: Path) -> str:
    meta = folder / "audiometa.txt"
    return audio_licence(meta.read_text(errors="replace")) if meta.exists() else "unknown"


def _parts(folder: Path) -> list[Path]:
    """An article's audio: one `audio.ogg`, or `audio1.ogg`, `audio2.ogg` ... in order."""
    single = folder / "audio.ogg"
    if single.exists():
        return [single]
    parts = sorted(folder.glob("audio[0-9]*.ogg"), key=lambda p: int(p.stem.removeprefix("audio")))
    if not parts:
        raise FileNotFoundError(f"{folder}: an aligned article without audio")
    return parts


@cache
def _headers(folder: Path) -> tuple[tuple[float, int], ...]:
    return tuple(audio_header(p) for p in _parts(folder))


def _durations(folder: Path) -> tuple[float, ...]:
    return tuple(duration for duration, _ in _headers(folder))


@cache
def _ends(folder: Path) -> tuple[float, ...]:
    """The audio length of each part: the header's, or where the audio ends when digital silence pads it. An 8 kHz
    part is left out of the index and not read.
    """
    return tuple(
        duration if rate == EIGHT_KHZ else audio_end(part, duration)
        for part, (duration, rate) in zip(_parts(folder), _headers(folder), strict=True)
    )


_WARM_THREADS = 16


def _warm(folders: Iterable[Path], tails: Collection[Path] = ()) -> None:
    """Read the files of each article on threads ahead of the serial code, which then finds them cached.

    Each article costs about 100 to 150 ms of latency on the share, not CPU: its `info.json`, `aligned.swc`,
    `audiometa.txt` and the header of each audio part, and for the articles in `tails` the end of each part's audio.
    This fills the page cache, `_headers` and `_ends` and changes nothing the caller sees, because an error is left
    for the serial read to raise, at the same article and in the same order.
    """

    def one(folder: Path) -> None:
        for name in ("info.json", "aligned.swc", "audiometa.txt"):
            with contextlib.suppress(OSError):
                (folder / name).read_bytes()
        with contextlib.suppress(Exception):
            _headers(folder)
            if folder in tails:
                _ends(folder)

    with ThreadPoolExecutor(_WARM_THREADS) as pool:
        list(pool.map(one, folders))


def _speech_hours(folder: Path) -> float:
    """The article's aligned speech, as the gap rule leaves it."""
    return sum(e - s for s, e in apply_gap_rule(_article_timings(folder)[0], 0)) / 3_600_000


def clips(raw: Path, languages: set[str] | None = None, report: dict | None = None) -> Iterator[Clip]:
    """One clip per audio file; an article in several parts gives `<language>/<article>#<part>` per part.

    The splits come from the readers' hours in every language on disk and only then are narrowed to `languages`,
    so a slice and the full build give a reader the same split. A part at 8 kHz is left out and its clip ID goes
    to `report["eight_khz"]` (ADR 0009: `decode_16k` does not upsample with the OpenVAD resampler); the other parts
    of its article stay, and `timings` still counts the dropped part's length in the article's timeline.

    An article without a reader name is left out whole (owner decision): it would bypass the speaker cap and no
    split could be checked for it. `report["readerless"]` counts those of the languages asked for: their `articles`
    and the aligned speech `hours`, measured as the reader hours are. They carry no reader hours, so no split moves.

    `duration_s` is the part's audio, so a part padded with digital silence is shorter than its file; `timings`
    keeps the header lengths, which the word times run over, and `plan` cuts the masks to the clip.
    """
    eight_khz: list[str] = []
    readerless = {"articles": 0, "hours": 0.0}
    if report is not None:
        report["eight_khz"] = eight_khz
        report["readerless"] = readerless
    listed = [
        (language_dir, language, article.parent)
        for language_dir, language in LANGUAGES.items()
        for article in sorted((raw / language_dir).glob("*/aligned.swc"))
    ]
    _warm(
        (folder for *_, folder in listed),
        {folder for _, language, folder in listed if languages is None or language in languages},
    )
    articles = []
    for language_dir, language, folder in listed:
        names = article_readers(json.loads((folder / "info.json").read_text()))
        if names:
            articles.append((language_dir, language, folder, names))
        elif languages is None or language in languages:
            readerless["articles"] += 1
            readerless["hours"] += _speech_hours(folder)
    readerless["hours"] = round(readerless["hours"], 3)
    canonical = merge_readers(names for *_, names in articles)
    hours: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for _, language, folder, names in articles:
        hours[canonical[min(names)]][language] += _speech_hours(folder)
    splits = assign_splits(hours)
    for language_dir, language, folder, names in articles:
        if languages is not None and language not in languages:
            continue
        reader = canonical[min(names)]
        split = splits[reader]
        parts = _parts(folder)
        for part, (_, rate), duration in zip(parts, _headers(folder), _ends(folder), strict=True):
            key = f"{language_dir}/{folder.name}"
            clip_id = key if len(parts) == 1 else f"{key}#{part.stem.removeprefix('audio')}"
            if rate == EIGHT_KHZ:
                eight_khz.append(clip_id)
                continue
            yield Clip(
                clip_id=clip_id,
                source=SOURCE,
                language=language,
                speaker=reader,
                split=split,
                path=(RAW_PREFIX / key / part.name).as_posix(),
                offset_s=0.0,
                # The header's length, not the last word's end: the mask after the last word needs it. Digital silence
                # after the audio is not counted (`audio_end`): a talker read lands in it and cannot mix.
                duration_s=duration,
                licence=_licence(folder),
                transcript=None,
            )


def _span(n: ET.Element) -> tuple[int, int] | None:
    start, end = n.get("start"), n.get("end")
    return None if start is None or end is None else (int(start), int(end))


def _tokens(doc: ET.Element) -> list[ET.Element]:
    """Spoken tokens in time order; `ignored` parts (images, tables) are not read aloud.

    The boilerplate in `extra` is spoken before and after the article, but the file lists it in one block.
    shortcut: each `extra` sentence goes before the body when its first aligned word does, and a sentence
    with no aligned word goes first only if it opens the block; revisit if a corpus audit shows otherwise.
    """
    ignored = {t for e in doc.iter("ignored") for t in e.iter("t")}

    def first_start(tokens: Iterable[ET.Element]) -> int | None:
        return min((s[0] for t in tokens for n in t.findall("n") if (s := _span(n))), default=None)

    body = [t for part in doc if part.tag not in ("ignored", "extra") for t in part.iter("t") if t not in ignored]
    body_start = first_start(body)
    before: list[ET.Element] = []
    after: list[ET.Element] = []
    for extra in doc.findall("extra"):
        for i, sentence in enumerate(extra.findall("s")):
            tokens = list(sentence.iter("t"))
            start = first_start(tokens)
            leads = i == 0 if start is None or body_start is None else start < body_start
            (before if leads else after).extend(tokens)
    return before + body + after


def _word_timings(doc: ET.Element, duration_ms: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Aligned words, and the masks: everything before the first and after the last aligned word, each gap between
    two aligned words that has an unaligned token inside or lasts `SWC_MAX_LABELLED_GAP_MS` or more, and each word
    over `SWC_MAX_WORD_MS`, which counts as an unaligned token. Stretches the aligner never reached are unknown
    (docs/project/spec/dataset-construction.md#labels), so they are masked and not labelled non-speech.
    """
    words: list[tuple[int, int]] = []
    masks: list[tuple[int, int]] = []
    last_end = 0
    unaligned = False
    for token in _tokens(doc):
        for n in token.findall("n"):  # a token without `n` is punctuation
            span = _span(n)
            if span is None:
                unaligned = True
                continue
            start, end = span
            if end - start > SWC_MAX_WORD_MS:
                masks.append(span)
                unaligned = True
                continue
            if words and start > last_end and (unaligned or start - last_end >= SWC_MAX_LABELLED_GAP_MS):
                masks.append((last_end, start))
            unaligned = False
            words.append((start, end))
            last_end = max(last_end, end)
    if not words:
        return [], [(0, duration_ms)] if duration_ms > 0 else []
    first_start = min(s for s, _ in words)
    edges = [(0, first_start), (last_end, duration_ms)]
    return words, sorted([m for m in masks + edges if m[1] > m[0]])


@lru_cache(maxsize=4)
def _article_timings(folder: Path) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Words and masks over the article's whole timeline, which runs over the concatenation of its parts."""
    doc = ET.parse(folder / "aligned.swc").getroot().find("d")
    assert doc is not None
    return _word_timings(doc, round(sum(_durations(folder)) * 1000))


def timings(raw: Path, clips: Iterable[Clip]) -> Iterator[Timing]:
    clips = list(clips)
    _warm(dict.fromkeys(raw / Path(clip.path).relative_to(RAW_PREFIX).parent for clip in clips))
    for clip in clips:
        path = Path(clip.path).relative_to(RAW_PREFIX)
        folder = raw / path.parent
        durations = _durations(folder)
        k = [p.name for p in _parts(folder)].index(path.name)
        start, end = (round(sum(durations[:i]) * 1000) for i in (k, k + 1))
        speech, mask = _article_timings(folder)
        yield Timing(
            clip.clip_id, "word", rebase(speech, start, end), rebase(mask, start, end), None, "swc:aligned.swc"
        )
