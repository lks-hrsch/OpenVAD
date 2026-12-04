# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The hand check and the quality bar of the `align` stage (ADR 0025, spec section "Quality bar").

`handcheck-sample` draws clips from the words tables across the log-likelihood quantiles into the store,
`handcheck-assign` hands them to a labeller, who labels them blind in Praat, and `handcheck-score` compares the labels
with the labels training would see. Everything stays on the share (ADR 0024). The hand labels of every build are in
one place, `datasets/manual/` (`manual_dir`):

- `README.md`: how to label (`LABELLING_README`).
- `index.json`: clip name (`h0001` to `h9999`) to source, language, `clip_id`, `n_samples` and `sha256`. It holds
  nothing of MFA, so a labeller can read it. An entry may have a `build` key, which nothing reads.
- `clips/`: every clip once, as `hNNNN.wav`, 16 kHz. A name carries no MFA boundary and no score (the spec asks for
  labels blind to MFA). The language is audible anyway.
- `<USER>/`: one directory per labeller, named by three capital letters (`USER_CODE`). It holds a hard link of the wav
  of each clip handed to them and, beside it, their `hNNNN.TextGrid` (one tier `speech`, nothing labelled until they
  label it). Only the owner makes one (`add_user`) and hands clips over (`assign_clips`).

The MFA side stays out of the store, under `work/<config>/handcheck/` (`handcheck_dir`):

- `key.json`: clip name to clip, language, score, group and the MFA intervals and mask of the draw. Scoring reads
  the words tables as they are now, scores every clip of the store against them (the clips the tables lack are
  counted as left out) and uses the key only for a clip's group and to count the clips whose intervals differ now (see
  `_scored_clips`). The key is optional.
- `report.json`: the output of `handcheck-score`.
- `ready-report.json` and `ready-report.md`: the output of `ready-compare` (`ready.py`).

Besides the plain draw, two draws add to the store (a clip already in it is not drawn again): the VoxPopuli clips
whose first word starts at 0 ms (from h0201) and, per language of the model table the operator names, a sample of its
own (from h0226, owner ruling Q40). `handcheck-score` judges each language by its frame agreement (ADR 0025) and
lists what the owner has to decide.
"""

import argparse
import copy
import datetime
import itertools
import json
import logging
import os
import re
import shutil
from collections import Counter
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import polars as pl
import soundfile as sf

from openvad_train.dataset.align import WORDS_SCHEMA, DropReason, _read_index, _read_tables, _tier, parse_textgrid
from openvad_train.dataset.codecs import decode_16k
from openvad_train.dataset.config import CONFIGS, BuildConfig, work_dir
from openvad_train.dataset.labels import FRAME_MS, apply_gap_rule, rasterise
from openvad_train.dataset.models import load_models
from openvad_train.dataset.schema import Clip, rank
from openvad_train.raw import cache_dir, data_dir, file_hash, take_share_lock, write_json_atomic


log = logging.getLogger(__name__)

# The default languages of a draw (spec, Tooling), less those a configuration holds out.
HANDCHECK_LANGUAGES = ("en", "de", "it", "ca")
PER_LANGUAGE = 25
# A boundary with no partner within MISS_MS on the other side is a miss (ADR 0025).
MISS_MS = 50
WITHIN_MS = (20, MISS_MS)
# A language passes the hand check at this frame agreement or more; below it the owner decides (ADR 0025).
PASS_FRAME_AGREEMENT = 0.9
# The text of the one interval over a whole clip in which the owner hears no speech (ADR 0025).
NONE_MARKER = "none"

# The 25 VoxPopuli clips whose first word starts at 0 ms, numbered from h0201 (ADR 0025).
VOXPOPULI_SOURCE = "voxpopuli"
VOXPOPULI_GROUP = "voxpopuli-0ms"
VOXPOPULI_CLIPS = 25
FIRST_VOXPOPULI_NUMBER = 201

# A language of the model table that finished aligning after 2026-11-20 has a sample of its own, 10 clips numbered from
# h0226 on (owner, Q40). The operator names the languages (`--languages`) as their alignments finish.
NEW_LANGUAGE_CLIPS = 10
FIRST_NEW_LANGUAGE_NUMBER = 226
_WORDS_COLUMNS = ["clip_id", "speech_ms", "mask_ms", "metrics"]


def handcheck_dir(cfg: BuildConfig) -> Path:
    """The MFA side of a build's sample, beside the words tables on the share, not under the dataset tree that
    `publish` writes: `key.json`, `report.json` and, where `ready-compare` ran, `ready-report.json` and
    `ready-report.md`. The clips and the labels are in the store (`manual_dir`).
    """
    return work_dir(cfg) / "handcheck"


# ---------------------------------------------------------------------------------------------------- the store

# The labeller's code: the first letter of the first name and the first two letters of the last name, capitals.
USER_CODE = re.compile(r"[A-Z]{3}")
MAX_NUMBER = 9999

LABELLING_README = """\
# Hand labels

One directory per labeller, named by the labeller's code: three capital letters, the first letter of the first name
and the first two letters of the last name. Only the owner creates a directory (`just dataset handcheck-add-user XYZ`)
and hands clips over (`just dataset handcheck-assign XYZ h0226-h0300`). A directory holds the wav files handed to the
labeller (hard links of the files in `clips/`) and one `hNNNN.TextGrid` for each, beside it. Label in Praat and save
the TextGrid in place.

## How to label

- Listen to the clip. In the tier `speech`, mark every stretch of speech as an interval with any text (`speech` is
  fine) and leave the rest of the tier empty.
- A pause may be marked as its own gap: pauses shorter than 200 ms are merged afterwards, for the labels training
  sees as for yours.
- If you hear no speech in a clip, mark one interval over the whole clip with the text `none`. Never put `none` and
  speech intervals in one clip.
- A TextGrid with no text at all counts as not labelled yet, not as no speech.
- Keep the one tier `speech`.

## Check before you hand in

- No interval you meant as speech has empty text (an empty interval is silence).
- No tab character in an interval text.
- No `none` interval beside speech intervals.
- The TextGrid is saved under the name of its wav.

## Do not

- Do not look at MFA output or at any `key.json` under `work/`: labels are blind to MFA.
- Do not change `clips/`, `index.json` or the directory of another labeller.
"""


def manual_dir() -> Path:
    """The one place of every hand label, whichever build the clip came from (ADR 0024: on the share)."""
    return data_dir() / "datasets" / "manual"


def clips_dir() -> Path:
    """Every clip once, as `hNNNN.wav`."""
    return manual_dir() / "clips"


def user_dir(user: str) -> Path:
    """The directory of a labeller: the wavs handed to them and their TextGrids, side by side."""
    if not USER_CODE.fullmatch(user):
        raise ValueError(
            f"{user!r} is not a labeller code: three capital letters (first letter of the first name, two of the last)"
        )
    return manual_dir() / user


def clip_name(n: int) -> str:
    if not 1 <= n <= MAX_NUMBER:
        raise ValueError(f"clip number {n} is outside 1 to {MAX_NUMBER}")
    return f"h{n:04d}"


def _number(name: str) -> int:
    return int(name[1:])


def read_index() -> dict[str, dict]:
    """Clip name to `source`, `language`, `clip_id`, `n_samples` and `sha256` (an entry may also have an `old_id` and a
    `build`, which nothing reads); nothing of the MFA output, so a labeller can read it. Empty before the first draw.
    """
    path = manual_dir() / "index.json"
    return json.loads(path.read_text(encoding="utf-8"))["clips"] if path.is_file() else {}


def _write_index(index: dict[str, dict]) -> None:
    write_json_atomic(manual_dir() / "index.json", {"clips": index})


def _init_store() -> None:
    clips_dir().mkdir(parents=True, exist_ok=True)
    readme = manual_dir() / "README.md"
    if not readme.exists():
        readme.write_text(LABELLING_README, encoding="utf-8")


@contextmanager
def _store_lock() -> Iterator[None]:
    """Hold the share lock `handcheck-store` while a draw or `assign_clips` reads and writes the
    index and the clips, so two runs cannot pick the same free names. A held lock stops the run with the holder named.
    """
    cache_dir().mkdir(parents=True, exist_ok=True)
    lock = take_share_lock("handcheck-store")
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def _link(source: Path, link: Path) -> None:
    """Hard-link `source` at `link`: the labeller's wav is the canonical file, not a copy of it."""
    try:
        os.link(source, link)
    except OSError as e:
        raise OSError(
            f"cannot hard-link {source} to {link} ({e}): the store must be on one filesystem, "
            "and there is no copy to fall back on"
        ) from e


_WARNED: set[str] = set()


def _freeze(wav: Path) -> str:
    """Make the canonical wav read-only, so a labeller's editor cannot rewrite it through the hard link, if the
    filesystem lets us (the share's NFSv4 ACLs refuse every chmod: then the sha256 in the index is the protection, and
    `assign_clips` refuses a wav that no longer has it), and return its sha256 for the index.
    """
    try:
        wav.chmod(0o444)
    except OSError as e:
        if (reason := e.strerror or type(e).__name__) not in _WARNED:  # once per run, not once per wav
            _WARNED.add(reason)
            log.warning("cannot make the wavs of the store read-only (%s): the sha256 in the index guards them", reason)
    return file_hash(wav, "sha256")


def _users() -> list[str]:
    """The labellers: every directory of the store but `clips/`, each named by a valid code (anything else is an error:
    only the owner creates a user directory, and a stray name would be a labeller nobody added).
    """
    root = manual_dir()
    found = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")) if root.is_dir() else []
    found = [n for n in found if n != clips_dir().name]
    if bad := [n for n in found if not USER_CODE.fullmatch(n)]:
        raise ValueError(f"{root}: directories that are not a labeller code: {', '.join(bad)}")
    return found


def add_user(user: str) -> Path:
    """Create the directory of a labeller; an error if there is one already."""
    where = user_dir(user)
    _init_store()
    where.mkdir()
    return where


def parse_names(spec: str) -> list[str]:
    """Clip names from `h0226`, `h0226-h0300` (both ends included) or a comma-separated list of them."""
    names: list[str] = []
    for part in spec.split(","):
        m = re.fullmatch(r"h(\d{4})(?:-h(\d{4}))?", part.strip())
        if m is None:
            raise ValueError(f"{part!r} is not a clip name (h0226) or a range of them (h0226-h0300)")
        first, last = int(m[1]), int(m[2] or m[1])
        if last < first:
            raise ValueError(f"{part!r}: the range runs backwards")
        names += [clip_name(n) for n in range(first, last + 1)]
    return names


def assign_clips(user: str, names: Sequence[str]) -> list[str]:
    """Hand the clips `names` to `user`: a hard link of each wav and, beside it, a blank TextGrid (never over one that
    is there, it may hold labels). The labeller needs a directory made by `add_user`. An error, with nothing done, for
    a name that is not in the index or whose canonical wav no longer has the sha256 the index recorded.
    """
    where = user_dir(user)
    if not where.is_dir():
        raise FileNotFoundError(f"{where} does not exist: the owner creates a labeller with add_user first")
    with _store_lock():
        index = read_index()
        if unknown := [n for n in names if n not in index]:
            raise ValueError(f"not in {manual_dir() / 'index.json'}: {', '.join(unknown)}")
        if changed := [n for n in names if file_hash(clips_dir() / f"{n}.wav", "sha256") != index[n]["sha256"]]:
            raise ValueError(f"the wav of {', '.join(changed)} is not the one the index recorded (sha256)")
        for name in names:
            link = where / f"{name}.wav"
            source = clips_dir() / f"{name}.wav"
            if link.exists():
                if not link.samefile(source):
                    raise FileExistsError(f"{link} is not a link of {source}")
            else:
                _link(source, link)
            textgrid = where / f"{name}.TextGrid"
            if not textgrid.exists():
                textgrid.write_text(_empty_textgrid(index[name]["n_samples"]), encoding="utf-8")
    return list(names)


# ---------------------------------------------------------------------------------------------------- quality bar


# Drop reasons of `align`: the fixed-rule share counts the fixed rules only (the log-likelihood floor removes about 5%
# by construction), a clip MFA could not align is a failure, and the last three never reach MFA.
FIXED_RULES = (
    DropReason.NEEDS_WIDER_BEAM,
    DropReason.WORD_TOO_LONG,
    DropReason.PHONE_TOO_LONG,
    DropReason.LOW_COVERAGE,
    DropReason.STARTS_TOO_EARLY,
)
BEFORE_MFA = (DropReason.NO_TRANSCRIPT, DropReason.DECODE_FAILED, DropReason.NUMERAL)
FAILURE = DropReason.NO_ALIGNMENT


def _rate(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def _failure_rate(failed: int, sent: int) -> float:
    """A language with nothing sent to MFA has no evidence for the bar, so it fails it (owner, 2026-11-24)."""
    return failed / sent if sent else 1.0


class BarFigures(NamedTuple):
    calibrated: bool
    sent: int  # clips sent to MFA; for a language that did not calibrate, those of the calibration run
    aligned: int
    failure_rate: float
    drop_share: float  # fixed-rule drops over the aligned clips; reported, never judged (owner, 2026-11-21)


def bar_figures(language: dict) -> BarFigures:
    """The figures of the bar, from one language of a words manifest (`languages[<language>]`): the failure rate judges,
    the drop share is for the reports. A language that did not calibrate sent nothing past the calibration run, so its
    figures are that run's own. A language with nothing sent to MFA has a failure rate of 1.0 (`_failure_rate`) and a
    drop share of 0.0.
    """
    drops, calibration = language["dropped"], language["calibration"] or {}
    if calibration.get("outcome") == "too_few_to_calibrate":
        # A calibration.json without `sent` has only the numeral count to leave out.
        sent = calibration.get("sent", calibration.get("clips", 0) - calibration.get("numeral", 0))
        aligned = calibration.get("aligned", 0)
        fixed = sum(calibration.get("fixed_rule_drops", {}).values())
        return BarFigures(False, sent, aligned, _failure_rate(sent - aligned, sent), _rate(fixed, aligned))
    sent = language["kept"] + sum(n for r, n in drops.items() if r not in BEFORE_MFA)
    aligned = sent - drops.get(FAILURE, 0)
    fixed = sum(drops.get(r, 0) for r in FIXED_RULES)
    return BarFigures(True, sent, aligned, _failure_rate(drops.get(FAILURE, 0), sent), _rate(fixed, aligned))


def pool_hours(index: pl.DataFrame) -> dict[str, float]:
    """Train hours of an index table per language, reserved speakers left out (shown by the report, judged by none)."""
    pool = index.filter((pl.col("split") == "train") & ~pl.col("reserved"))
    return {language: s / 3600 for language, s in pool.group_by("language").agg(pl.col("duration_s").sum()).iter_rows()}


# ---------------------------------------------------------------------------------------------------- sample


def _stratified(scored: list[tuple[float, str]], k: int, language: str, skip: Collection[str] = ()) -> list[str]:
    """`k` clip ids spread over the scores: the clips sorted by score are cut into `k` equal strata and each gives the
    clip with the lowest `rank` that is not in `skip`, so the draw is a function of the table alone. A skipped clip
    still counts for the cut, so skipping changes only the picks that fall on it. `language` is for the error.
    """
    ordered = sorted(scored)
    n = len(ordered)
    picks = []
    for i in range(k):
        stratum = [c for _, c in ordered[i * n // k : (i + 1) * n // k] if c not in skip]
        if not stratum:
            raise ValueError(f"language {language}: stratum {i + 1} of {k} has only skipped clips")
        picks.append(min(stratum, key=lambda c: (rank(c), c)))
    return picks


def _empty_textgrid(n_samples: int) -> str:
    """Praat's long format with the `speech` tier as one blank interval over the whole clip (the way Praat represents
    an empty interval tier, which cannot have none), so no speech is labelled.
    """
    end = f"{n_samples / 16000:.7f}"
    return "\n".join(
        [
            'File type = "ooTextFile"',
            'Object class = "TextGrid"',
            "",
            "xmin = 0",
            f"xmax = {end}",
            "tiers? <exists>",
            "size = 1",
            "item []:",
            "    item [1]:",
            '        class = "IntervalTier"',
            '        name = "speech"',
            "        xmin = 0",
            f"        xmax = {end}",
            "        intervals: size = 1",
            "        intervals [1]:",
            "            xmin = 0",
            f"            xmax = {end}",
            '            text = ""',
            "",
        ]
    )


def dropped_pairs(cfg: BuildConfig, languages: Collection[str]) -> set[tuple[str, str]]:
    """The (source, language) pairs the plans of `cfg` leave out: `failed_languages` in each source's plan manifest
    (the failure rule), which `construct` obeys, and the languages held out of the source (`BuildConfig.held_for`),
    which no plan reads. A source whose words tables
    cover `languages` (those the draw reads) needs a manifest that applied the rule: without one its dropped pairs are
    unknown and a draw could pick from them, so that is an error naming the source.
    """
    base = work_dir(cfg)
    drawn = {p.parent.name for language in languages for p in (base / "words").glob(f"*/{language}")}
    pairs = set()
    for source in sorted({*cfg.sources, *drawn}):
        pairs |= {(source, language) for language in cfg.held_for(source)}
        path = base / "plan" / f"{source}.manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        if manifest is not None and manifest.get("failure_rule") == "applied":
            pairs |= {(source, lang) for lang in manifest.get("failed_languages", [])}
        elif source in drawn:
            what = (
                f"no plan manifest at {path}"
                if manifest is None
                else f"its plan manifest records the failure rule as '{manifest.get('failure_rule', 'not recorded')}'"
            )
            raise ValueError(
                f"source {source}: {what}, so the pairs it drops are unknown (run plan with a quality bar)"
            )
    return pairs


def _leave_out(cfg: BuildConfig, languages: Collection[str]) -> set[tuple[str, str]]:
    """`dropped_pairs`, named on stdout so a run shows what it leaves out."""
    pairs = dropped_pairs(cfg, languages)
    print("leaving out the pairs the plans drop: " + (", ".join(f"{s}/{lang}" for s, lang in sorted(pairs)) or "none"))
    return pairs


def _default_languages(cfg: BuildConfig) -> tuple[str, ...]:
    return tuple(lang for lang in HANDCHECK_LANGUAGES if lang not in cfg.held_out)


def _words_rows(
    base: Path,
    language: str,
    source: str = "*",
    *,
    scored: bool = True,
    wanted: Collection[str] | None = None,
    columns: list[str] = _WORDS_COLUMNS,
) -> list[tuple[str, dict]]:
    """(source, row) of every clip in the words tables of `language` under `base` (those of `source`, by default of
    every source); only the clips with a log-likelihood if `scored` (which needs the `metrics` column), only those
    with a `clip_id` in `wanted` if given, filtered while each table is read, and only the `columns` of the tables
    (a full build's table is too big to hold as rows).
    """
    where = None if wanted is None else pl.col("clip_id").is_in(list(wanted))
    return [
        (source_dir.parent.name, r)
        for source_dir in sorted((base / "words").glob(f"{source}/{language}"))
        for r in _read_tables(sorted(source_dir.glob("*.parquet")), WORDS_SCHEMA, columns, where).iter_rows(named=True)
        if not scored or json.loads(r["metrics"]).get("loglik") is not None
    ]


def _pick(language: str, source: str, r: dict) -> dict:
    return {
        "language": language,
        "source": source,
        "score": json.loads(r["metrics"])["loglik"],
        "speech_ms": [[w["start"], w["end"]] for w in r["speech_ms"]],
        "mask_ms": [[w["start"], w["end"]] for w in r["mask_ms"]],
    }


def _draw(
    cfg: BuildConfig,
    per_language: int,
    languages: tuple[str, ...],
    exclude: Collection[tuple[str, str]],
    already: Collection[str] = (),
) -> dict[str, dict]:
    """The picks of `sample_handcheck`: clip id to its language, source, score and MFA intervals, language by
    language in the order of the strata. The strata are cut over every aligned clip of the language and a clip of an
    `exclude`d (source, language) pair, or one of `already` (in the sample on disk), is never picked. A language is
    held as clip id, source and score only; the intervals are read for the picks alone.
    """
    base = work_dir(cfg)
    picked: dict[str, dict] = {}
    short = []
    for language in languages:
        by_id = {
            r["clip_id"]: (source, json.loads(r["metrics"])["loglik"])
            for source, r in _words_rows(base, language, columns=["clip_id", "metrics"])
        }
        skip = {c for c, (source, _) in by_id.items() if (source, language) in exclude or c in already}
        if len(by_id) - len(skip) < per_language:
            short.append(f"{language} ({len(by_id) - len(skip)})")
            continue
        chosen = _stratified([(loglik, c) for c, (_, loglik) in by_id.items()], per_language, language, skip)
        rows = {r["clip_id"]: (source, r) for source, r in _words_rows(base, language, wanted=chosen)}
        for clip_id in chosen:
            source, r = rows[clip_id]
            picked[clip_id] = _pick(language, source, r)
    if short:
        raise ValueError(f"fewer than {per_language} aligned clips with a score for: {', '.join(short)}")
    return picked


def _voxpopuli_languages(cfg: BuildConfig) -> tuple[str, ...]:
    """The languages with a VoxPopuli words table in `cfg`."""
    where = work_dir(cfg) / "words" / VOXPOPULI_SOURCE
    return tuple(sorted(p.name for p in where.iterdir() if p.is_dir())) if where.is_dir() else ()


def _draw_zero_start(
    cfg: BuildConfig, count: int, exclude: Collection[tuple[str, str]], already: Collection[str]
) -> dict[str, dict]:
    """`count` VoxPopuli clips whose first word starts at 0 ms, picked like a language's clips: the clips of every
    VoxPopuli language that are not of an `exclude`d (source, language) pair are sorted together by log-likelihood and
    cut into `count` strata, and each gives its clip of lowest `rank` that is not in `already`. The pool is cut after
    the exclusion, because a whole dropped language can fill the lowest strata. Each pick has the `VOXPOPULI_GROUP`.
    """
    base = work_dir(cfg)
    pool = {}
    for language in _voxpopuli_languages(cfg):
        if (VOXPOPULI_SOURCE, language) in exclude:
            continue
        for source, r in _words_rows(base, language, VOXPOPULI_SOURCE):
            if r["speech_ms"] and min(w["start"] for w in r["speech_ms"]) == 0:
                pool[r["clip_id"]] = (language, source, r)
    skip = pool.keys() & set(already)
    if len(pool) - len(skip) < count:
        raise ValueError(
            f"fewer than {count} aligned clips with a score whose first word starts at 0 ms for: "
            f"{VOXPOPULI_SOURCE} ({len(pool) - len(skip)})"
        )
    scored = [(json.loads(r["metrics"])["loglik"], c) for c, (_, _, r) in pool.items()]
    return {
        c: _pick(pool[c][0], pool[c][1], pool[c][2]) | {"group": VOXPOPULI_GROUP}
        for c in _stratified(scored, count, VOXPOPULI_SOURCE, skip)
    }


def _write_clip(directory: Path, name: str, clip: Clip) -> tuple[int, str]:
    """Write `clip`, decoded by `decode_16k` as `align` and `construct` do, as the 16 kHz WAV `name` in `directory`
    (never over a file that is there), make it read-only, and return its length in samples and its sha256. A call that
    fails after creating the file removes it.
    """
    audio = decode_16k(str(data_dir() / clip.path), clip.offset_s, clip.duration_s)
    path = directory / f"{name}.wav"
    f = path.open("xb")  # a file that is there is another run's: the error leaves it alone
    try:
        with f:
            sf.write(f, audio, 16000, subtype="PCM_16", format="WAV")
        return len(audio), _freeze(path)
    except BaseException:
        path.unlink(missing_ok=True)  # the partial file is this call's own
        raise


def _read_key(cfg: BuildConfig) -> dict | None:
    """The MFA side of the build's sample (`work/<config>/handcheck/key.json`), None if none was drawn."""
    path = handcheck_dir(cfg) / "key.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _existing_key(cfg: BuildConfig, *, append: bool) -> dict | None:
    """The key of the sample drawn for `cfg`, None if there is none. A plain draw refuses to run after one, because
    the clips are labelled by now.
    """
    key = _read_key(cfg)
    if key is not None and not append:
        raise FileExistsError(f"{handcheck_dir(cfg) / 'key.json'} exists: a sample was drawn for {cfg.name} already")
    return key


def _free_names(index: dict[str, dict], first_number: int, count: int) -> list[str]:
    """The names of the first run of `count` numbers from `first_number` on that no clip of the index has."""
    taken = {_number(n) for n in index}
    start = first_number
    while any(n in taken for n in range(start, start + count)):
        start += 1
    return [clip_name(n) for n in range(start, start + count)]


def _write_sample(
    cfg: BuildConfig, picked: dict[str, dict], first_number: int, per_language: int, existing: dict | None
) -> list[str]:
    """Write the clips `picked` to the store, in order of `rank`, under the first run of free numbers from
    `first_number` on (the index spans every build, so a name is used once), and return their names. The wavs go to
    `clips/` (read-only, each created new, and the index records its sha256), the index gets an entry for each, and the
    build's `key.json` (with `existing`, if the build has one) the MFA side. The caller holds the store lock. The index
    is written last; a draw that fails removes the wavs it made (and, if the key was written, puts the key back as it
    was) and no others, and wavs that a killed run left refuse the next one. Nothing is handed to a labeller:
    `assign_clips` does that.
    """
    _init_store()
    index = read_index()
    key = existing or {"gap_ms": cfg.gap_ms, "per_language": per_language, "files": {}}
    if key["gap_ms"] != cfg.gap_ms:
        raise ValueError(f"the sample of {cfg.name} was drawn with a gap of {key['gap_ms']} ms, not {cfg.gap_ms} ms")
    ordered = sorted(picked, key=lambda c: (rank(c), c))
    names = _free_names(index, first_number, len(ordered))
    if stray := [n for n in names if (clips_dir() / f"{n}.wav").exists()]:
        raise FileExistsError(f"{clips_dir()} has files of {', '.join(stray)} that no index names: look at them")
    ids_of: dict[str, list[str]] = {}
    for clip_id, p in picked.items():
        ids_of.setdefault(p["source"], []).append(clip_id)
    clips = {c.clip_id: c for source, ids in ids_of.items() for c in _read_index(work_dir(cfg), source, clip_ids=ids)}
    created: list[str] = []  # the wavs this run made, the only ones a failure removes
    key_path = handcheck_dir(cfg) / "key.json"
    before = copy.deepcopy(existing)
    key_written = False
    try:
        for name, clip_id in zip(names, ordered, strict=True):
            n_samples, sha256 = _write_clip(clips_dir(), name, clips[clip_id])
            created.append(name)
            key["files"][name] = {"clip_id": clip_id, "n_samples": n_samples} | picked[clip_id]
            index[name] = {
                "source": picked[clip_id]["source"],
                "language": picked[clip_id]["language"],
                "clip_id": clip_id,
                "n_samples": n_samples,
                "sha256": sha256,
            }
        handcheck_dir(cfg).mkdir(parents=True, exist_ok=True)
        write_json_atomic(key_path, key)
        key_written = True
        _write_index(index)
    except BaseException:
        if key_written:  # roll the key back first: if that fails, the wavs stay for whoever reads the key
            if before is None:
                key_path.unlink(missing_ok=True)
            else:
                write_json_atomic(key_path, before)
        for name in created:  # nothing names them now: a failed draw leaves none of its wavs behind
            (clips_dir() / f"{name}.wav").unlink(missing_ok=True)
        raise
    log.info("hand check: %d clips in %s", len(names), clips_dir())
    return names


def sample_handcheck(
    cfg: BuildConfig,
    per_language: int = PER_LANGUAGE,
    languages: tuple[str, ...] | None = None,
    first_number: int = 1,
    exclude: Collection[tuple[str, str]] = (),
) -> list[str]:
    """Draw the hand-check sample of `cfg` into the store and return the names of its clips (hand them to a labeller
    with `assign_clips`). `languages` defaults to `HANDCHECK_LANGUAGES` without those `cfg` holds out, which have no
    words tables. The clips are numbered from `first_number` on, the first free run (see `_write_sample`).

    Per language, the clips of every words table of `align` (clips that passed the drop rules) are sorted by
    log-likelihood and cut into `per_language` equal strata, each giving the clip of lowest `rank`, except that a clip
    of an `exclude`d (source, language) pair, or one the store has already (from any build), is never given
    (`dropped_pairs` names the pairs a plan drops). Each clip is decoded by `decode_16k` as `align` and `construct` do
    and written as a 16 kHz WAV. Refuses to run for a build that has a sample already, whose clips may be labelled.
    """
    languages = languages or _default_languages(cfg)
    with _store_lock():
        _existing_key(cfg, append=False)
        picked = _draw(cfg, per_language, languages, exclude, _indexed_clips())
        return _write_sample(cfg, picked, first_number, per_language, None)


def _indexed_clips() -> set[str]:
    return {e["clip_id"] for e in read_index().values()}


def sample_new_languages(
    cfg: BuildConfig,
    languages: tuple[str, ...],
    per_language: int = NEW_LANGUAGE_CLIPS,
    first_number: int = FIRST_NEW_LANGUAGE_NUMBER,
    exclude: Collection[tuple[str, str]] = (),
) -> list[str]:
    """Draw `per_language` clips (10, owner Q40) of each of `languages`, each a row of the model table that has no
    sample in `cfg` yet, by the draw of `sample_handcheck`, into the store, and return their names. The numbers run
    from `first_number` (h0226) on, the first free run, so the operator can draw as languages finish. A clip that is
    in the store already (from any build) is not drawn again. The draw of a language depends on its own words tables
    alone, not on the other languages drawn with it.
    """
    if not languages:
        raise ValueError(f"no language to draw in {cfg.name}: name them")
    if unknown := [lang for lang in languages if lang not in load_models()]:
        raise ValueError(f"{', '.join(unknown)}: not a row of the model table, so not a language the build aligns")
    with _store_lock():
        existing = _existing_key(cfg, append=True)
        # The languages with a sample of their own; the VoxPopuli clips drawn as a group do not count.
        sampled = {f["language"] for f in existing["files"].values() if not f.get("group")} if existing else set()
        if again := [lang for lang in languages if lang in sampled]:
            raise ValueError(f"{', '.join(again)}: already has a sample for {cfg.name}")
        picked = _draw(cfg, per_language, languages, exclude, _indexed_clips())
        return _write_sample(cfg, picked, first_number, per_language, existing)


def sample_voxpopuli_zero_start(
    cfg: BuildConfig,
    count: int = VOXPOPULI_CLIPS,
    first_number: int = FIRST_VOXPOPULI_NUMBER,
    exclude: Collection[tuple[str, str]] = (),
) -> list[str]:
    """Draw `count` (25) VoxPopuli clips whose first word starts at 0 ms, to check that speech starts at frame 0 in the
    clips the onset exemption keeps (ADR 0025), into the store, and return their names, numbered from `first_number`
    (h0201) on, the first free run. A clip that is in the store already is not drawn again, and a build whose sample has
    the group already is refused: the 25 clips are drawn once. Each clip counts toward its language's figure and is
    also reported as the group `VOXPOPULI_GROUP`.
    """
    with _store_lock():
        existing = _existing_key(cfg, append=True)
        if existing and any(f.get("group") == VOXPOPULI_GROUP for f in existing["files"].values()):
            raise FileExistsError(f"the sample of {cfg.name} has the {VOXPOPULI_GROUP} clips already")
        picked = _draw_zero_start(cfg, count, exclude, _indexed_clips())
        return _write_sample(cfg, picked, first_number, count, existing)


# ---------------------------------------------------------------------------------------------------- score


def pair_boundaries(owner: list[int], mfa: list[int]) -> list[tuple[int, int]]:
    """One-to-one nearest pairing of two lists of boundary times (ms), as (owner, mfa) index pairs.

    All pairs are ranked by distance, ties by the two indices, and taken in that order unless one of the two is
    already paired. No distance limit applies, so a far boundary is still paired (and then misses the 20 and 50 ms
    windows, which makes both of its boundaries misses); the boundaries left over, `abs(len(owner) - len(mfa))` of
    them, are unpaired.
    """
    candidates = sorted((abs(o - m), i, j) for i, o in enumerate(owner) for j, m in enumerate(mfa))
    used_owner: set[int] = set()
    used_mfa: set[int] = set()
    pairs = []
    for _, i, j in candidates:
        if i not in used_owner and j not in used_mfa:
            used_owner.add(i)
            used_mfa.add(j)
            pairs.append((i, j))
    return pairs


def _owner_label(textgrid: Path, name: str) -> tuple[list[tuple[int, int]], bool]:
    """The owner's speech intervals in ms and whether the clip is marked as having none. An interval is speech if its
    text is not blank and not the `none` marker (so a label other than `speech` counts as speech too), and the marker
    is a text of `none` (ignoring case and spaces). A tier with both is an error: a clip without speech has the one
    interval `none`.
    """
    tier = _tier(parse_textgrid(textgrid.read_text(encoding="utf-8")), "speech")
    marked = [(round(a * 1000), round(b * 1000), text.strip()) for a, b, text in tier]
    speech = [(a, b) for a, b, text in marked if text and text.lower() != NONE_MARKER and b > a]
    none = any(text.lower() == NONE_MARKER and b > a for a, b, text in marked)
    if speech and none:
        raise ValueError(
            f"{name}: the speech tier has a '{NONE_MARKER}' interval and speech intervals; a clip without speech has "
            f"the one interval '{NONE_MARKER}'"
        )
    return speech, none


def _boundaries(runs: list[tuple[int, int]]) -> dict[str, list[int]]:
    return {"onsets": [s for s, _ in runs], "offsets": [e for _, e in runs]}


def _share(n: int, of: int) -> float | None:
    return n / of if of else None


def language_verdict(agree: int, frames: int) -> Literal["pass", "owner", "unscored"]:
    """A language passes at `PASS_FRAME_AGREEMENT` frame agreement or more (exactly 90% passes) and below it goes to the
    owner (ADR 0025); one with no scored frame is not judged yet.
    """
    if not frames:
        return "unscored"
    return "pass" if agree / frames >= PASS_FRAME_AGREEMENT else "owner"


def _boundary_summary(c: Counter, kind: str) -> dict:
    """The shares are over every boundary of both sides: a boundary without a partner within the window is a miss and
    counts in the denominator, so unmatched boundaries lower the figure. A pair counts for both of its boundaries.
    """
    boundaries = 2 * c[f"{kind}_paired"] + c[f"{kind}_unpaired_owner"] + c[f"{kind}_unpaired_mfa"]
    return {
        "paired": c[f"{kind}_paired"],
        **{f"within_{w}_ms": _share(2 * c[f"{kind}_within_{w}"], boundaries) for w in WITHIN_MS},
        "unpaired_owner": c[f"{kind}_unpaired_owner"],
        "unpaired_mfa": c[f"{kind}_unpaired_mfa"],
        "boundaries": boundaries,
        f"missed_{MISS_MS}_ms": boundaries - 2 * c[f"{kind}_within_{MISS_MS}"],
    }


def _summary(c: Counter) -> dict:
    return {
        "clips": c["clips"],
        "frames": c["frames"],
        "frame_agreement": _share(c["agree"], c["frames"]),
        **{kind: _boundary_summary(c, kind) for kind in ("onsets", "offsets")},
    }


def _table_intervals(cfg: BuildConfig, language: str, wanted: Collection[str]) -> dict[str, tuple[list, list]]:
    """Clip id to its MFA speech and mask intervals, from every words table of `language` in `cfg`, of the `wanted`
    clips only.
    """
    return {
        r["clip_id"]: (
            [[w["start"], w["end"]] for w in r["speech_ms"]],
            [[w["start"], w["end"]] for w in r["mask_ms"]],
        )
        for _, r in _words_rows(work_dir(cfg), language, scored=False, wanted=wanted)
    }


def _scored_clips(cfg: BuildConfig, left_out: Counter, drift: dict | None = None) -> dict[str, dict]:
    """The clips of the store to score, by name, each with its language, `n_samples`, MFA intervals and mask and group,
    all from the words tables of `cfg` as they are now: align may have run again since the draw, and the key keeps only
    what the tables said then. Every clip of the store is scored against `cfg`, whichever build it was drawn from; one
    of a language or a (source, language) pair `cfg` holds out (`BuildConfig.held_for`, whether or not align left
    tables of it), or with no row in the tables (a clip its drop rules removed or a later align dropped), is not
    scored and is counted in `left_out` by language.

    The key of `cfg` (`key.json`), if it has one, gives the group of the clips it lists (found by `clip_id`) and
    nothing else is read from it. `drift`, if given, is filled for those clips: how many were `checked`, how many
    `drifted` (their intervals or mask in the tables are not those of the key) and the names `dropped` because the
    tables no longer have them. An error for a key that lists a clip the index lacks (a draw that stopped), and for a
    key drawn with another gap.
    """
    index_path = manual_dir() / "index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"{index_path} does not exist: the hand labels are not in the store")
    index = read_index()
    key = _read_key(cfg)
    if key is not None and key["gap_ms"] != cfg.gap_ms:
        raise ValueError(f"the sample of {cfg.name} was drawn with a gap of {key['gap_ms']} ms, not {cfg.gap_ms} ms")
    own = {f["clip_id"]: f for f in key["files"].values()} if key else {}
    indexed = {e["clip_id"] for e in index.values()}
    if lost := sorted(n for n, f in (key["files"] if key else {}).items() if f["clip_id"] not in indexed):
        raise ValueError(
            f"{handcheck_dir(cfg) / 'key.json'} lists clips that {index_path} does not have: {', '.join(lost)} "
            "(find the draw that stopped)"
        )
    wanted: dict[str, set[str]] = {}
    for e in index.values():
        wanted.setdefault(e["language"], set()).add(e["clip_id"])
    tables = {language: _table_intervals(cfg, language, ids) for language, ids in wanted.items()}
    checked = drifted = 0
    dropped: list[str] = []
    clips: dict[str, dict] = {}
    for name, e in sorted(index.items()):
        f = own.get(e["clip_id"])
        checked += f is not None
        held = e["language"] in cfg.held_for(e["source"])
        now = None if held else tables[e["language"]].get(e["clip_id"])
        if now is None:
            left_out[e["language"]] += 1
            if f is not None:
                dropped.append(name)
            continue
        if f is not None:
            drifted += now != (f["speech_ms"], f["mask_ms"])
        clips[name] = {**e, "speech_ms": now[0], "mask_ms": now[1], "group": f.get("group") if f else None}
    if drift is not None:
        drift.update(checked=checked, drifted=drifted, dropped=dropped)
    return clips


def _labels(users: Sequence[str], name: str) -> dict[str, tuple[list[tuple[int, int]], bool]]:
    """The labels of a clip by labeller: speech intervals and whether the clip is marked `none`. A labeller with no
    TextGrid for it, or one with no text, has not labelled it and is not in the result.
    """
    labels = {}
    for user in users:
        path = user_dir(user) / f"{name}.TextGrid"
        if path.is_file():
            speech, none = _owner_label(path, f"{user}/{name}")
            if speech or none:
                labels[user] = (speech, none)
    return labels


def _mask_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """The runs of speech frames as ms intervals."""
    edges = np.diff(np.concatenate(([0], (mask == 1).astype(np.int8), [0])))
    return [
        (int(a) * FRAME_MS, int(b) * FRAME_MS)
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)
    ]


def _clip_counts(
    name: str,
    language: str,
    theirs: np.ndarray,
    ours: np.ndarray,
    owner_runs: list[tuple[int, int]],
    mfa_ms: list[tuple[int, int]],
) -> tuple[Counter, list[dict]]:
    """The counts of one labelled clip and its misses: the boundaries with no partner within `MISS_MS`. `theirs` and
    `ours` are the rasterised labels of MFA and of the labeller, `owner_runs` and `mfa_ms` the runs after the gap rule.
    """
    unmasked = theirs != 2
    c = Counter(clips=1, frames=int(unmasked.sum()), agree=int((theirs == ours)[unmasked].sum()))
    misses = []
    mine, reference = _boundaries(owner_runs), _boundaries(mfa_ms)
    for kind in ("onsets", "offsets"):
        pairs = pair_boundaries(mine[kind], reference[kind])
        errors = [abs(mine[kind][i] - reference[kind][j]) for i, j in pairs]
        c[f"{kind}_paired"] = len(pairs)
        for w in WITHIN_MS:
            c[f"{kind}_within_{w}"] = sum(e <= w for e in errors)
        c[f"{kind}_unpaired_owner"] = len(mine[kind]) - len(pairs)
        c[f"{kind}_unpaired_mfa"] = len(reference[kind]) - len(pairs)
        hit = [(i, j) for (i, j), e in zip(pairs, errors, strict=True) if e <= MISS_MS]
        for side, times, partnered in (
            ("owner", mine[kind], {i for i, _ in hit}),
            ("mfa", reference[kind], {j for _, j in hit}),
        ):
            misses += [
                {"file": name, "language": language, "kind": kind[:-1], "side": side, "ms": ms}
                for k, ms in enumerate(times)
                if k not in partnered
            ]
    return c, misses


def consensus(
    runs: dict[str, list[tuple[int, int]]], masks: dict[str, np.ndarray], gap_ms: int, n_samples: int
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """The one label scored of a clip, as its frames and its speech runs: the labeller's own with one labeller, else
    the frame-wise majority of their masks (a tie is speech) with the gap rule applied to its runs once more.
    `runs` and `masks` are the labellers' runs after the gap rule and their rasterised masks, by labeller.
    """
    if len(masks) == 1:
        (u,) = masks
        return masks[u], runs[u]
    majority = (2 * np.sum(list(masks.values()), axis=0) >= len(masks)).astype(np.uint8)
    owner_runs = apply_gap_rule(_mask_runs(majority), gap_ms)  # the majority can hold a gap no labeller had
    return rasterise(owner_runs, [], n_samples), owner_runs


def _inter_annotator(c: Counter) -> dict:
    return {
        "clips": c["ia_clips"],
        "pairs": c["ia_pairs"],
        "frames": c["ia_frames"],
        "frame_agreement": _share(c["ia_agree"], c["ia_frames"]),
    }


def write_report(cfg: BuildConfig, report: dict, stem: str = "report") -> None:
    """Write `<stem>.json` of the build, after copying a different one that is there to `<stem>.<date>.json` (the date
    it was written, a number added if that name is taken), because an earlier report may be cited (ADR 0025).
    """
    path = handcheck_dir(cfg) / f"{stem}.json"
    handcheck_dir(cfg).mkdir(parents=True, exist_ok=True)
    if path.is_file():
        try:
            same = json.loads(path.read_text(encoding="utf-8")) == report
        except json.JSONDecodeError:
            same = False
        if not same:
            day = datetime.date.fromtimestamp(path.stat().st_mtime).isoformat()
            backup, n = path.with_name(f"{stem}.{day}.json"), 0
            while backup.exists():
                n += 1
                backup = path.with_name(f"{stem}.{day}.{n}.json")
            shutil.copyfile(path, backup)
    write_json_atomic(path, report)


def score_handcheck(cfg: BuildConfig) -> dict:
    """Compare the hand labels in the store with the labels training would see, and write `report.json` into
    `handcheck_dir(cfg)`. Every clip of the store is scored against the words tables of `cfg` as they are now, not the
    intervals `key.json` kept at the draw (see `_scored_clips`). The report's `left_out` counts, per language, the clips
    that are not scored because the tables have no row for them, and its `drift` says how many clips of the key differ
    now and which it dropped because the tables no longer have them.

    The training labels are the MFA word intervals after the gap rule with the G of the build configuration,
    rasterised on the 10 ms grid by `labels.rasterise` with the clip's mask. A labeller's intervals get the same gap
    rule, because the comparison is of the labels training would see on both sides, so a labeller who marks the words
    and pauses by the same convention scores 1.0. An interval counts as speech if its text is not blank and not `none`
    (see `_owner_label`); a clip with one interval `none` is labelled silence, scored frame by frame like any other,
    so MFA speech in it is disagreement.

    One label per clip is scored (ADR 0025). With one labeller it is theirs. Where several labelled the clip it is the
    frame-wise majority of their speech masks on the 10 ms grid: a frame is speech if at least half of the labellers
    marked it, so a tie is speech, then the gap rule with G is applied to that mask's runs once more (the majority can
    hold a gap shorter than G that no labeller had), and the frames and the onsets and offsets are those of the result.
    A labeller with no text in their
    TextGrid has not labelled the clip and does not count, and a clip nobody labelled is left out of every total and
    counted in `empty_textgrids`. `per_user` scores each labeller alone, reported only, and `inter_annotator` is the
    frame agreement between each pair of labellers on the clips two or more labelled, over the same unmasked frames,
    pooled over pairs and clips, reported only.

    - Frame agreement: the share of frames with the same label, over the frames the mask leaves unmasked, summed
      over the clips (not an average of per-clip shares). A language passes at 90% (`language_verdict`); the ones
      below go to `owner_review`, the ones with no scored frame to `unscored`. The pooled figure has no threshold.
    - Onsets and offsets: the starts and ends of the scored label's speech runs against those of the MFA runs after
      the gap rule, in ms, paired per clip by `pair_boundaries`. A boundary inside a masked stretch is not excluded. A
      boundary with no partner within 50 ms, one that is unpaired or whose pair is farther apart, is a miss: it counts
      in the denominator of `within_20_ms` and `within_50_ms`, which are shares of all the boundaries of both sides,
      and is listed in `misses` (`handcheck-score` prints them).

    The report has the totals, `per_language`, `per_user` and `groups` for the clips drawn as a group (the VoxPopuli
    clips at 0 ms, which also count toward their language).
    """
    left_out: Counter = Counter()
    drift: dict = {}
    clips = _scored_clips(cfg, left_out, drift)
    gap_ms = cfg.gap_ms
    users = _users()
    totals: Counter = Counter()
    by_language: dict[str, Counter] = {}
    by_group: dict[str, Counter] = {}
    by_user: dict[str, Counter] = {}
    misses: list[dict] = []
    for name, f in clips.items():
        mine = by_language.setdefault(f["language"], Counter())
        labels = _labels(users, name)
        if not labels:
            totals["empty"] += 1
            mine["empty"] += 1
            continue
        mfa_ms = apply_gap_rule([(a, b) for a, b in f["speech_ms"]], gap_ms)
        theirs = rasterise(mfa_ms, [(a, b) for a, b in f["mask_ms"]], f["n_samples"])
        runs = {u: apply_gap_rule(speech, gap_ms) for u, (speech, _) in labels.items()}
        masks = {u: rasterise(r, [], f["n_samples"]) for u, r in runs.items()}
        for u in masks:
            by_user.setdefault(u, Counter()).update(
                _clip_counts(name, f["language"], theirs, masks[u], runs[u], mfa_ms)[0]
            )
        ours, owner_runs = consensus(runs, masks, gap_ms, f["n_samples"])
        c, clip_misses = _clip_counts(name, f["language"], theirs, ours, owner_runs, mfa_ms)
        c["none_clips"] = int(all(none for _, none in labels.values()))
        if len(masks) > 1:
            unmasked = theirs != 2
            pairs = list(itertools.combinations(sorted(masks), 2))
            c["ia_clips"], c["ia_pairs"] = 1, len(pairs)
            c["ia_frames"] = int(unmasked.sum()) * len(pairs)
            c["ia_agree"] = sum(int((masks[u] == masks[v])[unmasked].sum()) for u, v in pairs)
        totals += c
        mine.update(c)
        if f.get("group"):
            by_group.setdefault(f["group"], Counter()).update(c)
        misses += clip_misses
    verdicts = {lang: language_verdict(c["agree"], c["frames"]) for lang, c in sorted(by_language.items())}
    report = {
        "gap_ms": gap_ms,
        "pass_frame_agreement": PASS_FRAME_AGREEMENT,
        "empty_textgrids": totals["empty"],
        "none_clips": totals["none_clips"],
        "left_out": dict(sorted(left_out.items())),
        "drift": drift,
        **_summary(totals),
        "inter_annotator": _inter_annotator(totals),
        "per_language": {
            lang: _summary(c)
            | {
                "empty_textgrids": c["empty"],
                "none_clips": c["none_clips"],
                "verdict": verdicts[lang],
                "inter_annotator": _inter_annotator(c),
            }
            for lang, c in sorted(by_language.items())
        },
        "per_user": {user: _summary(c) for user, c in sorted(by_user.items())},
        "owner_review": [lang for lang, v in verdicts.items() if v == "owner"],
        "unscored": [lang for lang, v in verdicts.items() if v == "unscored"],
        "groups": {group: _summary(c) for group, c in sorted(by_group.items())},
        "misses": misses,
    }
    write_report(cfg, report)
    return report


# ---------------------------------------------------------------------------------------------------- stages


def drift_line(drift: dict | None) -> str | None:
    """What a report says of the key's clips whose words tables changed since the draw (align ran again), None when
    none did. Those clips are scored against the tables as they are now.
    """
    if not drift or not (drift["drifted"] or drift["dropped"]):
        return None
    return (
        f"drifted since the draw: {drift['drifted']} of {drift['checked']} clips, scored against the tables as they "
        f"are now; dropped, no longer in the tables: {', '.join(drift['dropped']) or 'none'}"
    )


def _report_lines(report: dict) -> list[str]:
    """What `handcheck-score` prints after the figures: each miss, and the languages that need the owner."""
    lines = [f"miss {m['file']} {m['language']} {m['kind']} {m['side']} {m['ms']} ms" for m in report.get("misses", [])]
    if report.get("owner_review"):
        lines.append(
            f"below {PASS_FRAME_AGREEMENT:.0%} frame agreement, for the owner: {', '.join(report['owner_review'])}"
        )
    if report.get("unscored"):
        lines.append(f"no scored clip yet: {', '.join(report['unscored'])}")
    if report.get("left_out"):
        lines.append(
            f"not scored, no row in the words tables: {sum(report['left_out'].values())} clips, "
            f"{json.dumps(report['left_out'], sort_keys=True)}"
        )
    if line := drift_line(report.get("drift")):
        lines.append(line)
    return lines


def _range_text(names: Sequence[str]) -> str:
    return names[0] if len(names) == 1 else f"{names[0]}-{names[-1]}"


def main_sample(args: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="dataset handcheck-sample", description=__doc__)
    parser.add_argument("--config", choices=tuple(CONFIGS), required=True)
    parser.add_argument(
        "--per-language",
        type=int,
        help=f"clips per language (default {PER_LANGUAGE}; {NEW_LANGUAGE_CLIPS} with --new-languages)",
    )
    parser.add_argument(
        "--first-number",
        type=int,
        help=(
            "number of the first clip (h0001 by default; h0226 with --new-languages, h0201 with "
            "--voxpopuli-zero-start); the first run of free numbers from it on"
        ),
    )
    parser.add_argument(
        "--languages",
        help=f"comma-separated codes; default: {','.join(HANDCHECK_LANGUAGES)} less those the config holds out "
        "(required with --new-languages: rows of the model table whose alignment has finished)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--new-languages",
        action="store_true",
        help="draw the sample of each language in --languages (owner, Q40)",
    )
    mode.add_argument(
        "--voxpopuli-zero-start",
        action="store_true",
        help=f"draw {VOXPOPULI_CLIPS} VoxPopuli clips whose first word is at 0 ms, not from the pairs the plans drop",
    )
    parser.add_argument(
        "--exclude-dropped",
        action="store_true",
        help="never draw a clip of a (source, language) pair the plans drop (always so for --voxpopuli-zero-start)",
    )
    parser.add_argument(
        "--include-dropped",
        action="store_true",
        help="with --voxpopuli-zero-start: draw from the pairs the plans drop too",
    )
    ns = parser.parse_args(args)
    if ns.voxpopuli_zero_start and (ns.languages or ns.per_language):
        parser.error("--voxpopuli-zero-start takes no --languages and no --per-language")
    if ns.include_dropped and not ns.voxpopuli_zero_start:
        parser.error("--include-dropped only goes with --voxpopuli-zero-start")
    if ns.include_dropped and ns.exclude_dropped:
        parser.error("--include-dropped and --exclude-dropped exclude each other")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = CONFIGS[ns.config]
    if ns.voxpopuli_zero_start:
        exclude = () if ns.include_dropped else _leave_out(cfg, _voxpopuli_languages(cfg))
        names = sample_voxpopuli_zero_start(
            cfg, first_number=ns.first_number or FIRST_VOXPOPULI_NUMBER, exclude=exclude
        )
    elif ns.new_languages:
        if not ns.languages:
            parser.error("--new-languages needs --languages: name the languages whose alignment has finished")
        languages = tuple(ns.languages.split(","))
        exclude = _leave_out(cfg, languages) if ns.exclude_dropped else ()
        names = sample_new_languages(
            cfg,
            languages,
            ns.per_language or NEW_LANGUAGE_CLIPS,
            ns.first_number or FIRST_NEW_LANGUAGE_NUMBER,
            exclude,
        )
    else:
        languages = tuple(ns.languages.split(",")) if ns.languages else _default_languages(cfg)
        exclude = _leave_out(cfg, languages) if ns.exclude_dropped else ()
        names = sample_handcheck(cfg, ns.per_language or PER_LANGUAGE, languages, ns.first_number or 1, exclude)
    print(f"drew {len(names)} clips into {clips_dir()}: {_range_text(names)}")
    print(f"hand them over: just dataset handcheck-assign <USER> {_range_text(names)}")


def main_add_user(args: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="dataset handcheck-add-user", description=add_user.__doc__)
    parser.add_argument("user", help="three capital letters: first letter of the first name, two of the last")
    print(f"created {add_user(parser.parse_args(args).user)}")


def main_assign(args: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="dataset handcheck-assign", description=assign_clips.__doc__)
    parser.add_argument("user")
    parser.add_argument("clips", help="clip names: h0226, h0226-h0300 or a comma-separated list")
    ns = parser.parse_args(args)
    names = assign_clips(ns.user, parse_names(ns.clips))
    print(f"handed {len(names)} clips to {user_dir(ns.user)}")


def main_score(args: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="dataset handcheck-score", description=score_handcheck.__doc__)
    parser.add_argument("--config", choices=tuple(CONFIGS), required=True)
    ns = parser.parse_args(args)
    report = score_handcheck(CONFIGS[ns.config])
    print(json.dumps({k: v for k, v in report.items() if k != "misses"}, indent=1, sort_keys=True))
    for line in _report_lines(report):
        print(line)
