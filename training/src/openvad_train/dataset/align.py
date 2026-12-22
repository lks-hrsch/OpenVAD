# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Stage `align`: word intervals of the MFA sources from the Montreal Forced Aligner (ADR 0025).

Per source and language, the foreground clips of the index go through MFA in batches: speakers in rank order, each
speaker whole in one batch, so a batch is a target size and one speaker may exceed it. Every clip is decoded in this
process by the decode `construct` uses, cut to its offset and duration and written as a 16 kHz WAV into a local
temporary directory, so the times MFA returns are relative to the samples `construct` will cut. MFA never reads a source
file. While MFA aligns a batch, the next batch decodes in a background thread (`_ReadAhead`), one batch ahead at most;
that changes when a clip is decoded and nothing that is written. A clip that does not decode is dropped as
`decode_failed` with the error in its `metrics`, but a source file that is missing or cannot be opened, or more such
clips in a round or a batch than max(2, 1%), stops the run before the batch or the calibration writes anything
(`_check_decode_failures`). Before the first batch a calibration batch (many speakers, a few clips each) fits the drop
thresholds, which are then frozen; its alignments are discarded. Each clip ends as exactly one row in
`work/words/<source>/<language>/<batch>.parquet` or one drop in
`work/words/<source>/<language>/dropped/<batch>.parquet`; `work/words/<source>/dropped.parquet` is their union. A source
is aligned on its own, and its `manifest.json` and `align-timing.json` sit beside its drop table.

Several hosts may align one build at once, each on languages the others are not aligning: a language is aligned under
the share lock `align-<build>-<source>-<language>`, and a language whose lock another live process holds is skipped with
a warning and left to it, so the same command on two hosts takes the languages from a shared queue; the run then exits 3
after all its other work, naming them, so a lane can tell an incomplete run from a finished one (exit 0) and a failure
(exit 1). What is per source (`dropped.parquet`, `align-timing.json`, `manifest.json`) is written under the lock
`align-<build>-<source>` (`_source_lock`), which a run also takes once before it aligns a source, so that it waits for
any run that still holds that name instead of aligning beside it. `manifest.json` merges: a run replaces the
entries of the languages it aligned and keeps the others (`_write_manifest`), so partial runs add up to one manifest
that judges every language.

MFA runs with `--no_textgrid_cleanup` (`_run_mfa`), because its default cleanup drops `spn` where a model types it as
silence and so desynchronises the words of every later file of the run, and `_align_round` fails a run in which a clip
has a log-likelihood and no TextGrid. `spn` is therefore a phone for those models, which moves the phone metrics of
clips with an unknown word; a batch aligned with MFA's default cleanup keeps its phones tier, without `spn` for those
models (docs/project/notes/forced-alignment.md, "Robustness and failure signals").

`mfa_models.tsv` has one row per language: the acoustic model, dictionary and G2P model with the release version to
download, a `status` (`downloaded`: used in a real run; `listed`: the name and version are in the mfa-models release
index but the model was not downloaded; `external`: hosted outside mfa-models on Hugging Face or GitHub and placed by
hand, or trained by OpenVAD via `dataset train-model`) and a `note`.
"""

import argparse
import asyncio
import csv
import dataclasses
import hashlib
import json
import logging
import os
import platform
import re
import shutil
import socket
import sqlite3
import subprocess
import tempfile
import threading
import time
import unicodedata
import zipfile
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import closing, contextmanager, suppress
from enum import StrEnum
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import soundfile as sf

from openvad_train.dataset import lexicon
from openvad_train.dataset.codecs import DecodeError, decode_16k
from openvad_train.dataset.config import (
    ALIGN_SPEAKER_CAP_HOURS,
    CONFIGS,
    EXEMPT_FROM_ONSET,
    EXEMPT_FROM_RATE,
    BuildConfig,
    add_source_argument,
    resolve_sources,
    work_dir,
)
from openvad_train.dataset.index import SOURCES
from openvad_train.dataset.labels import SAMPLES_PER_FRAME, apply_gap_rule, speech_ratio
from openvad_train.dataset.models import (
    MODELS_TSV,
    OPENVAD_G2P_SUFFIX,
    ModelSpec,
    is_trained_g2p,
    load_models,
    spec_for,
)
from openvad_train.dataset.parquet_io import read_parquet, read_parquets, write_parquet
from openvad_train.dataset.schema import Clip, Timing, rank
from openvad_train.dataset.textgrid import parse_textgrid
from openvad_train.raw import (
    cache_dir,
    data_dir,
    file_hash,
    read_manifest,
    try_share_lock,
    write_manifest,
    write_text_atomic,
)


log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).parents[4]
# Untuned: a batch is one MFA run, whose start costs about 35 s. The spec leaves the batch size to the builder.
BATCH_HOURS = 5.0
# Decoding is ffmpeg subprocesses and share reads, so threads suffice; cold NFS reads still scaled at 8 threads. 16 is
# untuned, twice that, for a decode that runs beside MFA: two lanes at 16 stay within the 32 parallel reads that
# measured 179 files/s against 19 serial, and 16 ffmpeg children are two thirds of the 24 threads of the workstation.
# A refill round decoding in place beside the read-ahead (only a speaker over the cap has one) doubles that for a while.
DECODE_WORKERS = 16
# How long a run waits for the lock `align-<build>-<source>` (see `_source_lock`) before it stops with its holder named.
SOURCE_LOCK_WAIT_S = 600.0
SOURCE_LOCK_POLL_S = 5.0
EXIT_LEFT_TO_OTHERS = 3  # the exit status of `main` when another live run holds a language this run skipped

# ADR 0025, drop rules: a word over 1.5 s, a phone over 0.5 s, a first word in the first 20 ms, speech under 20%,
# a speaking rate more than three median absolute deviations from the median, and the bottom 5% of log-likelihoods.
# The last two are fitted on a calibration batch (`calibration_clips`, `DropRules`). The deviation is scaled by
# 1.4826, consistent with the standard deviation of a normal population (owner to confirm): unscaled, 3 of them are
# 2.02 sigma and drop 4.3% of a clean population.
MAX_WORD_MS = 1500
MAX_PHONE_MS = 500
MIN_ONSET_MS = 20
MIN_COVERAGE = 0.2
RATE_MADS = 3.0
MAD_SCALE = 1.4826
LOGLIK_QUANTILE = 0.05
# The calibration batch: clips in rank order, at most 10 per speaker, 1000 clips; fewer than 50 aligned clips and the
# language is not aligned. Its alignments are not labels and are discarded.
CALIBRATION_PER_SPEAKER = 10
CALIBRATION_MAX_CLIPS = 1000
MIN_CALIBRATION_CLIPS = 50
# A round or batch with more `decode_failed` clips than this many, or this share of its clips if that is more, stops
# the run before any table is written: so many failures mean unreadable input, not damaged clips (owner, 2026-11-18).
MAX_DECODE_FAILED = 2
MAX_DECODE_FAILED_SHARE = 0.01

# What a silence interval is called: MFA's default TextGrid cleanup leaves the empty string, and
# `--no_textgrid_cleanup` `sil` in the phones tier and `<eps>` in the words tier. Every acoustic model of
# `mfa_models.tsv` that has been downloaded names its optional silence `sil` and its out-of-vocabulary phone `spn`
# (meta.json, or the default where a model has only a meta.yaml; checked 2026-11-14). The two tiers have their own
# sets, because `sil` is also a word of the French, Turkish and Polish dictionaries (owner, 2026-11-15).
_SILENT_WORDS = frozenset({"", "<eps>"})
_SILENT_PHONES = frozenset({"", "sil"})
_OOV_PHONE = "spn"
# MFA's cleanup joins two words less than this far apart when the first ends or the second starts with the clitic marker
# (`l'` and `homme`), the first of its default clitic markers.
_CLITIC_MARKER = "'"
_CLITIC_GAP_MS = 20

WORDS_SCHEMA = {
    "clip_id": pl.String,
    "kind": pl.String,
    "speech_ms": pl.List(pl.Struct({"start": pl.Int64, "end": pl.Int64})),
    "mask_ms": pl.List(pl.Struct({"start": pl.Int64, "end": pl.Int64})),
    "metrics": pl.String,  # JSON: MFA's analysis columns plus what is measured on the TextGrid
    "provenance": pl.String,  # JSON: MFA version and commit, each model's name, release, version and SHA-256
}
DROPPED_SCHEMA = {
    "clip_id": pl.String,
    "source": pl.String,
    "language": pl.String,
    "batch": pl.String,
    "reason": pl.String,
    "metrics": pl.String,  # JSON, or null when the clip never produced an alignment
}


class ToolsNotBuiltError(RuntimeError):
    """MFA or Kaldi is missing, or was built from a commit other than the pinned one."""


class MfaFailedError(RuntimeError):
    """An `mfa` command exited non-zero, or its output does not add up to the clips it was given."""


class StateMismatchError(RuntimeError):
    """Finished batches on disk belong to another batch composition or other tools than this run."""


class DecodeFailuresError(RuntimeError):
    """More clips of a round or a batch failed to decode than `_check_decode_failures` allows."""


# ---------------------------------------------------------------------------------------------------- tools


class Tools(NamedTuple):
    root: Path
    version: str
    commit: str  # the full gitlink of tools/montreal-forced-aligner


def _gitlink(root: Path) -> str:
    done = subprocess.run(
        ["git", "-C", str(root), "rev-parse", ":tools/montreal-forced-aligner"], capture_output=True, text=True
    )
    if done.returncode:
        raise ToolsNotBuiltError(f"cannot read the pinned MFA commit from git in {root}: {done.stderr.strip()}")
    return done.stdout.strip()


def check_tools(root: Path = REPO_ROOT) -> Tools:
    """The MFA of `tools/` if it is built from the commit the repository pins, else `ToolsNotBuiltError` naming
    `just build-mfa`. The commit comes from MFA's generated `_version.py`, which the editable install writes.
    """
    version_file = root / "tools/montreal-forced-aligner/montreal_forced_aligner/_version.py"
    built = (root / "tools/kaldi/dist/bin").is_dir() and (root / "tools/mfa/.venv/bin/mfa").exists()
    if not (built and version_file.is_file()):
        raise ToolsNotBuiltError(f"MFA or Kaldi is not built in {root / 'tools'}: run `just build-mfa`")
    text = version_file.read_text()
    version = re.search(r"__version__ = version = '([^']+)'", text)
    commit = re.search(r"__commit_id__ = commit_id = '([0-9a-z]+)'", text)
    if not (version and commit):
        raise ToolsNotBuiltError(f"{version_file} has no version or commit: run `just build-mfa`")
    pinned = _gitlink(root)
    short = commit.group(1).removeprefix("g")  # vcs-versioning writes `g<abbreviated sha>`
    if len(short) < 7 or not pinned.startswith(short):
        raise ToolsNotBuiltError(
            f"MFA was built from {short} but tools/montreal-forced-aligner pins {pinned}: run `just build-mfa`"
        )
    return Tools(root, version.group(1), pinned)


# MFA 3.4.3 and 3.4.4 (g2p/generator.py, lines 629 and 695) take `min(scores)` over the first G2P result, which is empty
# for some out-of-vocabulary forms (Thai `น์`). Which result comes first is random, so the same call passes on a rerun.
_G2P_FIRST_EMPTY = "ValueError: min() iterable argument is empty"
_MFA_ATTEMPTS = 3


def _mfa(tools: Tools, mfa_root: Path, *args: str) -> None:
    """`mfa <args>` as `just mfa` runs it, with `mfa_root` as MFA's root (its models, databases and temp files). A run
    that ends on MFA's empty-G2P-result `ValueError` is repeated without `PYTHONHASHSEED`, up to `_MFA_ATTEMPTS` runs in
    all; any other failure raises at once.
    """
    env = os.environ | {
        "PATH": f"{tools.root / 'tools/kaldi/dist/bin'}{os.pathsep}{os.environ['PATH']}",
        "MFA_ROOT_DIR": str(mfa_root),
    }
    env.pop("VIRTUAL_ENV", None)  # the root workspace's, which `uv run --project tools/mfa` would warn about
    cmd = ["uv", "run", "--project", str(tools.root / "tools/mfa"), "--no-sync", "mfa", *args]
    attempt = 1
    while True:
        done = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if not done.returncode:
            return
        if _G2P_FIRST_EMPTY not in done.stdout or attempt == _MFA_ATTEMPTS:
            break
        attempt += 1
        # The lanes pin PYTHONHASHSEED=0, which would fix the order of MFA's set of out-of-vocabulary words, so a rerun
        # could fail on the same first result.
        env = {k: v for k, v in env.items() if k != "PYTHONHASHSEED"}
        log.warning(
            "MFA's G2P took an empty first result: rerunning `mfa %s` (attempt %d of %d)",
            args[0],
            attempt,
            _MFA_ATTEMPTS,
        )
    tail = "\n".join(done.stdout.splitlines()[-25:])
    raise MfaFailedError(f"`mfa {' '.join(args[:2])}` exited {done.returncode}:\n{tail}")


class Models(NamedTuple):
    acoustic: Path
    dictionary: Path | None  # None for a model without one, which gets a rule-based lexicon in `_align_language`
    g2p: Path | None
    info: dict  # name, release, version (as read from the model, None for a dictionary) and SHA-256 of each


def _model_dir(kind: str, name: str, release: str) -> Path:
    return data_dir() / "models/mfa" / kind / name / release


def _placed(kind: str, name: str, release: str) -> Path | None:
    """The file of one model release where it was downloaded or placed, or None. A dotfile (`.DS_Store`, `._name`, an
    NFS `.nfs` leftover) is never the model.
    """
    dest = _model_dir(kind, name, release)
    return found[0] if dest.is_dir() and (found := sorted(p for p in dest.iterdir() if p.name[0] != ".")) else None


def _config_key(cfg: BuildConfig) -> str:
    """The `--config` value that names `cfg`, or its name for a configuration outside `CONFIGS` (tests)."""
    return next((key for key, c in CONFIGS.items() if c.name == cfg.name), cfg.name)


def _not_placed(kind: str, name: str, release: str, config: str = "<build>") -> str:
    if kind == "g2p" and is_trained_g2p(name):
        language = name.removesuffix(OPENVAD_G2P_SUFFIX)
        return (
            f"{kind} {name} {release}: train it with `just dataset train-g2p --config {config} --language {language}`"
        )
    if kind == "acoustic" and is_trained_g2p(name):
        language = name.removesuffix(OPENVAD_G2P_SUFFIX)
        return (
            f"{kind} {name} {release}: train it with `just dataset train-model --config {config} --language {language}`"
        )
    return f"{kind} {name} {release}: place it in {_model_dir(kind, name, release)}"


def _check_external(specs: Iterable[ModelSpec], config: str = "<build>") -> None:
    """Fail with every model of an `external` row that is not in place, so that none is found missing after other
    languages were aligned.
    """
    wanted = {
        (kind, name, release)
        for spec in specs
        if spec.status == "external"
        for kind, name, release in (
            ("acoustic", spec.acoustic, spec.acoustic_version),
            ("dictionary", spec.dictionary, spec.dictionary_version),
            ("g2p", spec.g2p or "", spec.g2p_version or ""),
        )
        if name
    }
    if missing := [_not_placed(*m, config) for m in sorted(wanted) if _placed(*m) is None]:
        raise FileNotFoundError(
            f"external models are not in place (download URLs are in {MODELS_TSV.name}, or train *_openvad models):\n"
            + "\n".join(f"  {m}" for m in missing)
        )


def _fetch_model(tools: Tools, kind: str, name: str, release: str, external: bool = False) -> Path:
    """The downloaded file of one model release. Each release has its own directory, and the download goes through a
    private MFA root, so a second process fetching the same model cannot see a half-written file. An `external` model
    is not in mfa-models, so it is only ever found where it was placed by hand.
    """
    if (found := _placed(kind, name, release)) is not None:
        return found
    if external:
        raise FileNotFoundError(f"{_not_placed(kind, name, release)} (hosted outside mfa-models)")
    dest = _model_dir(kind, name, release)
    models_dir = data_dir() / "models/mfa"
    models_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=models_dir, prefix=".download-") as tmp:
        _mfa(tools, Path(tmp), "model", "download", kind, name, "--version", release)
        (file,) = (Path(tmp) / "pretrained_models" / kind).iterdir()
        dest.mkdir(parents=True, exist_ok=True)
        os.replace(file, dest / file.name)
    return dest / file.name


def _add_meta(model: Path, fields: dict) -> None:
    """Rewrite the zip `model` with `fields` added to its `meta.json`; every other entry stays as it was."""
    with zipfile.ZipFile(model) as z:
        entries = [(i, z.read(i)) for i in z.infolist()]
        meta = lexicon.zip_member(z, "meta.json")
    if meta is None:
        raise ValueError(f"{model} has no meta.json: not an MFA model")
    rewritten = model.with_name(f".{model.name}")
    with zipfile.ZipFile(rewritten, "w") as out:
        for item, data in entries:
            if item.filename == meta:
                data = json.dumps(json.loads(data) | fields, indent=4).encode()
            out.writestr(item, data, compress_type=item.compress_type)
    os.replace(rewritten, model)


def _trained_on(g2p: Path) -> dict | None:
    """What a G2P model of `train_g2p` was trained from (the `openvad` field of its `meta.json`), else None."""
    with zipfile.ZipFile(g2p) as z:
        meta = lexicon.zip_member(z, "meta.json")
        return json.loads(z.read(meta)).get("openvad") if meta else None


def train_g2p(language: str) -> Path:
    """Train the G2P model the row of `language` names (`<language>_openvad`) with `mfa train_g2p` on its placed
    dictionary alone, no speaker data (owner, 2026-11-20), and place it where `fetch_models` finds it, so that every
    later run hashes the same file into its provenance. A placed model is kept: it is trained once per version.

    MFA trains in a local temporary directory (its root, SQLite database and temporary files do not belong on the
    share); its `meta.json` gets an `openvad` field with the lexicon's SHA-256 and the MFA version and commit, and the
    finished zip is copied into a `.partial-*` directory beside the release directory and moved into place from there.
    """
    spec = spec_for(load_models(), language)
    name, version = spec.g2p, spec.g2p_version
    if name is None or version is None or not is_trained_g2p(name):
        raise ValueError(f"{language}: its row names no G2P model trained by OpenVAD ({name or 'none'})")
    if (found := _placed("g2p", name, version)) is not None:
        log.info("%s %s is already in place: %s", name, version, found)
        return found
    dictionary = _placed("dictionary", spec.dictionary, spec.dictionary_version)
    if dictionary is None:
        raise FileNotFoundError(_not_placed("dictionary", spec.dictionary, spec.dictionary_version))
    tools = check_tools()
    trained_on = {
        "lexicon_sha256": file_hash(dictionary, "sha256"),
        "mfa_version": tools.version,
        "mfa_commit": tools.commit,
    }
    dest = _model_dir("g2p", name, version)
    with tempfile.TemporaryDirectory(prefix="openvad-train-g2p-") as tmp:
        out = Path(tmp) / f"{name}.zip"  # MFA names the model after the file's stem
        _mfa(tools, Path(tmp), "train_g2p", "--clean", str(dictionary), str(out))
        _add_meta(out, {"openvad": trained_on})
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".partial-") as partial:
            shutil.copyfile(out, Path(partial) / out.name)
            dest.mkdir(parents=True, exist_ok=True)
            os.replace(Path(partial) / out.name, dest / out.name)
    log.info("trained %s: %s, SHA-256 %s", name, dest / out.name, file_hash(dest / out.name, "sha256"))
    return dest / out.name


def _model_version(path: Path) -> str | None:
    """The version in the model's own `meta.json`, or in the `meta.yaml` of a model made by MFA 2 (`italian_cv`
    2.0.0), which MFA 3.4.3 also reads. A dictionary is a plain text file and carries none.
    """
    if path.suffix != ".zip":
        return None
    with zipfile.ZipFile(path) as z:
        if meta := lexicon.zip_member(z, "meta.json"):
            return json.loads(z.read(meta))["version"]
        meta = lexicon.zip_member(z, "meta.yaml")
        if meta is None:
            raise ValueError(f"{path} has neither meta.json nor meta.yaml: not an MFA model")
        # The one top-level scalar needed, without a YAML parser the training package does not depend on.
        version = re.search(r"^version: *['\"]?([^'\"\r\n]+?)['\"]?\r?$", z.read(meta).decode(), re.M)
        if version is None:
            raise ValueError(f"{path}: {meta} has no version")
        return version.group(1)


def fetch_models(tools: Tools, spec: ModelSpec) -> Models:
    wanted = {
        "acoustic": (spec.acoustic, spec.acoustic_version),
        **({"dictionary": (spec.dictionary, spec.dictionary_version)} if spec.dictionary else {}),
        **({"g2p": (spec.g2p, spec.g2p_version)} if spec.g2p and spec.g2p_version else {}),
    }
    external = spec.status == "external"
    paths = {kind: _fetch_model(tools, kind, name, release, external) for kind, (name, release) in wanted.items()}
    info = {
        kind: {
            "name": name,
            "release": release,
            "version": _model_version(paths[kind]),
            "sha256": file_hash(paths[kind], "sha256"),
        }
        for kind, (name, release) in wanted.items()
    }
    if is_trained_g2p(spec.g2p) and (trained_on := _trained_on(paths["g2p"])) is not None:
        if trained_on["lexicon_sha256"] != info["dictionary"]["sha256"]:
            raise ValueError(
                f"{spec.g2p} was trained on another lexicon than the placed {paths['dictionary']}: train a new version"
            )
        info["g2p"]["trained_on"] = trained_on
    return Models(paths["acoustic"], paths.get("dictionary"), paths.get("g2p"), info)


def _provenance(tools: Tools, models: Models) -> str:
    return json.dumps(
        {"aligner": "mfa", "version": tools.version, "commit": tools.commit, "models": models.info},
        sort_keys=True,
        separators=(",", ":"),
    )


def _without_tools(state: dict) -> dict:
    """`state` without the MFA version and commit of its provenance, without its switch log and without `max_clips`
    (a field that only a stored state has, null): what a resumed run must have equal to the stored state.
    """
    provenance = json.loads(state["provenance"])
    del provenance["version"], provenance["commit"]
    return {k: v for k, v in state.items() if k not in ("mfa_switches", "max_clips")} | {"provenance": provenance}


def _tools_of(state: dict) -> dict[str, str]:
    """The MFA version and commit that last aligned in the directory of `state`: its latest switch, else its
    provenance.
    """
    last = state["mfa_switches"][-1] if state.get("mfa_switches") else json.loads(state["provenance"])
    return {"version": last["version"], "commit": last["commit"]}


# ---------------------------------------------------------------------------------------------------- text


def _is_edge(char: str) -> bool:
    category = unicodedata.category(char)
    return category[0] in "PS" or category == "Cf"


def _strip_edges(word: str) -> str:
    """`word` without leading and trailing punctuation, symbols and format characters (Unicode categories P, S and
    Cf: a byte order mark, a zero-width space, direction marks). Marks (M) stay: Thai vowels and tones, and the
    accents of text that is not precomposed, are part of the word.
    """
    start, end = 0, len(word)
    while start < end and _is_edge(word[start]):
        start += 1
    while end > start and _is_edge(word[end - 1]):
        end -= 1
    return word[start:end]


def has_numeral(text: str) -> bool:
    """Whether `text` has a digit: any `str.isdigit` character, so every Unicode decimal digit (Thai, Arabic-Indic,
    full-width) and the superscript, subscript and circled digits. A fraction (`½`), a Roman numeral character and the
    CJK numeral ideographs are not: the last are ordinary Mandarin and Japanese words, and Latin letters cannot tell
    a Roman numeral from a word. Checked on the raw transcript of every language, before `prepare_transcript`, whose
    tokenising leaves a number inside unspaced text (Thai) in a token it turns to `<unk>` or None.
    """
    return any(c.isdigit() for c in text)


# Every character that NFKC folds to one of `)]}>`: MFA folds the `.lab`, so these reach its tokeniser as ASCII.
_CLOSER = r"[)\]}>\u207e\u208e\uff09\ufe36\ufe38\ufe48\ufe5a\ufe5c\ufe65\uff3d\uff5d\uff1e]"
_CLOSER_RUN = re.compile(rf"({_CLOSER}){_CLOSER}+")


# The CJK Unified Ideographs, Extension A, the compatibility block and the supplementary planes up to Extension H: the
# Han characters of the Cantonese lexicon, which has one entry per character.
_HAN = re.compile("([\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af])")


def prepare_transcript(text: str, language: str) -> str | None:
    """The transcript MFA gets, or None when no word is left to align.

    The text is composed to NFC. Punctuation and symbols at the edges of a word go. A word with a digit becomes
    `<unk>`; Japanese and Mandarin have no spaces, so there each digit run becomes one. `<unk>` is not a word: a
    transcript of digits and punctuation is None. MFA's tokenisers differ on a literal `<unk>` (the tokenisers alone,
    MFA 3.4.3, 2026-11-13): Korean and Mandarin keep it as a word, Thai glues it to the preceding word, Japanese
    splits it into `<` and `unk>`. Not verified through `mfa align`, which no transcript with a digit reaches
    (`has_numeral`), so the `<unk>`s are only read, and skipped, by `_with_lexicon`.

    For Japanese a run of closing brackets becomes its first: MFA 3.4.4 NFKC-folds the `.lab` and its tokeniser keeps a
    lone `)` as a word with no reading, so `normalize_text` raises an IndexError at the next out-of-vocabulary word.
    This is the only pattern found in Common Voice ja: a scan of all 278k prepared ja transcripts (NFKC, MFA 3.4.4
    JapaneseTokenizer) found no other token-count mismatch, except one clip whose reading keeps a space (more tokens, no
    crash). Other bracket shapes (`()`, `)、)`, `)-(` after the fold) can still desync the tokeniser for other data.

    For Cantonese every Han character is a word and the rest of a token stays one (`AI好` becomes `AI 好`): its lexicon
    has one entry per character and MFA has no Cantonese tokeniser (owner, 2026-11-20).
    """
    text = unicodedata.normalize("NFC", text)
    if language == "ja":
        text = _CLOSER_RUN.sub(r"\1", text)
    words = []
    for token in text.split():
        if language in ("ja", "zh"):
            parts = re.split(r"(\d+)", token)
        elif language == "yue":
            parts = _HAN.split(token)
        else:
            parts = [token]
        for part in parts:
            if (word := _strip_edges(part)) and any(c.isalnum() for c in word):  # not a lone combining mark
                words.append("<unk>" if has_numeral(word) else word)
    return " ".join(words) if any(w != "<unk>" for w in words) else None


# ---------------------------------------------------------------------------------------------------- TextGrid


def _tier(tiers: dict[str, list[tuple[float, float, str]]], kind: str) -> list[tuple[float, float, str]]:
    # One speaker per file is named `words`; MFA prefixes the speaker (`<speaker> - words`) when a file has several.
    names = [n for n in tiers if n == kind or n.endswith(f" - {kind}")]
    if len(names) != 1:
        raise ValueError(f"expected one {kind!r} tier, found {sorted(tiers)}")
    return tiers[names[0]]


def _ms(seconds: float) -> int:
    return round(seconds * 1000)


def _recombined(words: list[tuple[int, int, str]]) -> list[tuple[int, int]]:
    """The word intervals with the clitic parts joined, as MFA's TextGrid cleanup does and `--no_textgrid_cleanup` does
    not. MFA compares seconds as floats, so a gap of exactly 20 ms went either way there and is never joined here.
    """
    joined: list[tuple[int, int, str]] = []
    for start, end, text in words:
        if (
            joined
            and start - joined[-1][1] < _CLITIC_GAP_MS
            and (joined[-1][2].endswith(_CLITIC_MARKER) or text.startswith(_CLITIC_MARKER))
        ):
            joined[-1] = (joined[-1][0], end, joined[-1][2] + text)
        else:
            joined.append((start, end, text))
    return [(start, end) for start, end, _ in joined]


def read_alignment(textgrid: Path, metrics: dict, provenance: str = "") -> Timing:
    """The word intervals of one TextGrid in whole milliseconds, with `metrics` extended by what the two tiers say.

    Every non-silent word interval is speech, a word MFA could not look up (`spn` in the phones tier, its spelling
    kept in the words tier) included; nothing is excluded for being out of vocabulary. `clip_id` is the file stem.
    The TextGrid is the one `mfa align --no_textgrid_cleanup` writes (`_run_mfa`), which keeps every interval, silence
    and `spn` included; dropping the silent intervals and joining the clitic parts, as the cleanup would, is done here.
    """
    return read_alignment_text(textgrid.read_text(encoding="utf-8"), textgrid.stem, metrics, provenance)


def read_alignment_text(text: str, clip_id: str, metrics: dict, provenance: str = "") -> Timing:
    """`read_alignment` for the text of a TextGrid that is not a file of its own, such as a member of a zip."""
    tiers = parse_textgrid(text)
    words = _recombined(
        [(_ms(a), _ms(b), t) for a, b, t in _tier(tiers, "words") if t not in _SILENT_WORDS and _ms(b) > _ms(a)]
    )
    phones = [(_ms(a), _ms(b), t) for a, b, t in _tier(tiers, "phones") if t not in _SILENT_PHONES and _ms(b) > _ms(a)]
    speech_s = sum(e - s for s, e in words) / 1000
    oov = sum(t == _OOV_PHONE for _, _, t in phones)
    measured = {
        "n_words": len(words),
        "n_phones": len(phones),
        "oov_words": oov,
        "oov_share": oov / len(words) if words else 0.0,
        "max_word_ms": max((e - s for s, e in words), default=0),
        "max_phone_ms": max((e - s for s, e, _ in phones), default=0),
        # `spn` swallows pauses, so the rule on phone length trips on every long OOV word; this shows how often.
        "max_phone_ms_without_spn": max((e - s for s, e, t in phones if t != _OOV_PHONE), default=0),
        "first_word_ms": words[0][0] if words else None,
        "rate": len(phones) / speech_s if speech_s > 0 else None,  # phones per second of speech
    }
    return Timing(clip_id, "word", words, [], metrics | measured, provenance)


# ---------------------------------------------------------------------------------------------------- drop rules


class DropReason(StrEnum):
    """Why a clip has no row in a words table: the `reason` column of the drop tables and the keys of the manifests'
    `dropped` counts. A reason is its own text, so a table and a manifest read the same as they were written.
    """

    # Dropped before MFA runs (`BEFORE_MFA`); a clip MFA gave no alignment is the failure the quality bar judges.
    NO_TRANSCRIPT = "no_transcript"
    DECODE_FAILED = "decode_failed"
    NUMERAL = "numeral"
    NO_ALIGNMENT = "no_alignment"
    # The fixed rules (`FIXED_RULES`), then the fitted ones.
    NEEDS_WIDER_BEAM = "needs_wider_beam"
    WORD_TOO_LONG = "word_too_long"
    PHONE_TOO_LONG = "phone_too_long"
    LOW_COVERAGE = "low_coverage"
    STARTS_TOO_EARLY = "starts_too_early"
    RATE_OUTLIER = "rate_outlier"
    LOW_LOGLIK = "low_loglik"


class Drop(NamedTuple):
    clip_id: str
    reason: DropReason
    metrics: dict | None


@dataclasses.dataclass(frozen=True)
class DropRules:
    """ADR 0025's drop rules for one language and source. The thresholds that depend on data (the log-likelihood
    floor and the speaking rate's median and spread) are fitted once, on the calibration batch, and then saved and
    loaded; `calibration` says which clips they came from.
    """

    source: str
    loglik_floor: float | None
    rate_median: float | None
    rate_mad: float | None  # raw, not scaled
    mad_scale: float = MAD_SCALE
    calibration: dict | None = None

    @classmethod
    def fit(cls, timings: Iterable[Timing], source: str = "", calibration: dict | None = None) -> "DropRules":
        metrics = [t.metrics or {} for t in timings]
        logliks = [m["loglik"] for m in metrics if m.get("loglik") is not None]
        rates = np.array([m["rate"] for m in metrics if m.get("rate") is not None])
        median = float(np.median(rates)) if rates.size else None
        return cls(
            source,
            float(np.quantile(logliks, LOGLIK_QUANTILE)) if logliks else None,
            median,
            float(np.median(np.abs(rates - median))) if median is not None else None,
            calibration=calibration,
        )

    def apply(self, timing: Timing) -> DropReason | None:
        """The reason to drop the clip, or None. A rule whose threshold could not be fitted is skipped."""
        m = timing.metrics or {}
        if m.get("retried"):
            return DropReason.NEEDS_WIDER_BEAM
        words = apply_gap_rule(timing.speech_ms, 0)
        if max((e - s for s, e in timing.speech_ms), default=0) > MAX_WORD_MS:
            return DropReason.WORD_TOO_LONG
        if m.get("max_phone_ms", 0) > MAX_PHONE_MS:
            return DropReason.PHONE_TOO_LONG
        if speech_ratio(words, m["duration_ms"]) < MIN_COVERAGE:
            return DropReason.LOW_COVERAGE
        if self.source not in EXEMPT_FROM_ONSET and timing.speech_ms and timing.speech_ms[0][0] < MIN_ONSET_MS:
            return DropReason.STARTS_TOO_EARLY
        rate = m.get("rate")
        # A spread of 0 (one clip, or equal rates) switches the rule off.
        spread = RATE_MADS * self.mad_scale * (self.rate_mad or 0.0)
        if (
            self.source not in EXEMPT_FROM_RATE
            and rate is not None
            and spread
            and abs(rate - (self.rate_median or 0.0)) > spread
        ):
            return DropReason.RATE_OUTLIER
        if self.loglik_floor is not None and m.get("loglik") is not None and m["loglik"] < self.loglik_floor:
            return DropReason.LOW_LOGLIK
        return None

    def save(self, path: Path) -> None:
        _write_atomically(path, json.dumps(dataclasses.asdict(self), sort_keys=True) + "\n")

    @classmethod
    def load(cls, path: Path) -> "DropRules":
        return cls(**json.loads(path.read_text()))


# ---------------------------------------------------------------------------------------------------- batches, cap


def _by_rank(clips: Iterable[Clip]) -> list[Clip]:
    return sorted(clips, key=lambda c: (rank(c.clip_id), c.clip_id))


def make_batches(clips: Iterable[Clip], batch_hours: float) -> Iterator[list[Clip]]:
    """Batches of about `batch_hours`: speakers in the order of their lowest-ranked clip, each speaker whole in one
    batch even if that exceeds the target. A clip without a speaker is a unit of its own.
    """
    units: dict[tuple[str, str], list[Clip]] = defaultdict(list)
    for c in clips:
        units[("s", c.speaker) if c.speaker is not None else ("c", c.clip_id)].append(c)
    ordered = sorted((_by_rank(u) for u in units.values()), key=lambda u: (rank(u[0].clip_id), u[0].clip_id))
    batch: list[Clip] = []
    seconds = 0.0
    for unit in ordered:
        size = sum(c.duration_s for c in unit)
        if batch and seconds + size > batch_hours * 3600:
            yield batch
            batch, seconds = [], 0.0
        batch += unit
        seconds += size
    if batch:
        yield batch


def _leading(clips: list[Clip], budget_s: float) -> int:
    """How many leading clips fit in `budget_s` together; the first that would exceed it ends the count, even if a
    smaller one follows (the rule of `apply_cap_rank`).
    """
    total = 0.0
    for i, c in enumerate(clips):
        total += c.duration_s
        if total > budget_s:
            return i
    return len(clips)


def calibration_clips(clips: Iterable[Clip]) -> list[Clip]:
    """The calibration batch: clips in rank order, at most `CALIBRATION_PER_SPEAKER` per speaker, stopping at
    `CALIBRATION_MAX_CLIPS`. A clip without a speaker counts as a speaker of its own. Because the first speakers in
    rank order are the most prolific, a batch of whole speakers would be one voice; this one is many.
    """
    taken: Counter[str] = Counter()
    chosen: list[Clip] = []
    for c in _by_rank(clips):
        if c.speaker is not None:
            if taken[c.speaker] >= CALIBRATION_PER_SPEAKER:
                continue
            taken[c.speaker] += 1
        chosen.append(c)
        if len(chosen) >= CALIBRATION_MAX_CLIPS:
            break
    return chosen


class _Walk:
    """The cap walk of one speaker: clips in rank order and the seconds of surviving audio still allowed."""

    def __init__(self, clips: Iterable[Clip], hours: float):
        self.pending = _by_rank(clips)
        self.left_s = hours * 3600

    def next_chunk(self) -> list[Clip]:
        """The next clips to align: as many as fit if every one survived. Empty once the cap leaves no room."""
        n = _leading(self.pending, self.left_s)
        chunk, self.pending = self.pending[:n], self.pending[n:] if n else []
        return chunk

    def survived(self, clip: Clip) -> None:
        self.left_s -= clip.duration_s


def _walk(
    walks: list[_Walk],
    align_batch: Callable[[list[Clip]], list[Timing]],
    judge: Callable[[list[Timing]], list[DropReason | None]],
    dropped: list[Drop],
) -> Iterator[Timing]:
    """Rounds over several speakers, one `align_batch` call per round. A round takes from each speaker the clips that
    fit its remaining budget if all survive; drops leave room, and the next round refills it from the rank order.
    """
    while True:
        owner: dict[str, tuple[_Walk, Clip]] = {}
        chunk: list[Clip] = []
        for w in walks:
            for c in w.next_chunk():
                owner[c.clip_id] = (w, c)
                chunk.append(c)
        if not chunk:
            return
        timings = align_batch(chunk)
        for timing, reason in zip(timings, judge(timings), strict=True):
            if reason is None:
                owner[timing.clip_id][0].survived(owner[timing.clip_id][1])
                yield timing
            else:
                dropped.append(Drop(timing.clip_id, reason, timing.metrics))


# ---------------------------------------------------------------------------------------------------- one MFA run


_CSV_FLOATS = {
    "loglik": "overall_log_likelihood",
    "speech_loglik": "speech_log_likelihood",
    "phone_duration_deviation": "phone_duration_deviation",
    "snr": "snr",
    "intensity_deviation": "intensity_deviation",
}


def _analysis(path: Path) -> dict[str, dict]:
    """`alignment_analysis.csv` by file stem. A clip MFA could not align has a row of blank cells."""
    with path.open(newline="", encoding="utf-8") as f:
        return {row["file"]: row for row in csv.DictReader(f)}


def _metrics_of(row: dict, duration_ms: int, retried: bool) -> dict:
    metrics = {k: float(row[col]) if row[col] else None for k, col in _CSV_FLOATS.items()}
    short = row["max_running_short_interval"]
    return metrics | {
        "max_running_short_interval": int(float(short)) if short else None,
        "duration_ms": duration_ms,
        "retried": retried,
    }


_KALPY_START = re.compile(r" - DEBUG - Aligning with (?!model: )")


def _retried(mfa_root: Path, corpus: str) -> set[str]:
    """File stems that MFA aligned only with its retry beam, in the pass whose alignment is written. kalpy logs
    `Retried <speaker id>-<utterance id>` at debug level in the per-job alignment logs; the database maps those ids
    to file names. The final pass is the speaker-adapted one (`align.<job>.fmllr.log`) when it ran, else the single
    pass (`align.<job>.log`).

    Anything unexpected is an error, because a clip not checked would pass the beam rule: no database or logs, or
    a log without kalpy's start message (`Aligning with <path>`; MFA's own `Aligning with model: <path>` in the same
    file does not count), which would mean a reworded log and no `Retried` ever.
    """
    log_dir = mfa_root / corpus / "alignment/log"
    db, logs = (
        mfa_root / corpus / f"{corpus}.db",
        sorted(log_dir.glob("align.*.fmllr.log")) or sorted(log_dir.glob("align.*.log")),
    )
    if not (db.is_file() and logs):
        raise MfaFailedError(
            f"MFA left no database or alignment logs under {mfa_root / corpus}: cannot tell retried clips"
        )
    texts = [log_file.read_text() for log_file in logs]
    if missing := [f.name for f, t in zip(logs, texts, strict=True) if not _KALPY_START.search(t)]:
        raise MfaFailedError(f"{missing} lack kalpy's 'Aligning with' message: its log changed, retries cannot be read")
    with closing(sqlite3.connect(db)) as con:
        names = dict(
            con.execute("SELECT u.speaker_id || '-' || u.id, f.name FROM utterance u JOIN file f ON f.id = u.file_id")
        )
    ids = {m for text in texts for m in re.findall(r"^.* - DEBUG - Retried (\S+)$", text, re.M)}
    if unknown := ids - names.keys():
        raise MfaFailedError(f"MFA retried utterances {sorted(unknown)} that its database does not know")
    return {names[i] for i in ids}


# What this run spent in `mfa align` alone, which is what the spec's throughput gate measures; reset by `run_align`.
# The next batch decodes beside it (`_ReadAhead`), so the wall time includes what that takes from MFA's CPUs.
_CLOCK = {"wall_s": 0.0, "audio_hours": 0.0}
# Each call on its own, because a call costs a fixed start plus a time per audio hour, and only calls of different
# sizes tell the two apart.
_CALLS: list[dict[str, float]] = []


def _machine() -> dict[str, str]:
    """Host and CPU model, so a throughput figure says which machine it is for."""
    cpu = platform.processor()
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8")
        cpu = next(
            (line.split(":", 1)[1].strip() for line in cpuinfo.splitlines() if line.startswith("model name")), cpu
        )
    except OSError:
        done = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        cpu = done.stdout.strip() or cpu
    return {"host": socket.gethostname(), "cpu": cpu}


def timing_path(cfg: BuildConfig, source: str) -> Path:
    return work_dir(cfg) / "words" / source / "align-timing.json"


def _record_timing(cfg: BuildConfig, source: str) -> None:
    """Append this run of one source to its `align-timing.json`: its `mfa align` time and audio hours in total and
    per call, and the machine. A run that sent nothing records nothing.
    """
    if not _CLOCK["audio_hours"]:
        return
    path = timing_path(cfg, source)
    runs = json.loads(path.read_text())["runs"] if path.is_file() else []
    runs.append(dict(_CLOCK) | {"calls": list(_CALLS), "machine": _machine()})
    _write_atomically(path, json.dumps({"runs": runs}, sort_keys=True) + "\n")


def _without_macos_entries(acoustic: Path, into: Path) -> Path:
    """`acoustic`, or when it has `__MACOSX/` entries a copy of it in `into` without them. MFA unpacks a zip and looks
    for the model files in its top-level folder only when there is exactly one, so a second folder, which a zip made
    on macOS carries (`kab_vxc_acoustic20`), makes it fail with `Could not find final.mdl`. The copy keeps the file
    name, which MFA names its extracted folder after, and the placed file, which the models' hash describes, is
    never edited.
    """
    with zipfile.ZipFile(acoustic) as source:
        items = [i for i in source.infolist() if not i.filename.startswith("__MACOSX/")]
        if len(items) == len(source.infolist()):
            return acoustic
        into.mkdir(parents=True, exist_ok=True)
        copy = into / acoustic.name
        with zipfile.ZipFile(copy, "w") as out:
            for item in items:
                out.writestr(item, source.read(item), compress_type=zipfile.ZIP_STORED)
    return copy


def _run_mfa(tools: Tools, models: Models, corpus: Path, out: Path, mfa_root: Path) -> None:
    acoustic = _without_macos_entries(models.acoustic, mfa_root)
    # MFA's default TextGrid cleanup drops the silence-typed phones and the silence words, then pairs the two tiers of a
    # file by position. A model that types `spn` as silence (a position-dependent model without a `phone_mapping`; see
    # docs/project/notes/forced-alignment.md for the models) leaves a file whose words are all out of vocabulary with a
    # word and no phone, and every later file of the run gets the words of its neighbour (MFA 3.4.3, `portuguese_mfa`
    # 2.0.0a, 2026-11-14): the export stops at a kalpy assertion, or exits 0 with a truncated export.
    args = ["align", "--clean", "-v", str(corpus), str(models.dictionary), str(acoustic), str(out)]
    args += ["--no_textgrid_cleanup"]
    if models.g2p is not None:
        args += ["--g2p_model_path", str(models.g2p)]
    _mfa(tools, mfa_root, *args)


def _decode_to_wav(clip: Clip, path: Path) -> int:
    """Decode `clip` into a 16 kHz PCM_16 WAV at `path` and return its sample count; `DecodeError` if it is damaged.
    A source file that is missing or cannot be opened raises its `OSError`: that is the input, not the clip.
    """
    n = round(clip.duration_s * 16000)
    source = data_dir() / clip.path
    try:
        audio = decode_16k(str(source), clip.offset_s, clip.duration_s)
    except DecodeError:
        with source.open("rb"):  # opened only after a failure, so a healthy clip costs the share no extra open
            pass
        raise
    if abs(len(audio) - n) > SAMPLES_PER_FRAME:  # the check `construct` makes, so its labels would drift
        raise DecodeError(f"{clip.path}: decoded {len(audio)} samples for {n}")
    sf.write(path, audio, 16000, subtype="PCM_16")
    return len(audio)


class _Staged(NamedTuple):
    """A round decoded into an MFA corpus and waiting for its MFA run; `tmp` owns the folder."""

    tmp: tempfile.TemporaryDirectory[str]
    sent: dict[str, tuple[Clip, int]]  # file stem to the clip and its sample count
    drops: list[Drop]  # the clips that got no file, in clip order


def _check_decode_failures(drops: Iterable[Drop], clips: int) -> None:
    """Raise `DecodeFailuresError` when more of `clips` are `decode_failed` than `MAX_DECODE_FAILED` or
    `MAX_DECODE_FAILED_SHARE` of them, whichever is more.
    """
    failed = [d for d in drops if d.reason == DropReason.DECODE_FAILED]
    if len(failed) > max(MAX_DECODE_FAILED, MAX_DECODE_FAILED_SHARE * clips):
        first = "; ".join(f"{d.clip_id}: {d.metrics['error'] if d.metrics else ''}" for d in failed[:3])
        raise DecodeFailuresError(
            f"{len(failed)} of {clips} clips did not decode, more than max({MAX_DECODE_FAILED}, "
            f"{MAX_DECODE_FAILED_SHARE:.0%}): the input looks unreadable, so no table is written; first: {first}"
        )


def _decode_round(
    clips: list[Clip], language: str, stop: threading.Event | None = None, into: Path | None = None
) -> _Staged:
    """The decode half of `_align_round`: the clips decode in parallel into a staging folder; the speaker folders, the
    file names and the drops are then settled one clip at a time in clip order, so they do not depend on which decode
    finishes first. With `stop` set the decode ends between two clips with `CancelledError`. A source file that is
    missing or cannot be opened, or more `decode_failed` clips than `_check_decode_failures` allows, stops the round.
    A failure of any kind removes the folder, which is made in `into` (default: the system's temporary directory).
    """
    tmp = tempfile.TemporaryDirectory(prefix="openvad-align-", dir=into)
    try:
        corpus = Path(tmp.name) / "corpus"
        staging = Path(tmp.name) / "decoded"  # outside `corpus`, which MFA reads whole
        staging.mkdir()
        drops: list[Drop] = []
        sent: dict[str, tuple[Clip, int]] = {}
        speakers: dict[tuple[bool, str], str] = {}
        numerals = [has_numeral(clip.transcript or "") for clip in clips]
        texts = [
            None if numeral else prepare_transcript(clip.transcript or "", language)
            for clip, numeral in zip(clips, numerals, strict=True)
        ]
        with ThreadPoolExecutor(DECODE_WORKERS) as pool:
            decodes = {
                i: pool.submit(_decode_to_wav, clip, staging / f"u{i:07d}.wav")
                for i, (clip, text) in enumerate(zip(clips, texts, strict=True))
                if text is not None
            }
            try:
                for i, (clip, text) in enumerate(zip(clips, texts, strict=True)):
                    if stop is not None and stop.is_set():
                        raise CancelledError
                    if text is None:
                        drops.append(
                            Drop(clip.clip_id, DropReason.NUMERAL if numerals[i] else DropReason.NO_TRANSCRIPT, None)
                        )
                        continue
                    try:
                        n_samples = decodes[i].result()
                    except DecodeError as e:
                        log.warning("%s: %s", clip.clip_id, e)
                        # The drop tables are published: the error names the file relative to the data root.
                        error = str(e).replace(f"{data_dir()}{os.sep}", "")
                        drops.append(Drop(clip.clip_id, DropReason.DECODE_FAILED, {"error": error}))
                        continue
                    stem = f"u{i:07d}"
                    # A clip without a speaker is a speaker of its own, so fMLLR never adapts across unrelated voices.
                    key = (clip.speaker is None, clip.clip_id if clip.speaker is None else clip.speaker)
                    folder = corpus / speakers.setdefault(key, f"s{len(speakers)}")
                    folder.mkdir(parents=True, exist_ok=True)
                    os.replace(staging / f"{stem}.wav", folder / f"{stem}.wav")
                    (folder / f"{stem}.lab").write_text(text + "\n", encoding="utf-8")
                    sent[stem] = (clip, n_samples)
            finally:
                for decode in decodes.values():
                    decode.cancel()  # a failure at one clip stops the decodes still queued behind it
        _check_decode_failures(drops, len(clips))
    except BaseException:
        tmp.cleanup()
        raise
    return _Staged(tmp, sent, drops)


class _ReadAhead:
    """The decode of the round after the current one, in a thread while MFA aligns the current one, so that a batch's
    decode hides behind its predecessor's MFA run. At most one round is read ahead, so at most two are on disk.

    The caller sets `next`, the clips to read ahead; `start` begins on them once the current round's own decode is
    done, and does nothing while a round is already read ahead. `take` gives a round over only if its clips are exactly
    the ones read ahead and decodes it in place otherwise (a refill round, or a prediction that missed), so the result
    is the same either way. A failure of the read-ahead surfaces in `take`, when its round is due, as it would
    without the read-ahead. `close` stops it, waits for the thread and removes a round nobody took.
    """

    def __init__(self, language: str):
        self.next: list[Clip] | None = None
        self._language = language
        self._pool = ThreadPoolExecutor(1)
        self._stop = threading.Event()
        self._pending: tuple[list[Clip], Future[_Staged]] | None = None

    def start(self) -> None:
        if self._pending is None and self.next:
            self._pending = (self.next, self._pool.submit(_decode_round, self.next, self._language, self._stop))

    def take(self, clips: list[Clip]) -> _Staged:
        if self._pending is None or self._pending[0] != clips:
            return _decode_round(clips, self._language)
        while True:  # short waits: with polars imported, a SIGINT does not interrupt one long `result()`
            try:
                staged = self._pending[1].result(timeout=0.5)
                break
            except TimeoutError:
                pass
        self._pending = None  # only now, so that an interrupt while waiting leaves the round for `close`
        return staged

    def close(self) -> None:
        self._stop.set()
        self._pool.shutdown(wait=True)
        if self._pending is not None:
            with suppress(Exception):  # a failed read-ahead removed its own folder
                self._pending[1].result().tmp.cleanup()
            self._pending = None


def _align_round(
    clips: list[Clip],
    language: str,
    tools: Tools,
    models: Models,
    provenance: str,
    ahead: _ReadAhead | None = None,
) -> tuple[list[Timing], list[Drop]]:
    """One MFA run on `clips`. Every clip ends as one timing or one drop, or the run fails.

    A clip without a usable transcript, with a numeral in it (`numeral`, owner, 2026-11-13: MFA labels each digit word
    `<unk>`, one `spn` phone as long as the spoken number, so the labels would be guesses) or that does not decode is
    dropped before MFA starts, because one corrupt file aborts a whole MFA run. A clip with a blank analysis row, or one
    MFA returns neither a TextGrid nor an analysis row for, is `no_alignment` although MFA exits 0. A clip with an
    analysis log-likelihood and no TextGrid fails the run: only an export that stopped early leaves that.

    The decode is `_decode_round`, taken from `ahead` when the previous round read it ahead; as MFA starts, `ahead`
    begins on the next round.
    """
    staged = _decode_round(clips, language) if ahead is None else ahead.take(clips)
    with staged.tmp as tmp:
        corpus, out, mfa_root = Path(tmp) / "corpus", Path(tmp) / "out", Path(tmp) / "mfa"
        drops, sent = staged.drops, staged.sent
        timings: list[Timing] = []
        if sent:
            if ahead is not None:
                ahead.start()
            started = time.monotonic()
            _run_mfa(tools, models, corpus, out, mfa_root)
            call = {
                "wall_s": time.monotonic() - started,
                "audio_hours": sum(n for _, n in sent.values()) / 16000 / 3600,
            }
            _CALLS.append(call)
            _CLOCK["wall_s"] += call["wall_s"]
            _CLOCK["audio_hours"] += call["audio_hours"]
            csv_path = out / "alignment_analysis.csv"
            if not csv_path.is_file():  # exit 0 and no analysis: nothing aligned, and every clip is reconciled below
                log.warning("MFA wrote no alignment_analysis.csv: every clip of this run is no_alignment")
            analysis = _analysis(csv_path) if csv_path.is_file() else {}
            textgrids = {p.stem: p for p in out.rglob("*.TextGrid")}
            if extra := (textgrids.keys() | analysis.keys()) - sent.keys():
                raise MfaFailedError(f"MFA returned results for files it was not given: {sorted(extra)[:5]}")
            if lost := sorted(s for s, row in analysis.items() if row["overall_log_likelihood"] and s not in textgrids):
                ids = sorted(sent[s][0].clip_id for s in lost)[:5]
                raise MfaFailedError(
                    f"MFA analysed {len(lost)} clips and wrote no TextGrid for them (an export that stopped early, "
                    f"whose other TextGrids can carry the words of a neighbour): {ids}"
                )
            retried = _retried(mfa_root, "corpus")
            for stem, (clip, n_samples) in sent.items():
                row = analysis.get(stem)
                if stem not in textgrids or row is None or not row["overall_log_likelihood"]:
                    drops.append(Drop(clip.clip_id, DropReason.NO_ALIGNMENT, None))
                    continue
                metrics = _metrics_of(row, round(n_samples / 16), stem in retried)
                timing = read_alignment(textgrids[stem], metrics, provenance)
                timings.append(dataclasses.replace(timing, clip_id=clip.clip_id))
    accounted = [t.clip_id for t in timings] + [d.clip_id for d in drops]
    if sorted(accounted) != sorted(c.clip_id for c in clips):
        raise MfaFailedError(f"{len(clips)} clips went in but {len(accounted)} came out as a row or a drop")
    return timings, drops


# ---------------------------------------------------------------------------------------------------- the stage


def _write_atomically(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, text)


def _interval_rows(intervals: list[tuple[int, int]]) -> list[dict]:
    return [{"start": s, "end": e} for s, e in intervals]


def _table(timings: list[Timing]) -> pl.LazyFrame:
    rows = [
        {
            "clip_id": t.clip_id,
            "kind": t.kind,
            "speech_ms": _interval_rows(t.speech_ms),
            "mask_ms": _interval_rows(t.mask_ms),
            "metrics": json.dumps(t.metrics, sort_keys=True),
            "provenance": t.provenance,
        }
        for t in sorted(timings, key=lambda t: t.clip_id)
    ]
    return pl.DataFrame(rows, schema=WORDS_SCHEMA).lazy()


def _drop_table(source: str, language: str, batch: str, drops: list[Drop]) -> pl.LazyFrame:
    rows = [
        {
            "clip_id": d.clip_id,
            "source": source,
            "language": language,
            "batch": batch,
            "reason": d.reason,
            "metrics": None if d.metrics is None else json.dumps(d.metrics, sort_keys=True),
        }
        for d in sorted(drops, key=lambda d: d.clip_id)
    ]
    return pl.DataFrame(rows, schema=DROPPED_SCHEMA).lazy()


def _read_tables(
    paths: list[Path], schema: dict, columns: list[str] | None = None, where: pl.Expr | None = None
) -> pl.DataFrame:
    frames = asyncio.run(read_parquets(paths, columns, where)) if paths else []
    return pl.concat(frames) if frames else pl.DataFrame(schema=schema).select(columns or list(schema))


def _dropped_files(base: Path, source: str = "*") -> list[Path]:
    """The drop tables of finished batches, of one source or of every source. They live inside each language's words
    folder, so deleting that folder to start over deletes its drops too; one whose words table is missing belongs
    to a batch a kill cut short.
    """
    return sorted(
        p for p in (base / "words").glob(f"{source}/*/dropped/*.parquet") if (p.parent.parent / p.name).is_file()
    )


def _build_dropped(base: Path, source: str) -> pl.DataFrame:
    """`words/<source>/dropped.parquet`, the union of the source's per-batch drop tables, written atomically."""
    frame = _read_tables(_dropped_files(base, source), DROPPED_SCHEMA)
    out = base / "words" / source
    out.mkdir(parents=True, exist_ok=True)
    asyncio.run(write_parquet({out / "dropped.parquet": frame.sort("source", "language", "batch", "clip_id").lazy()}))
    return frame


def _index_path(base: Path, source: str) -> Path:
    path = base / "index" / f"{source}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist: run the index stage first")
    return path


def _index_languages(base: Path, source: str) -> set[str]:
    """The languages of a source's index, from its `language` column alone."""
    return set(asyncio.run(read_parquet(_index_path(base, source), ["language"]))["language"].unique())


def _read_index(
    base: Path, source: str, language: str | None = None, *, clip_ids: Collection[str] | None = None
) -> list[Clip]:
    """The clips of a source's index, in file order; of one language if `language` is given, so that align holds one
    language's clips at a time, and only those with a `clip_id` in `clip_ids` if given. A value that repeats from clip
    to clip is one `str` in memory, not one per clip: the 13M Common Voice clips held 12 GiB otherwise.
    """
    where = None if language is None else pl.col("language") == language
    if clip_ids is not None:
        listed = pl.col("clip_id").is_in(list(clip_ids))
        where = listed if where is None else where & listed
    frame = asyncio.run(
        read_parquet(_index_path(base, source), [f.name for f in dataclasses.fields(Clip)], where=where)
    )
    shared: dict[str, str] = {}
    clips = []
    for row in frame.iter_rows(named=True):
        for key in ("source", "language", "speaker", "split", "licence"):
            if row[key] is not None:
                row[key] = shared.setdefault(row[key], row[key])
        clips.append(Clip(**row))
    return clips


def _index_counts(clips: list[Clip]) -> dict[str, int]:
    """What the manifest says of a language's index clips, counted while they are in memory."""
    return {
        "index_clips": len(clips),
        "reserved_not_aligned": sum(c.reserved for c in clips),
        "no_transcript_not_aligned": sum(not c.reserved and c.transcript is None for c in clips),
        "taken": sum(_is_aligned(c) for c in clips),
    }


def _digest(clip_ids: Iterable[str]) -> str:
    return hashlib.blake2b("\0".join(clip_ids).encode(), digest_size=16).hexdigest()


def _align_batch(
    batch: list[Clip],
    full: dict[str | None, list[Clip]],
    name: str,
    source: str,
    language: str,
    words_dir: Path,
    rules: DropRules,
    run: Callable[[list[Clip]], tuple[list[Timing], list[Drop]]],
) -> None:
    """Align one batch to its two tables with the frozen `rules`. The words table is written last, so its existence
    means the batch is finished.
    """
    unaligned: list[Drop] = []
    sent = 0

    def align(chunk: list[Clip]) -> list[Timing]:
        nonlocal sent
        timings, drops = run(chunk)
        unaligned.extend(drops)
        sent += len(chunk)
        return timings

    walks = [_Walk(clips, hours) for clips, hours in _walks_of(batch, full)]
    ruled: list[Drop] = []
    kept = list(_walk(walks, align, lambda ts: [rules.apply(t) for t in ts], ruled))
    _check_decode_failures(unaligned, sent)  # each round passed, but refill rounds can add up over the limit
    drops = unaligned + ruled
    (words_dir / "dropped").mkdir(parents=True, exist_ok=True)
    asyncio.run(
        write_parquet(
            {
                words_dir / "dropped" / f"{name}.parquet": _drop_table(source, language, name, drops),
                words_dir / f"{name}.parquet": _table(kept),
            }
        )
    )
    log.info("%s/%s batch %s: %d clips, %d kept, %d dropped", source, language, name, len(batch), len(kept), len(drops))


def _first_chunk(batch: list[Clip], full: dict[str | None, list[Clip]]) -> list[Clip]:
    """The clips `_walk` takes in its first round over `batch`, in the order it takes them: speakers first, then the
    loose clips, which is not the order of the batch. This is what `_align_batch` sends to `run` first.
    """
    return [c for clips, hours in _walks_of(batch, full) for c in _Walk(clips, hours).next_chunk()]


def _walks_of(batch: list[Clip], full: dict[str | None, list[Clip]]) -> list[tuple[list[Clip], float]]:
    """The clips and cap of each walk in a batch: a speaker's whole list (the walk takes what fits, refills included),
    and the batch's own clips without a speaker, which are not capped.
    """
    speakers = dict.fromkeys(c.speaker for c in batch if c.speaker is not None)
    walks = [(full[speaker], ALIGN_SPEAKER_CAP_HOURS) for speaker in speakers]
    if loose := [c for c in batch if c.speaker is None]:
        walks.append((loose, float("inf")))
    return walks


def _calibrate(
    source: str,
    language: str,
    clips: list[Clip],
    words_dir: Path,
    run: Callable[[list[Clip]], tuple[list[Timing], list[Drop]]],
) -> DropRules | None:
    """The frozen drop rules of a language and source: loaded if a calibration batch was run before, else fitted on
    one MFA run of `clips`, whose alignments are discarded. Only calibration clips that pass the fixed rules (beam,
    word and phone length, coverage, onset) are fitted on and counted: thresholds describe acceptable alignments,
    and a clip the fixed rules drop would lower the log-likelihood floor. With fewer than `MIN_CALIBRATION_CLIPS`
    of those the language is not aligned (None), and that outcome is saved too, so a re-run reproduces it.
    """
    rules_path, outcome_path = words_dir / "rules.json", words_dir / "calibration.json"
    if rules_path.is_file():
        return DropRules.load(rules_path)
    if outcome_path.is_file():
        return None
    timings, drops = run(clips)
    fixed = DropRules(source, None, None, None)  # with nothing fitted, `apply` runs the fixed rules only
    verdicts = [(t, fixed.apply(t)) for t in timings]
    passing = [t for t, reason in verdicts if reason is None]
    enough = len(passing) >= MIN_CALIBRATION_CLIPS
    info = {
        "outcome": "fitted" if enough else "too_few_to_calibrate",
        "clips": len(clips),
        # What MFA got: the clips it aligned or failed, not those dropped before it (no transcript, damaged, numeral).
        "sent": len(timings) + sum(d.reason == DropReason.NO_ALIGNMENT for d in drops),
        "numeral": sum(d.reason == DropReason.NUMERAL for d in drops),
        "decode_failed": sum(d.reason == DropReason.DECODE_FAILED for d in drops),
        "speakers": len({c.speaker if c.speaker is not None else c.clip_id for c in clips}),
        "aligned": len(timings),
        "passing_fixed_rules": len(passing),
        "fixed_rule_drops": dict(sorted(Counter(reason for _, reason in verdicts if reason).items())),
        "rank_cut": rank(clips[-1].clip_id) if clips else None,
        "digest": _digest(c.clip_id for c in clips),
        "per_speaker": CALIBRATION_PER_SPEAKER,
        "max_clips": CALIBRATION_MAX_CLIPS,
        "min_aligned": MIN_CALIBRATION_CLIPS,
    }
    if not enough:
        log.warning(
            "%s/%s: %d of %d calibration clips aligned and passed the fixed rules, not enough: not aligning",
            source,
            language,
            len(passing),
            len(clips),
        )
        _write_atomically(outcome_path, json.dumps(info, sort_keys=True) + "\n")
        return None
    rules = DropRules.fit(passing, source, info)
    rules.save(rules_path)
    return rules


def _is_aligned(clip: Clip) -> bool:
    return not clip.reserved and clip.transcript is not None


def _nfc_keys(text: str) -> str:
    """The dictionary `text` with the key of each line composed to NFC, as `prepare_transcript` composes the words,
    and every other character as it was, so an NFC lexicon (Dutch, Kinyarwanda, Catalan) comes back byte for byte.
    `italian.dict` stores its accented keys decomposed. MFA NFKC-folds a key when it reads a dictionary
    (`utils.parse_dictionary_file`, MFA 3.4.4), so the decomposed line is not kept beside the composed one.
    """
    lines = []
    for line in text.splitlines(keepends=True):
        key = line.split(maxsplit=1)[0] if line.strip() else ""
        lines.append(unicodedata.normalize("NFC", key) + line[len(key) :] if key and line.startswith(key) else line)
    return "".join(lines)


def lexicon_words(clips: Iterable[Clip], language: str) -> list[str]:
    """The words of `clips` a lexicon needs, sorted: as `prepare_transcript` sends them, lower-cased as MFA folds them,
    and without `<unk>`. Alignment (`_with_lexicon`) and model training (`train_model`) both build a lexicon from it.
    """
    return sorted(
        {
            w.lower()
            for c in clips
            for w in (prepare_transcript(c.transcript or "", language) or "").split()
            if w != "<unk>"
        }
    )


def _with_lexicon(models: Models, clips: Iterable[Clip], language: str, words_dir: Path) -> tuple[Models, str]:
    """`models` with a rule-based lexicon (`lexicon.build_lexicon`) built from the words of every clip given, as
    `prepare_transcript` sends them and lower-cased as MFA folds them, and limited to the model's phone inventory. A
    word with a hyphen or an apostrophe keeps that spelling: MFA looks a whole word up before it splits it at those
    marks, and its pronunciation drops them. For an acoustic model without a dictionary the lexicon is the whole
    dictionary. For one with a shipped dictionary (a row with both a dictionary and an Epitran code) the lexicon
    holds only the words the dictionary lacks and is appended to it, so every shipped line stays as shipped. It is
    written beside the words tables, since it is made from the transcripts (ADR 0024), and the same clips give the
    same file, so a resumed run sees the same provenance. Returns the models and the file's text; the caller writes
    it only once the run's state is accepted, so a refused run never changes the file the state's hash describes.
    """
    words = lexicon_words(clips, language)
    shipped = _nfc_keys(models.dictionary.read_text(encoding="utf-8")) if models.dictionary is not None else ""
    known = {line.split(maxsplit=1)[0].lower() for line in shipped.splitlines() if line.strip()}
    left_out: list[str] = []
    phones = lexicon.model_phones(models.acoustic)
    entries = lexicon.build_lexicon([w for w in words if w not in known], language, phones, left_out=left_out)
    text = shipped if not shipped or shipped.endswith("\n") else shipped + "\n"
    text += "".join(f"{w}\t{p}\n" for w, p in sorted(entries.items()))
    built = {
        "name": f"epitran:{lexicon.EPITRAN_CODES[language]}",
        "release": lexicon.epitran_release(),
        "words": len(entries),
        "left_out": len(left_out),
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    info = {**built, "version": None} if models.dictionary is None else {**models.info["dictionary"], "epitran": built}
    return models._replace(dictionary=words_dir / "lexicon.dict", info=models.info | {"dictionary": info}), text


def speaker_groups(clips: Iterable[Clip]) -> dict[str | None, list[Clip]]:
    """The clips of one language that `align` considers, per speaker in rank order: not reserved, with a transcript."""
    by_speaker: dict[str | None, list[Clip]] = defaultdict(list)
    for c in clips:
        if _is_aligned(c):
            by_speaker[c.speaker].append(c)
    return {speaker: _by_rank(group) for speaker, group in by_speaker.items()}


def first_round(full: dict[str | None, list[Clip]]) -> list[Clip]:
    """The clips `align` sends in its first round: each speaker's leading clips within `ALIGN_SPEAKER_CAP_HOURS`. A clip
    without a speaker is not capped.
    """
    return [
        c
        for speaker, group in full.items()
        for c in (group if speaker is None else group[: _leading(group, ALIGN_SPEAKER_CAP_HOURS * 3600)])
    ]


def _align_language(
    cfg: BuildConfig,
    source: str,
    language: str,
    clips: list[Clip],
    tools: Tools,
    models: Models,
) -> Models:
    """Align one language of one source; returns the models it used, with the lexicon if it built one.

    `words/<source>/<language>/state.json` holds `provenance` (the MFA version and commit, and each model), the batch
    and calibration digests and the batch size, and a run whose state differs raises
    `StateMismatchError`. The one exception is a change of MFA version or commit alone (the same batches, models and
    calibration): the run resumes, `provenance` stays as the first run wrote it, and the state gains
    `mfa_switches`, a list of `{"version", "commit", "first_batch", "rules_frozen"}`, one entry per change, where
    `first_batch` is the index of the first batch not yet finished, the first one the new MFA aligns, and
    `rules_frozen` tells whether `rules.json` existed then, so that the earlier version fitted the drop thresholds
    (the only way to tell when `first_batch` is 0). The batches before it keep the version of the earlier entry, or
    of `provenance` for the first. A run on the version of the last entry changes
    nothing, and nor does a change in a directory with every batch finished, which has nothing left to align. Every
    row of a batch table records its own MFA version in its `provenance`.
    """
    base = work_dir(cfg)
    words_dir = base / "words" / source / language
    # Reserved speakers feed babble and competing talkers only and are never foreground (R-i), so they are not aligned.
    # A clip without a transcript has fixed labels from its adapter (background noise) and never reaches MFA.
    full = speaker_groups(clips)
    batches = list(make_batches(first_round(full), BATCH_HOURS))
    calibration = calibration_clips(c for group in full.values() for c in group)
    lexicon_text = None
    if models.dictionary is None or language in lexicon.EPITRAN_CODES:
        models, lexicon_text = _with_lexicon(models, (c for group in full.values() for c in group), language, words_dir)
    provenance = _provenance(tools, models)
    state = {
        "provenance": provenance,
        "batch_hours": BATCH_HOURS,
        "batches": [_digest(c.clip_id for c in b) for b in batches],
        "calibration": [
            CALIBRATION_PER_SPEAKER,
            CALIBRATION_MAX_CLIPS,
            MIN_CALIBRATION_CLIPS,
            _digest(c.clip_id for c in calibration),
        ],
    }
    state_path = words_dir / "state.json"
    stored = json.loads(state_path.read_text()) if state_path.is_file() else None
    if stored is not None and _without_tools(stored) != _without_tools(state):
        raise StateMismatchError(
            f"{words_dir} was made with other batches or tools than this run: delete it to start over"
        )

    def finished(i: int) -> bool:
        return (words_dir / f"{i:05d}.parquet").is_file()

    if lexicon_text is not None and models.dictionary is not None:
        _write_atomically(models.dictionary, lexicon_text)
    now = {"version": tools.version, "commit": tools.commit}
    if stored is None and batches:
        _write_atomically(state_path, json.dumps(state, sort_keys=True) + "\n")
    elif stored is not None and _tools_of(stored) != now:
        first = next((i for i in range(len(batches)) if not finished(i)), None)
        if first is not None:
            frozen = (words_dir / "rules.json").is_file()  # fitted by the earlier version, also at `first_batch` 0
            switches = [*stored.get("mfa_switches", []), {**now, "first_batch": first, "rules_frozen": frozen}]
            _write_atomically(state_path, json.dumps(stored | {"mfa_switches": switches}, sort_keys=True) + "\n")

    ahead = _ReadAhead(language)

    def run(chunk: list[Clip]) -> tuple[list[Timing], list[Drop]]:
        return _align_round(chunk, language, tools, models, provenance, ahead)

    def after(i: int) -> list[Clip] | None:
        """The first round of the next batch after `i` that this run aligns."""
        return next((_first_chunk(batches[j], full) for j in range(i + 1, len(batches)) if not finished(j)), None)

    try:
        ahead.next = after(-1)  # decodes beside the calibration run, which is wasted if the language is not aligned
        rules = _calibrate(source, language, calibration, words_dir, run) if batches else None
        if rules is None:
            return models
        for i, batch in enumerate(batches):
            name = f"{i:05d}"
            if finished(i):
                log.info("%s/%s batch %s is finished", source, language, name)
                continue
            ahead.next = after(i)
            _align_batch(batch, full, name, source, language, words_dir, rules, run)
    finally:
        ahead.close()
    return models


def aligned_languages(
    cfg: BuildConfig,
    source: str,
    present: Iterable[str],
    only: Sequence[str] | None = None,
) -> set[str]:
    """Which of the languages `present` in the index of `source` `run_align` aligns. A language held out of the source
    (`BuildConfig.held_for`) is never aligned; of the rest, `only` (the `--languages` choice) narrows the set.
    """
    kept = set(present) - set(cfg.held_for(source))
    return kept if only is None else kept & set(only)


def run_align(
    cfg: BuildConfig,
    sources: Sequence[str] | None = None,
    languages: list[str] | None = None,
) -> list[str]:
    """Align the MFA sources of `cfg` named in `sources` (all of them for None, skipping those labelled without MFA),
    one source after another and one MFA run per batch, resumable per batch; see the module docstring.

    A language whose share lock another live process holds is skipped and gets no entry from this run; see the module
    docstring. Returns those languages as `<source>/<language> (<holder>)`, after all other work of the run.
    """
    if cfg.alignment_release is not None:
        raise ValueError(
            f"{cfg.name} names alignment_release {cfg.alignment_release}: its tables are frozen, and aligning again "
            "would change them; take the field out of the configuration to align for a new release"
        )
    chosen = resolve_sources(cfg, sources)
    if unknown := [n for n in chosen if n not in SOURCES]:
        raise ValueError(f"no index adapter for source {unknown[0]!r}; have {sorted(SOURCES)}")
    if sources is not None and (as_is := [n for n in chosen if not SOURCES[n].MFA_ALIGNED]):
        raise ValueError(f"{as_is[0]!r} is not labelled by MFA, so there is nothing to align")
    mfa_sources = [n for n in chosen if SOURCES[n].MFA_ALIGNED]
    for lang in languages or ():
        # Held in every source it could be aligned in (`held_for`, so a pair counts), not only by `held_out`.
        if mfa_sources and all(lang in cfg.held_for(n) for n in mfa_sources):
            raise ValueError(f"{lang} is held out of {cfg.name}: {cfg.held_for(mfa_sources[0])[lang]}")
    tools = check_tools()
    table = load_models()
    base = work_dir(cfg)
    per_source: dict[str, list[str]] = {}  # the languages each source aligns; its clips are read a language at a time
    present: dict[str, set[str]] = {}  # per source: the languages of its index
    for name in mfa_sources:  # a source whose labels do not come from MFA is not in it, so it is skipped
        present[name] = _index_languages(base, name)
        kept = aligned_languages(cfg, name, present[name], languages)
        if kept:
            per_source[name] = sorted(kept)
        else:
            log.warning("%s has no clip in the chosen languages: nothing to align", name)
    specs = {lang: spec_for(table, lang) for kept in per_source.values() for lang in kept}
    if languages is not None and (bad := [lang for lang in languages if lang not in table]):
        raise ValueError(f"no row for language {bad[0]!r} in {MODELS_TSV.name}; have {sorted(table)}")
    for lang in languages or ():
        # The first check covers a language held in every chosen source. A runner passes one list to every source, so
        # a name that no index has is only narrowed away, but one that a hold keeps out of the sources that have it
        # would align nothing in silence: that is refused.
        if not mfa_sources or any(lang in kept for kept in per_source.values()):
            continue
        if holders := [n for n in mfa_sources if lang in present[n] and lang in cfg.held_for(n)]:
            raise ValueError(
                f"{lang} is held out of {', '.join(holders)} ({cfg.held_for(holders[0])[lang]}) and no other chosen "
                f"source has it: nothing to align"
            )
        log.warning("%s has no clip in the index of %s: nothing to align for it", lang, ", ".join(mfa_sources))

    _check_external(specs.values(), _config_key(cfg))
    fetched: dict[str, Models] = {}
    cache_dir().mkdir(parents=True, exist_ok=True)
    left_to_others: list[str] = []  # the languages another run holds, for the warning at the end
    for name, kept in per_source.items():
        with _source_lock(cfg, name):
            pass  # waits for any run that still holds this name
        _CLOCK.update(wall_s=0.0, audio_hours=0.0)
        _CALLS.clear()
        used: dict[str, Models] = {}  # per language, with the lexicon where one was built
        counts: dict[str, dict[str, int]] = {}  # per language, the index counts of the manifest
        failing = True
        try:
            for language in kept:
                lock, holder = try_share_lock(f"align-{cfg.name}-{name}-{language}")
                if holder is not None:
                    log.warning(
                        "%s/%s: held by %s, so this run skips it; delete %s if no align is running there",
                        name,
                        language,
                        holder,
                        lock,
                    )
                    left_to_others.append(f"{name}/{language} ({holder})")
                    continue
                try:
                    if language not in fetched:
                        fetched[language] = fetch_models(tools, specs[language])
                    clips = _read_index(base, name, language)  # only this language's clips are in memory
                    counts[language] = _index_counts(clips)
                    used[language] = _align_language(cfg, name, language, clips, tools, fetched[language])
                    del clips
                finally:
                    lock.unlink(missing_ok=True)
            failing = False
        finally:
            if counts:  # a run that skipped every language has nothing to write
                try:
                    with _source_lock(cfg, name):
                        _build_dropped(base, name)
                        _record_timing(cfg, name)
                except SystemExit as stuck:
                    if not failing:
                        raise
                    log.error(
                        "%s: its drop table and timing are not written: %s", name, stuck
                    )  # the error in flight wins
        if counts:
            with _source_lock(cfg, name):
                _write_manifest(cfg, tools, name, counts, used)
    if left_to_others:
        log.warning("not aligned by this run, held by another align run: %s", ", ".join(left_to_others))
    return left_to_others


@contextmanager
def _source_lock(cfg: BuildConfig, source: str) -> Iterator[None]:
    """Hold the share lock `align-<build>-<source>`, which guards the writes of a source's drop table, timing and
    manifest. A held lock is polled every `SOURCE_LOCK_POLL_S` for up to `SOURCE_LOCK_WAIT_S` and then stops the run
    with the holder named; the language tables the run wrote stay, so the next run resumes after them.
    """
    name = f"align-{cfg.name}-{source}"
    deadline = time.monotonic() + SOURCE_LOCK_WAIT_S
    while True:
        path, holder = try_share_lock(name)
        if holder is None:
            break
        if time.monotonic() >= deadline:
            raise SystemExit(
                f"{name}: held by {holder} for over {SOURCE_LOCK_WAIT_S:.0f} s; delete {path} if no align is running "
                "there. A lane started before the per-language locks holds this name for its whole run: stop it "
                "first. The words tables already written stay, and the next run resumes after them"
            )
        time.sleep(SOURCE_LOCK_POLL_S)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def _aligners(words_dir: Path) -> list[dict] | None:
    """The MFA versions that aligned a language, read from its `state.json` and not from the tables: the version and
    commit of `provenance` from batch 0, then each `mfa_switches` entry. A batch has the MFA of the last entry whose
    `first_batch` is at most its index, unless a batch table was deleted by hand and aligned again after a later
    version began: the `provenance` of each table row (the per-sample `aligner` column of the plan) is authoritative.
    None for a language without a state (no batch).
    """
    state_path = words_dir / "state.json"
    if not state_path.is_file():
        return None
    state = json.loads(state_path.read_text())
    entries = [{**json.loads(state["provenance"]), "first_batch": 0}, *state.get("mfa_switches", [])]
    return [{"mfa": e["version"], "commit": e["commit"], "first_batch": e["first_batch"]} for e in entries]


def _write_manifest(
    cfg: BuildConfig,
    tools: Tools,
    source: str,
    counts: dict[str, dict[str, int]],
    used: dict[str, Models],
) -> None:
    base = work_dir(cfg)
    dropped = _read_tables(_dropped_files(base, source), DROPPED_SCHEMA)
    summary: dict[str, dict] = {}
    for language, n in counts.items():
        words_dir = base / "words" / source / language
        words = _read_tables(sorted(words_dir.glob("*.parquet")), WORDS_SCHEMA, ["clip_id"]).height
        mine = dropped.filter(pl.col("language") == language)
        rules = json.loads((words_dir / "rules.json").read_text()) if (words_dir / "rules.json").is_file() else None
        calibration = rules.pop("calibration") if rules else None
        if rules is None and (words_dir / "calibration.json").is_file():
            calibration = json.loads((words_dir / "calibration.json").read_text())
        unaligned = n["taken"] - words - mine.height
        too_few = calibration is not None and calibration["outcome"] == "too_few_to_calibrate"
        summary[language] = {
            "index_clips": n["index_clips"],
            "reserved_not_aligned": n["reserved_not_aligned"],
            "no_transcript_not_aligned": n["no_transcript_not_aligned"],
            "kept": words,
            "dropped": dict(mine.group_by("reason").len().sort("reason").iter_rows()),
            "over_cap_not_aligned": 0 if too_few else unaligned,
            "not_aligned_too_few_to_calibrate": unaligned if too_few else 0,
            "calibration": calibration,
            "rules": rules,
            "models": used[language].info if language in used else None,
            "aligners": _aligners(words_dir),
        }
    out = base / "words" / source
    out.mkdir(parents=True, exist_ok=True)
    before = read_manifest(out) or {}  # the caller holds the source lock, so no other run writes it meanwhile
    held = cfg.held_for(source)
    write_manifest(
        out,
        {
            "stage": "align",
            "config": cfg.name,
            "source": source,
            # The MFA of this run, not of every batch: `languages[...]["aligners"]` has each language's own.
            "aligner": {"mfa": tools.version, "commit": tools.commit},
            # The entries of an earlier run stay, except those of a language this run aligned (a language is judged by
            # the run that aligned it last) and of a held-out language (no run judges it; deleting this file resets
            # the rest).
            "languages": {k: v for k, v in before.get("languages", {}).items() if k not in held} | summary,
        },
    )


def main(args: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="dataset align", description=__doc__)
    parser.add_argument("--config", choices=tuple(CONFIGS), required=True)
    add_source_argument(parser)
    parser.add_argument(
        "--languages",
        help="comma-separated language codes; default: every language of the index; naming one the build holds out "
        "of every chosen source is an error",
    )
    ns = parser.parse_args(args)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    left = run_align(CONFIGS[ns.config], ns.source, ns.languages.split(",") if ns.languages else None)
    if left:
        # Exit 3, not 1: nothing failed, but the run is incomplete; the languages are left to other runs (owner,
        # 2026-11-20).
        raise SystemExit(EXIT_LEFT_TO_OTHERS)


def main_train_g2p(args: list[str]) -> None:
    """The `train-g2p` stage: `train_g2p` for one language of the build, which must not hold it out."""
    parser = argparse.ArgumentParser(prog="dataset train-g2p", description=train_g2p.__doc__)
    parser.add_argument("--config", choices=tuple(CONFIGS), required=True)
    parser.add_argument("--language", required=True)
    ns = parser.parse_args(args)
    cfg = CONFIGS[ns.config]
    if ns.language in cfg.held_out:
        raise ValueError(f"{ns.language} is held out of {cfg.name}: {cfg.held_out[ns.language]}")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    train_g2p(ns.language)
