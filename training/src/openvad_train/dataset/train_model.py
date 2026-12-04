# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Stages `train-model` and `train-model-check`: an MFA acoustic model OpenVAD trains itself, for a language no usable
model exists for (Catalan, owner rulings Q32, Q37, Q38 and Q41 of 2026-11-17 to 2026-11-20).

The training data are Common Voice clips of the build's index in the `train` split only, so no index validation or
test speaker is heard by the model (`plan` re-splits later, so some build validation and test speakers are: ADR
0018). A clip whose transcript never reaches MFA in `align` (none, a numeral, or nothing left after
`prepare_transcript`) is left out. Each speaker keeps its leading clips in rank order within 10 h (a cap of
this corpus alone, apart from the build's speaker cap), and of what remains the clips with the lowest seeded rank
(`_blake2_64` of the build's seed) within 100 h are the corpus. The lexicon is Epitran's over the corpus words
(`align.lexicon_words`, `lexicon.build_lexicon`), the code that builds the lexicon `align` uses, so training and
alignment have one pronunciation source; with no model yet there is no phone inventory to limit it to, and the
model's inventory is then the phones of this lexicon.

The corpus (16 kHz WAV and `.lab`, one folder per speaker, decoded as `align` decodes) and MFA's own files go to a
local work directory (`--work-dir` or `OPENVAD_STAGE_DIR`), never the data directory, which is the IOPS-bound share.
MFA has no GPU path, so `mfa train` runs on the CPU with a pinned job count (`JOBS`) and `--clean`. The model is placed
at `models/mfa/acoustic/<language>_openvad/<release>/` in the data directory, where `align` finds it as an `external`
row of `mfa_models.tsv`, with a provenance record and the sorted clip ids beside it. The work directory is emptied
only once the model is placed; a failure keeps it and names it. MFA picks its training subsets with SQL `random()`, so
a retrained model is not bitwise the same: the placed model and its SHA-256 are the anchor, and a release is never
overwritten. The stage refuses a language whose row does not name `<language>_openvad` at `RELEASE`.

`train-model-check` compares, for a language with such a model, the share of the clips sent to MFA that the drop
rules removed (the fixed rules and `low_loglik`) in validation against train, from the language's finished batches,
and names the owner when validation is more than 5 percentage points above train (Q41). It reports and changes nothing.
"""

import argparse
import asyncio
import json
import os
import shutil
import time
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Literal, NamedTuple

import polars as pl

from openvad_train.dataset import align, lexicon
from openvad_train.dataset.align import DROPPED_SCHEMA, WORDS_SCHEMA, DropReason, has_numeral, prepare_transcript
from openvad_train.dataset.config import CONFIGS, BuildConfig, work_dir
from openvad_train.dataset.handcheck import BEFORE_MFA, FIXED_RULES
from openvad_train.dataset.models import MODELS_TSV, load_models
from openvad_train.dataset.parquet_io import read_parquet
from openvad_train.dataset.provenance import git_state
from openvad_train.dataset.schema import Clip, _blake2_64, rank
from openvad_train.raw import data_dir, file_hash


SOURCE = "common-voice"
TRAIN_SPEAKER_CAP_HOURS = 10.0  # per speaker in the Catalan training corpus (owner, Q37): its own cap, not the build's
TARGET_HOURS = 100.0  # owner, Q37: about 100 h
# Pinned, because Kaldi's accumulation splits by job: 12 is the physical core count of the reference workstation.
JOBS = 12
RELEASE = "v1"  # the `acoustic_version` of the language's row in `mfa_models.tsv`
STAGE_DIR_ENV = "OPENVAD_STAGE_DIR"
OWNER_MARGIN = Fraction(5, 100)  # owner, Q41: validation more than 5 pp above train goes to the owner
RULE_DROPS = (*FIXED_RULES, DropReason.LOW_LOGLIK)


def model_name(language: str) -> str:
    return f"{language}_openvad"


# ---------------------------------------------------------------------------------------------------- selection


def _reaches_mfa(clip: Clip, language: str) -> bool:
    text = clip.transcript
    return text is not None and not has_numeral(text) and prepare_transcript(text, language) is not None


def select_clips(clips: Iterable[Clip], language: str, seed: int) -> list[Clip]:
    """The training corpus: train clips whose transcript reaches MFA, each speaker's leading clips in rank order
    within `TRAIN_SPEAKER_CAP_HOURS` (the first that would exceed it ends the speaker), then the clips of lowest seeded
    rank within `TARGET_HOURS`. A clip without a speaker is a speaker of its own. The result depends on the clips and
    the seed alone, not on their order.
    """
    speakers: dict[tuple[bool, str], list[Clip]] = defaultdict(list)
    for c in clips:
        if c.split == "train" and _reaches_mfa(c, language):
            speakers[(c.speaker is None, c.clip_id if c.speaker is None else c.speaker)].append(c)
    capped = []
    for group in speakers.values():
        ordered = sorted(group, key=lambda c: (rank(c.clip_id), c.clip_id))
        capped += ordered[: align._leading(ordered, TRAIN_SPEAKER_CAP_HOURS * 3600)]
    drawn = sorted(capped, key=lambda c: (_blake2_64(str(seed), "mfa-train", c.clip_id), c.clip_id))
    return drawn[: align._leading(drawn, TARGET_HOURS * 3600)]


# ---------------------------------------------------------------------------------------------------- training


def _check_self_trained(language: str) -> None:
    """Raise unless the language's row in `mfa_models.tsv` names the model this stage trains, at `RELEASE`, and
    neither a dictionary nor a G2P model, so that training and alignment build the same lexicon.
    """
    row = load_models().get(language)
    if row is None or (row.acoustic, row.acoustic_version) != (model_name(language), RELEASE):
        named = "no row" if row is None else f"the row names {row.acoustic} {row.acoustic_version}"
        raise ValueError(
            f"{language} is not a self-trained language: {named}, not {model_name(language)} {RELEASE} "
            f"({MODELS_TSV.name})"
        )
    if row.dictionary or row.g2p:
        # Training builds its lexicon with Epitran alone; align would take the named dictionary or G2P instead.
        raise ValueError(
            f"{language}: a self-trained row names no dictionary and no G2P, but {MODELS_TSV.name} names "
            f"{row.dictionary or '-'} and {row.g2p or '-'}"
        )


def run_train(cfg: BuildConfig, language: str, work: Path, command: list[str]) -> Path:
    """Train the model of `language` from `cfg`'s Common Voice index in `work` and place it; returns the model.
    `command` is the stage's command line, for the provenance. Everything that can be checked before the decode is
    checked first. The work files are removed only once the model is placed; a failure keeps them (MFA's logs, the
    corpus and the trained zip) and names their folder in a note on the exception.
    """
    started, clock = datetime.now(UTC), time.monotonic()
    work, data = work.resolve(), data_dir().resolve()
    if work == data or data in work.parents:
        raise ValueError(f"{work} is inside the data directory {data}: give a local work directory")
    _check_self_trained(language)
    name = model_name(language)
    dest = align._model_dir("acoustic", name, RELEASE)
    if dest.is_dir() and any(dest.iterdir()):
        raise FileExistsError(f"{dest} already holds {name} {RELEASE}: a placed model is never overwritten")
    tools = align.check_tools()
    commit, dirty = git_state(align.REPO_ROOT)  # the code that selects, decodes and trains, read before it runs
    transliterate = lexicon._epitran(language)  # Epitran missing or without a code fails here, not after the decode
    index_path = align._index_path(work_dir(cfg), SOURCE)
    index_sha256 = file_hash(index_path, "sha256")
    clips = select_clips(align._read_index(work_dir(cfg), SOURCE, language), language, cfg.global_seed)
    if not clips:
        raise ValueError(f"{SOURCE} has no train clip of {language} to train on")
    work.mkdir(parents=True, exist_ok=True)
    staged = align._decode_round(clips, language, into=work)
    tmp = Path(staged.tmp.name)
    try:
        sent = [clip for clip, _ in staged.sent.values()]
        entries = lexicon.build_lexicon(align.lexicon_words(sent, language), language, transliterate=transliterate)
        text = "".join(f"{w}\t{p}\n" for w, p in sorted(entries.items()))
        dictionary = tmp / "lexicon.dict"
        dictionary.write_text(text, encoding="utf-8")
        trained = tmp / f"{name}.zip"
        args = ["train", "--clean", "-j", str(JOBS), str(tmp / "corpus"), str(dictionary), str(trained)]
        align._mfa(tools, tmp / "mfa", *args)
        # The release folder is filled beside its place and renamed into it, so `align` never sees half of it; one
        # left by a failed placement holds nothing the local work files lack. `align` takes the first file of the
        # folder in name order, which the names below keep the model.
        partial = dest.with_name(f".{RELEASE}.partial")
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        model = partial / trained.name
        shutil.copyfile(trained, model)
        ids = sorted(c.clip_id for c in sent)
        (partial / f"{trained.name}.clips.txt").write_text("".join(f"{i}\n" for i in ids), encoding="utf-8")
        provenance = {
            "openvad_commit": commit,
            "openvad_commit_dirty": dirty,
            "mfa_version": tools.version,
            "mfa_commit": tools.commit,
            "command": command,
            "mfa_command": args,
            "jobs": JOBS,
            "machine": align._machine(),
            "started": started.isoformat(timespec="seconds"),
            "ended": datetime.now(UTC).isoformat(timespec="seconds"),
            "wall_s": round(time.monotonic() - clock, 1),
            "seed": cfg.global_seed,
            "config": cfg.name,
            "index_sha256": index_sha256,
            "source": SOURCE,
            "language": language,
            "split": "train",
            "speaker_cap_hours": TRAIN_SPEAKER_CAP_HOURS,
            "target_hours": TARGET_HOURS,
            "clips": len(sent),
            "clips_digest": align._digest(ids),
            "decode_failed": sum(d.reason == DropReason.DECODE_FAILED for d in staged.drops),
            "hours": sum(c.duration_s for c in sent) / 3600,
            "speakers": len({c.speaker for c in sent}),
            "lexicon": {
                "name": f"epitran:{lexicon.EPITRAN_CODES[language]}",
                "release": lexicon.epitran_release(),
                "words": len(entries),
                "sha256": file_hash(dictionary, "sha256"),
            },
            "model_sha256": file_hash(model, "sha256"),  # the copy on the share, which `align` reads
        }
        (partial / f"{trained.name}.provenance.json").write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n"
        )
        os.replace(partial, dest)
    except BaseException as e:
        # Out of the TemporaryDirectory's reach, whose cleanup at garbage collection skips a missing folder.
        kept = work / f"{name}-failed-{started:%Y%m%dT%H%M%SZ}"
        os.replace(tmp, kept)
        e.add_note(f"the work files (MFA's logs, the corpus, any trained zip) are kept in {kept}")
        raise
    staged.tmp.cleanup()
    return dest / trained.name


# ---------------------------------------------------------------------------------------------------- the check


class SplitDrops(NamedTuple):
    dropped: int  # by the fixed rules or `low_loglik`
    sent: int  # clips sent to MFA: kept, failed and dropped by any rule


def split_drops(cfg: BuildConfig, language: str) -> dict[str, SplitDrops]:
    """Rule drops and clips sent to MFA per split, over the finished batches (those with a words table) of the
    language's Common Voice alignment.
    """
    base = work_dir(cfg)
    words = base / "words" / SOURCE / language
    batches = sorted(words.glob("*.parquet"))
    kept = align._read_tables(batches, WORDS_SCHEMA, ["clip_id"]).with_columns(pl.lit(None, pl.String).alias("reason"))
    drop_paths = [p for b in batches if (p := words / "dropped" / b.name).is_file()]
    drops = align._read_tables(drop_paths, DROPPED_SCHEMA, ["clip_id", "reason"])
    splits = asyncio.run(
        read_parquet(align._index_path(base, SOURCE), ["clip_id", "split"], where=pl.col("language") == language)
    )
    counted = (
        pl.concat([kept, drops])
        .filter(~pl.col("reason").is_in(BEFORE_MFA).fill_null(False))
        .join(splits, on="clip_id", how="left")
        .group_by("split")
        .agg(pl.col("reason").is_in(RULE_DROPS).fill_null(False).sum().alias("dropped"), pl.len().alias("sent"))
    )
    return {split: SplitDrops(dropped, sent) for split, dropped, sent in counted.sort("split").iter_rows()}


def generalisation(train: SplitDrops, validation: SplitDrops) -> Literal["ok", "owner"]:
    """`owner` when validation's rule-drop share is more than `OWNER_MARGIN` above train's, else `ok`."""
    for split, figures in (("train", train), ("validation", validation)):
        if not figures.sent:
            raise ValueError(f"no {split} clip was sent to MFA in a finished batch")
    gap = Fraction(validation.dropped, validation.sent) - Fraction(train.dropped, train.sent)
    return "owner" if gap > OWNER_MARGIN else "ok"


# ---------------------------------------------------------------------------------------------------- CLI


def _arguments(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=f"dataset {prog}", description=__doc__)
    parser.add_argument("--config", choices=tuple(CONFIGS), required=True)
    parser.add_argument("--language", required=True)
    return parser


def main(args: list[str]) -> None:
    parser = _arguments("train-model")
    parser.add_argument(
        "--work-dir", type=Path, help=f"a local directory for the corpus and MFA's files; default: ${STAGE_DIR_ENV}"
    )
    ns = parser.parse_args(args)
    work = ns.work_dir or (Path(os.environ[STAGE_DIR_ENV]) if os.environ.get(STAGE_DIR_ENV) else None)
    if work is None:
        parser.error(f"give --work-dir or set {STAGE_DIR_ENV} to a local directory (never the share)")
    print(run_train(CONFIGS[ns.config], ns.language, work, ["dataset", "train-model", *args]))


def main_check(args: list[str]) -> None:
    ns = _arguments("train-model-check").parse_args(args)
    try:
        _check_self_trained(ns.language)
        shares = split_drops(CONFIGS[ns.config], ns.language)
        train, validation = shares.get("train", SplitDrops(0, 0)), shares.get("validation", SplitDrops(0, 0))
        verdict = generalisation(train, validation)
    except ValueError as e:
        raise SystemExit(f"train-model-check: {e}") from e
    figures = ", ".join(
        f"{split} {d.dropped} of {d.sent} ({d.dropped / d.sent:.1%})"
        for split, d in (("train", train), ("validation", validation))
    )
    gap = validation.dropped / validation.sent - train.dropped / train.sent
    note = "goes to the owner: validation is more than 5 pp above train" if verdict == "owner" else "ok"
    print(f"{ns.language} {SOURCE}, rule drops of the clips sent to MFA: {figures}; gap {gap * 100:+.1f} pp, {note}")
