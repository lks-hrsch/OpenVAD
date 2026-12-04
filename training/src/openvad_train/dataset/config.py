# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Build configuration: every tunable of docs/project/spec/dataset-construction.md, with two presets."""

import argparse
import dataclasses
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from openvad_train.raw import data_dir


# ADR 0018: no speaker contributes more than this to a source (owner, 2026-11-24). It counts the clips that survive, so
# `plan` fills a speaker's room from later clips in rank order when some fail alignment.
SPEAKER_CAP_HOURS = 8.0
# What `align` sends to MFA per speaker: more than `SPEAKER_CAP_HOURS`, so the words tables stay a superset of what
# `plan` keeps and `plan` accepts all of them. No table records the cap it was aligned with, so the value is fixed: a
# resumed align sends what the finished batches did.
ALIGN_SPEAKER_CAP_HOURS = 30.0

# Spare reads the plan records for every talker read (babble, SSN, a competing segment), which `construct` tries in
# order when the read before them is silent (owner, 2026-12-01). `config_hash` counts it.
TALKER_SPARES = 3

# 9 LibriVAD noise categories plus clean and competing talker.
_NOISE_CATEGORIES = ("babble", "ssn", "city", "domestic", "nature", "office", "public", "street", "transport")
DEMAND_CATEGORIES = ("domestic", "nature", "office", "public", "street", "transport")

# Per-source rules, by source name (a key of `fetch.FETCHERS` and the `SOURCE` of its index adapter). Each rule is
# written once here and imported by the code that applies it.
# The sources whose clips get the channel augmentation (`plan`); every other source is used as it is.
AUGMENTED_SOURCES = {"common-voice", "mls", "fleurs", "swc"}
# The one source whose clips carry a WADA-SNR baseline (`construct`).
WADA_BASELINE_SOURCE = "common-voice"
# Sources whose adapter keeps a dev or test speaker ID out of train in every language of the dataset (ADR 0018). Their
# train rows are checked against validation and test in every language, and validation and test may share an ID of two
# languages, counted as a note (owner, 2026-11-14 and 2026-11-18).
ACROSS_LANGUAGES_SOURCES = ("common-voice", "mls")

# The tier rules. They decide which rows a plan keeps, in which split and in which tier, so `config_hash` counts them.
# Every language is re-split per speaker into these shares (ADR 0018 "Splits", owner 2026-11-24).
RESPLIT_SHARES = {"train": 0.8, "validation": 0.1, "test": 0.1}
# The nested tiers (ADR 0028 and ADR 0029, owner 2026-11-27) that `tiers.select_tiers` marks, smallest first. Every row
# is in Big, which has no flag.
TIERS: tuple[str, ...] = ("small", "medium")
# Every tier a row or a shard can be in, smallest first: `plan.assign_shards` names a shard after the first that holds
# its row.
TIERS_ORDER: tuple[str, ...] = (*TIERS, "big")
# The train target of each tier per language, in sample hours.
TIER_TRAIN_SAMPLE_HOURS: dict[str, float] = {"small": 2.0, "medium": 10.0}
# Validation and test each target the tier's train target divided by this.
TIER_EVAL_DIVISOR = 8
# A language is in the tiers only with more kept hours than this, over every split and source.
TIER_MIN_KEPT_HOURS = 10.0
# The only sources the tiers take for a language; a language not named here takes all of its sources.
TIER_SOURCES: dict[str, tuple[str, ...]] = {"en": ("librivad",)}

# Speech Commands is exempt from the speaking-rate and first-20-ms rules (owner, 2026-11-06). VoxPopuli is exempt from
# the first-20-ms rule only (owner, 2026-11-13): its clips start at the upstream VAD onset, so there is no leading
# silence and MFA puts the first word at 0 ms, which the rule would drop as a fault; its speaking rate stays judged.
EXEMPT_FROM_RATE = frozenset({"speech-commands"})
EXEMPT_FROM_ONSET = EXEMPT_FROM_RATE | {"voxpopuli"}


def _full_shares() -> dict[str, float]:
    return {"clean": 0.15, "competing": 0.15} | {c: 0.7 / len(_NOISE_CATEGORIES) for c in _NOISE_CATEGORIES}


def _slice_shares() -> dict[str, float]:
    # The slice has DEMAND only: clean plus its six scenes.
    return {"clean": 0.15} | {c: 0.85 / len(DEMAND_CATEGORIES) for c in DEMAND_CATEGORIES}


class QualityBar:
    """The automatic bar per language: the most alignment failures a language may have, as a share of the clips sent
    to MFA and inclusive. The full configuration carries the owner's bar (`OWNER_BAR`); the slice has none and judges
    nothing. The share of clips the fixed drop rules remove is reported (`handcheck.bar_figures`) and judges nothing
    (owner, 2026-11-21).
    """

    def __init__(self, max_failure_rate: float):
        if max_failure_rate is None:
            raise ValueError("QualityBar: max_failure_rate is unset; a bar judges nothing without a threshold")
        self.max_failure_rate = max_failure_rate

    def thresholds(self) -> dict[str, float]:
        return {"max_failure_rate": self.max_failure_rate}

    def passes(self, failure_rate: float) -> bool:
        return failure_rate <= self.max_failure_rate


@dataclass(frozen=True)
class BuildConfig:
    name: str
    sources: tuple[str, ...]  # speech sources, named as in fetch.FETCHERS
    noise: tuple[str, ...]  # noise pools: DEMAND, WHAM! and the MUSAN noise files
    languages: tuple[str, ...] | None  # None: every language of the sources
    plan_version: str = "v2"
    global_seed: int = 0
    condition_shares: dict[str, float] = field(default_factory=_full_shares)
    snr_grid_db: tuple[int, ...] = (-5, 0, 5, 10, 15, 20)
    # Padding, labels and clean-sample dither (G is applied only at rasterisation).
    speech_fraction: float = 0.33
    gap_ms: int = 200
    dither_dbfs: tuple[float, float] = (-90.0, -70.0)
    # Sources cut at word gaps: speech per chunk and the length of the padded sample.
    max_chunk_speech_s: float = 6.6
    min_chunk_speech_s: float = 0.2
    chunk_total_s: tuple[float, float] = (10.0, 20.0)
    # Competing talker (ADR 0022) and babble.
    competing_segments: tuple[int, int] = (1, 3)
    competing_coverage: tuple[float, float] = (0.10, 0.50)
    competing_tir_db: tuple[float, float] = (0.0, 15.0)
    competing_lowpass_hz: tuple[float, float] = (1000.0, 4000.0)
    # No segment is shorter: a few samples cannot be filtered or heard, and a 10 ms ramp must fit inside.
    competing_min_segment_ms: int = 200
    babble_talkers: int = 6
    # A language with fewer speakers than this in its source draws its talkers from every language of the source.
    babble_min_speakers: int = 50
    # FLEURS has no speaker IDs and reserves none, so its talkers come from another source's reserved speakers.
    talker_donors: dict[str, str] = field(default_factory=lambda: {"fleurs": "common-voice"})
    reserved_share: float = 0.05
    # Transients: synthetic clicks and DTMF.
    transient_p: float = 0.3
    transient_peak_db: tuple[float, float] = (-18.0, 0.0)
    # Stored channel chain: probability per step and its parameter ranges.
    room_p: float = 0.5
    handset_p: float = 0.7
    handset_highpass_hz: tuple[float, float] = (100.0, 300.0)
    handset_lowpass_hz: tuple[float, float] = (3400.0, 7000.0)
    handset_peak_db: float = 6.0
    agc_p: float = 0.5
    agc_target_dbfs: tuple[float, float] = (-26.0, -16.0)
    agc_attack_ms: tuple[float, float] = (5.0, 20.0)
    agc_release_ms: tuple[float, float] = (100.0, 500.0)
    clip_p: float = 0.15
    clip_drive_db: tuple[float, float] = (3.0, 12.0)
    suppression_p: float = 0.3
    # Stored codec leg: share and bitrate range in kbit/s (no bitrate for none).
    codec_shares: dict[str, float] = field(
        default_factory=lambda: {"none": 0.4, "g722": 0.3, "amr_wb": 0.15, "opus": 0.05, "amr_nb": 0.1}
    )
    codec_bitrate_kbps: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "g722": (64.0, 64.0),
            "amr_wb": (6.6, 23.85),
            "opus": (12.0, 32.0),
            "amr_nb": (4.75, 12.2),
        }
    )
    p_narrow: float = 0.35  # training parameter: share of wide samples narrowed at train time
    flac_mb_per_hour: float = 64.8  # measured on the slice, tars per hour of audio: docs/project/notes/datasets.md
    max_samples: int | None = None  # keep the lowest ranks once drawn; for the slice, whose draw is far larger
    # Languages left out of align and plan, each with the reason: an owner hold until a new model is found.
    held_out: dict[str, str] = field(default_factory=dict)
    # Pairs left out the same way, each keyed "<source>/<language>" with the reason: a language that stays in its
    # other sources (a failure rate over the bar in one source). `held_for` joins the two for a source.
    held_out_pairs: dict[str, str] = field(default_factory=dict)
    # While it is None, `plan` drops no language for failing it (the slice).
    quality_bar: QualityBar | None = None
    # The release hash (`release.release_digest`) of the published alignment timings that `plan` must read and no others
    # (ADR 0024 decision 7, owner 2026-11-18). None until the Hugging Face release exists: `plan` then reads whatever
    # tables are there and records the digest it read.
    alignment_release: str | None = None

    def __post_init__(self) -> None:
        for pair in self.held_out_pairs:
            source, _, language = pair.partition("/")
            if not (source and language):
                raise ValueError(f"{self.name}: held_out_pairs is keyed by source/language, not {pair!r}")

    def held_for(self, source: str) -> dict[str, str]:
        """The languages left out of `source`, each with its reason: every `held_out` language and the pairs of the
        source. A language held in both ways keeps the reason of `held_out`.
        """
        pairs = {p.partition("/")[2]: why for p, why in self.held_out_pairs.items() if p.partition("/")[0] == source}
        return pairs | self.held_out


# Owner decision of 2026-11-27 (tier redesign): a language fails when more than 1% of its clips fail alignment. The
# fixed rules drop their clips, but no language fails for the share they drop (owner, 2026-11-21).
OWNER_BAR = QualityBar(max_failure_rate=0.01)

# Languages not aligned and not planned in any source of the full build, each with the reason: Abkhaz only. Italian,
# Catalan and Kabyle have their models in `mfa_models.tsv` (Italian `it_vxc_acoustic17`, Catalan `ca_openvad`, the
# model OpenVAD trained), so they are aligned; Catalan passes the bar (failure rate 0.08% in Common Voice and 0.03% in
# FLEURS, drop share 1.31% and 2.78%, on a calibration sample, 2026-11-21).
HELD_OUT: dict[str, str] = {
    "ab": "owner ruling of 2026-11-21: dropped from the dataset (its failure rate passes the bar)",
}

# Pairs of source and language left out of the full build, the language staying in its other sources: each has a
# failure rate over the bar (owner drop, 2026-11-21). A failing pair is excluded unless ready-made TextGrids of
# proven high quality exist for it (owner exception rule); none qualifies.
_OVER_BAR = "failure rate {} over the 1% bar on a calibration sample (2026-11-21)"
HELD_OUT_PAIRS: dict[str, str] = {
    pair: _OVER_BAR.format(rate)
    for pair, rate in {
        "voxpopuli/it": "10.64%",
        "fleurs/bg": "5.19%",
        "fleurs/bn": "6.69%",
        "fleurs/cy": "11.97%",
        "fleurs/hu": "17.32%",
        "fleurs/yue": "5.67%",
    }.items()
}

FULL = BuildConfig(
    name="openvad-v1",
    sources=(
        "common-voice",
        "mls",
        "fleurs",
        "swc",
        "voxpopuli",
        "ami",
        "callhome",
        "speech-commands",
        "voices",
        "librivad",
    ),
    noise=("demand", "wham", "musan"),
    languages=None,
    quality_bar=OWNER_BAR,
    held_out=HELD_OUT,
    held_out_pairs=HELD_OUT_PAIRS,
)

SLICE = BuildConfig(
    name="openvad-slice",
    sources=("swc",),
    noise=("demand",),
    languages=("de",),
    condition_shares=_slice_shares(),
    max_samples=500,
)

# The configurations a stage's `--config` names.
CONFIGS = {"slice": SLICE, "full": FULL}


def dataset_root(cfg: BuildConfig) -> Path:
    return data_dir() / "datasets/processed" / cfg.name


def work_dir(cfg: BuildConfig) -> Path:
    """Working state of every stage of one configuration, so a slice run never overwrites the full build's."""
    return dataset_root(cfg).parent / "work" / cfg.name


def resolve_sources(cfg: BuildConfig, names: Sequence[str] | None) -> tuple[str, ...]:
    """The sources a stage works on: all of `cfg.sources` for None, else the named ones in config order."""
    if names is None:
        return cfg.sources
    if isinstance(names, str):
        raise TypeError(f"names must be a sequence of source names, not the string {names!r}")
    for name in names:
        if name not in cfg.sources:
            raise ValueError(f"{cfg.name} has no source {name!r}; have {cfg.sources}")
    if len(set(names)) != len(names):
        raise ValueError(f"{cfg.name}: repeated source in {list(names)}")
    return tuple(s for s in cfg.sources if s in names)


# Fields that reach no draw and no stored audio, so builds that differ only here share a config hash.
_HASH_EXCLUDED = (
    "name",  # labels the tree
    "sources",  # selects rows
    "max_samples",  # keeps the lowest ranks of the draw
    "p_narrow",  # train-time narrowing; the build stores 16 kHz only
    "flac_mb_per_hour",  # shard size estimate; the plan hash guards shard changes
)


def config_hash(cfg: BuildConfig) -> str:
    """SHA-256 over every field that changes a draw; asdict recurses so nested dataclasses are covered. The quality
    bar decides which samples exist, so it counts, by its threshold (it is not a dataclass), and so do the
    held-out languages and pairs, by code (the wording of a reason changes no draw). The release hash counts too: it
    fixes the tables the clips and timings come from. An absent bar, no held-out language or pair or no release adds
    nothing to the hash. The speaker cap counts as well, though it is a constant and no field: it decides which clips a
    plan keeps, so a plan or a constructed shard of another cap must not pass for this build's. The tier rules (the
    re-split shares of ADR 0018 and the tier constants of ADR 0028 and ADR 0029) count for the same reason: they decide
    which rows a plan keeps and in which split or tier. So does the number of spare talker reads: a shard of a plan
    without them would leave out rows this build keeps.
    """
    fields = {k: v for k, v in dataclasses.asdict(cfg).items() if k not in _HASH_EXCLUDED}
    fields["speaker_cap_hours"] = SPEAKER_CAP_HOURS
    fields["talker_spares"] = TALKER_SPARES
    fields["tier_rules"] = {
        "resplit_shares": RESPLIT_SHARES,
        "tiers": TIERS,
        "tier_train_sample_hours": TIER_TRAIN_SAMPLE_HOURS,
        "tier_eval_divisor": TIER_EVAL_DIVISOR,
        "tier_min_kept_hours": TIER_MIN_KEPT_HOURS,
        "tier_sources": TIER_SOURCES,
    }
    if (bar := cfg.quality_bar) is not None:
        fields["quality_bar"] = bar.thresholds()
    else:
        del fields["quality_bar"]
    for name in ("held_out", "held_out_pairs"):
        if getattr(cfg, name):
            fields[name] = sorted(getattr(cfg, name))
        else:
            del fields[name]
    if cfg.alignment_release is None:
        del fields["alignment_release"]
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def add_source_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--source",
        action="append",
        help="a source of the build configuration; repeatable; default: every source",
    )
