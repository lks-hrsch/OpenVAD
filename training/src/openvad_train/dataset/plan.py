# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Stage `plan`: one row per sample with every random draw resolved, so construction is a pure function of a row."""

import argparse
import asyncio
import dataclasses
import json
import logging
import math
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import numpy as np
import polars as pl

from openvad_train.dataset.align import WORDS_SCHEMA, _dropped_files
from openvad_train.dataset.channel import SUPPRESSION_METHODS, RirPool
from openvad_train.dataset.codecs import AMR_MODES_BPS
from openvad_train.dataset.config import (
    AUGMENTED_SOURCES,
    CONFIGS,
    DEMAND_CATEGORIES,
    SPEAKER_CAP_HOURS,
    TALKER_SPARES,
    TIERS_ORDER,
    BuildConfig,
    add_source_argument,
    config_hash,
    resolve_sources,
    work_dir,
)
from openvad_train.dataset.cutting import MAX_CHUNK_S, Chunk, cut_long, rebase, split_over
from openvad_train.dataset.handcheck import bar_figures
from openvad_train.dataset.index import SOURCES, apply_cap_rank
from openvad_train.dataset.labels import SAMPLE_RATE, SAMPLES_PER_MS, apply_gap_rule, rasterise, speech_ratio
from openvad_train.dataset.mix import TRANSIENT_KINDS, padded_length
from openvad_train.dataset.noise import NoisePool, TalkerPool, any_language, talker_offset
from openvad_train.dataset.parquet_io import read_parquet, read_parquets, write_parquet
from openvad_train.dataset.provenance import commit_state
from openvad_train.dataset.release import (
    ReleaseError,
    _unfinished,
    assert_unchanged,
    check_release,
    release_stamp,
    unaligned_languages,
    unjudged_languages,
)
from openvad_train.dataset.resplit import resplit
from openvad_train.dataset.schema import Clip, Timing, rank, sample_seed
from openvad_train.dataset.tiers import SIZES_COLUMNS, select_tiers
from openvad_train.raw import (
    cache_dir,
    data_dir,
    file_hash,
    raw_dir,
    read_manifest,
    take_share_lock,
    write_json_atomic,
)


log = logging.getLogger(__name__)

_CLIPS_PER_BATCH = 1024
# A hold is about label quality; talker audio needs no labels, and keeping those clips leaves every other row as it was.
HELD_OUT_TALKER_NOTE = "held-out languages still donate talkers"
_ROWS_PER_FRAME = 50_000

# A clip shorter than this is left out of every source (owner, 2026-11-24), counted as `short_clips`. Samples are
# counted at 16 kHz whatever the clip's own rate, as `source_n` and `total_n` are: construction decodes every clip to
# 16 kHz first. Noise suppression runs an STFT window of 512 (`channel.suppress`) and the handset filter needs 28
# (`channel.handset`), so a shorter clip would fail in `construct`; 32 ms holds no frame worth a label either.
MIN_CLIP_N = 512
# The noise set a condition draws its file from (MUSAN only adds to the DEMAND categories), and the conditions whose
# audio is reserved speakers.
NOISE_SET_OF = {"city": "wham"} | dict.fromkeys(DEMAND_CATEGORIES, "demand")
TALKER_CONDITIONS = ("babble", "ssn", "competing")
_CONDITIONS = {"clean", *NOISE_SET_OF, *TALKER_CONDITIONS}
# The reserved talkers and the RIRs of competing segments draw from a stream of their own next to the main one
# (`default_rng([seed, n])`), so a pool or a RIR tree that is absent never moves another draw.
_TALKER_STREAM = 10
# The spare talker reads have their own stream and are drawn last, so they move no primary draw (owner, 2026-12-01).
_SPARE_STREAM = 11

_INTERVALS = pl.List(pl.List(pl.Int64))
PLAN_SCHEMA = {
    "sample_id": pl.String,
    "clip_id": pl.String,
    "split": pl.String,
    "rank": pl.UInt64,
    "seed": pl.UInt64,
    "shard": pl.String,
    "source": pl.String,
    "language": pl.String,
    "speaker": pl.String,
    "licence": pl.String,
    "treatment": pl.String,
    "aligner": pl.String,
    "audio_filepath": pl.String,
    "audio_format": pl.String,
    "byte_offset": pl.Int64,
    "byte_length": pl.Int64,
    "offset": pl.Float64,
    "duration": pl.Float64,
    "row_in_file": pl.Int64,
    "labels": pl.List(pl.UInt8),
    "band": pl.String,
    # Set by `run_plan` from the sizes table (`tiers.select_tiers`) of the whole build, whatever `max_samples`.
    "in_small": pl.Boolean,
    "in_medium": pl.Boolean,
    "speech_ratio": pl.Float64,
    "condition": pl.String,
    "noise_source_ids": pl.List(pl.String),
    "noise_offsets": pl.List(pl.Int64),
    "snr_db": pl.Float64,
    "tir_db": pl.Float64,
    "baseline_snr_db": pl.Float64,
    "room": pl.Boolean,
    "rir_id": pl.String,
    "handset": pl.Struct(
        {
            "highpass_hz": pl.Float64,
            "lowpass_hz": pl.Float64,
            "peaks": pl.List(pl.Struct({"freq_hz": pl.Float64, "gain_db": pl.Float64})),
        }
    ),
    "agc": pl.Struct({"target_dbfs": pl.Float64, "attack_ms": pl.Float64, "release_ms": pl.Float64}),
    "clip_drive_db": pl.Float64,
    "suppression": pl.String,
    "codec": pl.String,
    "bitrate": pl.Float64,
    "codec_delay_ms": pl.Int64,
    "transients": pl.List(pl.Struct({"kind": pl.String, "offset_n": pl.Int64, "peak_db": pl.Float64})),
    "gap_ms": pl.Int64,
    "dither_dbfs": pl.Float64,
    "segments": pl.List(
        pl.Struct(
            {
                "clip_id": pl.String,
                "start_n": pl.Int64,
                "end_n": pl.Int64,
                "rir_id": pl.String,
                "lowpass_hz": pl.Float64,
                "source_path": pl.String,
                "source_offset_n": pl.Int64,
            }
        )
    ),
    # Per talker read (a segment, or an entry of `noise_source_ids`): its spare reads, and, set by `construct`, which
    # read it took (0 the primary, k the k-th spare).
    "talker_spares": pl.List(pl.List(pl.Struct({"source_path": pl.String, "source_offset_n": pl.Int64}))),
    "talker_used": pl.List(pl.Int64),
    "source_path": pl.String,
    "source_offset_n": pl.Int64,
    "source_n": pl.Int64,
    "speech_offset_n": pl.Int64,
    "total_n": pl.Int64,
    "speech_ms": _INTERVALS,
    "mask_ms": _INTERVALS,
}


def _draw_bitrate(codec: str, cfg: BuildConfig, rng: np.random.Generator) -> float | None:
    if codec not in cfg.codec_bitrate_kbps:
        return None
    low, high = cfg.codec_bitrate_kbps[codec]
    if codec in AMR_MODES_BPS:
        # bit/s to kbit/s by one division, which gives the same double as the literal 4.75.
        modes = [m / 1000 for m in AMR_MODES_BPS[codec] if low <= m / 1000 <= high]
        if not modes:
            raise ValueError(
                f"{codec} has no mode between {low} and {high} kbit/s, modes: {AMR_MODES_BPS[codec]} bit/s"
            )
        return float(rng.choice(modes))
    return float(rng.uniform(low, high))


def _draw_handset(cfg: BuildConfig, rng: np.random.Generator) -> dict:
    highpass, lowpass = float(rng.uniform(*cfg.handset_highpass_hz)), float(rng.uniform(*cfg.handset_lowpass_hz))
    return {
        "highpass_hz": highpass,
        "lowpass_hz": lowpass,
        "peaks": [
            {
                "freq_hz": float(np.exp(rng.uniform(np.log(highpass), np.log(lowpass)))),
                "gain_db": float(rng.uniform(-cfg.handset_peak_db, cfg.handset_peak_db)),
            }
            for _ in range(2)
        ],
    }


def _draw_mix_and_chain(cfg: BuildConfig, total_n: int, rng: np.random.Generator) -> dict:
    condition = str(rng.choice(list(cfg.condition_shares), p=list(cfg.condition_shares.values())))
    clean = condition == "clean"
    snr_db = None if clean or condition == "competing" else float(rng.choice(cfg.snr_grid_db))
    # Padding is never digital silence: a competing talker covers only its segments.
    dither_dbfs = float(rng.uniform(*cfg.dither_dbfs)) if clean or condition == "competing" else None
    transients = (
        [
            {
                "kind": str(rng.choice(TRANSIENT_KINDS)),
                "offset_n": int(rng.integers(total_n)),
                "peak_db": float(rng.uniform(*cfg.transient_peak_db)),
            }
        ]
        if rng.random() < cfg.transient_p
        else []
    )
    room = bool(rng.random() < cfg.room_p)
    handset = _draw_handset(cfg, rng) if rng.random() < cfg.handset_p else None
    agc = (
        {
            "target_dbfs": float(rng.uniform(*cfg.agc_target_dbfs)),
            "attack_ms": float(rng.uniform(*cfg.agc_attack_ms)),
            "release_ms": float(rng.uniform(*cfg.agc_release_ms)),
        }
        if rng.random() < cfg.agc_p
        else None
    )
    clip_drive_db = float(rng.uniform(*cfg.clip_drive_db)) if rng.random() < cfg.clip_p else None
    suppression = str(rng.choice(SUPPRESSION_METHODS)) if rng.random() < cfg.suppression_p else None
    codec = str(rng.choice(list(cfg.codec_shares), p=list(cfg.codec_shares.values())))
    return {
        "condition": condition,
        "snr_db": snr_db,
        "dither_dbfs": dither_dbfs,
        "transients": transients,
        "room": room,
        "handset": handset,
        "agc": agc,
        "clip_drive_db": clip_drive_db,
        "suppression": suppression,
        "codec": codec,
        "bitrate": _draw_bitrate(codec, cfg, rng),
        "band": "narrow_leg" if codec == "amr_nb" else "wide",
    }


def _draw_segments(
    clip: Clip, total_n: int, cfg: BuildConfig, talkers: TalkerPool, rirs: RirPool | None, rng: np.random.Generator
) -> tuple[list[dict], list[Clip], bool]:
    """The competing-talker segments of one sample (ADR 0022): up to `competing_segments` of them, not overlapping,
    each at least `competing_min_segment_ms` long, their union covering `competing_coverage` of the whole sample,
    each a different reserved talker with its own low-pass and, from the clip's split, its own RIR. When the drawn
    coverage cannot hold the drawn count at that length, the count is reduced. The sample must be at least twice
    the minimum (`_holds_a_segment`). The RIRs are drawn last, so a missing tree moves nothing else. Returns the
    segments, the clip of each and the `any_language` coin of the sample.
    """
    low, high = cfg.competing_coverage
    floor_n = cfg.competing_min_segment_ms * SAMPLES_PER_MS
    # The coverage stays inside its range; a short sample takes the shortest cover that holds one segment.
    cover = round(rng.uniform(low, high) * total_n)
    cover = max(int(np.clip(cover, math.ceil(low * total_n), math.floor(high * total_n))), floor_n)
    k = min(int(rng.integers(cfg.competing_segments[0], cfg.competing_segments[1] + 1)), cover // floor_n)
    # Each segment takes the minimum, and the rest of the cover is split at k - 1 random cuts.
    extra = cover - k * floor_n
    lengths = floor_n + np.diff([0, *np.sort(rng.integers(0, extra + 1, k - 1)), extra])
    # Sorted cuts through the free samples put k blocks in order with a gap (maybe none) before each.
    cuts = np.sort(rng.integers(0, total_n - cover + 1, k))
    starts = cuts + np.cumsum(lengths) - lengths
    borrow = any_language(clip.language, rng)
    donors = talkers.draw(_donor_source(clip.source, cfg), clip.language, clip.split, k, rng, borrow=borrow)
    segments = [
        {
            "clip_id": f"{c.source}/{c.clip_id}",
            "start_n": int(start),
            "end_n": int(start + length),
            "rir_id": None,
            "lowpass_hz": float(rng.uniform(*cfg.competing_lowpass_hz)),
            "source_path": c.path,
            "source_offset_n": _read_offset(c, int(length), rng),
        }
        for c, start, length in zip(donors, starts, lengths, strict=True)
    ]
    if rirs is not None:
        for segment in segments:
            segment["rir_id"] = rirs.draw(clip.split, rng).file.relative_to(data_dir()).as_posix()
    return segments, donors, borrow


def _donor_source(source: str, cfg: BuildConfig) -> str:
    """The source whose reserved speakers are the talkers of `source`: its own, or the declared donor (FLEURS)."""
    return cfg.talker_donors.get(source, source)


def _holds_a_segment(total_n: int, cfg: BuildConfig) -> bool:
    """Whether a sample is long enough for one segment of the minimum length inside the coverage cap."""
    return math.floor(cfg.competing_coverage[1] * total_n) >= cfg.competing_min_segment_ms * SAMPLES_PER_MS


def _span(clip: Clip, chunk: Chunk | None) -> tuple[int, int]:
    """The milliseconds of `clip` a sample is cut from: the whole clip, or its `chunk`."""
    return (0, round(clip.duration_s * 1000)) if chunk is None else chunk


def _sample_id(clip: Clip, chunk: Chunk | None) -> str:
    return f"{clip.source}/{clip.clip_id}" + ("" if chunk is None else f"@{chunk.start_ms}")


def _lengths(
    clip: Clip, speech_ms: list[tuple[int, int]], cfg: BuildConfig, chunk: Chunk | None
) -> tuple[int, int, float]:
    """(`source_n`, `total_n`, `duration`) of the sample of `clip`, or of its `chunk`, from the clip alone: the draws
    never change a length. `speech_ms` are its intervals counted from the sample's start. `draw_sample` and the sizes
    pre-pass (`_clip_samples`) both take their lengths from here, so a sample hour is known before any draw.
    """
    start_ms, end_ms = _span(clip, chunk)
    source_n = round(clip.duration_s * SAMPLE_RATE) if chunk is None else (end_ms - start_ms) * SAMPLES_PER_MS
    if clip.source not in AUGMENTED_SOURCES:
        return source_n, source_n, clip.duration_s if chunk is None else (end_ms - start_ms) / 1000
    # Padding uses the word union at G = 0, so a change of G leaves the audio as it is.
    speech_s = sum(e - s for s, e in apply_gap_rule(speech_ms, 0)) / 1000
    if chunk is None:
        total_s = padded_length(speech_s, cfg.speech_fraction, max(0.0, clip.duration_s - speech_s))
    else:
        total_s = float(np.clip(speech_s / cfg.speech_fraction, *cfg.chunk_total_s))
    total_n = max(round(total_s * SAMPLE_RATE), source_n)
    return source_n, total_n, total_n / SAMPLE_RATE


def draw_sample(
    clip: Clip,
    timing: Timing,
    cfg: BuildConfig,
    pool: NoisePool | None = None,
    chunk: Chunk | None = None,
    rirs: RirPool | None = None,
    talkers: TalkerPool | None = None,
) -> dict:
    """The plan row of `clip`, or of its `chunk`; its draws come only from the seed of its sample id.

    The row's columns are the spec's split columns plus what construction reads: `source_path`, `source_offset_n`
    and `source_n` say which audio is the foreground, `speech_offset_n` where it goes inside `total_n`, and
    `speech_ms` and `mask_ms` hold the intervals counted from the foreground's start.
    Without `pool` a noise condition is named but has no noise source, without `rirs` a room has no `rir_id`, and
    without `talkers` babble, SSN and competing talkers have no donor, for tests that look only at the draws. The RIR
    is drawn from the rooms of the clip's split, after the noise; the donors of the reserved-talker conditions come
    from the split's reserved speakers and are drawn from their own stream.
    """
    sample_id = _sample_id(clip, chunk)
    seed = sample_seed(cfg.global_seed, cfg.plan_version, sample_id)
    start_ms, end_ms = _span(clip, chunk)
    speech_ms, mask_ms = rebase(timing.speech_ms, start_ms, end_ms), rebase(timing.mask_ms, start_ms, end_ms)
    source_n, total_n, duration = _lengths(clip, speech_ms, cfg, chunk)
    row = {
        "sample_id": sample_id,
        "clip_id": clip.clip_id,
        "split": clip.split,
        "rank": rank(sample_id),
        "seed": seed,
        "source": clip.source,
        "language": clip.language,
        "speaker": clip.speaker,
        "licence": clip.licence,
        "aligner": timing.provenance,
        # Frame labels (LibriVAD) and turn-based sources (CallHome) are used as given, with no gap rule (ADR 0022).
        "gap_ms": 0 if timing.kind in ("frame", "turn") else cfg.gap_ms,
        "byte_offset": None,
        "byte_length": None,
        "row_in_file": clip.row_in_file,
        "labels": None,
        # A draw knows no tier: `run_plan` sets both flags once the whole build is sized.
        "in_small": None,
        "in_medium": None,
        "shard": None,
        "tir_db": None,
        "baseline_snr_db": None,
        "rir_id": None,
        "codec_delay_ms": None,
        "segments": [],
        "talker_spares": [],
        "talker_used": [],
        "source_path": clip.path,
        "source_offset_n": round(clip.offset_s * SAMPLE_RATE) + start_ms * SAMPLES_PER_MS,
        "source_n": source_n,
        "speech_ms": speech_ms,
        "mask_ms": mask_ms,
        "noise_source_ids": [],
        "noise_offsets": [],
    }
    if clip.source not in AUGMENTED_SOURCES:
        return row | {
            "treatment": "as_is",
            "audio_filepath": clip.path,
            "audio_format": "file" if clip.row_in_file is None else "callhome_parquet",
            "offset": clip.offset_s + start_ms / 1000,
            "duration": duration,
            "speech_ratio": speech_ratio(speech_ms, end_ms - start_ms),
            "speech_offset_n": 0,
            "total_n": total_n,
            "condition": "as_is",
            "snr_db": None,
            "dither_dbfs": None,
            "transients": [],
            "room": False,
            "handset": None,
            "agc": None,
            "clip_drive_db": None,
            "suppression": None,
            "codec": "none",
            "bitrate": None,
            "band": getattr(SOURCES.get(clip.source), "BAND", "wide"),
        }

    rng = np.random.default_rng(seed)
    # Each draw is appended after the ones before it, so adding one leaves the values drawn so far unchanged. A
    # whole-ms offset keeps labels exact.
    speech_offset_n = SAMPLES_PER_MS * int(rng.integers((total_n - source_n) // SAMPLES_PER_MS + 1))
    drawn = _draw_mix_and_chain(cfg, total_n, rng)
    if drawn["condition"] == "competing" and not _holds_a_segment(total_n, cfg):
        # Under 0.4 s at the default: no segment fits the coverage cap. The row already has its dither.
        drawn["condition"] = "clean"
    if pool is not None and drawn["condition"] in NOISE_SET_OF:
        noise = pool.draw(drawn["condition"], clip.split, rng)
        row["noise_source_ids"] = [noise.source_id(data_dir())]
        row["noise_offsets"] = [noise.offset_n]
    if rirs is not None and drawn["room"]:
        row["rir_id"] = rirs.draw(clip.split, rng).file.relative_to(data_dir()).as_posix()
    if talkers is not None and drawn["condition"] in TALKER_CONDITIONS:
        columns, reads, borrow = _draw_talkers(
            clip, drawn["condition"], total_n, cfg, talkers, rirs, np.random.default_rng([seed, _TALKER_STREAM])
        )
        spare_rng = np.random.default_rng([seed, _SPARE_STREAM])
        row |= columns | {"talker_spares": _draw_spares(clip, reads, borrow, cfg, talkers, spare_rng)}
    return (
        row
        | {
            "treatment": "augmented",
            "audio_filepath": None,
            "audio_format": "flac_tar",
            "offset": 0.0,
            "duration": duration,
            "speech_ratio": speech_ratio(speech_ms, total_n // SAMPLES_PER_MS),
            "speech_offset_n": speech_offset_n,
            "total_n": total_n,
        }
        | drawn
    )


def _draw_talkers(
    clip: Clip,
    condition: str,
    total_n: int,
    cfg: BuildConfig,
    talkers: TalkerPool,
    rirs: RirPool | None,
    rng: np.random.Generator,
) -> tuple[dict, list[tuple[Clip, int]], bool]:
    """The row columns of a reserved-talker condition, per talker read its clip and the samples it reads, and the
    `any_language` coin of the sample.
    Babble and SSN name their donor files in `noise_source_ids` with the sample each is read from in `noise_offsets`;
    a competing talker has `segments` and a TIR.
    """
    if condition == "competing":
        tir_db = float(rng.uniform(*cfg.competing_tir_db))
        segments, donors, borrow = _draw_segments(clip, total_n, cfg, talkers, rirs, rng)
        spans = [segment["end_n"] - segment["start_n"] for segment in segments]
        return {"tir_db": tir_db, "segments": segments}, list(zip(donors, spans, strict=True)), borrow
    wanted = cfg.babble_talkers if condition == "babble" else 1
    borrow = any_language(clip.language, rng)
    donors = talkers.draw(_donor_source(clip.source, cfg), clip.language, clip.split, wanted, rng, borrow=borrow)
    columns = {
        "noise_source_ids": [c.path for c in donors],
        "noise_offsets": [_read_offset(c, total_n, rng) for c in donors],
    }
    return columns, [(c, total_n) for c in donors], borrow


def _read_offset(clip: Clip, span_n: int, rng: np.random.Generator) -> int:
    """The sample of the file of `clip` that a read of `span_n` samples starts at."""
    return round(clip.offset_s * SAMPLE_RATE) + talker_offset(clip, span_n, rng)


def _draw_spares(
    clip: Clip,
    reads: list[tuple[Clip, int]],
    borrow: bool,
    cfg: BuildConfig,
    talkers: TalkerPool,
    rng: np.random.Generator,
) -> list[list[dict]]:
    """Per talker read of the sample of `clip`, up to `TALKER_SPARES` other reads for `construct` to try when the
    primary is silent: reserved clips drawn by the rules of the primaries and with their coin `borrow`, none of
    them a clip the sample has already, each with its own offset over the span of its read.
    """
    taken = [donor for donor, _ in reads]
    source = _donor_source(clip.source, cfg)
    spares = []
    for _, span_n in reads:
        donors = talkers.draw(source, clip.language, clip.split, TALKER_SPARES, rng, taken=taken, borrow=borrow)
        taken += donors
        spares.append([{"source_path": c.path, "source_offset_n": _read_offset(c, span_n, rng)} for c in donors])
    return spares


def _has_speech_frame(timing: Timing, start_ms: int, end_ms: int) -> bool:
    speech, mask = rebase(timing.speech_ms, start_ms, end_ms), rebase(timing.mask_ms, start_ms, end_ms)
    return bool((rasterise(speech, mask, (end_ms - start_ms) * SAMPLES_PER_MS) == 1).any())


def _cutting(source: str) -> str | None:
    return getattr(SOURCES.get(source), "CUTTING", None)


def _inside(timing: Timing, duration_ms: int) -> Timing:
    """`timing` inside the clip: the adapter's timeline may round a millisecond past it."""
    return dataclasses.replace(
        timing, speech_ms=rebase(timing.speech_ms, 0, duration_ms), mask_ms=rebase(timing.mask_ms, 0, duration_ms)
    )


def _is_split_over(clip: Clip) -> bool:
    """Whether `clip` is an as-is clip long enough to be cut at its word gaps."""
    return _cutting(clip.source) == "split_over" and round(clip.duration_s * 1000) > MAX_CHUNK_S * 1000


def _needs_timing(clip: Clip) -> bool:
    """Whether the samples of `clip` depend on its timing: an augmented sample's length follows its speech, and a long
    as-is clip is cut at its word gaps.
    """
    return clip.source in AUGMENTED_SOURCES or _is_split_over(clip)


def _pieces(
    clip: Clip, timing: Timing, cfg: BuildConfig, counts: Counter | None = None
) -> list[tuple[Timing, Chunk | None]]:
    """The samples of one clip that is not reserved, as (timing, chunk) in order; a `chunk` of None is the whole clip.

    An as-is clip above 30 s of a `split_over` source is cut at word gaps and not padded (a clip without a word stays
    whole). An augmented sample only exists if a frame of it is speech, and a chunk of a `cut_long` source also needs
    `cfg.min_chunk_speech_s` of speech, since one word in a padded sample teaches nothing. `counts` adds up the chunks
    left out, as `short_chunks` and `masked_chunks`. `clip_rows` draws a row of each piece and the sizes pre-pass
    only measures it, so both see the same samples.
    """
    duration_ms = round(clip.duration_s * 1000)
    if clip.source not in AUGMENTED_SOURCES:
        if _is_split_over(clip):
            inside = _inside(timing, duration_ms)
            return [(inside, c) for c in split_over(inside, end_ms=duration_ms)] or [(timing, None)]
        return [(timing, None)]
    if _cutting(clip.source) != "cut_long":
        return [(timing, None)] if _has_speech_frame(timing, 0, duration_ms) else []
    inside = _inside(timing, duration_ms)
    counts = Counter() if counts is None else counts
    pieces: list[tuple[Timing, Chunk | None]] = []
    # The default G of `cut_long`, never cfg.gap_ms: ablating G must change labels and leave the audio identical.
    for c in cut_long(inside, cfg.max_chunk_speech_s, max_span_s=cfg.chunk_total_s[1]):
        chunk = Chunk(c.start_ms, min(c.end_ms, duration_ms))
        speech_ms = sum(e - s for s, e in apply_gap_rule(rebase(inside.speech_ms, *chunk), 0))
        if speech_ms < round(cfg.min_chunk_speech_s * 1000):
            counts["short_chunks"] += 1
        elif not _has_speech_frame(inside, *chunk):
            counts["masked_chunks"] += 1
        else:
            pieces.append((inside, chunk))
    return pieces


def clip_rows(
    clip: Clip,
    timing: Timing,
    cfg: BuildConfig,
    pool: NoisePool | None = None,
    counts: Counter | None = None,
    rirs: RirPool | None = None,
    talkers: TalkerPool | None = None,
) -> list[dict]:
    """The rows of one clip, one for each of its `_pieces`: none if it is reserved."""
    if clip.reserved:
        return []
    return [draw_sample(clip, t, cfg, pool, chunk, rirs, talkers) for t, chunk in _pieces(clip, timing, cfg, counts)]


def _clip_samples(clip: Clip, timing: Timing | None, cfg: BuildConfig) -> list[tuple[str, int, float]]:
    """(`sample_id`, `source_n`, `duration`) of the rows `clip_rows` draws for `clip`, without a draw. A reserved clip
    and one under `MIN_CLIP_N` (which `plan` leaves out first) have none. An as-is clip that is not cut
    (`_needs_timing`) needs no `timing`.
    """
    if clip.reserved or _is_short(clip):
        return []
    if timing is None:
        if _needs_timing(clip):
            raise ValueError(f"{clip.source}/{clip.clip_id}: its samples need the clip's timing")
        pieces: Sequence[tuple[Timing | None, Chunk | None]] = [(None, None)]
    else:
        pieces = _pieces(clip, timing, cfg)
    samples: list[tuple[str, int, float]] = []
    for t, chunk in pieces:
        speech_ms = [] if t is None else rebase(t.speech_ms, *_span(clip, chunk))
        source_n, _, duration = _lengths(clip, speech_ms, cfg, chunk)
        samples.append((_sample_id(clip, chunk), source_n, duration))
    return samples


def assign_shards(frame: pl.DataFrame, bytes_per_hour: float, target_bytes: int = 1_000_000_000) -> pl.DataFrame:
    """`frame` sorted by rank, with each augmented row's `shard` as `<source>/<split>/<tier>/<number>`, the tar's path
    under `data/`. The tier is the smallest that holds the row: `small` if `in_small`, else `medium` if `in_medium`,
    else `big`, so a tier is built by its shards and those of the tiers below it.

    Shards fill in rank order within a (source, split, tier), so an early stop leaves a clean prefix and a source's
    shards do not move when another source is planned. A new shard starts once the target is reached, so one can pass
    it by its last sample, and numbers have no holes. As-is rows have none.
    """
    augmented = pl.col("treatment") == "augmented"
    small, medium, big = TIERS_ORDER
    tier = pl.when("in_small").then(pl.lit(small)).when("in_medium").then(pl.lit(medium)).otherwise(pl.lit(big))
    group = ["source", "split", "_tier"]
    size = pl.when(augmented).then((pl.col("duration") / 3600 * bytes_per_hour).round()).otherwise(0).cast(pl.Int64)
    number = pl.col("_number").rank("dense").over(group) - 1
    return (
        frame.sort("rank")
        .with_columns(_tier=tier)
        .with_columns(_number=size.cum_sum().shift(1, fill_value=0).over(group) // target_bytes)
        .with_columns(
            shard=pl.when(augmented).then(
                pl.format("{}/{}/{}/{}", "source", "split", "_tier", number.cast(pl.String).str.zfill(5))
            )
        )
        .drop("_tier", "_number")
    )


def shard_tier(shard: str) -> str:
    """The tier of a shard named by `assign_shards`: its third `/` segment."""
    return shard.split("/")[2]


def _read_tables(paths: list[Path], columns: list[str] | None = None) -> pl.DataFrame:
    return pl.concat(asyncio.run(read_parquets(paths, columns)))


def _kept_ids(words: Path) -> set[str]:
    """The clips `align` kept a timing for."""
    paths = sorted(words.glob("*/*.parquet"))
    return set(_read_tables(paths, ["clip_id"])["clip_id"]) if paths else set()


def _failing_languages(cfg: BuildConfig, name: str, index: pl.DataFrame) -> tuple[list[str], list[str]]:
    """The languages of an MFA source that fail `cfg.quality_bar`, and those that did not calibrate. A failing language
    is dropped whatever its pool (owner, 2026-11-21: no pool-size exception). A language that did not calibrate fails
    the bar like any other; the second list names it so that it is never dropped silently.
    """
    bar = cfg.quality_bar
    assert bar is not None
    manifest = read_manifest(work_dir(cfg) / "words" / name)
    if not manifest or "languages" not in manifest:
        raise FileNotFoundError(f"{name} has no align manifest under words/{name}: run the align stage first")
    # The align manifest merges the languages of partial runs, so a language with tables and no entry has no finished
    # run (another host may still be aligning it) or was judged by a manifest the merge did not yet protect.
    # A held-out language is judged by no align run, and the plan drops its clips.
    if unjudged := unjudged_languages(work_dir(cfg) / "words" / name, manifest, cfg.held_for(name)):
        raise ValueError(
            f"{name} has words tables for {unjudged} that the align manifest does not judge: let the align run that "
            "holds them finish, or run align for them (a partial run adds its languages to the manifest)"
        )
    # A language with nothing on disk (its lane never began, or died before writing) would leave as `not_aligned`.
    if unknown := unaligned_languages(index["language"].unique(), manifest, cfg.held_for(name)):
        raise ValueError(
            f"{name}: the index has {unknown}, neither judged by the align manifest nor held out: align them"
        )
    dropped, uncalibrated = [], []
    for language, stats in sorted(manifest["languages"].items()):
        figures = bar_figures(stats)
        if not figures.calibrated:
            uncalibrated.append(language)
        if not (figures.calibrated and bar.passes(figures.failure_rate)):
            dropped.append(language)
    return dropped, uncalibrated


def _is_short(clip: Clip) -> bool:
    return round(clip.duration_s * SAMPLE_RATE) < MIN_CLIP_N


def _surviving_clips(
    cfg: BuildConfig, name: str, index: pl.DataFrame, failed: Collection[str] = ()
) -> tuple[list[Clip], Counter]:
    """The clips of an MFA source that have a timing, in language order, and how many were left out and why.

    `align` caps each speaker per language, which is an upper bound. The cap that counts is `apply_cap_rank` keyed
    (source, speaker) over the clips that kept a timing, in rank order. Both stages count audio seconds
    (`duration_s`), because `align` decides before any alignment exists; non-MFA sources (SWC, AMI, CallHome, VOiCES,
    LibriVAD) count speech seconds in `index`. A clip
    without a transcript has fixed labels from the adapter and needs no table. Reserved clips are counted here:
    they are never foreground. The clips of a language in `failed` and those under `MIN_CLIP_N` samples are left out
    before the cap, so they use none of a speaker's allowance.
    """
    words = work_dir(cfg) / "words" / name
    if not words.is_dir():
        raise FileNotFoundError(f"{name} is labelled by MFA and {words} does not exist: run the align stage first")
    # A manifest entry only says some run judged the language: a stopped re-align leaves its old figures beside
    # partial tables, so every batch must have its table before anything is planned.
    if unfinished := _unfinished(work_dir(cfg) / "words", name, cfg.held_for(name)):
        raise ValueError(
            f"align is not finished, so `plan` would read partial tables; finish it: {'; '.join(unfinished)}"
        )
    kept = _kept_ids(words)
    # Only finished batches: a drop table whose words table is missing belongs to a batch a kill cut short.
    dropped = {
        clip_id
        for path in _dropped_files(work_dir(cfg))
        if path.parents[2].name == name
        for clip_id in asyncio.run(read_parquet(path, ["clip_id"]))["clip_id"]
    }
    counts: Counter = Counter()
    # shortcut: the clips that kept a timing are all held at once for the cap, about 0.5 KB each; batch by speaker
    # if a source reaches tens of millions of them.
    labelled: list[Clip] = []
    for row in index.iter_rows(named=True):
        clip = Clip(**row)
        if clip.reserved:
            counts["reserved"] += 1
        elif clip.language in failed:
            counts["failed_language"] += 1
        elif clip.transcript is None or clip.clip_id in kept:
            # Left out before the cap, so a clip that is no sample uses none of a speaker's allowance.
            if _is_short(clip):
                counts["short_clips"] += 1
            else:
                labelled.append(clip)
        else:
            counts["dropped_by_align" if clip.clip_id in dropped else "not_aligned"] += 1
    capped = list(apply_cap_rank(labelled))
    counts["over_cap"] = len(labelled) - len(capped)
    return sorted(capped, key=lambda c: c.language), counts


class _MfaTimings:
    """The timings of one MFA source: its words tables, one language in memory at a time (clips come in language
    order), and the adapter's `timings` for the clips without a transcript.
    """

    def __init__(self, cfg: BuildConfig, name: str, module: ModuleType):
        self._words, self._name, self._module = work_dir(cfg) / "words" / name, name, module
        self._language: str | None = None
        self._table: dict[str, Timing] = {}

    def _load(self, language: str) -> None:
        # shortcut: a whole language's timings are held at once, about 1 KB per clip; read the tables per batch of
        # speakers if one language reaches millions of kept clips.
        paths = sorted((self._words / language).glob("*.parquet"))
        frame = _read_tables(paths) if paths else pl.DataFrame(schema=WORDS_SCHEMA)
        self._table = {
            r["clip_id"]: Timing(
                r["clip_id"],
                r["kind"],
                [(w["start"], w["end"]) for w in r["speech_ms"]],
                [(m["start"], m["end"]) for m in r["mask_ms"]],
                json.loads(r["metrics"]),
                r["provenance"],
            )
            for r in frame.iter_rows(named=True)
        }
        self._language = language

    def __call__(self, clips: list[Clip]) -> Iterator[Timing]:
        unlabelled = [c for c in clips if c.transcript is None]
        if unlabelled and not hasattr(self._module, "timings"):
            raise ValueError(f"{self._name}: {unlabelled[0].clip_id!r} has no transcript and the adapter no timings")
        fixed = {t.clip_id: t for t in self._module.timings(raw_dir(self._name), unlabelled)} if unlabelled else {}
        for clip in clips:
            if clip.transcript is None:
                yield fixed[clip.clip_id]
                continue
            if clip.language != self._language:
                self._load(clip.language)
            yield self._table[clip.clip_id]


@dataclasses.dataclass
class _Opened:
    """A source ready to be walked, which `_plan_source` and the sizes pre-pass both start from: its clips after every
    rule that needs no draw (held-out and failing languages, drop by align, the speaker cap, reserved clips), their
    timings, and what was left out and why.
    """

    batches: Iterator[list[Clip]]
    timings: Callable[[list[Clip]], Iterable[Timing]]
    counts: Counter
    kinds: list[str]
    failure: dict
    total: int
    held: dict[str, str]


def _open_source(cfg: BuildConfig, name: str) -> _Opened:
    module = SOURCES[name]
    fields = [f.name for f in dataclasses.fields(Clip)]
    index = asyncio.run(read_parquet(work_dir(cfg) / "index" / f"{name}.parquet", fields))
    total = index.height
    # Languages held out of this source (an owner hold) are never planned; their clips stay in the index, counted here.
    held = cfg.held_for(name)
    index = index.filter(~pl.col("language").is_in(list(held)))
    held_out_clips = total - index.height
    counts: Counter = Counter()
    kinds = ["reserved", "short_clips", "without_sample", "short_chunks", "masked_chunks", "held_out_language"]
    batches: Iterator[list[Clip]]
    timings: Callable[[list[Clip]], Iterable[Timing]]
    bar = cfg.quality_bar
    failed, uncalibrated = _failing_languages(cfg, name, index) if module.MFA_ALIGNED and bar is not None else ([], [])
    # The thresholds beside the result: a plan manifest says which bar its dropped languages failed.
    failure: dict = {
        "quality_bar": None if bar is None else bar.thresholds(),
        "failure_rule": "not applied: no quality bar set",
    }
    if bar is not None:
        failure |= {"failure_rule": "applied", "failed_languages": failed, "uncalibrated_languages": uncalibrated}
    if module.MFA_ALIGNED:
        survivors, counts = _surviving_clips(cfg, name, index, failed)
        batches = (survivors[i : i + _CLIPS_PER_BATCH] for i in range(0, len(survivors), _CLIPS_PER_BATCH))
        timings = _MfaTimings(cfg, name, module)
        kinds += ["failed_language", "dropped_by_align", "not_aligned", "over_cap"]
    else:
        slices = index.iter_slices(_CLIPS_PER_BATCH)
        batches = ([Clip(**row) for row in batch.iter_rows(named=True)] for batch in slices)
        timings = lambda clips: module.timings(raw_dir(name), clips)  # noqa: E731
    counts["held_out_language"] = held_out_clips
    return _Opened(batches, timings, counts, kinds, failure, total, held)


def _check_order(name: str, clip: Clip, timing: Timing) -> None:
    if timing.clip_id != clip.clip_id:
        raise ValueError(f"{name}: timings out of clip order at {clip.clip_id!r}, got {timing.clip_id!r}")


# What the re-split moves together, from the adapter's `RESPLIT_UNIT`. An AMI clip id starts with its meeting
# (`ES2008a.Headset-0`), and the first six characters are the session the official partition splits by.
_UNIT_OF: dict[str, Callable[[Clip], str | None]] = {
    "speaker": lambda c: c.speaker,
    "session": lambda c: c.clip_id[:6],
    "call": lambda c: c.clip_id,
}


def _unit(clip: Clip) -> str | None:
    """The unit of `clip` that the re-split moves whole, or None if the clip never moves."""
    kind = getattr(SOURCES.get(clip.source), "RESPLIT_UNIT", None)
    return None if kind is None else _UNIT_OF[kind](clip)


def _moved(clip: Clip, moves: Mapping[tuple[str, str], str]) -> Clip:
    """`clip` in the split the re-split gave its unit. A reserved clip stays: it has no sample."""
    unit = None if clip.reserved else _unit(clip)
    split = moves.get((clip.source, unit), clip.split) if unit is not None else clip.split
    return clip if split == clip.split else dataclasses.replace(clip, split=split)


def _plan_source(
    cfg: BuildConfig,
    name: str,
    pool: NoisePool,
    rirs: RirPool | None,
    talkers: TalkerPool | None,
    moves: Mapping[tuple[str, str], str],
) -> tuple[list[pl.DataFrame], dict]:
    """The rows of one source as frames, and its counts. Clips, timings and row dicts stay in memory only per batch:
    a dict is about 4 KB, which at 15 M rows would cost over 60 GB. The clips are in the splits the re-split gave them.
    """
    source = _open_source(cfg, name)
    counts = source.counts
    frames: list[pl.DataFrame] = []
    rows: list[dict] = []
    moved_s = 0.0
    for clips in source.batches:
        for clip, timing in zip(clips, source.timings(clips), strict=True):
            _check_order(name, clip, timing)
            if not clip.reserved and _is_short(clip):
                counts["short_clips"] += 1
                continue
            planned = _moved(clip, moves)
            sample_rows = clip_rows(planned, timing, cfg, pool, counts, rirs, talkers)
            rows += sample_rows
            counts["reserved"] += clip.reserved
            counts["without_sample"] += not sample_rows and not clip.reserved
            if planned is not clip and sample_rows:
                counts["moved_clips"] += 1
                moved_s += sum(r["duration"] for r in sample_rows)
            if len(rows) >= _ROWS_PER_FRAME:
                frames.append(pl.DataFrame(rows, schema=PLAN_SCHEMA))
                rows = []
    frames.append(pl.DataFrame(rows, schema=PLAN_SCHEMA))
    return frames, {
        "clips": source.total,
        **{k: counts[k] for k in source.kinds},
        # Beside the counts: language to the reason it was held out, for the report.
        "held_out_languages": source.held,
        **({"held_out_note": HELD_OUT_TALKER_NOTE} if source.held else {}),
        **source.failure,
        "resplit": {
            "units_moved": sum(source_name == name for source_name, _ in moves),
            "clips_moved": counts["moved_clips"],
            "hours_moved": round(moved_s / 3600, 3),
        },
    }


# One row per sample `clip_rows` would draw, after every rule `plan` applies. `source_n` (16 kHz samples of source audio
# the sample is cut from) and `duration` (seconds of the sample) are those of the drawn row. `split` is the index's,
# before the re-split; `unit` is what the re-split moves whole (`RESPLIT_UNIT`), None for a clip that never moves.
SAMPLE_SIZE_SCHEMA = {
    "source": pl.Categorical,
    "language": pl.Categorical,
    "speaker": pl.String,
    "clip_id": pl.String,
    "sample_id": pl.String,
    "split": pl.Categorical,
    "treatment": pl.Categorical,
    "rank": pl.UInt64,
    "source_n": pl.Int64,
    "duration": pl.Float64,
    "unit": pl.String,
}
# `SAMPLE_SIZE_SCHEMA` by clip: the number of its samples, the hours of source audio they are cut from and their hours.
SIZE_SCHEMA = {
    "source": pl.Categorical,
    "language": pl.Categorical,
    "speaker": pl.String,
    "clip_id": pl.String,
    "split": pl.Categorical,
    "treatment": pl.Categorical,
    "clip_rank": pl.UInt64,
    "samples": pl.Int64,
    "kept_h": pl.Float64,
    "sample_h": pl.Float64,
    "unit": pl.String,
}


def _size_rows(cfg: BuildConfig, name: str) -> Iterator[tuple]:
    """The sample size rows of one source in the order of `SAMPLE_SIZE_SCHEMA`. Timings are read only for the clips
    that `_needs_timing`: every other clip is one sample, as long as the index says.
    """
    source = _open_source(cfg, name)
    treatment = "augmented" if name in AUGMENTED_SOURCES else "as_is"
    for clips in source.batches:
        # A reserved clip and one under `MIN_CLIP_N` give no sample, whatever its timing says.
        kept = [c for c in clips if not c.reserved and not _is_short(c)]
        timed = [c for c in kept if _needs_timing(c)]
        timings: dict[str, Timing] = {}
        # No call without a clip: `strict` would still start the adapter's generator, and VOiCES reads tables first.
        for clip, timing in zip(timed, source.timings(timed) if timed else [], strict=True):
            _check_order(name, clip, timing)
            timings[clip.clip_id] = timing
        for clip in kept:
            for sample_id, source_n, duration in _clip_samples(clip, timings.get(clip.clip_id), cfg):
                yield (
                    name, clip.language, clip.speaker, clip.clip_id, sample_id, clip.split,
                    treatment, rank(sample_id), source_n, duration, _unit(clip),
                )  # fmt: skip


def sample_sizes(cfg: BuildConfig) -> pl.DataFrame:
    """The table of `SAMPLE_SIZE_SCHEMA` of every source of `cfg`, without a draw: the re-split of `plan` and what comes
    after it are functions of it. Reads the index of every source and the timings of the clips that `_needs_timing`.
    """
    frames: list[pl.DataFrame] = []
    for name in cfg.sources:
        rows: list[tuple] = []
        for row in _size_rows(cfg, name):
            rows.append(row)
            if len(rows) >= _ROWS_PER_FRAME:
                frames.append(pl.DataFrame(rows, schema=SAMPLE_SIZE_SCHEMA, orient="row"))
                rows = []
        frames.append(pl.DataFrame(rows, schema=SAMPLE_SIZE_SCHEMA, orient="row"))
    samples = pl.concat(frames)
    ids = samples["sample_id"]
    if ids.n_unique() != samples.height:
        raise ValueError(f"sample id {ids.filter(ids.is_duplicated())[0]!r} is repeated in the sizes of {cfg.name}")
    return samples


def clip_sizes(samples: pl.DataFrame) -> pl.DataFrame:
    """The table of `SIZE_SCHEMA` of the clips of `samples` (`sample_sizes`), in the order of their first sample."""
    clips = samples.group_by("source", "clip_id", maintain_order=True).agg(
        pl.col("language", "speaker", "split", "treatment", "unit").first(),
        samples=pl.len().cast(pl.Int64),
        kept_h=pl.col("source_n").sum() / SAMPLE_RATE / 3600,
        sample_h=pl.col("duration").sum() / 3600,
    )
    clip_rank = pl.col("clip_id").map_elements(rank, return_dtype=pl.UInt64)
    return clips.with_columns(clip_rank=clip_rank).select(list(SIZE_SCHEMA))


def _after_resplit(sizes: pl.DataFrame, moves: Mapping[tuple[str, str], str]) -> pl.DataFrame:
    """`sizes` with `split` the one each unit has after the re-split, as `_moved` gives it to the clips of a plan."""
    moved = pl.DataFrame(
        [(source, unit, split) for (source, unit), split in moves.items()],
        schema={"source": pl.String, "unit": pl.String, "moved": pl.String},
        orient="row",
    )
    return (
        sizes.cast({"source": pl.String, "split": pl.String})
        .join(moved, on=["source", "unit"], how="left")
        .with_columns(split=pl.coalesce("moved", "split"))
        .drop("moved")
    )


def _with_tiers(rows: pl.DataFrame, flags: pl.DataFrame) -> pl.DataFrame:
    """`rows` with `in_small` and `in_medium` of their sample from `flags` (`select_tiers`, beside the `sized_source_n`
    and `sized_duration` the sizes pass gave each sample), in the order of `PLAN_SCHEMA`. A row without flags, with two
    lines of flags or with other lengths than its size means the sizes and the draw disagree on the samples.
    """
    joined = rows.drop("in_small", "in_medium").join(flags, on="sample_id", how="left", maintain_order="left")
    if joined.height != rows.height:
        twice = joined["sample_id"].filter(joined["sample_id"].is_duplicated())[0]
        raise ValueError(f"sample {twice!r} has two lines of tier flags: the sizes table repeats it")
    unflagged = joined.filter(pl.col("in_small").is_null() | pl.col("in_medium").is_null())["sample_id"]
    if unflagged.len():
        raise ValueError(
            f"{unflagged.len()} plan rows have no tier flags, first {unflagged[0]!r}: the sizes and the draw disagree "
            "on the samples"
        )
    # The tiers counted the sizes' lengths, so a drawn row of other lengths has hours its tier does not count.
    other = (pl.col("source_n") != pl.col("sized_source_n")) | (pl.col("duration") != pl.col("sized_duration"))
    if (off := joined.filter(other)["sample_id"]).len():
        raise ValueError(
            f"{off.len()} plan rows have other lengths than their sizes, first {off[0]!r}: the sizes and the draw "
            "disagree on the samples"
        )
    return joined.select(list(PLAN_SCHEMA))


def reserved_speakers(cfg: BuildConfig) -> set[tuple[str, str, str]]:
    """(source, speaker, split) of every reserved clip in the index of the sources of `cfg`, whatever the language and
    whether or not it is held out: a held-out language still donates talkers.
    """
    found: set[tuple[str, str, str]] = set()
    for name in cfg.sources:
        path = work_dir(cfg) / "index" / f"{name}.parquet"
        people = asyncio.run(
            read_parquet(path, ["speaker", "split"], pl.col("reserved") & pl.col("speaker").is_not_null())
        )
        found |= {(name, speaker, split) for speaker, split in people.unique().iter_rows()}
    return found


def _needs_talkers(cfg: BuildConfig, names: Sequence[str] | None = None) -> list[str]:
    """The augmented sources among `names` (default: all of `cfg`) that have a talker condition to draw."""
    wanted = any(cfg.condition_shares.get(c, 0) > 0 for c in TALKER_CONDITIONS)
    return [name for name in resolve_sources(cfg, names) if wanted and name in AUGMENTED_SOURCES]


def _check_donors(cfg: BuildConfig, names: Sequence[str]) -> None:
    """Refuse, before any source is planned, a donor source the config lacks."""
    for name in _needs_talkers(cfg, names):
        donor = _donor_source(name, cfg)
        if donor not in cfg.sources:
            raise ValueError(f"{cfg.name}: the talkers of {name} come from {donor}, which is not in its sources")


def _talker_pool(cfg: BuildConfig) -> TalkerPool:
    """The reserved clips and language speaker counts of the donor sources of `cfg`, from their index tables: of every
    source of the build, since the re-split asks whether a source can draw talkers in a split whichever sources the
    run plans. Only augmented sources donate: AMI and VoxPopuli clips are spans of recordings with other speakers in
    them, CallHome audio is not a file, and LibriVAD and VOiCES reserve no speaker.
    """
    fields = [f.name for f in dataclasses.fields(Clip)]
    donors = sorted({_donor_source(name, cfg) for name in _needs_talkers(cfg)})
    clips: list[Clip] = []
    speakers: dict[tuple[str, str], int] = {}
    for name in donors:
        path = work_dir(cfg) / "index" / f"{name}.parquet"
        people = asyncio.run(read_parquet(path, ["language", "speaker"], pl.col("speaker").is_not_null()))
        speakers |= {(name, r[0]): r[1] for r in people.group_by("language").agg(pl.col("speaker").n_unique()).rows()}
        clips += [
            Clip(**row) for row in asyncio.run(read_parquet(path, fields, pl.col("reserved"))).iter_rows(named=True)
        ]
    return TalkerPool(clips, speakers, cfg.babble_min_speakers)


def _can_draw_talkers(cfg: BuildConfig, talkers: TalkerPool | None) -> Callable[[str, str], bool]:
    """Whether a source can draw its talkers in a split, which the re-split asks before it moves a speaker there: its
    donor has a reserved clip in the split. A source without a talker condition always can.
    """
    donors = {name: _donor_source(name, cfg) for name in _needs_talkers(cfg)}
    return lambda source, split: talkers is None or source not in donors or talkers.has(donors[source], split)


def _check_talker_splits(
    cfg: BuildConfig,
    names: Sequence[str],
    pool: TalkerPool,
    sizes: pl.DataFrame,
    moves: Mapping[tuple[str, str], str],
) -> None:
    """Every (source, split) of `names` with a planned row, in the splits of the re-split, must have a reserved clip to
    draw talkers from, checked before any source is planned so that a plan never stops half way.
    """
    for name in _needs_talkers(cfg, names):
        units = sizes.filter(pl.col("source") == name).select("split", "unit").unique().iter_rows()
        planned = {moves.get((name, unit), split) for split, unit in units}
        donor = _donor_source(name, cfg)
        if lacking := sorted(s for s in planned if not pool.has(donor, s)):
            raise ValueError(
                f"{cfg.name}: {name} has rows in {lacking[0]}, where {donor} has no reserved clip to draw talkers from"
            )


def _check_indexes(cfg: BuildConfig) -> None:
    """Refuse, before any source is planned, a build with a source that has no index: the re-split of one source reads
    every source.
    """
    if missing := [n for n in cfg.sources if not (work_dir(cfg) / "index" / f"{n}.parquet").is_file()]:
        raise FileNotFoundError(
            f"{cfg.name}: the re-split needs the index of every source of the build: run `dataset index` for "
            f"{', '.join(missing)}"
        )


def _check_index_caps(cfg: BuildConfig, names: Sequence[str]) -> None:
    """Refuse, before any source is planned, a non-MFA source whose index was capped at another speaker cap than the
    build's: `index` applies the cap to such a source and `plan` cannot redo it, so the plan would mix two caps. An
    index whose manifest records no cap is refused too. An MFA source is capped here, and a source with no speaker at
    all (CallHome, `"speakers": 0`) is never capped, so its index stands.
    """
    for name in names:
        if SOURCES[name].MFA_ALIGNED:
            continue
        path = work_dir(cfg) / "index" / f"{name}.manifest.json"
        manifest = json.loads(path.read_text()) if path.is_file() else {}
        if manifest.get("speakers") == 0:
            continue
        built = manifest.get("speaker_cap_hours")
        if built != SPEAKER_CAP_HOURS:
            raise ValueError(
                f"{cfg.name}: the index of {name} was capped at {built} h per speaker (None: no cap recorded) and the "
                f"build caps at {SPEAKER_CAP_HOURS} h: run `dataset index` for {name} again"
            )


def _print_summary(df: pl.DataFrame, bytes_per_hour: float) -> list[dict]:
    """Hours and estimated constructed bytes per source, split and condition; as-is sources store nothing."""
    built_s = pl.col("duration").filter(pl.col("treatment") == "augmented").sum()
    summary = (
        df.group_by("source", "split", "condition")
        .agg(samples=pl.len(), hours=pl.col("duration").sum() / 3600, bytes=built_s / 3600 * bytes_per_hour)
        .sort("source", "split", "condition")
        .to_dicts()
    )
    for s in summary:
        print(
            f"{s['source']} {s['split']} {s['condition']}: "
            f"{s['samples']} samples, {s['hours']:.2f} h, {s['bytes'] / 1e9:.2f} GB"
        )
    hours, size = sum(s["hours"] for s in summary), sum(s["bytes"] for s in summary)
    print(f"total: {df.height} samples, {hours:.2f} h, {size / 1e9:.2f} GB")
    return summary


@contextmanager
def _plan_locks(cfg: BuildConfig, names: Sequence[str]) -> Iterator[None]:
    """The share lock of every source of this run (`max_samples` cuts over all of them), taken before any is planned,
    so a source that another run is planning stops this one at once. The `construct-<build>-<source>` lock too, which
    `construct` and `publish` hold while they read the plan: a re-plan under them would change it.
    All are released at the end.
    """
    cache_dir().mkdir(parents=True, exist_ok=True)
    held: list[Path] = []
    try:
        for name in names:
            held.append(take_share_lock(f"plan-{cfg.name}-{name}"))
            held.append(take_share_lock(f"construct-{cfg.name}-{name}"))
        yield
    finally:
        for lock in held:
            lock.unlink(missing_ok=True)


def run_plan(cfg: BuildConfig, sources: Sequence[str] | None = None) -> None:
    """Write `work/<name>/plan/<source>.parquet` in rank order and `<source>.manifest.json` for each of `sources`
    (default: every source of `cfg`), from the index stage's tables, and `resplit.json` and `tiers.json`.
    `cfg.max_samples` keeps the lowest ranks over the union of the sources of this run, and each source's file holds
    its part.

    The splits of the index are first re-split per language (`resplit`), which is a function of the index and the
    timings of every source of `cfg`, so every source needs its index whatever `sources` selects. A source's rows are
    the same whichever sources are planned with it: only `max_samples`, which cuts by rank over the union, depends on
    the others.
    """
    names = resolve_sources(cfg, sources)
    wanted = {c for c, share in cfg.condition_shares.items() if share > 0}
    if unknown_conditions := sorted(wanted - _CONDITIONS):
        raise ValueError(f"no draw for condition {unknown_conditions[0]!r}; have {sorted(_CONDITIONS)}")
    for condition in sorted(wanted & NOISE_SET_OF.keys()):
        if NOISE_SET_OF[condition] not in cfg.noise:
            raise ValueError(f"{cfg.name}: condition {condition!r} needs {NOISE_SET_OF[condition]!r} in its noise sets")
    if "competing" in wanted and cfg.room_p <= 0:
        raise ValueError(f"{cfg.name}: a competing talker has an RIR of its own, which needs room_p above 0")
    if unknown := [name for name in cfg.sources if name not in SOURCES]:
        raise ValueError(f"no index adapter for source {unknown[0]!r}; have {sorted(SOURCES)}")
    _check_donors(cfg, cfg.sources)
    # The re-split reads every source, so the released tables are those of every MFA source of the build.
    mfa = [name for name in cfg.sources if SOURCES[name].MFA_ALIGNED]
    commit = commit_state(cfg, "plan")  # before any work: the full build plans only from a clean tree
    _check_indexes(cfg)
    _check_index_caps(cfg, cfg.sources)

    with _plan_locks(cfg, names):
        # The released tables or none (ADR 0024 decision 7): a table that is not the released one stops the run here.
        stamp = release_stamp(cfg, mfa)  # before the hashing, so a write during it shows too
        released = check_release(cfg, mfa) if mfa else None
        pool = NoisePool(*(raw_dir(n) if n in cfg.noise else None for n in ("demand", "wham", "musan")))
        rirs = RirPool(raw_dir("rirs")) if cfg.room_p > 0 else None
        talkers = _talker_pool(cfg) if wanted & set(TALKER_CONDITIONS) else None
        samples = sample_sizes(cfg)
        sizes = clip_sizes(samples)
        moves, resplit_report = resplit(sizes, reserved_speakers(cfg), _can_draw_talkers(cfg, talkers))
        log.info("re-split: %s", resplit_report["units"])
        if talkers is not None:
            _check_talker_splits(cfg, names, talkers, sizes, moves)
        del sizes
        # The tiers of the whole build, on the rows in the splits they will have. Only the columns they need are kept:
        # `unit` only until the re-split has joined on it.
        narrow = _after_resplit(samples.select(*SIZES_COLUMNS, "unit"), moves).drop("unit")
        del samples
        flags, tiers_report = select_tiers(narrow)
        # The lengths each sample was counted with, which its drawn row must have (`_with_tiers`).
        sized = narrow.select("sample_id", sized_source_n="source_n", sized_duration="duration")
        flags = flags.join(sized, on="sample_id", how="left", maintain_order="left")
        del narrow, sized
        log.info("tiers: languages %s", tiers_report["languages"])
        frames: list[pl.DataFrame] = []
        per_source: dict[str, dict] = {}
        for name in names:
            source_frames, per_source[name] = _plan_source(cfg, name, pool, rirs, talkers, moves)
            per_source[name]["alignment_release"] = released if name in mfa else None
            # A sample id starts with its source, so each frame is joined with the flags of its own source only.
            source_flags = flags.filter(pl.col("sample_id").str.starts_with(f"{name}/"))
            # One frame at a time (at most `_ROWS_PER_FRAME` rows): the join of the whole plan at once would hold a
            # second copy of every row beside `frames`, which at the full build is tens of GB.
            for i, frame in enumerate(source_frames):
                source_frames[i] = _with_tiers(frame, source_flags)
            # Every drawn row has one line of flags, so fewer rows than lines is a sized sample the draw never made,
            # whose hours its tier counts. More rows is a repeated sample, which the check after the draw names.
            if (drawn := sum(frame.height for frame in source_frames)) < source_flags.height:
                ids = pl.concat(frame.select("sample_id") for frame in source_frames)
                missing = source_flags.join(ids, on="sample_id", how="anti")["sample_id"]
                raise ValueError(
                    f"{name}: the draw has {drawn} samples and the sizes {source_flags.height}, first not drawn "
                    f"{missing[0]!r}: the sizes and the draw disagree on the samples"
                )
            del source_flags  # the next source is planned without it
            frames += source_frames
            del source_frames  # `frames` holds them: no name keeps a list of them once `frames` is freed
            log.info("%s: %s", name, per_source[name])
        del flags  # one line per sample of the whole build, needed no more
        assert_unchanged(cfg, mfa, stamp)  # the tables were hashed first and read since: they must be the same files

        # Sorted before the cap: `assign_shards` only sees what `max_samples` keeps. The flags are those of the whole
        # build, so a cap that cuts a language short leaves the tiers as they are.
        df = pl.concat(frames).sort("rank")
        del frames  # a second copy of every drawn row beside the sorted one
        if cfg.max_samples is not None:
            # The lowest ranks after the draw, so a kept row is the one drawn without a cap.
            df = df.head(cfg.max_samples)
        if df["sample_id"].n_unique() != df.height:
            raise ValueError("a sample id is repeated: rows would overwrite each other's rank and seed")
        bytes_per_hour = cfg.flac_mb_per_hour * 1e6
        df = assign_shards(df, bytes_per_hour)
        summary = _print_summary(df, bytes_per_hour)
        out = work_dir(cfg) / "plan"
        out.mkdir(parents=True, exist_ok=True)
        mine = {name: df.filter(pl.col("source") == name) for name in names}
        del df  # `mine` holds its rows
        asyncio.run(write_parquet({out / f"{name}.parquet": part.lazy() for name, part in mine.items()}))
        config_sha256 = config_hash(cfg)
        # The same files whichever sources this run plans: the re-split and the tiers are functions of the whole build.
        for stem, report in (("resplit", resplit_report), ("tiers", tiers_report)):
            write_json_atomic(
                out / f"{stem}.json", {"stage": "plan", "config": cfg.name, "config_sha256": config_sha256, **report}
            )
        for name, part in mine.items():
            write_json_atomic(
                out / f"{name}.manifest.json",
                {
                    "stage": "plan",
                    "config": cfg.name,
                    "source": name,
                    "config_sha256": config_sha256,
                    "plan_version": cfg.plan_version,
                    "global_seed": cfg.global_seed,
                    **commit,
                    "max_samples": cfg.max_samples,
                    "speaker_cap_hours": SPEAKER_CAP_HOURS,
                    # The re-split this plan was made under: `publish` refuses a source planned under another one.
                    "resplit_sha256": resplit_report["resplit_sha256"],
                    # The tiers too: another source's index or align can change them without the re-split.
                    "tiers_sha256": tiers_report["tiers_sha256"],
                    # The bytes of this plan file: `construct` refuses a file that is not the one planned.
                    "plan_sha256": file_hash(out / f"{name}.parquet", "sha256"),
                    **per_source[name],
                    "samples": part.height,
                    # Samples (rows, after the cap) with each flag.
                    "tiers": {"in_small": int(part["in_small"].sum()), "in_medium": int(part["in_medium"].sum())},
                    "summary": [s for s in summary if s["source"] == name],
                },
            )


def main(args: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="dataset plan", description=__doc__)
    parser.add_argument("--config", choices=tuple(CONFIGS), required=True)
    add_source_argument(parser)
    ns = parser.parse_args(args)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        run_plan(CONFIGS[ns.config], ns.source)
    except ReleaseError as error:
        raise SystemExit(str(error)) from error
