# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Scoring of finished prediction runs against the prepared labels, the results tables and the speed table."""

import hashlib
import json
import math
import os
from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from openvad_bench import bootstrap, boundaries, metrics
from openvad_bench.datasets import (
    ACCURACY_DATASETS,
    DATASETS,
    INTERPOLATE_2X,
    RESAMPLER_DELAY_KEY,
    UPSAMPLING_KEY,
    family,
)
from openvad_bench.paths import cache_dir, prepared_dir, results_dir, runs_dir, timing_dir
from openvad_bench.systems import Row
from openvad_bench_driver.digest import file_sha256


NAN = float("nan")

METRICS = ("auc", "ap", "eer", "min_dcf", "p_miss", "p_fa", "f1", "bg_far", "competing_miss")

_BOUNDARY_VALUES = (
    "onset_median_ms", "onset_p90_ms", "offset_median_ms", "offset_p90_ms", "missed_onset_share",
    "missed_offset_share", "false_off_rate", "detected_speech_s",
)  # fmt: skip
_BOUNDARY_COUNTS = (
    "segments", "onsets_scored", "offsets_scored", "missed_onsets", "merged_onsets", "missed_offsets",
    "premature_offsets", "false_speech_offs",
)  # fmt: skip
BOUNDARY_COLUMNS = (*_BOUNDARY_VALUES, *_BOUNDARY_COUNTS)

COLLAR_S = 0.25  # the width of the second pass around a turn boundary; `collar_s` is 0.0 on the primary pass

# the reference granularity G of the labels (the gap rule of the word union): the labels file of each. G = 0 exists for
# openvad-medium only and is a secondary table, `all` stratum at the primary threshold; its file is optional
LABELS_FILES = {"g200": "labels.parquet", "g0": "labels-g0.parquet"}
REFERENCES = tuple(LABELS_FILES)

# rows of another digest are dropped and their runs scored again; `score.py` renders too, so a change of a table's
# text also rescores
SCORER_SHA256 = hashlib.sha256(
    b"".join(
        Path(__file__).with_name(name).read_bytes()
        for name in ("metrics.py", "boundaries.py", "bootstrap.py", "score.py")
    )
).hexdigest()

RESULT_SCHEMA: dict[str, Any] = {
    "dataset": pl.String,
    "system": pl.String,
    "chunk_samples": pl.Int64,
    "causal": pl.Boolean,
    "binary": pl.Boolean,
    "stratum_kind": pl.String,
    "stratum": pl.String,
    "run_id": pl.String,
    "labels_sha256": pl.String,  # the labels file the row was scored against (the run id covers the manifest only)
    "reference": pl.String,  # which labels file: a key of LABELS_FILES
    "scorer_sha256": pl.String,  # the scoring code that made the row (SCORER_SHA256)
    "n_files": pl.Int64,
    "n_units": pl.Int64,
    "n_frames": pl.Int64,
    "threshold": pl.Float64,
    "prior": pl.Float64,
    "algorithmic_latency_ms": pl.Float64,
    **{f"{name}{suffix}": pl.Float64 for name in METRICS for suffix in ("", "_lo", "_hi")},
    **dict.fromkeys(_BOUNDARY_VALUES, pl.Float64),
    **dict.fromkeys(_BOUNDARY_COUNTS, pl.Int64),
    "collar_s": pl.Float64,  # 0.0 is the primary pass
    "threshold_source": pl.String,
    "resampler_delay_ms": pl.Float64,
}
# what `results_frame` fills in before NaN or None; a results file that lacks any column of the schema is stale
RESULT_DEFAULTS: dict[str, Any] = {
    "scorer_sha256": SCORER_SHA256,
    "reference": "g200",
    "collar_s": 0.0,
    "threshold_source": "default",
    "resampler_delay_ms": 0.0,
}

SPEED_SCHEMA: dict[str, Any] = {
    "system": pl.String,
    "chunk_samples": pl.Int64,
    "run_id": pl.String,
    "rtf_mean": pl.Float64,
    "rtf_std": pl.Float64,
    "push_p50_us": pl.Float64,
    "push_p99_us": pl.Float64,
    "push_max_us": pl.Float64,
    "peak_rss_mb": pl.Float64,
    "weights_bytes": pl.Int64,
    "algorithmic_latency_ms": pl.Float64,
    "empty_detector_rtf_mean": pl.Float64,
    "n_runs": pl.Int64,
    "governor": pl.String,
    "boost": pl.String,
    "co_running": pl.String,
    "lane": pl.Int64,
}

NOTE_NON_CAUSAL = (
    "(non-causal): the system needs the whole file, runs once whatever the chunk size and has no latency or speed "
    "figure; it is an upper bound, not a competitor."
)
NOTE_TASK_DIFFERENCE = (
    "Task difference: the labels mark only the dominant speaker as speech, while the reference VADs detect any speech, "
    "so a system that rightly detects a background talker counts as a false alarm here."
)
NOTE_BG_FAR = (
    "BG-FAR counts the whole talker segment as 'talker speaks': it is the share of the non-speech frames inside a "
    "competing talker's segment that a system calls speech."
)
NOTE_LIBRIVAD_INTERVALS = (
    "Intervals: the bootstrap unit is the clean utterance, and the concatenated files reuse plain utterances, so these "
    "intervals are narrower than independent units would give."
)
NOTE_GRANULARITY = {
    "openvad-medium": (
        "Reference granularity: in the word-aligned sources a pause shorter than 200 ms is speech (G = 200 ms), "
        "CallHome is turn-level (pauses inside a turn are speech) and the LibriVAD rows keep LibriVAD's own labels, so "
        "the pooled numbers mix the three."
    ),
    **dict.fromkeys(
        ("librivad-medium", "librivad-small"),
        "Reference granularity: LibriVAD's own per-sample labels, reduced to 10 ms frames by majority; no pause is "
        "closed.",
    ),
}
NOTE_BOUNDARIES = (
    "Boundary delays are in milliseconds, negative when early, pooled over the files of the row. An edge next to a "
    "masked frame or the end of a file is not scored (CallHome masks the frames around every turn change and so adds "
    "almost no boundaries). A merged onset (the detector was already on) and a premature offset (it dropped more than "
    "200 ms early and stayed off before the reference offset) are counted and not timed; other offsets are timed from "
    "where the detector turns off for good."
)
NOTE_STYLE = (
    "Read sources: MLS, Common Voice, FLEURS, SWC, LibriVAD. Spontaneous sources: AMI, CallHome, VoxPopuli (its place "
    "in this group is an assumption). VOiCES and Speech Commands are in neither group. The pooled number stays the "
    "headline."
)
NOTE_THRESHOLDS = (
    "A threshold without a mark is the system's own default, not tuned on this task: every metric of the binary "
    "decisions depends on it (P_miss, P_FA, F1, DetER, the boundary delays and counts, the false speech-off rate, "
    "BG-FAR and the competing-talker P_miss); AUC, AP, EER and minDCF do not. (dev) marks the threshold that maximises "
    "F1 on the development split."
)
NOTE_COLLAR = (
    f"Rows with a collar mask the frames within {COLLAR_S} s of a turn boundary and report frame metrics only; the "
    "boundary delays are those of the labels without the collar, because a masked frame ends a reference segment and "
    "no edge would border a non-speech frame."
)
NOTE_G0 = (
    "The primary tables label pauses shorter than 200 ms as speech (G = 200 ms); this table labels the word union "
    "(G = 0). CallHome stays turn-level in both."
)
NOTE_AVA = (
    "Labels: a frame is speech when the three speech classes (clean speech, speech with music, speech with noise) "
    "together cover more than half of it, and its class is the speech class with the largest share; frames not "
    "covered by any label are masked. The audio is the 900 s to 1800 s span of each video, mono by averaging the "
    "channels; nine labelled videos are not on the mirror and stay out. P_FA is the same for every class and is "
    "reported under all. The alignment of the label times to the audio is unverified to within about 3 to 6 frames, "
    "so the onset and offset delays of this dataset are indicative."
)
NOTE_SIMSAMU = (
    "Labels: the turns of the RTTM files; pauses inside a turn are speech. Roles are caller and regulator; both marks "
    "frames where the two speak at once. Rows with a collar of 0.25 s mask the frames around every turn boundary and "
    "report frame metrics only; the boundary delays come from the labels without the collar. The caller's speech "
    "runs through the telephone network, the regulator's does not."
)
NOTE_PICOVOICE = (
    "Labels: each 10 ms frame takes the label of the nearest 512-sample label frame by the upstream rule; unknown "
    "label frames are masked. One recording, so the row has no interval. The published Picovoice numbers are ROC "
    "curves over each engine's own frames and are not comparable frame for frame. The ROC points of every row are in "
    "picovoice-roc.parquet beside this file."
)
FAMILY_NOTES = {"ava": NOTE_AVA, "simsamu": NOTE_SIMSAMU, "picovoice": NOTE_PICOVOICE}
NOTE_FEWER_RUNS = "Some units ran fewer than 10 timed runs; see the Runs column."


# the manifest's `source` names; VoxPopuli's place is an assumption, voices and speech-commands are in neither group
READ_SOURCES = ("mls", "common-voice", "fleurs", "swc", "librivad")
SPONTANEOUS_SOURCES = ("ami", "callhome", "voxpopuli")


@dataclass(frozen=True)
class Prepared:
    dataset: str
    labels_sha256: str
    reference: str  # a key of LABELS_FILES: the labels file `labels_sha256` is of
    manifest: pl.DataFrame  # sorted by file_id, the file order of everything below
    file_ids: list[str]
    starts: np.ndarray  # n_files + 1 offsets into the frame arrays
    label: np.ndarray
    competing: np.ndarray
    frame_file: np.ndarray  # the file index of every frame
    resampler_delay_ms: float  # the manifest's key-value metadata; 0.0 for a dataset that was never upsampled
    stratum: np.ndarray | None = None  # uint8 per frame, 0 = no class, else 1 + the index in `stratum_names`
    stratum_names: tuple[str, ...] = ()  # the sorted distinct non-empty values of the labels' `stratum` column
    collar: np.ndarray | None = None  # bool per frame, from the labels' `collar` column


def _resampler_delay_ms(manifest: Path, rebuild: str) -> float:
    metadata = pl.read_parquet_metadata(manifest)
    raw = metadata.get(RESAMPLER_DELAY_KEY)  # written as repr(float) at build time
    if raw is None:
        if metadata.get(UPSAMPLING_KEY) == INTERPOLATE_2X:  # an upsampled dataset always has a delay, never default it
            raise ValueError(f"{manifest}: upsampling is interpolate_2x but resampler_delay_ms is missing; {rebuild}")
        return 0.0
    try:
        delay = float(raw)
    except ValueError:
        delay = NAN
    if not math.isfinite(delay) or delay < 0:
        raise ValueError(f"{manifest}: resampler_delay_ms must be a finite number of milliseconds >= 0, not {raw!r}")
    return delay


def load_prepared(dataset: str, reference: str = "g200") -> Prepared:
    directory = prepared_dir(dataset)
    name = LABELS_FILES[reference]
    # prepare writes the labels first and the manifest last
    if not (directory / "manifest.parquet").is_file():
        raise FileNotFoundError(
            f"{directory}: no manifest.parquet (an unfinished prepare); run: just bench-prepare {dataset}"
        )
    manifest = pl.read_parquet(directory / "manifest.parquet").sort("file_id")
    labels = pl.read_parquet(directory / name).sort("file_id", "frame")
    # for labels.parquet: prepare writes it for `librivad-small` only; for the others it keeps it while a manifest
    # exists, so running it again alone would change nothing
    delete = f"{directory} and {cache_dir() / dataset}"
    rebuild = f"to rebuild, delete {delete} by hand and run: just bench-prepare {dataset}"
    if reference == "g0":  # the labels come from the G = 0 sidecars, the rest from the published rows
        # prepare keeps the file while the sidecars' digest matches, so it goes by hand; no sidecars, no new file
        rebuild_labels = (
            f"to rebuild, delete {directory / name} by hand and run: just bench-prepare {dataset} "
            "(it is rewritten from the G = 0 sidecars; without them prepare writes nothing "
            "and the G = 0 rows are dropped)"
        )
    else:
        rebuild_labels = rebuild
    lengths = labels.group_by("file_id", maintain_order=True).agg(pl.len().alias("n"))
    file_ids = manifest["file_id"].to_list()
    n_frames = manifest["n_frames"].to_list()
    if lengths["file_id"].to_list() != file_ids or lengths["n"].to_list() != n_frames:
        raise ValueError(f"{dataset}: {name} and manifest.parquet disagree on files or n_frames; {rebuild_labels}")
    starts = np.concatenate([[0], np.cumsum(n_frames)]).astype(np.int64)
    frame_file = np.repeat(np.arange(len(file_ids), dtype=np.int32), np.diff(starts))
    if not np.array_equal(labels["frame"].to_numpy(), np.arange(starts[-1]) - starts[frame_file]):
        raise ValueError(f"{dataset}: {name} frames do not run 0 to n_frames - 1 in every file; {rebuild_labels}")
    names: tuple[str, ...] = ()
    codes = collar = None
    if "stratum" in labels.columns:  # the optional columns; absent ones leave a dataset scoring as it always did
        names = tuple(sorted(v for v in labels["stratum"].unique().to_list() if v))
        if len(names) > np.iinfo(np.uint8).max:  # a string per frame (13.6 M for AVA) would cost gigabytes
            raise ValueError(f"{dataset}: {len(names)} distinct stratum values, at most 255 fit the uint8 codes")
        mapping = {"": 0, **{name: i for i, name in enumerate(names, 1)}}
        codes = labels["stratum"].replace_strict(mapping, return_dtype=pl.UInt8).to_numpy()
    if "collar" in labels.columns:
        collar = labels["collar"].to_numpy()
    return Prepared(
        dataset=dataset,
        labels_sha256=file_sha256(directory / name),
        reference=reference,
        manifest=manifest,
        file_ids=file_ids,
        starts=starts,
        label=labels["label"].to_numpy(),
        competing=labels["competing"].to_numpy(),
        frame_file=frame_file,
        resampler_delay_ms=_resampler_delay_ms(directory / "manifest.parquet", rebuild),
        stratum=codes,
        stratum_names=names,
        collar=collar,
    )


def read_scores(run_dir: Path, prepared: Prepared) -> np.ndarray:
    """One float32 score per label frame, read one prediction part at a time."""
    scores = np.full(prepared.label.shape[0], np.nan, dtype=np.float32)
    index = pl.DataFrame({"file_id": prepared.file_ids, "start": prepared.starts[:-1], "n": np.diff(prepared.starts)})
    seen = 0
    for part in sorted((run_dir / "predictions").glob("part-*.parquet")):  # a `.tmp` part never matches
        joined = pl.read_parquet(part).join(index, on="file_id", how="left")
        if joined["start"].null_count():
            raise ValueError(f"{part}: a file_id is not in the manifest of {prepared.dataset}")
        frame = joined["frame"].to_numpy()
        if (frame < 0).any() or (frame >= joined["n"].to_numpy()).any():
            raise ValueError(f"{part}: a frame lies outside its file")
        scores[joined["start"].to_numpy() + frame] = joined["speech_prob"].to_numpy()
        seen += joined.height
    missing = int(np.isnan(scores).sum())
    if seen != scores.size or missing:
        found = f"{seen} prediction rows for {scores.size} frames, {missing} frames without a score"
        raise ValueError(f"{run_dir}: {found}")
    return scores


def latency_ms(run_dir: Path) -> float:
    """The algorithmic latency of a causal run: its buffering delay plus the declared look-ahead.

    The buffering delay is the largest `emit_sample - end_sample` over the pairs the hold uses: the last pair of each
    push. An earlier pair of the same push is replaced at once, and the short last chunk of a file is left out, because
    a stream has none. NaN when no full chunk returned a pair. The driver's own `buffering_delay_ms` covers every pair.
    """
    meta = json.loads((run_dir / "meta.json").read_text())
    file_id, emit = pl.col("file_id"), pl.col("emit_sample")
    last_of_push = ((file_id != file_id.shift(-1)) | (emit != emit.shift(-1))).fill_null(value=True)
    delays = [
        pl.read_parquet(part, columns=["file_id", "emit_sample", "end_sample"])
        .filter(last_of_push & (emit % meta["chunk_samples"] == 0))
        .select((emit - pl.col("end_sample")).max())
        .item()
        for part in sorted((run_dir / "events").glob("part-*.parquet"))
    ]
    found = [delay for delay in delays if delay is not None]
    return max(found) * 1000 / meta["sample_rate"] + meta["lookahead_ms"] if found else NAN


@dataclass(frozen=True)
class Stratum:
    kind: str
    value: str
    files: np.ndarray  # bool mask over the manifest's files that hold frames of the stratum
    frames: np.ndarray | None = None  # bool mask over the frames; None: all frames of `files`


LIBRIVAD_FAMILIES = ("librivad-medium", "librivad-small")


def strata(prepared: Prepared) -> list[Stratum]:
    n_files = len(prepared.file_ids)
    out = [Stratum("all", "all", np.ones(n_files, bool))]
    if family(prepared.dataset) in LIBRIVAD_FAMILIES:
        for kind in ("noise", "snr_db"):
            column = prepared.manifest[kind]
            out += [Stratum(kind, str(v), (column == v).to_numpy()) for v in column.unique().sort()]
        concat = prepared.manifest["concat"].to_numpy()
        out += [Stratum("concat", name, m) for name, m in (("plain", ~concat), ("concat", concat)) if m.any()]
    elif family(prepared.dataset) == "openvad-medium":
        source = prepared.manifest["source"]
        for name, group in (("read", READ_SOURCES), ("spontaneous", SPONTANEOUS_SOURCES)):
            files = source.is_in(group).to_numpy()
            if files.any():
                out.append(Stratum("style", name, files))
        talker_frames = np.bincount(prepared.frame_file, weights=prepared.competing, minlength=n_files)
        if talker_frames.any():
            out.append(Stratum("competing", "competing", talker_frames > 0))
    if prepared.stratum is not None:  # a class: its frames and the label-0 frames of the whole dataset
        for code, name in enumerate(prepared.stratum_names, 1):
            in_class = prepared.stratum == code
            if (in_class & (prepared.label == 1)).any():
                files = np.bincount(prepared.frame_file[in_class], minlength=n_files) > 0
                out.append(Stratum("stratum", name, files, in_class | (prepared.label == 0)))
    return out


# the metric seam: only the code up to `score_run` calls the metric modules

DCF = metrics.LIBRIVAD_DCF
THRESHOLD_FREE: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "auc": metrics.auc_from_counts,
    "ap": metrics.ap_from_counts,
    "eer": metrics.eer_from_counts,
    "min_dcf": lambda tp, fp: metrics.min_dcf_from_counts(tp, fp, **DCF),
}
RATES: dict[str, Callable[[metrics.Confusion], float]] = {
    "p_miss": metrics.p_miss,
    "p_fa": metrics.p_fa,
    "f1": metrics.f1,
}
# the `Confusion` fields (tp, fp, tn, fn) that a rate counts
_RATE_COLUMNS = {"p_miss": (0, 3), "p_fa": (1, 2), "f1": (0, 1, 3)}


def deter(p_miss: float, p_fa: float, prior: float) -> float:
    """Detection error rate, the false alarms and misses over the speech count; NaN without a prior or an input."""
    return p_miss + p_fa * (1 - prior) / prior if prior > 0 else math.nan


def _dense(units: np.ndarray) -> tuple[np.ndarray, int]:
    unique, codes = np.unique(units, return_inverse=True)  # sorted unit ids: the matrix rows have a fixed order
    return codes, len(unique)


def _on_histogram(from_counts: Callable[..., float]) -> Callable[[np.ndarray], float]:
    return lambda summed: from_counts(*bootstrap.hist_roc_counts(summed))


def _on_confusion(rate: Callable[[metrics.Confusion], float]) -> Callable[[np.ndarray], float]:
    return lambda summed: rate(metrics.Confusion.from_vector(summed))


def _frame_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
    units: np.ndarray,
    competing: np.ndarray,
    *,
    threshold: float,
    binary: bool,
    with_competing: bool,
    resamples: int,
) -> dict[str, float]:
    """Point value and 95% unit interval of every metric over the frames of one stratum, masked ones included.

    A metric whose frames fall in fewer than two units gets the point only; its bounds are NaN.
    """
    out: dict[str, float] = {}

    def put(name: str, point: float, interval: tuple[float, float]) -> None:
        out[name], out[f"{name}_lo"], out[f"{name}_hi"] = point, *interval

    codes, n_units = _dense(units)

    def interval_of(counts: np.ndarray, *args: Any, columns: Sequence[int] | None = None) -> tuple[float, float]:
        # a bootstrap over one unit returns [x, x], which reads as certainty: no interval below two units that have
        # frames of the metric (`columns` of the counts, all by default)
        used = counts if columns is None else counts[:, columns]
        return bootstrap.bootstrap(counts, *args) if np.count_nonzero(used.sum(axis=1)) > 1 else (NAN, NAN)

    if binary:  # a 0/1 output has no ranking, so there is no AUC, AP, EER or minDCF (spec)
        for name in THRESHOLD_FREE:
            put(name, NAN, (NAN, NAN))
    else:
        # one `roc_counts` for the four points, freed before the histograms: each costs about 1.2 GB on 23 M frames
        tp, fp = metrics.roc_counts(scores, labels)
        points = {name: from_counts(tp, fp) for name, from_counts in THRESHOLD_FREE.items()}
        del tp, fp
        hists = bootstrap.unit_hists(codes, scores, labels, n_units)
        for name, from_counts in THRESHOLD_FREE.items():
            interval = interval_of(hists, _on_histogram(from_counts), points[name], resamples)
            # the shift onto the exact value can push a bound past the metric's range
            put(name, points[name], tuple(np.clip(interval, 0.0, 1.0).tolist()))
        del hists
    confusion = metrics.confusion(scores, labels, threshold)
    cells = bootstrap.unit_confusions(codes, scores, labels, threshold, n_units)
    for name, rate in RATES.items():
        point = rate(confusion)
        put(name, point, interval_of(cells, _on_confusion(rate), point, resamples, columns=_RATE_COLUMNS[name]))
    out["prior"] = metrics.prior(confusion)
    for name in ("bg_far", "competing_miss"):
        put(name, NAN, (NAN, NAN))
    if with_competing:
        # BG-FAR: P_FA over the frames where only the background talker speaks (labelled non-speech);
        # competing P_miss: P_miss over the frames where both talk (labelled speech)
        for name, where, rate, count in (
            ("bg_far", metrics.bg_mask(labels, competing), metrics.p_fa, metrics.bg_far),
            ("competing_miss", metrics.overlap_mask(labels, competing), metrics.p_miss, metrics.competing_miss),
        ):
            point = rate(count(scores, labels, competing, threshold))
            restricted = bootstrap.unit_confusions(codes, scores, labels, threshold, n_units, where=where)
            put(name, point, interval_of(restricted, _on_confusion(rate), point, resamples))
    return out


def _boundary_columns(per_file: list[dict[str, Any]], files: np.ndarray) -> dict[str, float]:
    """Pool the per-file results of the files of one stratum; boundary statistics get no interval."""
    wanted = [result for result, in_stratum in zip(per_file, files, strict=True) if in_stratum]
    summary = boundaries.summarise_boundaries(wanted)
    return {name: summary[name] for name in BOUNDARY_COLUMNS}


def score_run(
    run_dir: Path,
    prepared: Prepared,
    row: Row,
    *,
    resamples: int = bootstrap.RESAMPLES,
    threshold: float | None = None,
    only_all: bool = False,
) -> pl.DataFrame:
    """Score one run at the row's default threshold, or at `threshold` (source "dev"; the row definition stays);
    `only_all` scores the `all` stratum alone. A dataset with a collar gets a second pass (`collar_s` is COLLAR_S) of
    frame metrics over the labels with the collar frames masked; its boundary columns are those of the first pass,
    because on the collared labels no edge would border a label-0 frame."""
    meta = json.loads((run_dir / "meta.json").read_text())
    if meta["system"] != row.name:
        raise ValueError(f"{run_dir}: meta.json is for system '{meta['system']}', not '{row.name}'")
    for key, wanted in (("causal", row.causal), ("default_threshold", row.default_threshold)):
        if meta[key] != wanted:
            raise ValueError(f"{run_dir}: meta.json has {key} {meta[key]}, row '{row.name}' has {wanted}")
    if threshold is not None:
        if row.binary:  # a threshold in (0, 1] is a no-op on a 0/1 output and would be mislabelled "dev"
            raise ValueError(f"row '{row.name}' is binary: it takes no threshold override")
        if not isinstance(threshold, float):  # the stored threshold is compared exactly with the thresholds file
            raise ValueError(f"threshold must be a float, not {type(threshold).__name__}")
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError(f"threshold must be a probability in [0, 1], not {threshold}")
    source = "default" if threshold is None else "dev"
    threshold = row.default_threshold if threshold is None else threshold
    scores = read_scores(run_dir, prepared)
    per_file = [  # whole files, masked frames included: the boundary rules look at the neighbours of label 2
        boundaries.boundary_delays(scores[a:b], prepared.label[a:b], threshold)
        for a, b in zip(prepared.starts[:-1], prepared.starts[1:], strict=True)
    ]
    unit_of_file = np.unique(prepared.manifest["unit"].to_numpy(), return_inverse=True)[1].astype(np.int32)
    no_files = np.zeros(len(prepared.file_ids), bool)  # a class of frames has no boundary statistics
    latency = latency_ms(run_dir) if row.causal else NAN
    collar = prepared.collar
    passes = (0.0, COLLAR_S) if collar is not None else (0.0,)
    rows, collar_rows = [], []  # the second pass comes after the first
    for stratum in strata(prepared):
        if only_all and stratum.kind != "all":
            continue
        # the frames of the stratum, masked ones included
        keep = stratum.files[prepared.frame_file] if stratum.frames is None else stratum.frames
        boundary = _boundary_columns(per_file, stratum.files if stratum.frames is None else no_files)
        labels = prepared.label[keep]
        stratum_scores = scores[keep]
        units = unit_of_file[prepared.frame_file[keep]]
        competing = prepared.competing[keep]
        for collar_s in passes:
            counted = labels
            if collar is not None and collar_s:  # a masked frame is out of every count and rate
                counted = np.where(collar[keep], np.uint8(metrics.MASKED), labels)
            scored = int((counted != metrics.MASKED).sum())
            if not collar_s and scored == 0:
                raise ValueError(f"{run_dir}: stratum {stratum.kind}/{stratum.value} has no scored frames")
            if collar_s and not (counted == 1).any():  # every positive frame is a collar frame: nothing to report
                continue
            values = _frame_metrics(
                stratum_scores, counted, units, competing,
                threshold=threshold, binary=row.binary, with_competing=stratum.kind == "competing",
                resamples=resamples,
            )  # fmt: skip
            if stratum.frames is not None:  # P_FA is reported once, under `all`
                # shortcut: p_fa and f1 are computed and discarded, drop the work when a frame-stratum dataset
                # shows a cost
                values |= {f"{name}{suffix}": NAN for name in ("p_fa", "f1") for suffix in ("", "_lo", "_hi")}
            (collar_rows if collar_s else rows).append(
                {
                    "dataset": prepared.dataset, "system": row.name, "chunk_samples": meta["chunk_samples"],
                    "causal": row.causal, "binary": row.binary, "stratum_kind": stratum.kind,
                    "stratum": stratum.value, "run_id": run_dir.name, "labels_sha256": prepared.labels_sha256,
                    "reference": prepared.reference,
                    "n_files": int(stratum.files.sum()), "n_units": len(np.unique(unit_of_file[stratum.files])),
                    "n_frames": scored, "threshold": threshold, "threshold_source": source, "collar_s": collar_s,
                    "resampler_delay_ms": prepared.resampler_delay_ms,
                    "algorithmic_latency_ms": latency,
                    **values, **boundary,
                }
            )  # fmt: skip
    return results_frame(rows + collar_rows)


# results files


def results_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            name: [row.get(name, RESULT_DEFAULTS.get(name, NAN if dtype == pl.Float64 else None)) for row in rows]
            for name, dtype in RESULT_SCHEMA.items()
        },
        schema=RESULT_SCHEMA,
    )


def _write_atomic(path: Path, write: Callable[[Path], object]) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    write(tmp)
    os.replace(tmp, path)


def _write_table(name: str, frame: pl.DataFrame, markdown: str) -> str:
    results_dir().mkdir(parents=True, exist_ok=True)
    _write_atomic(results_dir() / f"{name}.parquet", frame.write_parquet)
    _write_atomic(results_dir() / f"{name}.md", lambda tmp: tmp.write_text(markdown, encoding="utf-8"))
    roc = results_dir() / f"{name}-roc.parquet"
    if roc.is_file():  # the ROC points of a run go with its rows
        listed = pl.col("run_id").is_in(frame["run_id"].unique().to_list())
        _write_atomic(roc, pl.read_parquet(roc).filter(listed).write_parquet)
    return markdown


def _is_current(frame: pl.DataFrame) -> bool:
    return RESULT_SCHEMA.keys() <= set(frame.columns)


def _stored(dataset: str) -> pl.DataFrame | None:
    """The results of `dataset`; None if there is no file or it lacks a column of the current schema."""
    path = results_dir() / f"{dataset}.parquet"
    if not path.exists():
        return None
    frame = pl.read_parquet(path)
    return frame if _is_current(frame) else None


def _primary(dataset: str, *, all_stratum: bool = True, reference: str | None = "g200") -> pl.DataFrame:
    """The rows of the primary pass (no collar): those of stratum `all`, one per threshold a run was scored at, or
    with `all_stratum=False` those of every other stratum; of the labels `reference`, or of every one for None."""
    stored = _stored(dataset)
    found = (results_frame([]) if stored is None else stored).filter(
        ((pl.col("stratum_kind") == "all") == all_stratum) & (pl.col("collar_s") == 0.0)
    )
    return found if reference is None else found.filter(pl.col("reference") == reference)


def scored_run_ids(dataset: str) -> dict[tuple[str, int | None], tuple[str, float]]:
    """(system, chunk size) -> (run id, threshold) of the primary pass: stratum `all`, no collar, G = 200 (a G = 0 row
    has the same key). Read for the run id only: the threshold is one of the stored ones when a run has two `all`
    rows."""
    columns = _primary(dataset).select("system", "chunk_samples", "run_id", "threshold")
    return {(system, chunk): (run, threshold) for system, chunk, run, threshold in columns.iter_rows()}


def scored_settings(dataset: str) -> dict[tuple[str, int | None], frozenset[tuple[float, str, str]]]:
    """(system, chunk size) -> every (threshold, source, reference) the primary pass holds for it."""
    found: dict[tuple[str, int | None], set[tuple[float, str, str]]] = {}
    columns = _primary(dataset, reference=None).select(
        "system", "chunk_samples", "threshold", "threshold_source", "reference"
    )
    for system, chunk, threshold, source, reference in columns.iter_rows():
        found.setdefault((system, chunk), set()).add((threshold, source, reference))
    return {key: frozenset(triples) for key, triples in found.items()}


def scored_strata_thresholds(dataset: str) -> dict[tuple[str, int | None], float]:
    """(system, chunk size) -> the threshold of the strata other than `all` (no collar, G = 200); absent without such
    rows, NaN if they were scored at different thresholds, which only a stale file has: the run is due then."""
    found: dict[tuple[str, int | None], float] = {}
    for system, chunk, threshold in (
        _primary(dataset, all_stratum=False).select("system", "chunk_samples", "threshold").iter_rows()
    ):
        key = (system, chunk)
        found[key] = threshold if found.get(key, threshold) == threshold else NAN
    return found


def write_results(
    dataset: str,
    frames: list[pl.DataFrame],
    order: Sequence[str] = (),
    *,
    resamples: int = bootstrap.RESAMPLES,
) -> str:
    old = _stored(dataset)
    if old is None:
        old = results_frame([])
    new = pl.concat(frames) if frames else results_frame([])
    if new.height:  # replace the rows of the systems and chunk sizes just scored, every stratum of them
        key = ["system", "chunk_samples"]
        old = old.join(new.select(key).unique(), on=key, how="anti", nulls_equal=True, maintain_order="left")
    merged = pl.concat([old, new]).sort("system", "chunk_samples", nulls_last=True, maintain_order=True)
    table = render_markdown(dataset, merged, order, resamples=resamples)
    return _write_table(dataset, merged, table)


def write_roc(dataset: str, run_dir: Path, prepared: Prepared, row: Row) -> None:
    """Replace the ROC points of one run in `<dataset>-roc.parquet`: the false and true positive rate of
    `speech_prob >= threshold`, at the lower edge of every non-empty score bin of the bootstrap (`bootstrap.BINS`).
    `_write_table` removes the points of the runs that leave the results."""
    scores = read_scores(run_dir, prepared)
    counts = bootstrap.unit_hists(np.zeros(scores.size, np.int64), scores, prepared.label, 1)[0]
    tp, fp = bootstrap.hist_roc_counts(counts)
    bins = np.flatnonzero(counts[: bootstrap.BINS] + counts[bootstrap.BINS :])[::-1]  # top bin first, as tp and fp
    logit = bins * (2 * bootstrap.LOGIT_LIMIT / bootstrap.BINS) - bootstrap.LOGIT_LIMIT
    threshold = np.where(bins == 0, 0.0, 1 / (1 + np.exp(-logit)))  # the lowest bin holds everything down to 0
    chunk = json.loads((run_dir / "meta.json").read_text())["chunk_samples"]
    points = pl.DataFrame(
        {"threshold": threshold, "fpr": fp / fp[-1], "tpr": tp / tp[-1]}
    ).select(
        pl.lit(row.name).alias("system"), pl.lit(chunk, pl.Int64).alias("chunk_samples"),
        pl.lit(run_dir.name).alias("run_id"), "threshold", "fpr", "tpr",
    )  # fmt: skip
    path = results_dir() / f"{dataset}-roc.parquet"
    if path.is_file():
        old = pl.read_parquet(path).filter(pl.col("run_id") != run_dir.name)
        points = pl.concat([old, points]).sort("system", "chunk_samples", nulls_last=True, maintain_order=True)
    results_dir().mkdir(parents=True, exist_ok=True)
    _write_atomic(path, points.write_parquet)


def drop_stale_results(
    dataset: str,
    labels_sha256: str | Mapping[str, str],
    order: Sequence[str] = (),
    *,
    resamples: int = bootstrap.RESAMPLES,
    current_runs: Collection[str] | None = None,
) -> int:
    """Remove the rows scored against other labels or by other scoring code, and those of a run whose id is not in
    `current_runs` (None: not checked), from both results files, all of them if the file is of an older schema; return
    how many runs went. `labels_sha256` maps each reference to the SHA of its labels file, a str is that of G = 200;
    the rows of a reference with no file go. A run counts once per reference."""
    shas = {"g200": labels_sha256} if isinstance(labels_sha256, str) else labels_sha256
    path = results_dir() / f"{dataset}.parquet"
    if not path.exists():
        return 0
    old = pl.read_parquet(path)
    if _is_current(old):
        expected = pl.col("reference").replace_strict(shas, default=None, return_dtype=pl.String)
        kept = old.filter((pl.col("labels_sha256") == expected) & (pl.col("scorer_sha256") == SCORER_SHA256))
        if current_runs is not None:
            kept = kept.filter(pl.col("run_id").is_in(list(current_runs)))
    else:
        kept = results_frame([])
    if kept.height != old.height:
        _write_table(dataset, kept, render_markdown(dataset, kept, order, resamples=resamples))

    def runs(frame: pl.DataFrame) -> int:  # a run scored at two thresholds has two `all` rows; an old file no reference
        keys = [name for name in ("system", "chunk_samples", "reference") if name in frame.columns]
        return frame.filter(pl.col("stratum_kind") == "all").select(keys).unique().height

    return runs(old) - runs(kept)


def drop_run_results(
    dataset: str,
    system: str,
    chunk_samples: int | None,
    order: Sequence[str] = (),
    *,
    resamples: int = bootstrap.RESAMPLES,
) -> None:
    """Remove the rows of one system and chunk size from both results files: the run they were scored from is being
    replaced, and until its successor is scored it must count as not scored."""
    old = _stored(dataset)
    if old is None:
        return
    kept = old.filter(~((pl.col("system") == system) & pl.col("chunk_samples").eq_missing(chunk_samples)))
    if kept.height != old.height:
        _write_table(dataset, kept, render_markdown(dataset, kept, order, resamples=resamples))


# Markdown


def _cell(value: Any, spec: str = "") -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return format(value, spec)


def _interval(row: dict[str, Any], name: str) -> str:
    if math.isnan(row[name]):
        return "n/a"
    if math.isnan(row[f"{name}_lo"]):  # a row of one unit has no interval
        return f"{row[name]:.3f}"
    return f"{row[name]:.3f} [{row[f'{name}_lo']:.3f}, {row[f'{name}_hi']:.3f}]"


def _sorted_rows(frame: pl.DataFrame, order: Sequence[str]) -> list[dict[str, Any]]:
    """Systems in `order` (others after, alphabetical), then the non-causal row, then chunk size descending."""
    position = {name: i for i, name in enumerate(order)}

    def key(row: dict[str, Any]) -> tuple:
        chunk = row["chunk_samples"]
        return position.get(row["system"], len(position)), row["system"], chunk is not None, -(chunk or 0)

    return sorted(frame.iter_rows(named=True), key=key)


DISPLAY_NAMES = {"silero": "Silero VAD 6.3"}  # every table names the version (ADR 0003); other rows print their name


def _system_cells(row: dict[str, Any], rate: int) -> list[str]:
    """The system and its chunk in ms; `chunk_samples` counts samples at `rate`, the rate of the dataset it ran on."""
    chunk = row["chunk_samples"]
    name = f"{DISPLAY_NAMES.get(row['system'], row['system'])}{'' if row.get('causal', True) else ' (non-causal)'}"
    return [name, _cell(None if chunk is None else chunk * 1000 / rate, "g")]


def _table(columns: Sequence[str], body: Iterable[Sequence[str]]) -> list[str]:
    """A table of `columns` after the two system columns, with a blank line before it."""
    header = ["System", "Chunk (ms)", *columns]
    return ["", f"| {' | '.join(header)} |", f"|{'---|' * len(header)}", *(f"| {' | '.join(r)} |" for r in body)]


FLOORS = ("all-speech", "rms-energy")  # the trivial references: never in bold, and not in the contest for it
_HIGHER_IS_BETTER = {"auc": True, "ap": True, "f1": True}  # every other metric of a table is better lower


def winners(values: Sequence[float | None], groups: Sequence[Hashable | None], higher: bool) -> set[int]:
    """The indices holding the best value of their group, every index of a tie. A None or NaN value and a None group
    never win, so a floor row (group None) neither wins nor takes the win from another. The values are compared as
    given: the caller rounds them to the precision the table shows."""
    valid = [
        (i, v, g)
        for i, (v, g) in enumerate(zip(values, groups, strict=True))
        if v is not None and not math.isnan(v) and g is not None
    ]
    best = {g: (max if higher else min)(v for _, v, group in valid if group == g) for g in {g for _, _, g in valid}}
    return {i for i, v, g in valid if v == best[g]}


def _group(row: dict[str, Any]) -> str | None:
    """The contest a row is in: its causality, none for a floor row. The speed table has no `causal` column."""
    if row["system"] in FLOORS:
        return None
    return "causal" if row.get("causal", True) else "non-causal"


def _bolded(
    rows: Sequence[dict[str, Any]],
    body: Iterable[Sequence[str]],
    columns: Mapping[int, tuple[Callable[[dict[str, Any]], float | None], bool]],
    digits: int = 3,
) -> list[list[str]]:
    """`body`, one list of cells per entry of `rows`, with the value of every winning cell in bold: of each column
    of `columns` (cell index -> value of a row, higher is better), the best causal row and the best non-causal row
    at `digits` decimals. Only the leading token is bold, so an interval or a spread stays plain."""
    out = [list(cells) for cells in body]
    groups = [_group(r) for r in rows]
    for index, (value, higher) in columns.items():
        values = [None if (v := value(r)) is None else round(v, digits) for r in rows]
        for i in winners(values, groups, higher):
            head, *tail = out[i][index].split(" ", 1)
            out[i][index] = " ".join([f"**{head}**", *tail])
    return out


def _stratum_value(
    cells: Mapping[tuple, dict[str, Any]], metric: str, value: str
) -> Callable[[dict[str, Any]], float | None]:
    def get(row: dict[str, Any]) -> float | None:
        cell = cells.get((row["system"], row["chunk_samples"], value))
        return None if cell is None else cell[metric]

    return get


_DELAY_COLUMNS = (
    ("Onset median (ms)", "onset_median_ms", ".0f"),
    ("Onset p90 (ms)", "onset_p90_ms", ".0f"),
    ("Onsets scored", "onsets_scored", "d"),
    ("Offset median (ms)", "offset_median_ms", ".0f"),
    ("Offset p90 (ms)", "offset_p90_ms", ".0f"),
    ("Offsets scored", "offsets_scored", "d"),
    ("Missed onsets", "missed_onset_share", ".1%"),
    ("Missed offsets", "missed_offset_share", ".1%"),
    ("Merged onsets", "merged_onsets", "d"),
    ("Premature offsets", "premature_offsets", "d"),
    ("False speech-offs (/s)", "false_off_rate", ".3f"),
)

# stratum kind, its name in a title, the order of its values (strings in the parquet)
_STRATUM_TABLES: tuple[tuple[str, str, Callable[[str], Any]], ...] = (
    ("noise", "noise", str),
    ("snr_db", "SNR (dB)", int),
    ("concat", "plain or concatenated", ("plain", "concat").index),
    ("style", "read or spontaneous", ("read", "spontaneous").index),
)

# the word in "## AUC by <word>" of the tables of kind `stratum`, and the column order of a family that has one
STRATUM_TITLE = {"ava": "class", "simsamu": "role"}
STRATUM_ORDER = {"simsamu": ("caller", "regulator", "both")}  # other families: plain string order


def _threshold_cell(row: dict[str, Any]) -> str:
    # a run can have two rows that only this cell tells apart, so a tuned threshold shows four significant digits
    return (
        _cell(row["threshold"], ".4g") + " (dev)"
        if row["threshold_source"] == "dev"
        else _cell(row["threshold"], ".2f")
    )


def _frame_metric_table(rows: Iterable[dict[str, Any]], *, narrowband: bool, rate: int) -> list[str]:
    """The main table: the frame metrics of `rows`, the 2:1 resampler's delay only on a narrowband dataset. The best
    value of each metric is bold, and the detection error rate."""
    rows = list(rows)
    names = (*THRESHOLD_FREE, *RATES)
    columns: dict[int, tuple[Callable[[dict[str, Any]], float | None], bool]] = {
        3 + i: (lambda r, name=name: r[name], _HIGHER_IS_BETTER.get(name, False)) for i, name in enumerate(names)
    }
    columns[4 + len(names)] = (lambda r: deter(r["p_miss"], r["p_fa"], r["prior"]), False)  # after Prior
    body = (
        [
            *_system_cells(r, rate),
            _threshold_cell(r),
            *(_interval(r, name) for name in names),
            _cell(r["prior"], ".3f"),
            _cell(deter(r["p_miss"], r["p_fa"], r["prior"]), ".3f"),
            _cell(r["algorithmic_latency_ms"], ".1f"),
            *([_cell(r["resampler_delay_ms"], "g")] if narrowband else []),
        ]
        for r in rows
    )
    return _table(
        ("Threshold", "AUC", "AP", "EER", "minDCF", "P_miss", "P_FA", "F1", "Prior", "DetER", "Latency (ms)")
        + (("Resampler delay (ms)",) if narrowband else ()),
        _bolded(rows, body, columns),
    )


def render_markdown(
    dataset: str,
    frame: pl.DataFrame,
    order: Sequence[str] = (),
    *,
    resamples: int = bootstrap.RESAMPLES,
) -> str:
    base = family(dataset)  # an unregistered name is an error here, before anything is rendered
    primary = pl.col("collar_s") == 0.0  # every table and note comes from the primary pass; the collar rows add one
    g200, g0 = pl.col("reference") == "g200", pl.col("reference") == "g0"  # likewise from the G = 200 labels only
    all_stratum = pl.col("stratum_kind") == "all"
    rows = _sorted_rows(frame.filter(primary & g200), order)
    overall = [r for r in rows if r["stratum_kind"] == "all"]
    collared = _sorted_rows(frame.filter(~primary & g200 & all_stratum), order)
    word_union = _sorted_rows(frame.filter(primary & g0 & all_stratum), order)  # one more table, from G = 0
    lines = [
        f"# {dataset}",
        "",
        "Scored on the raw speech_prob at the threshold in the Threshold column; intervals are 95% bootstrap intervals "
        f"over units ({resamples:,} resamples, seed {bootstrap.SEED}).",
    ]
    narrowband = DATASETS[dataset].condition in ("8k", "tel", "tel5")  # the 2:1 resampler's delay only exists there
    rate = DATASETS[dataset].rate  # what a chunk's samples are counted at
    lines += _frame_metric_table(overall, narrowband=narrowband, rate=rate)
    lines += ["", "## Onset and offset delays"]
    lines += _table(  # the Threshold column tells apart the two `all` rows a run has at two thresholds
        ["Threshold", *(title for title, _, _ in _DELAY_COLUMNS)],
        (
            [
                *_system_cells(r, rate),
                _threshold_cell(r),
                *(_cell(r[column], spec) for _, column, spec in _DELAY_COLUMNS),
            ]
            for r in overall
        ),
    )
    lines += ["", NOTE_BOUNDARIES]
    if collared:
        lines += ["", f"## Frame metrics with a collar of {COLLAR_S} s"]
        lines += _frame_metric_table(collared, narrowband=narrowband, rate=rate)
        lines += ["", NOTE_COLLAR]
    if word_union:
        lines += ["", "## Secondary reference: G = 0 (the word union)"]
        lines += _frame_metric_table(word_union, narrowband=narrowband, rate=rate)
        lines += ["", NOTE_G0]
    stratum_order = STRATUM_ORDER[base].index if base in STRATUM_ORDER else str
    for kind, title, value_order in (*_STRATUM_TABLES, ("stratum", STRATUM_TITLE.get(base, "stratum"), stratum_order)):
        of_kind = [r for r in rows if r["stratum_kind"] == kind]
        if not of_kind:
            continue
        values = sorted({r["stratum"] for r in of_kind}, key=value_order)
        cells = {(r["system"], r["chunk_samples"], r["stratum"]): r for r in of_kind}
        units = {(r["system"], r["chunk_samples"]): r for r in of_kind}  # keeps the row order
        for metric, label in (("auc", "AUC"), ("p_miss", "P_miss")):
            lines += ["", f"## {label} by {title}"]
            columns = {
                2 + j: (_stratum_value(cells, metric, v), _HIGHER_IS_BETTER.get(metric, False))
                for j, v in enumerate(values)
            }
            body = (
                [
                    *_system_cells(r, rate),
                    *(_interval(cells[*unit, v], metric) if (*unit, v) in cells else "n/a" for v in values),
                ]
                for unit, r in units.items()
            )
            lines += _table(values, _bolded(list(units.values()), body, columns))
    competing = [r for r in rows if r["stratum_kind"] == "competing"]
    if competing:
        lines += ["", "## Competing talker"]
        body = ([*_system_cells(r, rate), _interval(r, "bg_far"), _interval(r, "competing_miss")] for r in competing)
        columns = {2: (lambda r: r["bg_far"], False), 3: (lambda r: r["competing_miss"], False)}
        lines += _table(("BG-FAR", "P_miss on the dominant speaker (overlap)"), _bolded(competing, body, columns))
    notes = [] if all(r["causal"] for r in rows) else [NOTE_NON_CAUSAL]
    if base == "openvad-medium":
        notes += [NOTE_TASK_DIFFERENCE, NOTE_BG_FAR]
    if base in NOTE_GRANULARITY:  # the other families state it in their own note
        notes.append(NOTE_GRANULARITY[base])
    if base in LIBRIVAD_FAMILIES:
        notes.append(NOTE_LIBRIVAD_INTERVALS)
    if base in FAMILY_NOTES:
        notes.append(FAMILY_NOTES[base])
    if any(r["stratum_kind"] == "style" for r in rows):
        notes.append(NOTE_STYLE)
    if overall:
        notes.append(NOTE_THRESHOLDS)
    if notes:
        lines += ["", "## Notes", "", *(f"- {note}" for note in notes)]
    return "\n".join(lines) + "\n"


# speed table


def _peak_rss_mb(runs: Iterable[Path]) -> float | None:
    return max((float(json.loads((run / "meta.json").read_text())["peak_rss_mb"]) for run in runs), default=None)


def _scored_latency_ms() -> dict[str, float]:
    """Run id -> the latency that the scorer stored for it, over the accuracy datasets."""
    found: dict[str, float] = {}
    for dataset in ACCURACY_DATASETS:
        rows = _primary(dataset).filter(
            (pl.col("scorer_sha256") == SCORER_SHA256) & pl.col("algorithmic_latency_ms").is_not_nan()
        )
        found.update(rows.select("run_id", "algorithmic_latency_ms").iter_rows())
    return found


def speed_frame(
    rows: list[Row],
    run_id_for: Callable[[Row, int], str],
    chunks: Sequence[int],
    predict_run_ids: Callable[[Row, int], Iterable[str]],
) -> pl.DataFrame:
    out = []
    latency = _scored_latency_ms()
    for row in rows:
        if not row.causal:
            continue
        for chunk in chunks:
            run_id = run_id_for(row, chunk)
            path = timing_dir() / row.name / str(chunk) / run_id / "timing.json"
            if not path.is_file():
                continue
            timing = json.loads(path.read_text())
            governor, boost = timing.get("governor"), timing.get("boost")
            # the finished prediction runs of this system and chunk size; a run of any other id is old
            predicted = [runs_dir() / row.name / run for run in predict_run_ids(row, chunk)]
            predicted = [run for run in predicted if (run / "meta.json").is_file()]
            out.append(
                {
                    "system": row.name,
                    "chunk_samples": chunk,
                    "run_id": run_id,
                    "rtf_mean": timing["rtf_mean"],
                    "rtf_std": timing["rtf_std"],
                    **{f"push_{q}_us": timing[f"push_ns_{q}"] / 1000 for q in ("p50", "p99", "max")},
                    "peak_rss_mb": _peak_rss_mb(predicted),
                    "weights_bytes": timing["weights_bytes"],
                    "algorithmic_latency_ms": max(
                        (latency[r.name] for r in predicted if r.name in latency), default=None
                    ),
                    "empty_detector_rtf_mean": timing["empty_detector_rtf_mean"],
                    "n_runs": len(timing["runs"]),
                    "governor": None if governor is None else ", ".join(sorted(governor)),
                    "boost": None if boost is None else "on" if boost else "off",
                    "co_running": timing.get("co_running"),
                    "lane": timing.get("lane"),
                }
            )
    return pl.DataFrame(out, schema=SPEED_SCHEMA)


_SPEED_COLUMNS = (
    "RTF (mean ± std)", "Push p50 (µs)", "Push p99 (µs)", "Push max (µs)", "Peak RSS (MB)", "Weights (KiB)",
    "Latency (ms)", "Empty-detector RTF", "Runs", "Governor, boost", "Co-running at start",
)  # fmt: skip


def render_speed_markdown(frame: pl.DataFrame, order: Sequence[str] = ()) -> str:
    rows = _sorted_rows(frame, order)
    lines = ["# Speed"]
    body = (
        [
            *_system_cells(r, 16_000),  # only 16 kHz rows are timed (speed.plan_units)
            f"{r['rtf_mean']:.4f} ± {r['rtf_std']:.4f}",
            *(_cell(r[f"push_{q}_us"], ".1f") for q in ("p50", "p99", "max")),
            _cell(r["peak_rss_mb"], ".0f"),
            _cell(None if r["weights_bytes"] is None else r["weights_bytes"] / 1024, ".0f"),
            _cell(r["algorithmic_latency_ms"], ".1f"),
            _cell(r["empty_detector_rtf_mean"], ".4f"),
            _cell(r["n_runs"]),
            f"{_cell(r['governor'])}, boost {_cell(r['boost'])}",
            r["co_running"] or "none",
        ]
        for r in rows
    )
    lines += _table(_SPEED_COLUMNS, _bolded(rows, body, {2: (lambda r: r["rtf_mean"], False)}, digits=4))  # RTF only
    if any(r["n_runs"] < 10 for r in rows):
        lines += ["", "## Notes", "", f"- {NOTE_FEWER_RUNS}"]
    return "\n".join(lines) + "\n"


def write_speed_results(
    rows: list[Row],
    run_id_for: Callable[[Row, int], str],
    chunks: Sequence[int],
    predict_run_ids: Callable[[Row, int], Iterable[str]],
    order: Sequence[str] = (),
) -> str:
    frame = speed_frame(rows, run_id_for, chunks, predict_run_ids)
    return _write_table("speed", frame, render_speed_markdown(frame, order))
