# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import dataclasses
import json
import math
from typing import Any

import numpy as np
import polars as pl
import pytest

from adapters_support import make_row
from openvad_bench import bootstrap, metrics
from openvad_bench.datasets import DATASETS, Dataset
from openvad_bench.paths import cache_dir, prepared_dir, results_dir, runs_dir, timing_dir
from openvad_bench.prepare import DIGEST_KEY
from openvad_bench.score import (
    BOUNDARY_COLUMNS,
    COLLAR_S,
    NOTE_AVA,
    NOTE_BG_FAR,
    NOTE_BOUNDARIES,
    NOTE_COLLAR,
    NOTE_FEWER_RUNS,
    NOTE_G0,
    NOTE_LIBRIVAD_INTERVALS,
    NOTE_NON_CAUSAL,
    NOTE_PICOVOICE,
    NOTE_SIMSAMU,
    NOTE_STYLE,
    NOTE_TASK_DIFFERENCE,
    NOTE_THRESHOLDS,
    RESULT_SCHEMA,
    Stratum,
    deter,
    drop_run_results,
    drop_stale_results,
    latency_ms,
    load_prepared,
    read_scores,
    render_markdown,
    results_frame,
    score_run,
    scored_run_ids,
    scored_settings,
    scored_strata_thresholds,
    speed_frame,
    strata,
    winners,
    write_results,
    write_roc,
    write_speed_results,
)
from openvad_bench_driver.digest import file_sha256
from prepared_support import (
    NOISES,
    SNRS,
    FakeFile,
    babble_flipped,
    class_files,
    delayed,
    ideal,
    labels_of,
    librivad_files,
    never,
    openvad_files,
    perfect,
    write_events,
    write_g0_labels,
    write_prepared,
    write_run,
)


def run_and_score(
    tmp_path, dataset, files, prob_of, row, *, chunk_samples: int | None = 512, resamples=50, **score_kwargs
):
    write_prepared(dataset, files)
    chunk = chunk_samples if row.causal else None
    run_dir = write_run(
        tmp_path / "run", files, prob_of, system=row.name, chunk_samples=chunk, causal=row.causal,
        threshold=row.default_threshold,
    )  # fmt: skip
    return score_run(run_dir, load_prepared(dataset), row, resamples=resamples, **score_kwargs)


def by_stratum(frame: pl.DataFrame) -> dict[tuple[str, str], dict[str, Any]]:
    return {(r["stratum_kind"], r["stratum"]): r for r in frame.iter_rows(named=True)}


# reading predictions


def test_the_latency_is_the_largest_delay_of_the_pairs_the_hold_uses(tmp_path):
    first = [
        ("a", 512, 160), ("a", 512, 320), ("a", 512, 480),  # 32 samples: only the last pair of a push is held
        ("a", 1024, 640), ("a", 1024, 960),  # 64
        ("a", 1100, 800),  # the short last chunk of the file: not counted
        ("b", 512, 400),  # 112, the largest
        ("c", 512, 512),  # another file, although its first push has the same emit_sample
    ]  # fmt: skip
    write_events(tmp_path, 0, first)
    write_events(tmp_path, 1, [("d", 512, 500)])
    meta = {"chunk_samples": 512, "sample_rate": 16_000, "lookahead_ms": 30.0}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    assert latency_ms(tmp_path) == 112 / 16 + 30


def test_a_run_without_a_pair_on_a_full_chunk_has_no_latency(tmp_path):
    write_events(tmp_path, 0, [("a", 300, 100)])
    meta = {"chunk_samples": 512, "sample_rate": 16_000, "lookahead_ms": 30.0}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    assert math.isnan(latency_ms(tmp_path))


def test_the_roc_points_are_the_rates_at_their_threshold_and_follow_the_results(tmp_path):
    files = librivad_files(("Babble",), (0,))
    rng = np.random.default_rng(3)
    probs = {f.file_id: rng.uniform(0, 1, len(f.labels)).astype(np.float32) for f in files}
    write_prepared("librivad-medium", files)
    prepared = load_prepared("librivad-medium")
    row = make_row("silero")
    for name in ("r1", "r2"):
        run = write_run(tmp_path / name, files, lambda f: probs[f.file_id], system="silero", chunk_samples=512)
        write_roc("librivad-medium", run, prepared, row)
        write_roc("librivad-medium", run, prepared, row)  # again: its points are replaced
    path = results_dir() / "librivad-medium-roc.parquet"
    points = pl.read_parquet(path)
    assert points["run_id"].unique(maintain_order=True).to_list() == ["r1", "r2"]
    points = points.filter(pl.col("run_id") == "r1")
    scores, label = read_scores(tmp_path / "r1", prepared), prepared.label
    assert len(points) > 50
    for threshold, fpr, tpr in points.select("threshold", "fpr", "tpr").iter_rows():
        assert fpr == pytest.approx(np.mean(scores[label == 0] >= threshold))
        assert tpr == pytest.approx(np.mean(scores[label == 1] >= threshold))
    assert points.row(-1)[-2:] == (1.0, 1.0)
    write_results("librivad-medium", [results_frame([rich_row("silero", 512, run_id="r2")])])  # r1 is not in it
    assert set(pl.read_parquet(path)["run_id"]) == {"r2"}


def test_incomplete_predictions_are_an_error(tmp_path):
    files = librivad_files(("Babble",), (0,))  # two files of 40 frames
    write_prepared("librivad-medium", files)
    run_dir = write_run(tmp_path / "run", files, perfect, system="silero", chunk_samples=512, part_size=1)
    prepared = load_prepared("librivad-medium")
    assert read_scores(run_dir, prepared).shape == (80,)

    (run_dir / "predictions" / "part-0001.parquet").unlink()
    with pytest.raises(ValueError, match=r"40 prediction rows for 80 frames, 40 frames without a score"):
        read_scores(run_dir, prepared)


def test_duplicated_and_unknown_predictions_are_errors(tmp_path):
    files = librivad_files(("Babble",), (0,))
    write_prepared("librivad-medium", files)
    run_dir = write_run(tmp_path / "run", files, perfect, system="silero", chunk_samples=512, part_size=1)
    prepared = load_prepared("librivad-medium")
    part = run_dir / "predictions" / "part-0000.parquet"
    (run_dir / "predictions" / "part-0002.parquet").write_bytes(part.read_bytes())
    with pytest.raises(ValueError, match=r"120 prediction rows for 80 frames"):
        read_scores(run_dir, prepared)

    unknown = FakeFile("not/in/the/manifest", "x:u", files[0].labels, files[0].competing)
    other = write_run(tmp_path / "other", [*files, unknown], perfect, system="silero", chunk_samples=512, part_size=1)
    with pytest.raises(ValueError, match="not in the manifest"):
        read_scores(other, prepared)


def test_a_part_under_a_temporary_name_is_ignored(tmp_path):
    files = librivad_files(("Babble",), (0,))
    write_prepared("librivad-medium", files)
    run_dir = write_run(tmp_path / "run", files, perfect, system="silero", chunk_samples=512)
    (run_dir / "predictions" / "part-0009.parquet.tmp").write_bytes(b"half a part")
    scores = read_scores(run_dir, load_prepared("librivad-medium"))
    assert not np.isnan(scores).any()


def test_labels_and_manifest_must_agree(tmp_path):
    write_prepared("librivad-medium", librivad_files(("Babble",), (0,)))
    path = prepared_dir("librivad-medium") / "manifest.parquet"
    pl.read_parquet(path).with_columns(n_frames=pl.col("n_frames") + 1).write_parquet(path)
    with pytest.raises(ValueError, match="disagree on files or n_frames") as error:
        load_prepared("librivad-medium")
    delete = f"delete {prepared_dir('librivad-medium')} and {cache_dir() / 'librivad-medium'} by hand"
    assert delete in str(error.value)


def test_labels_without_a_manifest_are_not_trusted():
    # prepare writes the manifest last, so a labels file alone is an unfinished prepare
    (write_prepared("librivad-medium", librivad_files(("Babble",), (0,))) / "manifest.parquet").unlink()
    with pytest.raises(FileNotFoundError, match=r"unfinished prepare.*just bench-prepare librivad-medium"):
        load_prepared("librivad-medium")


@pytest.mark.parametrize("shift", [1, -1])
def test_a_frame_outside_its_file_is_an_error(tmp_path, shift):
    files = librivad_files(("Babble",), (0,))
    write_prepared("librivad-medium", files)
    run_dir = write_run(tmp_path / "run", files, perfect, system="silero", chunk_samples=512)
    part = run_dir / "predictions" / "part-0000.parquet"
    pl.read_parquet(part).with_columns(frame=pl.col("frame") + shift).write_parquet(part)
    with pytest.raises(ValueError, match="a frame lies outside its file"):
        read_scores(run_dir, load_prepared("librivad-medium"))


def test_label_frames_must_count_up_from_zero_in_every_file():
    path = write_prepared("librivad-medium", librivad_files(("Babble",), (0,))) / "labels.parquet"
    pl.read_parquet(path).with_columns(frame=pl.col("frame") + 1).write_parquet(path)  # the counts still agree
    with pytest.raises(ValueError, match=r"frames do not run 0 to n_frames - 1"):
        load_prepared("librivad-medium")


@pytest.mark.parametrize(
    ("meta", "message"),
    [
        ({"causal": False}, r"run: meta\.json has causal False, row 'silero' has True"),
        ({"threshold": 0.3}, r"run: meta\.json has default_threshold 0\.3, row 'silero' has 0\.5"),
    ],
)
def test_a_run_made_under_another_row_definition_is_an_error(tmp_path, meta, message):
    files = librivad_files(("Babble",), (0,))
    write_prepared("librivad-medium", files)
    run_dir = write_run(tmp_path / "run", files, perfect, system="silero", chunk_samples=512, **meta)
    with pytest.raises(ValueError, match=message):
        score_run(run_dir, load_prepared("librivad-medium"), make_row("silero"), resamples=10)


def test_a_run_of_another_system_is_an_error(tmp_path):
    files = librivad_files(("Babble",), (0,))
    write_prepared("librivad-medium", files)
    run_dir = write_run(tmp_path / "run", files, perfect, system="silero", chunk_samples=512)
    with pytest.raises(ValueError, match=r"meta\.json is for system 'silero', not 'ten'"):
        score_run(run_dir, load_prepared("librivad-medium"), make_row("ten"), resamples=10)


# the threshold override


def forty_percent(file: FakeFile) -> np.ndarray:
    """Every speech frame scores 0.4, everything else 0."""
    return ideal(file.labels) * 0.4


def overall(frame: pl.DataFrame) -> dict[str, Any]:
    return by_stratum(frame)[("all", "all")]


def test_a_threshold_override_changes_the_rates_and_not_the_threshold_free_metrics(tmp_path):
    files = librivad_files(("Babble",), (0,))
    default = overall(run_and_score(tmp_path / "default", "librivad-medium", files, forty_percent, make_row("silero")))
    assert (default["p_miss"], default["threshold"], default["threshold_source"]) == (1.0, 0.5, "default")
    tuned = overall(
        run_and_score(tmp_path / "tuned", "librivad-medium", files, forty_percent, make_row("silero"), threshold=0.3)
    )
    assert (tuned["p_miss"], tuned["threshold"], tuned["threshold_source"]) == (0.0, 0.3, "dev")
    assert tuned["auc"] == default["auc"]


def test_every_stratum_carries_the_threshold_and_source_in_use(tmp_path):
    files = librivad_files(("Babble",), (0,))
    default = run_and_score(tmp_path / "default", "librivad-medium", files, perfect, make_row("silero"))
    tuned = run_and_score(tmp_path / "tuned", "librivad-medium", files, perfect, make_row("silero"), threshold=0.3)
    assert default.height == tuned.height > 1  # `all` and the noise stratum, at least
    assert default["threshold_source"].unique().to_list() == ["default"]
    assert default["threshold"].unique().to_list() == [0.5]
    assert tuned["threshold_source"].unique().to_list() == ["dev"]
    assert tuned["threshold"].unique().to_list() == [0.3]


def test_the_override_reaches_the_boundary_delays(tmp_path):
    files = librivad_files(("Babble",), (0,))
    default = overall(run_and_score(tmp_path / "default", "librivad-medium", files, forty_percent, make_row("silero")))
    assert default["missed_onsets"] == default["onsets_scored"] > 0
    tuned = overall(
        run_and_score(tmp_path / "tuned", "librivad-medium", files, forty_percent, make_row("silero"), threshold=0.3)
    )
    assert tuned["missed_onsets"] == 0


@pytest.mark.parametrize("threshold", [-0.1, 1.5, math.nan, math.inf])
def test_threshold_must_be_a_probability(tmp_path, threshold):
    with pytest.raises(ValueError, match="threshold"):
        run_and_score(
            tmp_path, "librivad-medium", librivad_files(("Babble",), (0,)), perfect, make_row("silero"),
            threshold=threshold,
        )  # fmt: skip


@pytest.mark.parametrize("threshold", [True, 1, 0, np.float32(0.3)])
def test_the_override_must_be_a_float(tmp_path, threshold):
    # the stored threshold is the exact float64 that is compared with the thresholds file
    with pytest.raises(ValueError, match="threshold"):
        run_and_score(
            tmp_path, "librivad-medium", librivad_files(("Babble",), (0,)), perfect, make_row("silero"),
            threshold=threshold,
        )  # fmt: skip


def test_a_numpy_float64_override_is_stored_as_the_float(tmp_path):
    frame = run_and_score(
        tmp_path, "librivad-medium", librivad_files(("Babble",), (0,)), perfect, make_row("silero"),
        threshold=np.float64(0.3),
    )  # fmt: skip
    assert frame["threshold"].unique().to_list() == [0.3]
    assert frame["threshold_source"].unique().to_list() == ["dev"]


def test_a_bad_threshold_is_reported_before_the_predictions_are_read(tmp_path):
    files = librivad_files(("Babble",), (0,))
    write_prepared("librivad-medium", files)
    run_dir = write_run(tmp_path / "run", files, perfect, system="silero", chunk_samples=512)
    for part in (run_dir / "predictions").glob("*.parquet"):
        part.unlink()  # read_scores would raise its own error
    with pytest.raises(ValueError, match="threshold"):
        score_run(run_dir, load_prepared("librivad-medium"), make_row("silero"), resamples=10, threshold=1.5)


def test_only_all_scores_the_all_stratum_alone(tmp_path):
    files = librivad_files(("Babble",), (0,))
    full = run_and_score(tmp_path / "full", "librivad-medium", files, forty_percent, make_row("silero"), threshold=0.3)
    alone = run_and_score(
        tmp_path / "alone", "librivad-medium", files, forty_percent, make_row("silero"), threshold=0.3, only_all=True
    )
    assert full.height > 1
    assert alone.select("stratum_kind", "stratum", "threshold", "threshold_source").rows() == [
        ("all", "all", 0.3, "dev")
    ]
    for column in ("p_miss", "auc", "n_files", "n_frames", "missed_onsets"):
        assert alone[column].to_list() == full.filter(pl.col("stratum_kind") == "all")[column].to_list()


def test_the_end_points_0_and_1_are_valid(tmp_path):
    files = librivad_files(("Babble",), (0,))
    everything = overall(
        run_and_score(tmp_path / "0", "librivad-medium", files, forty_percent, make_row("silero"), threshold=0.0)
    )
    assert (everything["p_miss"], everything["p_fa"]) == (0.0, 1.0)  # a score of 0 is called speech at 0.0
    run_and_score(tmp_path / "1", "librivad-medium", files, forty_percent, make_row("silero"), threshold=1.0)


@pytest.mark.parametrize("threshold", [0.0, 0.5, 1.0, 1.5])
def test_binary_rows_reject_every_threshold_override(tmp_path, threshold):
    # a threshold in (0, 1] is a no-op on a 0/1 output and would be mislabelled `dev`; one outside it is meaningless
    with pytest.raises(ValueError, match="binary"):
        run_and_score(
            tmp_path, "librivad-medium", librivad_files(("Babble",), (0,)), perfect, make_row("webrtc-m0", binary=True),
            threshold=threshold,
        )  # fmt: skip


# strata and values (hand counts: see the comments)


def test_score_run_strata_for_librivad(tmp_path):
    # 108 files x 39 scored frames (20 speech, 19 silence, the 40th masked). 12 Babble files (1/9) are inverted,
    # the rest perfect, so: AUC = 1 - 1/9, P_miss = P_FA = 1/9; counts tp 1920, fn 240, fp 228, tn 1824.
    frame = run_and_score(tmp_path, "librivad-medium", librivad_files(), babble_flipped, make_row("silero"))
    rows = by_stratum(frame)
    assert list(rows) == (
        [("all", "all")]
        + [("noise", noise) for noise in NOISES]
        + [("snr_db", str(snr)) for snr in SNRS]
        + [("concat", "plain"), ("concat", "concat")]
    )
    everything = rows[("all", "all")]
    assert (everything["n_files"], everything["n_units"], everything["n_frames"]) == (108, 12, 4212)
    assert (everything["system"], everything["chunk_samples"], everything["threshold"]) == ("silero", 512, 0.5)
    assert everything["algorithmic_latency_ms"] == 32.0
    assert everything["causal"]
    assert not everything["binary"]
    assert everything["auc"] == pytest.approx(8 / 9)
    assert (everything["p_miss"], everything["p_fa"]) == pytest.approx((1 / 9, 1 / 9))
    assert everything["f1"] == pytest.approx(3840 / 4308)
    assert everything["prior"] == pytest.approx(2160 / 4212)
    assert math.isnan(everything["bg_far"])
    assert math.isnan(everything["competing_miss"])
    # every unit holds exactly one inverted file, so every resample of units gives the same value
    for name in ("auc", "p_miss", "p_fa", "f1"):
        assert (everything[f"{name}_lo"], everything[f"{name}_hi"]) == pytest.approx((everything[name],) * 2)

    babble, calm = rows[("noise", "Babble")], rows[("noise", "Noise3")]
    assert (babble["n_files"], babble["n_units"]) == (12, 12)
    assert (babble["auc"], babble["p_miss"], babble["p_fa"], babble["f1"]) == pytest.approx((0.0, 1.0, 1.0, 0.0))
    assert (calm["auc"], calm["p_miss"], calm["p_fa"], calm["f1"]) == pytest.approx((1.0, 0.0, 0.0, 1.0))
    for key in [("snr_db", "-5"), ("snr_db", "20"), ("concat", "plain"), ("concat", "concat")]:
        assert rows[key]["auc"] == pytest.approx(8 / 9), key
    assert (rows[("snr_db", "-5")]["n_files"], rows[("concat", "plain")]["n_files"]) == (18, 54)


def test_librivad_small_has_the_marginal_strata():
    write_prepared("librivad-small", librivad_files(NOISES, SNRS))
    kinds = [s.kind for s in strata(load_prepared("librivad-small"))]
    assert list(dict.fromkeys(kinds)) == ["all", "noise", "snr_db", "concat"]


def test_every_stratum_row_carries_its_speech_prior(tmp_path):
    # Noise1 files are longer, so that the strata do not all share one prior: 20 speech frames in 39 scored for
    # Babble, in 59 for Noise1 (the last frame of a file is masked); 4 files each, so all: 160 in 156 + 236
    files = librivad_files(("Babble",), (0, 5)) + librivad_files(("Noise1",), (0, 5), n_frames=60)
    frame = run_and_score(tmp_path, "librivad-medium", files, perfect, make_row("silero"))
    prepared = load_prepared("librivad-medium")
    in_stratum = {(s.kind, s.value): s.files[prepared.frame_file] for s in strata(prepared)}
    rows = by_stratum(frame.filter(pl.col("collar_s") == 0.0))
    assert {kind for kind, _ in rows} >= {"all", "noise"}  # the loop below is not empty

    for key, row in rows.items():
        label = prepared.label[in_stratum[key]]
        assert 0 < row["prior"] < 1, key
        assert row["prior"] == pytest.approx((label == 1).sum() / (label != 2).sum()), key
    assert rows[("all", "all")]["prior"] == pytest.approx(160 / 392)
    assert (rows[("noise", "Babble")]["prior"], rows[("noise", "Noise1")]["prior"]) == pytest.approx((20 / 39, 20 / 59))


def errors_by_stratum(file: FakeFile) -> np.ndarray:
    # silence 0.1 and speech 0.9, but: the -5 dB files score speech frames 10 to 14 only 0.6, and the concatenated
    # files score silence frames 40 to 43 (too short to be a detection) 0.85
    probs = np.where(file.labels == 1, 0.9, 0.1).astype(np.float32)
    if file.snr_db == -5:
        probs[10:15] = 0.6
    if file.concat:
        probs[40:44] = 0.85
    return probs


def test_each_stratum_scores_its_own_frames_at_the_rows_threshold(tmp_path):
    # 4 files of 60 frames (20 speech, 40 silence), threshold 0.8, prediction rows shuffled inside every part
    files = librivad_files(("Noise1",), (-5, 10), n_frames=60, masked=False)
    write_prepared("librivad-medium", files)
    run_dir = write_run(tmp_path / "run", files, errors_by_stratum, system="silero", chunk_samples=512, threshold=0.8)
    for part in (run_dir / "predictions").glob("part-*.parquet"):
        pl.read_parquet(part).sample(fraction=1.0, shuffle=True, seed=0).write_parquet(part)
    row = make_row("silero", default_threshold=0.8)
    rows = by_stratum(score_run(run_dir, load_prepared("librivad-medium"), row, resamples=20))

    # (P_miss, P_FA, onset median): at 0.5 no speech frame would be missed
    expected = {
        ("all", "all"): (10 / 80, 8 / 160, 25.0),
        ("snr_db", "-5"): (10 / 40, 4 / 80, 50.0),
        ("snr_db", "10"): (0.0, 4 / 80, 0.0),
        ("concat", "plain"): (5 / 40, 0.0, 25.0),
        ("concat", "concat"): (5 / 40, 8 / 80, 25.0),
    }
    for key, values in expected.items():
        assert tuple(rows[key][c] for c in ("p_miss", "p_fa", "onset_median_ms")) == pytest.approx(values), key
        assert rows[key]["threshold"] == 0.8
    assert (rows[("snr_db", "-5")]["segments"], rows[("snr_db", "-5")]["onsets_scored"]) == (2, 2)
    # all: 70 speech at 0.9, 8 non-speech at 0.85, 10 speech at 0.6, 152 non-speech at 0.1
    everything = rows[("all", "all")]
    assert (everything["auc"], everything["ap"]) == pytest.approx((12720 / 12800, 70 / 80 + 10 / 80 * 80 / 88))
    assert (everything["eer"], everything["min_dcf"]) == pytest.approx((0.05, 10 * 0.01 * 10 / 80))
    quiet = rows[("snr_db", "10")]
    assert (quiet["auc"], quiet["ap"], quiet["eer"], quiet["min_dcf"]) == pytest.approx((1.0, 1.0, 0.0, 0.0))


def test_threshold_free_intervals_stay_inside_0_and_1(tmp_path, monkeypatch):
    monkeypatch.setattr("openvad_bench.score.bootstrap.bootstrap", lambda *args: (-0.1, 1.1))
    files = librivad_files(("Babble",), (0,))
    everything = by_stratum(run_and_score(tmp_path, "librivad-medium", files, perfect, make_row("silero")))
    row = everything[("all", "all")]
    for name in ("auc", "ap", "eer", "min_dcf"):
        assert (row[f"{name}_lo"], row[f"{name}_hi"]) == (0.0, 1.0), name
    assert (row["p_miss_lo"], row["p_miss_hi"]) == (-0.1, 1.1)  # a rate's interval is not shifted, so not clipped


def test_a_competing_stratum_without_files_is_left_out_and_the_style_stratum_stays():
    write_prepared("openvad-medium", openvad_files()[:6])
    assert [s.kind for s in strata(load_prepared("openvad-medium"))] == ["all", "style"]


def source_files(*sources: str) -> list[FakeFile]:
    """One file of every source in `sources`, plus a second one of `mls`; 40 frames, speech in frames 10 to 29."""
    names = [*sources, *(["mls"] if "mls" in sources else [])]
    return [
        FakeFile(f"{source}/{i}", f"{source}:{i}", labels_of(masked=False), np.zeros(40, bool), source)
        for i, source in enumerate(names)
    ]


STYLE_SOURCES = ("mls", "ami", "callhome", "voices", "speech-commands")


def style_masks(files: list[FakeFile]) -> tuple[dict[str, np.ndarray], list[str]]:
    write_prepared("openvad-medium", files)
    prepared = load_prepared("openvad-medium")
    sources = prepared.manifest["source"].to_list()
    return {s.value: s.files for s in strata(prepared) if s.kind == "style"}, sources


def test_read_and_spontaneous_strata_follow_the_source_groups():
    masks, sources = style_masks(source_files(*STYLE_SOURCES))
    assert list(masks) == ["read", "spontaneous"]
    assert [s for s, m in zip(sources, masks["read"], strict=True) if m] == ["mls", "mls"]
    assert sorted(s for s, m in zip(sources, masks["spontaneous"], strict=True) if m) == ["ami", "callhome"]


def test_sources_in_neither_group_stay_in_all_only():
    write_prepared("openvad-medium", source_files(*STYLE_SOURCES))
    prepared = load_prepared("openvad-medium")
    masks = {(s.kind, s.value): s.files for s in strata(prepared)}
    for source in ("voices", "speech-commands"):
        mine = prepared.manifest["source"].to_numpy() == source
        assert mine.sum() == 1
        assert masks[("all", "all")][mine].all()
        assert not masks[("style", "read")][mine].any()
        assert not masks[("style", "spontaneous")][mine].any()


def test_a_group_without_files_has_no_stratum():
    masks, _ = style_masks(source_files("mls"))
    assert list(masks) == ["read"]


def test_librivad_medium_has_no_style_strata():
    write_prepared("librivad-medium", librivad_files(("Babble",), (0,)))
    assert "style" not in {s.kind for s in strata(load_prepared("librivad-medium"))}


def test_the_style_rows_and_tables_are_scored_and_printed(tmp_path):
    files = source_files(*STYLE_SOURCES)
    frame = run_and_score(tmp_path, "openvad-medium", files, perfect, make_row("silero"))
    rows = by_stratum(frame)
    assert list(rows) == [("all", "all"), ("style", "read"), ("style", "spontaneous")]
    assert (rows[("style", "read")]["n_files"], rows[("style", "spontaneous")]["n_files"]) == (2, 2)
    assert math.isfinite(rows[("style", "read")]["auc"])
    text = render_markdown("openvad-medium", frame)
    assert "## AUC by read or spontaneous" in text.splitlines()
    assert "| System | Chunk (ms) | read | spontaneous |" in text.splitlines()
    assert NOTE_STYLE in text


@pytest.fixture
def frame_test(monkeypatch):
    """A dataset of its own, so that no family branch of `strata` interferes."""
    monkeypatch.setitem(DATASETS, "frame-test", Dataset("frame-test", "frame-test", 16_000, "16k", True, False))


def test_a_frame_stratum_is_the_class_frames_plus_all_non_speech_frames(tmp_path, frame_test):
    # x: 40 class frames (a, b) + 100 label-0 frames (20 in each of a, b, c, 40 in d); y and both: 10 + 100
    frame = run_and_score(tmp_path, "frame-test", class_files(), perfect, make_row("silero"))
    prepared = load_prepared("frame-test")
    found = strata(prepared)
    assert [(s.kind, s.value) for s in found] == [
        ("all", "all"), ("stratum", "both"), ("stratum", "x"), ("stratum", "y")
    ]  # fmt: skip
    both, x, y = found[1:]
    assert found[0].frames is None
    masks = [s.frames for s in (x, both, y)]
    assert all(m is not None for m in masks)
    assert [int(m.sum()) for m in masks if m is not None] == [140, 110, 110]
    assert x.files.tolist() == [True, True, False, False]
    assert x.frames is not None
    assert not x.frames[prepared.starts[2] + 10 : prepared.starts[2] + 30].any()  # the speech frames of c

    rows = by_stratum(frame)
    assert (rows[("all", "all")]["p_fa"], rows[("all", "all")]["n_frames"]) == (0.0, 160)
    for key, n_frames, n_files in (
        (("stratum", "x"), 140, 2),
        (("stratum", "y"), 110, 1),
        (("stratum", "both"), 110, 1),
    ):
        row = rows[key]
        assert (row["auc"], row["p_miss"]) == (1.0, 0.0), key
        assert all(math.isnan(row[f"{name}{suffix}"]) for name in ("p_fa", "f1") for suffix in ("", "_lo", "_hi"))
        assert (row["n_files"], row["n_units"], row["n_frames"]) == (n_files, n_files, n_frames), key
        assert row["prior"] == pytest.approx((n_frames - 100) / n_frames)
        for name in BOUNDARY_COLUMNS:  # the empty summary: NaN values, zero counts and seconds
            zero = name == "detected_speech_s" or not isinstance(row[name], float)
            assert row[name] == 0 if zero else math.isnan(row[name]), (key, name)


def test_the_bootstrap_of_a_frame_stratum_keeps_the_frames_of_every_drawn_unit(tmp_path, frame_test, monkeypatch):
    recorded = []
    real = bootstrap.unit_hists

    def record(*args, **kwargs):
        recorded.append(real(*args, **kwargs))
        return recorded[-1]

    monkeypatch.setattr("openvad_bench.score.bootstrap.unit_hists", record)
    run_and_score(tmp_path, "frame-test", class_files(), perfect, make_row("silero"), resamples=20)
    x = recorded[2]  # all, both, x, y
    assert x.shape == (4, 2 * bootstrap.BINS)
    assert x[:, : bootstrap.BINS].sum(axis=1).tolist() == [20, 20, 0, 0]  # class frames of u:a to u:d
    assert x[:, bootstrap.BINS :].sum(axis=1).tolist() == [20, 20, 20, 40]  # the shared negatives, d's included


def test_a_class_missing_from_a_resample_leaves_the_interval_finite(tmp_path, frame_test):
    # a resample that draws the silent unit d twice has no positives: NaN for it, left out of the percentiles
    a, _, _, d = class_files()
    row = by_stratum(run_and_score(tmp_path, "frame-test", [a, d], perfect, make_row("silero"), resamples=40))[
        ("stratum", "x")
    ]
    assert (row["auc"], row["auc_lo"], row["auc_hi"]) == (1.0, 1.0, 1.0)
    assert row["p_miss"] == 0.0
    assert math.isnan(row["p_miss_hi"])  # one unit only has speech frames: no interval


def test_a_rate_whose_class_is_in_one_unit_only_has_no_interval(tmp_path, frame_test):
    speech = FakeFile("cls/s", "u:s", labels_of(masked=False), np.zeros(40, bool), "cls")
    silence = [FakeFile(f"cls/{n}", f"u:{n}", np.zeros(40, np.uint8), np.zeros(40, bool), "cls") for n in "ab"]
    row = by_stratum(run_and_score(tmp_path, "frame-test", [speech, *silence], perfect, make_row("silero")))[
        ("all", "all")
    ]
    assert row["n_units"] == 3
    assert (row["p_miss"], row["f1"], row["p_fa"], row["p_fa_lo"], row["p_fa_hi"]) == (0.0, 1.0, 0.0, 0.0, 0.0)
    assert all(math.isnan(row[name]) for name in ("p_miss_lo", "p_miss_hi", "f1_lo", "f1_hi"))


def test_a_single_class_frame_stratum_reports_the_error_rate_only(tmp_path, frame_test):
    speech = FakeFile("cls/s", "u:s", np.ones(40, np.uint8), np.zeros(40, bool), "cls", stratum=("x",) * 40)
    row = by_stratum(run_and_score(tmp_path, "frame-test", [speech], perfect, make_row("silero")))[("stratum", "x")]
    for name in ("auc", "ap", "eer", "min_dcf"):
        assert all(math.isnan(row[f"{name}{suffix}"]) for suffix in ("", "_lo", "_hi")), name
    assert (row["p_miss"], row["n_frames"]) == (0.0, 40)


def test_a_value_without_positive_frames_creates_no_stratum(frame_test):
    # z only on the masked frame, w only on label-0 frames
    classes = ("w",) * 5 + ("",) * 34 + ("z",)
    write_prepared("frame-test", [FakeFile("cls/m", "u:m", labels_of(), np.zeros(40, bool), "cls", stratum=classes)])
    prepared = load_prepared("frame-test")
    assert prepared.stratum_names == ("w", "z")
    assert [(s.kind, s.value) for s in strata(prepared)] == [("all", "all")]


def test_a_dataset_without_the_optional_columns_scores_as_before(tmp_path):
    files = librivad_files(("Babble", "Noise1"), (0,))
    frame = run_and_score(tmp_path, "librivad-medium", files, perfect, make_row("silero"), resamples=20)
    prepared = load_prepared("librivad-medium")
    assert (prepared.stratum, prepared.collar, prepared.stratum_names) == (None, None, ())
    assert all(s.frames is None for s in strata(prepared))
    assert set(frame["stratum_kind"]) == {"all", "noise", "snr_db", "concat"}


def test_load_prepared_reads_the_optional_columns(frame_test):
    files = class_files()
    collar = tuple(i % 7 == 0 for i in range(40))
    files[1] = dataclasses.replace(files[1], collar=collar)
    write_prepared("frame-test", files)
    prepared = load_prepared("frame-test")
    assert prepared.stratum is not None
    assert prepared.collar is not None
    assert prepared.stratum_names == ("both", "x", "y")
    assert prepared.stratum.dtype == np.uint8
    assert prepared.stratum[:40].tolist() == [0] * 10 + [2] * 20 + [0] * 10  # file a: x is code 2
    assert prepared.stratum[80:120].tolist() == [0] * 10 + [3] * 10 + [1] * 10 + [0] * 10  # file c: y, both
    assert prepared.collar.dtype == bool
    assert prepared.collar.tolist() == [False] * 40 + list(collar) + [False] * 80


def test_more_than_255_stratum_values_are_an_error(frame_test):
    names = tuple(f"v{i:03}" for i in range(256))
    write_prepared("frame-test", [FakeFile("cls/n", "u:n", labels_of(256), np.zeros(256, bool), "cls", stratum=names)])
    with pytest.raises(ValueError, match=r"frame-test.*256"):
        load_prepared("frame-test")


def set_manifest_metadata(dataset, **metadata):
    """Rewrite the prepared manifest with more key-value metadata; the keys it already has stay."""
    path = prepared_dir(dataset) / "manifest.parquet"
    pl.read_parquet(path).write_parquet(path, metadata={**pl.read_parquet_metadata(path), **metadata})


def test_the_manifest_metadata_sets_the_resampler_delay_column(tmp_path):
    files = librivad_files(("Babble",), (0, 5))
    row = make_row("silero")
    frame = run_and_score(tmp_path, "librivad-medium", files, perfect, row, resamples=20)
    assert load_prepared("librivad-medium").resampler_delay_ms == 0.0  # no key: the dataset is never upsampled
    assert frame.schema["resampler_delay_ms"] == pl.Float64
    assert frame["resampler_delay_ms"].to_list() == [0.0] * frame.height

    # the string form the other lanes write, next to the upsampling key and the source digest, which stay as they are
    digest = "d" * 64
    set_manifest_metadata("librivad-medium", **{DIGEST_KEY: digest})
    path = prepared_dir("librivad-medium") / "manifest.parquet"
    before = pl.read_parquet(path)
    set_manifest_metadata("librivad-medium", upsampling="interpolate_2x", resampler_delay_ms=repr(2.0625))
    metadata = pl.read_parquet_metadata(path)
    assert (metadata[DIGEST_KEY], metadata["upsampling"], metadata["resampler_delay_ms"]) == (
        digest, "interpolate_2x", "2.0625",
    )  # fmt: skip
    prepared = load_prepared("librivad-medium")
    assert prepared.resampler_delay_ms == 2.0625
    assert prepared.manifest.equals(before.sort("file_id"))
    frame = score_run(tmp_path / "run", prepared, row, resamples=20)
    assert frame.schema["resampler_delay_ms"] == pl.Float64
    assert frame.height > 1  # every stratum row, not only `all`
    assert frame["resampler_delay_ms"].to_list() == [2.0625] * frame.height


def test_an_upsampled_manifest_without_the_resampler_delay_is_an_error():
    write_prepared("librivad-medium", librivad_files(("Babble",), (0,)))
    set_manifest_metadata("librivad-medium", upsampling="interpolate_2x")
    with pytest.raises(ValueError, match=r"manifest\.parquet.*resampler_delay_ms.*just bench-prepare librivad-medium$"):
        load_prepared("librivad-medium")


def test_a_manifest_without_upsampling_has_no_resampler_delay():
    write_prepared("librivad-medium", librivad_files(("Babble",), (0,)))
    assert load_prepared("librivad-medium").resampler_delay_ms == 0.0
    set_manifest_metadata("librivad-medium", upsampling="none")  # any value but interpolate_2x is not checked
    assert load_prepared("librivad-medium").resampler_delay_ms == 0.0


def test_a_non_numeric_resampler_delay_is_an_error():
    write_prepared("librivad-medium", librivad_files(("Babble",), (0,)))
    set_manifest_metadata("librivad-medium", resampler_delay_ms="two ms")
    with pytest.raises(ValueError, match=r"manifest\.parquet.*resampler_delay_ms.*'two ms'"):
        load_prepared("librivad-medium")


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-1.0"])
def test_a_non_finite_or_negative_resampler_delay_is_an_error(value):
    write_prepared("librivad-medium", librivad_files(("Babble",), (0,)))
    set_manifest_metadata("librivad-medium", resampler_delay_ms=value)
    with pytest.raises(ValueError, match=rf"manifest\.parquet.*resampler_delay_ms.*'{value}'"):
        load_prepared("librivad-medium")


# the second reference


def test_load_prepared_reads_the_second_labels_file():
    write_prepared("openvad-medium", openvad_files())
    path = write_g0_labels("openvad-medium")
    first, second = load_prepared("openvad-medium"), load_prepared("openvad-medium", "g0")
    assert (first.reference, second.reference) == ("g200", "g0")
    assert second.labels_sha256 == file_sha256(path)
    assert second.labels_sha256 != first.labels_sha256
    assert not np.array_equal(first.label, second.label)
    assert second.label[10:14].tolist() == [0] * 4  # the speech frames the sidecar turned to silence
    assert first.label[10:14].tolist() == [1] * 4
    assert np.array_equal(first.competing, second.competing)
    assert second.manifest.equals(first.manifest)


def test_g0_labels_must_agree_with_the_manifest():
    write_prepared("openvad-medium", openvad_files())
    path = write_g0_labels("openvad-medium")
    pl.read_parquet(path).head(-1).write_parquet(path)  # the last file is one frame short
    with pytest.raises(ValueError, match=r"labels-g0\.parquet and manifest\.parquet disagree on files or n_frames"):
        load_prepared("openvad-medium", "g0")
    assert load_prepared("openvad-medium").reference == "g200"


@pytest.mark.parametrize(
    ("damage", "cause"),
    [
        (lambda labels: labels.head(-1), "disagree on files or n_frames"),
        (lambda labels: labels.with_columns(frame=pl.col("frame") + 1), r"frames do not run 0 to n_frames - 1"),
    ],
)
def test_a_bad_g0_file_is_deleted_alone_by_hand(damage, cause):
    # prepare skips a labels-g0 file whose digest matches the sidecars, so the file must go first; nothing else must
    write_prepared("openvad-medium", openvad_files())
    path = write_g0_labels("openvad-medium")
    damage(pl.read_parquet(path)).write_parquet(path)
    with pytest.raises(ValueError, match=cause) as error:
        load_prepared("openvad-medium", "g0")
    message = str(error.value)
    assert f"to rebuild, delete {path} by hand and run: just bench-prepare openvad-medium" in message
    assert "rewritten from the G = 0 sidecars; without them prepare writes nothing" in message
    assert str(cache_dir()) not in message
    assert f"{prepared_dir('openvad-medium')} and" not in message


def test_a_row_without_a_reference_is_a_g200_row():
    frame = results_frame([rich_row("silero", 512), rich_row("silero", 512, kind="noise", stratum="Babble")])
    assert frame["reference"].to_list() == ["g200"] * 2
    assert frame.schema["reference"] == pl.String
    names = list(RESULT_SCHEMA)
    assert names[names.index("labels_sha256") + 1] == "reference"  # the two belong together


def test_a_scored_run_carries_its_reference(tmp_path):
    files = openvad_files()
    write_prepared("openvad-medium", files)
    write_g0_labels("openvad-medium")
    run = write_run(tmp_path / "run", files, perfect, system="silero", chunk_samples=512)
    row = make_row("silero")
    first = score_run(run, load_prepared("openvad-medium"), row, resamples=10)
    second = score_run(run, load_prepared("openvad-medium", "g0"), row, resamples=10, only_all=True)
    assert set(first["reference"]) == {"g200"}
    assert second["reference"].to_list() == ["g0"]
    assert second["labels_sha256"].to_list() == [file_sha256(prepared_dir("openvad-medium") / "labels-g0.parquet")]
    assert second["p_fa"].item() > 0  # the perfect predictions of the G = 200 labels call the G = 0 pauses speech
    assert first.filter(pl.col("stratum_kind") == "all")["p_fa"].item() == 0


def test_a_results_file_without_the_reference_column_is_stale():
    write_v1_results(["reference"])  # every other column is there, so this one alone makes it stale
    assert scored_settings("librivad-medium") == {}
    assert scored_run_ids("librivad-medium") == {}
    assert drop_stale_results("librivad-medium", "any", ["pyannote", "silero"], resamples=50) == 2
    assert pl.read_parquet(results_dir() / "librivad-medium.parquet").schema == RESULT_SCHEMA
    assert pl.read_parquet(results_dir() / "librivad-medium.parquet").height == 0


# the collar pass


def collared(*spans: slice, n_frames: int = 40) -> tuple[bool, ...]:
    mask = np.zeros(n_frames, bool)
    for span in spans:
        mask[span] = True
    return tuple(mask.tolist())


def collar_file(*spans: slice) -> FakeFile:
    """One 40-frame file (silence 0-9, speech 10-29, silence 30-38, masked 39) with a collar on `spans`."""
    return FakeFile("cls/a", "u:a", labels_of(), np.zeros(40, bool), "cls", collar=collared(*spans))


def collar_rows(frame: pl.DataFrame, collar_s: float) -> dict[tuple[str, str], dict[str, Any]]:
    return by_stratum(frame.filter(pl.col("collar_s") == collar_s))


def wrong_on_the_collar(file: FakeFile) -> np.ndarray:
    """Perfect, but every collar frame is wrong."""
    assert file.collar is not None
    wrong = np.array(file.collar)
    probs = ideal(file.labels)
    probs[wrong] = 1 - probs[wrong]
    return probs


def test_a_dataset_with_a_collar_column_gets_a_second_pass(tmp_path, frame_test):
    files = class_files()
    files[0] = dataclasses.replace(files[0], collar=collared(slice(10, 15)))
    files[2] = dataclasses.replace(files[2], collar=collared(slice(10, 13), slice(27, 30)))  # y and both keep frames
    frame = run_and_score(tmp_path, "frame-test", files, perfect, make_row("silero"))
    assert COLLAR_S == 0.25
    assert set(frame["collar_s"]) == {0.0, COLLAR_S}
    first, second = collar_rows(frame, 0.0), collar_rows(frame, COLLAR_S)
    assert set(first) == {("all", "all"), ("stratum", "both"), ("stratum", "x"), ("stratum", "y")}
    assert set(second) == set(first)
    assert frame["collar_s"].to_list() == [0.0] * len(first) + [COLLAR_S] * len(second)  # the second pass comes after


def test_the_second_pass_leaves_out_the_errors_on_collar_frames(tmp_path, frame_test):
    # frames 8-11 and 28-31 hold two speech and two silence frames each, frame 39 is masked (label 2) and in the collar
    files = [collar_file(slice(8, 12), slice(28, 32), slice(39, 40))]
    frame = run_and_score(tmp_path, "frame-test", files, wrong_on_the_collar, make_row("silero"))
    first, second = collar_rows(frame, 0.0)[("all", "all")], collar_rows(frame, COLLAR_S)[("all", "all")]
    assert (first["p_miss"], first["p_fa"]) == (pytest.approx(4 / 20), pytest.approx(4 / 19))  # 19 silence frames
    assert (second["p_miss"], second["p_fa"]) == (0.0, 0.0)
    assert (first["n_frames"], second["n_frames"]) == (39, 39 - 8)  # the masked collar frame was out of the count


def test_both_passes_report_the_boundaries_of_the_labels_without_the_collar(tmp_path, frame_test):
    files = [collar_file(slice(5, 15), slice(25, 35))]  # the onset at frame 10 and the offset at frame 30 are inside
    frame = run_and_score(tmp_path, "frame-test", files, delayed(3), make_row("silero"))
    first, second = collar_rows(frame, 0.0)[("all", "all")], collar_rows(frame, COLLAR_S)[("all", "all")]
    assert first["onsets_scored"] >= 1
    assert second["onsets_scored"] >= 1
    assert first["onset_median_ms"] == 30.0
    for name in BOUNDARY_COLUMNS:
        assert first[name] == second[name] or (math.isnan(first[name]) and math.isnan(second[name])), name


def test_a_dataset_without_a_collar_column_has_one_pass(tmp_path):
    frame = run_and_score(
        tmp_path, "librivad-medium", librivad_files(("Babble",), (0,)), perfect, make_row("silero"), resamples=20
    )
    assert frame["collar_s"].to_list() == [0.0] * frame.height
    assert frame.height == len(strata(load_prepared("librivad-medium")))


def test_a_stratum_without_positives_in_the_collar_pass_is_skipped(tmp_path, frame_test):
    files = class_files()
    files[2] = dataclasses.replace(files[2], collar=collared(slice(10, 20)))  # every positive frame of y
    frame = run_and_score(tmp_path, "frame-test", files, perfect, make_row("silero"))
    assert ("stratum", "y") in collar_rows(frame, 0.0)
    assert set(collar_rows(frame, COLLAR_S)) == {("all", "all"), ("stratum", "both"), ("stratum", "x")}


def test_a_collar_pass_without_negative_frames_gets_a_row_without_the_false_alarm_figures(tmp_path, frame_test):
    files = [collar_file(slice(0, 10), slice(30, 40))]  # every silence frame, the masked one too
    frame = run_and_score(tmp_path, "frame-test", files, perfect, make_row("silero"))
    second = collar_rows(frame, COLLAR_S)[("all", "all")]
    assert (second["n_frames"], second["p_miss"], second["prior"]) == (20, 0.0, 1.0)
    assert all(math.isnan(second[name]) for name in ("p_fa", "auc", "eer"))


def test_the_collar_rows_carry_the_threshold_of_the_pass_and_the_resampler_delay(tmp_path, frame_test):
    files = class_files()
    files[0] = dataclasses.replace(files[0], collar=collared(slice(10, 15)))
    row = make_row("silero")
    run_and_score(tmp_path, "frame-test", files, perfect, row)
    set_manifest_metadata("frame-test", upsampling="interpolate_2x", resampler_delay_ms=repr(2.0625))
    prepared = load_prepared("frame-test")
    for kwargs, threshold, source, height in (
        ({}, 0.5, "default", 8),
        ({"threshold": 0.3, "only_all": True}, 0.3, "dev", 2),  # both passes over `all` alone
    ):
        frame = score_run(tmp_path / "run", prepared, row, resamples=20, **kwargs)
        assert frame["collar_s"].to_list() == [0.0] * (height // 2) + [COLLAR_S] * (height // 2)
        assert frame["resampler_delay_ms"].to_list() == [2.0625] * height
        assert frame["threshold"].to_list() == [threshold] * height
        assert frame["threshold_source"].to_list() == [source] * height


def _register_derived_datasets(monkeypatch):
    for name, base in (("librivad-medium-8k", "librivad-medium"), ("openvad-medium-tel", "openvad-medium")):
        monkeypatch.setitem(DATASETS, name, Dataset(name, base, 16_000, "8k", True, False))


def test_strata_follow_the_family_not_the_name(monkeypatch):
    _register_derived_datasets(monkeypatch)
    for base, derived, files in (
        ("librivad-medium", "librivad-medium-8k", librivad_files(("Babble", "Noise1"), (0,))),
        ("openvad-medium", "openvad-medium-tel", openvad_files()),
    ):
        write_prepared(base, files)
        prepared = load_prepared(base)
        replaced = dataclasses.replace(prepared, dataset=derived)
        assert [(s.kind, s.value) for s in strata(replaced)] == [(s.kind, s.value) for s in strata(prepared)]
        assert len(strata(replaced)) > 1  # the base's strata, not just "all"


def test_notes_follow_the_family_not_the_name(monkeypatch):
    _register_derived_datasets(monkeypatch)

    def render(dataset: str) -> str:
        rows = [rich_row("silero", 512, dataset=dataset), rich_row("pyannote", None, causal=False, dataset=dataset)]
        return render_markdown(dataset, results_frame(rows))

    assert NOTE_LIBRIVAD_INTERVALS in render("librivad-medium-8k")
    for note in (NOTE_TASK_DIFFERENCE, NOTE_BG_FAR):
        assert note in render("openvad-medium-tel")


def test_intervals_resample_units(tmp_path):
    # Two units: an inverted Babble file and a perfect Noise1 file. Pooled AUC and P_miss are 0.5; a resample of
    # units draws (perfect, perfect) with probability 1/4 (AUC 1, P_miss 0) and (inverted, inverted) with 1/4
    # (AUC 0, P_miss 1), so the 95% interval is the whole of [0, 1] whatever the seed.
    both = librivad_files(("Babble", "Noise1"), (0,), masked=False)
    frame = run_and_score(
        tmp_path, "librivad-medium", [both[0], both[2]], babble_flipped, make_row("silero"), resamples=400
    )
    everything = by_stratum(frame)[("all", "all")]
    assert everything["n_units"] == 2
    assert (everything["auc"], everything["auc_lo"], everything["auc_hi"]) == pytest.approx((0.5, 0.0, 1.0))
    assert (everything["p_miss"], everything["p_miss_lo"], everything["p_miss_hi"]) == pytest.approx((0.5, 0.0, 1.0))


def test_a_row_of_one_unit_has_a_point_and_no_interval(tmp_path):
    # a bootstrap over one unit gives [x, x], which reads as certainty: the point stands alone
    files = librivad_files(("Babble",), (0,))[:1]
    frame = run_and_score(tmp_path, "librivad-medium", files, perfect, make_row("silero"), resamples=20)
    assert frame.height == 4  # all, noise, SNR and concat strata, each of the one file
    for row in frame.iter_rows(named=True):
        assert row["n_units"] == 1
        for name in ("auc", "ap", "eer", "min_dcf", "p_miss", "p_fa", "f1"):
            assert math.isfinite(row[name]), name
            assert all(math.isnan(row[f"{name}{suffix}"]) for suffix in ("_lo", "_hi")), name
        for name in ("bg_far", "competing_miss"):  # no competing stratum: no point, no interval
            assert all(math.isnan(row[f"{name}{suffix}"]) for suffix in ("", "_lo", "_hi")), name


def competing_probs(file: FakeFile) -> np.ndarray:
    # Background talker called speech in swc/A and swc/B only (BG-FAR 20/40); dominant speaker missed during the
    # overlap in swc/A only (competing P_miss 10/40); everything else perfect.
    probs = np.full(40, 0.1, np.float32)
    probs[10:30] = 0.9
    if file.file_id.startswith("swc/"):
        probs[0:10] = 0.9 if file.file_id in ("swc/A", "swc/B") else 0.1
        probs[10:20] = 0.1 if file.file_id == "swc/A" else 0.9
    return probs


def test_competing_stratum_reports_bg_far_and_competing_miss(tmp_path):
    frame = run_and_score(
        tmp_path, "openvad-medium", openvad_files(), competing_probs, make_row("silero"), resamples=400
    )
    rows = by_stratum(frame)
    assert list(rows) == [("all", "all"), ("style", "read"), ("competing", "competing")]
    everything, competing = rows[("all", "all")], rows[("competing", "competing")]
    assert (everything["n_files"], rows[("style", "read")]["n_files"]) == (10, 10)
    assert math.isnan(everything["bg_far"])
    assert competing["n_files"] == 4
    assert (competing["bg_far"], competing["competing_miss"]) == pytest.approx((0.5, 0.25))
    assert 0.0 <= competing["bg_far_lo"] <= 0.5 <= competing["bg_far_hi"] <= 1.0
    assert 0.0 <= competing["competing_miss_lo"] <= 0.25 <= competing["competing_miss_hi"] <= 1.0


def test_a_one_unit_stratum_of_a_larger_dataset_has_no_interval(tmp_path, monkeypatch):
    # the competing stratum of `openvad_files` has four units; a hand-made one holds swc/A alone, so one unit. The
    # dataset is openvad-medium, not librivad: only there is BG-FAR a number, so its missing interval is not a given
    def with_one_unit(prepared):
        one = (prepared.manifest["file_id"] == "swc/A").to_numpy()
        return [*strata(prepared), Stratum("competing", "swc/A", one)]

    monkeypatch.setattr("openvad_bench.score.strata", with_one_unit)
    frame = run_and_score(
        tmp_path, "openvad-medium", openvad_files(), competing_probs, make_row("silero"), resamples=50
    )
    rows = by_stratum(frame)
    one = rows[("competing", "swc/A")]
    assert (one["n_files"], one["n_units"]) == (1, 1)
    assert (one["bg_far"], one["competing_miss"]) == pytest.approx((1.0, 1.0))  # swc/A: every probability is wrong
    for name in ("auc", "ap", "eer", "min_dcf", "p_miss", "p_fa", "f1", "bg_far", "competing_miss"):
        assert math.isfinite(one[name]), name
        assert all(math.isnan(one[f"{name}{suffix}"]) for suffix in ("_lo", "_hi")), name
    for key in (("all", "all"), ("style", "read"), ("competing", "competing")):  # the other strata keep theirs
        assert rows[key]["n_units"] > 1, key
        for name in ("auc", "p_miss", "f1"):
            assert all(math.isfinite(rows[key][f"{name}{suffix}"]) for suffix in ("_lo", "_hi")), (key, name)
    assert math.isfinite(rows[("competing", "competing")]["bg_far_lo"])


def test_binary_rows_have_no_threshold_free_metrics(tmp_path):
    row = make_row("webrtc-m0", binary=True, needs_weights=False)
    frame = run_and_score(tmp_path, "librivad-medium", librivad_files(("Babble",), (0, 5)), perfect, row, resamples=20)
    for r in frame.iter_rows(named=True):
        for name in ("auc", "ap", "eer", "min_dcf"):
            assert all(math.isnan(r[column]) for column in (name, f"{name}_lo", f"{name}_hi")), (r["stratum"], name)
        assert (r["p_miss"], r["p_fa"], r["f1"]) == pytest.approx((0.0, 0.0, 1.0))


def test_boundary_delays_are_pooled_over_the_files_of_a_stratum(tmp_path):
    # 4 files of 60 frames, one speech segment each at frames 10 to 29, no masked frame: every edge is scored
    files = librivad_files(("Noise1",), (0, 5), n_frames=60, masked=False)
    row = make_row("silero")
    columns = (
        "onset_median_ms", "onset_p90_ms", "offset_median_ms", "offset_p90_ms", "missed_onset_share",
        "missed_offset_share",
    )  # fmt: skip
    counts = (
        "segments", "onsets_scored", "offsets_scored", "missed_onsets", "merged_onsets", "missed_offsets",
        "premature_offsets", "false_speech_offs",
    )  # fmt: skip
    for name, prob_of, delay_ms in [("perfect", perfect, 0.0), ("three-frames-late", delayed(3), 30.0)]:
        frame = run_and_score(tmp_path / name, "librivad-medium", files, prob_of, row, resamples=20)
        everything = by_stratum(frame)[("all", "all")]
        expected = (delay_ms, delay_ms, delay_ms, delay_ms, 0.0, 0.0)
        assert tuple(everything[c] for c in columns) == pytest.approx(expected), name
        assert tuple(everything[c] for c in counts) == (4, 4, 4, 0, 0, 0, 0, 0), name
        assert (everything["false_off_rate"], everything["detected_speech_s"]) == pytest.approx((0.0, 0.8)), name
    frame = run_and_score(tmp_path / "never", "librivad-medium", files, never, row, resamples=20)
    everything = by_stratum(frame)[("all", "all")]
    assert everything["missed_onset_share"] == pytest.approx(1.0)
    assert (everything["segments"], everything["onsets_scored"], everything["missed_onsets"]) == (4, 4, 4)
    assert everything["offsets_scored"] == 0  # a segment that was never detected has no offset to score
    assert everything["detected_speech_s"] == 0.0  # nothing was detected, so there is no rate either
    for name in ("onset_median_ms", "offset_median_ms", "missed_offset_share", "false_off_rate"):
        assert math.isnan(everything[name]), name


def test_non_causal_rows_have_no_chunk_and_no_latency(tmp_path):
    row = make_row("pyannote", causal=False)
    frame = run_and_score(
        tmp_path, "librivad-medium", librivad_files(("Babble",), (0, 5)), perfect, row, chunk_samples=None, resamples=20
    )
    assert frame["chunk_samples"].null_count() == frame.height
    assert frame["causal"].to_list() == [False] * frame.height
    assert frame["algorithmic_latency_ms"].is_nan().all()
    assert set(frame["run_id"]) == {"run"}  # the run directory name


# results files


def rich_row(system, chunk_samples, *, causal=True, binary=False, latency=32.04, kind="all", stratum="all", **extra):
    """A result row with every number fixed (values chosen away from rounding ties)."""
    values = {
        "auc": (0.9876, 0.9812, 0.9921),
        "ap": (0.9701, 0.9633, 0.9772),
        "eer": (0.0512, 0.0431, 0.0594),
        "min_dcf": (0.1013, 0.0921, 0.1102),
        "p_miss": (0.0214, 0.0183, 0.0247),
        "p_fa": (0.0311, 0.0272, 0.0349),
        "f1": (0.9342, 0.9288, 0.9391),
    }
    row: dict[str, Any] = {
        "dataset": "librivad-medium",
        "system": system,
        "chunk_samples": chunk_samples,
        "causal": causal,
        "binary": binary,
        "stratum_kind": kind,
        "stratum": stratum,
        "run_id": f"{system}-run",
        "threshold": 0.5,
        "prior": 0.5128,
        "algorithmic_latency_ms": latency if causal else math.nan,
    }
    for name, triple in values.items():
        missing = binary and name in ("auc", "ap", "eer", "min_dcf")
        for column, value in zip((name, f"{name}_lo", f"{name}_hi"), triple, strict=True):
            row[column] = math.nan if missing else value
    return row | extra


def test_write_results_replaces_only_the_scored_rows():
    both = (("all", "all"), ("noise", "Babble"))
    first = [
        rich_row(s, c, kind=k, stratum=v, run_id=run, auc=a, causal=c is not None)
        for s, c, run, a in [("silero", 512, "r1", 0.90), ("silero", 320, "r2", 0.91), ("pyannote", None, "r3", 0.95)]
        for k, v in both
    ]
    write_results("librivad-medium", [results_frame(first)], order=["pyannote", "silero"])
    again = [  # one stratum only: the old noise rows must go too
        rich_row("silero", 512, run_id="r4", auc=0.92),
        rich_row("pyannote", None, causal=False, run_id="r5", auc=0.96),
    ]
    write_results("librivad-medium", [results_frame(again)], order=["pyannote", "silero"])
    frame = pl.read_parquet(results_dir() / "librivad-medium.parquet")
    assert frame.select("system", "chunk_samples", "stratum_kind", "run_id", "auc").rows() == [
        ("pyannote", None, "all", "r5", 0.96),
        ("silero", 320, "all", "r2", 0.91),
        ("silero", 320, "noise", "r2", 0.91),
        ("silero", 512, "all", "r4", 0.92),
    ]
    assert (results_dir() / "librivad-medium.md").read_text().startswith("# librivad-medium")
    assert scored_run_ids("librivad-medium") == {
        ("pyannote", None): ("r5", 0.5),
        ("silero", 320): ("r2", 0.5),
        ("silero", 512): ("r4", 0.5),
    }
    assert scored_run_ids("openvad-medium") == {}


def test_scored_run_ids_let_the_cli_skip_unchanged_runs():
    write_results("librivad-medium", [results_frame([rich_row("silero", 512, run_id="r1")])])
    assert scored_run_ids("librivad-medium")[("silero", 512)] == ("r1", 0.5)
    write_results("librivad-medium", [])  # nothing new: the files are rewritten from what is there
    assert scored_run_ids("librivad-medium") == {("silero", 512): ("r1", 0.5)}


V2_COLUMNS = ["collar_s", "threshold_source", "resampler_delay_ms"]
FALSE_OFF_COLUMNS = ["false_off_rate", "detected_speech_s", "false_speech_offs"]


def write_v1_results(missing=V2_COLUMNS):
    """A results file that lacks the `missing` columns (by default from before schema v2): two runs, each with an
    `all` and a `noise` row."""
    rows = [
        rich_row(system, chunk, causal=chunk is not None, kind=kind, stratum=stratum)
        for system, chunk in (("silero", 512), ("pyannote", None))
        for kind, stratum in (("all", "all"), ("noise", "Babble"))
    ]
    results_dir().mkdir(parents=True)
    results_frame(rows).drop(missing).write_parquet(results_dir() / "librivad-medium.parquet")


def test_results_carry_the_v2_columns_with_defaults():
    frame = results_frame([rich_row("silero", 512)])
    assert frame.schema == RESULT_SCHEMA
    assert frame.select(V2_COLUMNS).row(0) == (0.0, "default", 0.0)
    assert list(RESULT_SCHEMA)[-3:] == V2_COLUMNS
    assert list(RESULT_SCHEMA).count("prior") == 1  # the column was there before and is not re-added


def test_a_results_file_from_before_the_v2_schema_is_dropped_whole():
    write_v1_results()
    assert drop_stale_results("librivad-medium", "any", ["pyannote", "silero"], resamples=50) == 2
    frame = pl.read_parquet(results_dir() / "librivad-medium.parquet")
    assert frame.schema == RESULT_SCHEMA
    assert frame.height == 0
    assert (results_dir() / "librivad-medium.md").exists()
    assert scored_run_ids("librivad-medium") == {}
    assert drop_stale_results("librivad-medium", "any", ["pyannote", "silero"], resamples=50) == 0


def test_results_file_without_the_false_off_columns_is_stale():
    write_v1_results(FALSE_OFF_COLUMNS)  # every other column is there, so these three alone make it stale
    assert drop_stale_results("librivad-medium", "any", ["pyannote", "silero"], resamples=50) == 2
    assert pl.read_parquet(results_dir() / "librivad-medium.parquet").height == 0
    assert scored_run_ids("librivad-medium") == {}


def test_write_results_over_an_old_file_starts_from_nothing():
    write_v1_results()
    write_results("librivad-medium", [results_frame([rich_row("silero", 512, run_id="r1")])])
    assert pl.read_parquet(results_dir() / "librivad-medium.parquet").select("system", "run_id").rows() == [
        ("silero", "r1")
    ]


def test_dropping_the_results_of_a_run_from_an_old_file_changes_nothing():
    write_v1_results()
    path = results_dir() / "librivad-medium.parquet"
    before = pl.read_parquet(path)
    drop_run_results("librivad-medium", "silero", 512)
    assert before.height == 4
    assert pl.read_parquet(path).equals(before)  # not even the silero rows went: the file is read as empty
    assert scored_run_ids("librivad-medium") == {}


def test_scored_run_ids_carry_the_threshold_and_ignore_the_collar_pass():
    rows = [  # the collar row differs and comes last, so it would win the key if the filter let it through
        rich_row("silero", 512, run_id="r1", threshold=0.4),
        rich_row("silero", 512, run_id="r2", threshold=0.9, collar_s=0.25),
    ]
    write_results("librivad-medium", [results_frame(rows)])
    assert scored_run_ids("librivad-medium") == {("silero", 512): ("r1", 0.4)}


def test_scored_settings_list_the_thresholds_of_each_run(tmp_path):
    files = librivad_files(("Babble",), (0,))
    write_prepared("librivad-medium", files)
    prepared = load_prepared("librivad-medium")
    row = make_row("silero")
    run = write_run(tmp_path / "run", files, perfect, system="silero", chunk_samples=512)
    other = write_run(tmp_path / "other", files, perfect, system="pyannote", chunk_samples=None, causal=False)
    tuned = score_run(run, prepared, row, resamples=10, threshold=0.3)
    own = score_run(run, prepared, row, resamples=10, threshold=0.35, only_all=True)
    default = score_run(other, prepared, make_row("pyannote", causal=False), resamples=10)
    write_results("librivad-medium", [tuned, own, default])
    assert scored_settings("librivad-medium") == {
        ("silero", 512): frozenset({(0.3, "dev", "g200"), (0.35, "dev", "g200")}),
        ("pyannote", None): frozenset({(0.5, "default", "g200")}),
    }


def test_scored_settings_read_the_primary_all_rows_only():
    rows = [  # the strata and the collar pass are at other thresholds and must not count
        rich_row("silero", 512, threshold=0.4, threshold_source="dev"),
        rich_row("silero", 512, kind="noise", stratum="Babble", threshold=0.6),
        rich_row("silero", 512, threshold=0.9, collar_s=0.25),
    ]
    write_results("librivad-medium", [results_frame(rows)])
    assert scored_settings("librivad-medium") == {("silero", 512): frozenset({(0.4, "dev", "g200")})}
    assert scored_settings("openvad-medium") == {}  # no file


def test_scored_strata_thresholds_give_the_threshold_of_the_strata_of_each_run():
    rows = [
        rich_row("silero", 512, threshold=0.42, threshold_source="dev"),
        rich_row("silero", 512, threshold=0.35, threshold_source="dev"),  # a second `all` row: not a stratum
        rich_row("silero", 512, kind="noise", stratum="Babble", threshold=0.42, threshold_source="dev"),
        rich_row("silero", 512, kind="snr_db", stratum="0", threshold=0.42, threshold_source="dev"),
        rich_row("silero", 512, kind="noise", stratum="Babble", threshold=0.9, collar_s=0.25),  # the collar pass
        rich_row("pyannote", None, causal=False),  # no stratum row: absent
    ]
    write_results("librivad-medium", [results_frame(rows)])
    assert scored_strata_thresholds("librivad-medium") == {("silero", 512): 0.42}
    assert scored_strata_thresholds("openvad-medium") == {}  # no file


def test_scored_strata_at_two_thresholds_read_as_nan_so_that_the_run_is_due():
    rows = [
        rich_row("silero", 512, kind="noise", stratum="Babble", threshold=0.42),
        rich_row("silero", 512, kind="snr_db", stratum="0", threshold=0.35),
        rich_row("silero", 512, kind="concat", stratum="plain", threshold=0.42),
    ]
    write_results("librivad-medium", [results_frame(rows)])
    assert math.isnan(scored_strata_thresholds("librivad-medium")[("silero", 512)])


def test_scored_strata_thresholds_read_a_file_that_is_not_current_as_empty():
    write_v1_results()
    assert scored_strata_thresholds("librivad-medium") == {}


def test_scored_settings_read_a_file_that_is_not_current_as_empty():
    write_v1_results()
    assert scored_settings("librivad-medium") == {}


def test_scored_run_ids_and_settings_read_the_right_rows():
    rows = [
        rich_row("silero", 512, run_id="r1", threshold=0.4, threshold_source="dev"),
        rich_row("silero", 512, run_id="r1", threshold=0.35, threshold_source="dev"),
        rich_row("silero", 512, run_id="r1", kind="noise", stratum="Babble", threshold=0.4, threshold_source="dev"),
        # the G = 0 rows come last, so they would win the key of the run id and of the strata if the filter let them in
        rich_row("silero", 512, run_id="r2", threshold=0.4, threshold_source="dev", reference="g0"),
        rich_row("silero", 512, run_id="r2", kind="noise", stratum="Babble", threshold=0.9, reference="g0"),
        rich_row("pyannote", None, causal=False, run_id="r3"),
    ]
    write_results("librivad-medium", [results_frame(rows)])
    assert scored_run_ids("librivad-medium")[("silero", 512)][0] == "r1"
    assert scored_run_ids("librivad-medium")[("pyannote", None)] == ("r3", 0.5)
    assert scored_strata_thresholds("librivad-medium") == {("silero", 512): 0.4}
    assert scored_settings("librivad-medium") == {
        ("silero", 512): frozenset({(0.4, "dev", "g200"), (0.35, "dev", "g200"), (0.4, "dev", "g0")}),
        ("pyannote", None): frozenset({(0.5, "default", "g200")}),
    }


def two_references(runs: list[tuple[str, int | None]], *, g200: str = "a", g0: str = "b") -> list[dict[str, Any]]:
    """Per run a G = 200 `all` and `noise` row scored against labels `g200`, and a G = 0 `all` row against `g0`."""
    rows = []
    for system, chunk in runs:
        causal = chunk is not None
        rows += [
            rich_row(system, chunk, causal=causal, labels_sha256=g200),
            rich_row(system, chunk, causal=causal, kind="noise", stratum="Babble", labels_sha256=g200),
            rich_row(system, chunk, causal=causal, reference="g0", labels_sha256=g0),
        ]
    return rows


RUNS = [("silero", 512), ("silero", 320), ("pyannote", None)]


def test_a_removed_g0_file_drops_its_rows():
    write_results("librivad-medium", [results_frame(two_references(RUNS))], order=["pyannote", "silero"])
    both = {"g200": "a", "g0": "b"}
    assert drop_stale_results("librivad-medium", both, ["pyannote", "silero"], resamples=50) == 0
    assert pl.read_parquet(results_dir() / "librivad-medium.parquet").height == 9
    assert SECONDARY in (results_dir() / "librivad-medium.md").read_text()
    # the file is gone: no SHA for its reference, so its rows go, the runs of the other reference stay
    assert drop_stale_results("librivad-medium", {"g200": "a"}, ["pyannote", "silero"], resamples=50) == 3
    frame = pl.read_parquet(results_dir() / "librivad-medium.parquet")
    assert frame["reference"].unique().to_list() == ["g200"]
    assert frame.height == 6
    assert SECONDARY not in (results_dir() / "librivad-medium.md").read_text()
    assert drop_stale_results("librivad-medium", {"g200": "a"}, ["pyannote", "silero"], resamples=50) == 0
    assert (
        drop_stale_results("librivad-medium", "a", ["pyannote", "silero"], resamples=50) == 0
    )  # a str is the G = 200 SHA


def test_changed_g0_labels_drop_only_the_g0_rows():
    write_results("librivad-medium", [results_frame(two_references(RUNS))], order=["pyannote", "silero"])
    assert drop_stale_results("librivad-medium", {"g200": "a", "g0": "c"}, ["pyannote", "silero"], resamples=50) == 3
    frame = pl.read_parquet(results_dir() / "librivad-medium.parquet")
    assert frame["reference"].to_list() == ["g200"] * 6
    assert frame["labels_sha256"].unique().to_list() == ["a"]
    assert scored_settings("librivad-medium")[("silero", 512)] == {(0.5, "default", "g200")}
    # the G = 200 labels changed: those rows go (3 runs), and the G = 0 rows stay for the rescore to replace
    write_results("librivad-medium", [results_frame(two_references(RUNS))], order=["pyannote", "silero"])
    assert drop_stale_results("librivad-medium", {"g200": "z", "g0": "b"}, ["pyannote", "silero"], resamples=50) == 3
    assert pl.read_parquet(results_dir() / "librivad-medium.parquet")["reference"].to_list() == ["g0"] * 3


def test_a_scored_run_carries_the_hash_of_its_labels(tmp_path):
    frame = run_and_score(tmp_path, "librivad-medium", librivad_files(("Babble",), (0,)), perfect, make_row("silero"))
    assert set(frame["labels_sha256"]) == {file_sha256(prepared_dir("librivad-medium") / "labels.parquet")}


def test_results_scored_against_other_labels_are_dropped_with_their_strata():
    stale = [rich_row("silero", 512, labels_sha256="old"), rich_row("silero", 512, kind="noise", stratum="Babble")]
    stale[1]["labels_sha256"] = "old"
    current = [rich_row("pyannote", None, causal=False, labels_sha256="new")]
    write_results("librivad-medium", [results_frame([*stale, *current])], order=["pyannote", "silero"])
    assert drop_stale_results("librivad-medium", "new", ["pyannote", "silero"], resamples=50) == 1  # runs, not strata
    frame = pl.read_parquet(results_dir() / "librivad-medium.parquet")
    assert frame.select("system", "labels_sha256").rows() == [("pyannote", "new")]
    assert "silero" not in (results_dir() / "librivad-medium.md").read_text()
    assert drop_stale_results("librivad-medium", "new", ["pyannote", "silero"], resamples=50) == 0


def test_a_run_scored_at_two_thresholds_is_dropped_as_one_run():
    stale = [
        rich_row("silero", 512, labels_sha256="old"),
        rich_row("silero", 512, threshold=0.3, threshold_source="dev", labels_sha256="old"),  # its own threshold
        rich_row("pyannote", None, causal=False, labels_sha256="old"),
    ]
    write_results("librivad-medium", [results_frame(stale)], order=["pyannote", "silero"])
    assert drop_stale_results("librivad-medium", "new", ["pyannote", "silero"], resamples=50) == 2


def test_collar_rows_do_not_change_what_the_cli_reads_of_a_results_file():
    primary = [
        rich_row("silero", 512, run_id="r1", threshold=0.4, threshold_source="dev"),
        rich_row("silero", 512, run_id="r1", kind="noise", stratum="Babble", threshold=0.4, threshold_source="dev"),
        rich_row("pyannote", None, causal=False),
    ]
    collar = [dict(r, run_id="r2", collar_s=COLLAR_S, threshold=0.9, threshold_source="default") for r in primary]

    def read() -> tuple[Any, Any, Any]:
        return (
            scored_run_ids("librivad-medium"),
            scored_settings("librivad-medium"),
            scored_strata_thresholds("librivad-medium"),
        )

    write_results("librivad-medium", [results_frame(primary)])
    without = read()
    assert without[2] == {("silero", 512): 0.4}
    write_results("librivad-medium", [results_frame([*primary, *collar])])
    assert pl.read_parquet(results_dir() / "librivad-medium.parquet").height == 6
    assert read() == without


def test_a_run_with_collar_rows_is_dropped_and_replaced_as_one_run():
    def run(system: str, chunk: int | None, **extra: Any) -> list[dict[str, Any]]:
        row = rich_row(system, chunk, causal=chunk is not None, **extra)
        return [row, dict(row, collar_s=COLLAR_S)]

    stale = [*run("silero", 512, labels_sha256="old"), *run("pyannote", None, labels_sha256="old")]
    write_results("librivad-medium", [results_frame(stale)], order=["pyannote", "silero"])
    assert drop_stale_results("librivad-medium", "new", ["pyannote", "silero"], resamples=50) == 2  # runs, not rows
    assert pl.read_parquet(results_dir() / "librivad-medium.parquet").height == 0

    write_results("librivad-medium", [results_frame(run("silero", 512, run_id="r1"))])
    write_results("librivad-medium", [results_frame([rich_row("silero", 512, run_id="r2")])])  # no collar rows now
    assert pl.read_parquet(results_dir() / "librivad-medium.parquet")["run_id"].to_list() == ["r2"]


def test_rows_of_other_scoring_code_or_of_a_superseded_run_are_dropped():
    rows = [
        rich_row("silero", 512, run_id="r1", labels_sha256="new"),
        rich_row("silero", 320, run_id="r2", labels_sha256="new", scorer_sha256="old"),
        rich_row("firered", 512, run_id="superseded", labels_sha256="new"),
    ]
    write_results("librivad-medium", [results_frame(rows)])
    assert drop_stale_results("librivad-medium", "new", resamples=50, current_runs={"r1", "r2"}) == 2
    assert pl.read_parquet(results_dir() / "librivad-medium.parquet")["run_id"].to_list() == ["r1"]
    assert "firered" not in (results_dir() / "librivad-medium.md").read_text()


def test_dropping_stale_results_without_a_results_file_does_nothing():
    assert drop_stale_results("librivad-medium", "new", ()) == 0
    assert not results_dir().exists()


def test_dropping_the_results_of_a_run_takes_every_stratum_of_that_system_and_chunk_only():
    rows = [
        rich_row("silero", 512),
        rich_row("silero", 512, kind="noise", stratum="Babble"),
        rich_row("silero", 320),
        rich_row("pyannote", None, causal=False),
    ]
    write_results("librivad-medium", [results_frame(rows)], order=["pyannote", "silero"])
    drop_run_results("librivad-medium", "silero", 512, ["pyannote", "silero"], resamples=50)
    assert scored_run_ids("librivad-medium") == {
        ("silero", 320): ("silero-run", 0.5),
        ("pyannote", None): ("pyannote-run", 0.5),
    }
    assert len(pl.read_parquet(results_dir() / "librivad-medium.parquet")) == 2
    drop_run_results("librivad-medium", "pyannote", None, ["pyannote", "silero"], resamples=50)  # no chunk: null key
    assert scored_run_ids("librivad-medium") == {("silero", 320): ("silero-run", 0.5)}
    assert "pyannote" not in (results_dir() / "librivad-medium.md").read_text()


def test_dropping_the_results_of_a_run_without_a_results_file_does_nothing():
    drop_run_results("librivad-medium", "silero", 512)
    assert not results_dir().exists()


# a row alone in its group wins every column, so these are the cells of a row in bold (Prior is never bold)
THRESHOLD_FREE = (
    "**0.988** [0.981, 0.992] | **0.970** [0.963, 0.977] | **0.051** [0.043, 0.059] | **0.101** [0.092, 0.110]"
)
RATES = "**0.021** [0.018, 0.025] | **0.031** [0.027, 0.035] | **0.934** [0.929, 0.939] | 0.513"
DETER = "**0.051**"


def test_deter_equals_the_error_count_over_the_speech_count():
    c = metrics.Confusion(tp=6, fp=1, tn=9, fn=2)
    assert deter(metrics.p_miss(c), metrics.p_fa(c), metrics.prior(c)) == pytest.approx(3 / 8)  # (fn + fp) / (tp + fn)


def test_deter_is_nan_without_a_prior_or_a_false_alarm_rate():
    assert math.isnan(deter(0.1, 0.1, 0.0))
    assert math.isnan(deter(0.1, math.nan, 0.5))


def test_markdown_marks_non_causal_and_prints_na():
    frame = results_frame(
        [rich_row("pyannote", None, causal=False), rich_row("silero", 512), rich_row("webrtc-m0", 512, binary=True)]
    )
    lines = render_markdown("librivad-medium", frame, order=["webrtc-m0", "silero", "pyannote"]).splitlines()
    header = (
        "| System | Chunk (ms) | Threshold | AUC | AP | EER | minDCF | P_miss | P_FA | F1 | Prior | DetER "
        "| Latency (ms) |"
    )
    start = lines.index(header)
    assert lines[start + 1] == "|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    # DetER = 0.0214 + 0.0311 * 0.4872 / 0.5128 = 0.0509 from the rich_row values
    assert lines[start + 2] == f"| webrtc-m0 | 32 | 0.50 | n/a | n/a | n/a | n/a | {RATES} | {DETER} | 32.0 |"
    assert lines[start + 3] == f"| Silero VAD 6.3 | 32 | 0.50 | {THRESHOLD_FREE} | {RATES} | {DETER} | 32.0 |"
    assert lines[start + 4] == f"| pyannote (non-causal) | n/a | 0.50 | {THRESHOLD_FREE} | {RATES} | {DETER} | n/a |"
    assert "## Onset and offset delays" in lines


def test_markdown_marks_a_dev_threshold_and_notes_the_default():
    frame = results_frame(
        [
            rich_row("silero", 512, threshold=0.42, threshold_source="dev"),
            rich_row("pyannote", None, causal=False),
        ]
    )
    text = render_markdown("librivad-medium", frame, order=["silero", "pyannote"])
    lines = text.splitlines()
    assert any(line.startswith("| Silero VAD 6.3 | 32 | 0.42 (dev) | ") for line in lines)
    assert any(line.startswith("| pyannote (non-causal) | n/a | 0.50 | ") for line in lines)
    assert NOTE_THRESHOLDS in text


COLLAR_TITLE = "## Frame metrics with a collar of 0.25 s"
MAIN_HEADER = (
    "| System | Chunk (ms) | Threshold | AUC | AP | EER | minDCF | P_miss | P_FA | F1 | Prior | DetER | Latency (ms) |"
)


def test_markdown_prints_the_main_tables_from_the_uncollared_rows_and_a_collar_section():
    collar: dict[str, Any] = {
        "collar_s": COLLAR_S,
        "auc": 0.9951,
        "auc_lo": 0.9902,
        "auc_hi": 0.9983,
        "onset_median_ms": 99.0,
    }
    frame = results_frame(
        [
            rich_row("silero", 512, onset_median_ms=30.0),
            rich_row("silero", 512, threshold=0.42, threshold_source="dev", **collar),
            rich_row("silero", 512, kind="noise", stratum="Babble", **collar),  # collar rows of strata: not shown
            rich_row("silero", 512, kind="style", stratum="read", **collar),
        ]
    )
    text = render_markdown("librivad-medium", frame, order=["silero"])
    lines = text.splitlines()
    main = lines.index(MAIN_HEADER)
    assert lines[main + 2] == f"| Silero VAD 6.3 | 32 | 0.50 | {THRESHOLD_FREE} | {RATES} | {DETER} | 32.0 |"
    assert lines[main + 3] == ""  # no second row: the table is that of the primary pass
    delays = lines.index("## Onset and offset delays")
    assert lines[delays + 4].startswith("| Silero VAD 6.3 | 32 | 0.50 | 30 |")
    assert lines[delays + 5] == ""
    start = lines.index(COLLAR_TITLE)
    assert start > delays
    collar_threshold_free = THRESHOLD_FREE.replace("**0.988** [0.981, 0.992]", "**0.995** [0.990, 0.998]")
    assert lines[start + 1 : start + 6] == [
        "",
        MAIN_HEADER,
        f"|{'---|' * 13}",
        f"| Silero VAD 6.3 | 32 | 0.42 (dev) | {collar_threshold_free} | {RATES} | {DETER} | 32.0 |",
        "",
    ]
    assert lines[start + 6] == NOTE_COLLAR
    assert text.count(NOTE_COLLAR) == 1
    assert "## AUC by noise" not in lines  # the strata tables and the notes come from the primary pass
    assert "## AUC by read or spontaneous" not in lines
    assert NOTE_STYLE not in text

    without = render_markdown("librivad-medium", results_frame([rich_row("silero", 512)]))
    assert COLLAR_TITLE not in without
    assert NOTE_COLLAR not in without


SECONDARY = "## Secondary reference: G = 0 (the word union)"


def test_the_g0_rows_form_a_secondary_table():
    g0: dict[str, Any] = {"reference": "g0", "auc": 0.9951, "auc_lo": 0.9902, "auc_hi": 0.9983, "threshold": 0.42}
    frame = results_frame(
        [
            rich_row("silero", 512, onset_median_ms=30.0),
            rich_row("silero", 512, kind="noise", stratum="Babble", auc=0.7),
            rich_row("silero", 512, threshold_source="dev", onset_median_ms=99.0, **g0),
            rich_row("silero", 512, kind="noise", stratum="Babble", **g0),  # a G = 0 stratum row is not printed
            rich_row("pyannote", None, causal=False, **dict(g0, threshold=0.5)),
        ]
    )
    text = render_markdown("librivad-medium", frame, order=["silero", "pyannote"])
    lines = text.splitlines()
    main = lines.index(MAIN_HEADER)
    assert lines[main + 2] == f"| Silero VAD 6.3 | 32 | 0.50 | {THRESHOLD_FREE} | {RATES} | {DETER} | 32.0 |"
    assert lines[main + 3] == ""  # the main table holds the G = 200 rows only
    start = lines.index(SECONDARY)
    assert start > lines.index("## Onset and offset delays")
    g0_threshold_free = THRESHOLD_FREE.replace("**0.988** [0.981, 0.992]", "**0.995** [0.990, 0.998]")
    assert lines[start + 1 : start + 7] == [
        "",
        MAIN_HEADER,
        f"|{'---|' * 13}",
        f"| Silero VAD 6.3 | 32 | 0.42 (dev) | {g0_threshold_free} | {RATES} | {DETER} | 32.0 |",
        f"| pyannote (non-causal) | n/a | 0.50 | {g0_threshold_free} | {RATES} | {DETER} | n/a |",
        "",
    ]
    assert lines[start + 7] == NOTE_G0
    assert NOTE_G0 == (
        "The primary tables label pauses shorter than 200 ms as speech (G = 200 ms); this table labels the word "
        "union (G = 0). CallHome stays turn-level in both."
    )
    assert text.count(NOTE_G0) == 1
    assert lines.count("## AUC by noise") == 1  # the strata tables are those of the G = 200 rows
    assert "**0.700** [" in text
    assert text.count("**0.995** [0.990, 0.998]") == 2  # only in the secondary table
    delays = lines.index("## Onset and offset delays")
    assert lines[delays + 4].startswith("| Silero VAD 6.3 | 32 | 0.50 | 30 |")
    assert lines[delays + 5] == ""

    without = render_markdown("librivad-medium", results_frame([rich_row("silero", 512)]))
    assert SECONDARY not in without
    assert NOTE_G0 not in without


def test_the_g0_table_of_a_narrowband_dataset_has_the_resampler_delay(monkeypatch):
    dataset = "librivad-medium-8k"
    monkeypatch.setitem(DATASETS, dataset, Dataset(dataset, "librivad-medium", 16_000, "8k", True, False))
    both = [rich_row("silero", 512, dataset=dataset, resampler_delay_ms=2.0625, reference=r) for r in ("g200", "g0")]
    lines = render_markdown(dataset, results_frame(both)).splitlines()
    start = lines.index(SECONDARY)
    assert lines[start + 2] == f"{MAIN_HEADER} Resampler delay (ms) |"
    assert lines[start + 4] == f"| Silero VAD 6.3 | 32 | 0.50 | {THRESHOLD_FREE} | {RATES} | {DETER} | 32.0 | 2.0625 |"


def test_the_collar_table_of_a_narrowband_dataset_has_the_resampler_delay(monkeypatch):
    dataset = "librivad-medium-8k"
    monkeypatch.setitem(DATASETS, dataset, Dataset(dataset, "librivad-medium", 16_000, "8k", True, False))
    extras: list[dict[str, Any]] = [{}, {"collar_s": COLLAR_S}]
    both = [rich_row("silero", 512, dataset=dataset, resampler_delay_ms=2.0625, **extra) for extra in extras]
    lines = render_markdown(dataset, results_frame(both)).splitlines()
    start = lines.index(COLLAR_TITLE)
    assert lines[start + 2] == f"{MAIN_HEADER} Resampler delay (ms) |"
    assert lines[start + 4] == f"| Silero VAD 6.3 | 32 | 0.50 | {THRESHOLD_FREE} | {RATES} | {DETER} | 32.0 | 2.0625 |"


def test_a_16k_table_has_no_resampler_column():
    frame = results_frame([rich_row("silero", 512)])
    assert "Resampler delay" not in render_markdown("librivad-medium", frame)
    with pytest.raises(ValueError, match="unknown dataset"):
        render_markdown("not-registered", frame)


def test_a_narrowband_table_adds_the_resampler_delay_after_the_latency(monkeypatch):
    header = (
        "| System | Chunk (ms) | Threshold | AUC | AP | EER | minDCF | P_miss | P_FA | F1 | Prior | DetER "
        "| Latency (ms) |"
    )
    for condition, dataset in (
        ("8k", "librivad-medium-8k"),
        ("tel", "librivad-medium-tel"),
        ("tel5", "librivad-medium-tel5"),
    ):
        monkeypatch.setitem(DATASETS, dataset, Dataset(dataset, "librivad-medium", 16_000, condition, True, False))
        frame = results_frame(
            [
                rich_row("silero", 512, dataset=dataset, resampler_delay_ms=2.0625),
                rich_row("pyannote", None, causal=False, dataset=dataset),
            ]
        )
        lines = render_markdown(dataset, frame, order=["silero", "pyannote"]).splitlines()
        start = lines.index(f"{header} Resampler delay (ms) |")
        assert lines[start + 1] == "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
        assert (
            lines[start + 2] == f"| Silero VAD 6.3 | 32 | 0.50 | {THRESHOLD_FREE} | {RATES} | {DETER} | 32.0 | 2.0625 |"
        )
        assert (
            lines[start + 3]
            == f"| pyannote (non-causal) | n/a | 0.50 | {THRESHOLD_FREE} | {RATES} | {DETER} | n/a | 0 |"
        )
    native = "librivad-medium-8k-native"
    monkeypatch.setitem(DATASETS, native, Dataset(native, "librivad-medium", 8_000, "8k-native", True, False))
    lines = render_markdown(native, results_frame([rich_row("silero", 512, dataset=native)])).splitlines()
    assert header in lines
    assert "Resampler delay" not in "\n".join(lines)


@pytest.mark.parametrize(
    ("rate", "chunk", "ms"), [(16_000, 512, "32"), (16_000, 320, "20"), (8_000, 256, "32"), (8_000, 160, "20")]
)
def test_markdown_prints_the_chunk_ms_from_the_dataset_rate(monkeypatch, rate, chunk, ms):
    dataset = f"chunk-ms-{rate}"  # registered in `datasets`: `family` reads it there
    condition = "16k" if rate == 16_000 else "8k-native"  # as the registry names a native 8 kHz dataset
    monkeypatch.setitem(DATASETS, dataset, Dataset(dataset, "openvad-medium", rate, condition, True, False))
    competing: dict[str, Any] = {"bg_far": 0.5, "competing_miss": 0.25}
    rows = [
        rich_row("silero", chunk, dataset=dataset),
        rich_row("silero", chunk, dataset=dataset, kind="noise", stratum="Babble"),
        rich_row("silero", chunk, dataset=dataset, kind="competing", stratum="competing", **competing),
    ]
    lines = [
        line
        for line in render_markdown(dataset, results_frame(rows)).splitlines()
        if line.startswith("| Silero VAD 6.3 |")
    ]
    assert len(lines) == 5  # the frame metrics, the delays, AUC and P_miss by noise, the competing talker
    assert all(line.startswith(f"| Silero VAD 6.3 | {ms} | ") for line in lines)


def test_notes_and_strata_tables_of_a_condition_follow_its_base(monkeypatch):
    _register_derived_datasets(monkeypatch)

    def render(dataset: str, *extra: dict[str, Any]) -> str:
        rows = [rich_row("silero", 512, dataset=dataset), rich_row("pyannote", None, causal=False, dataset=dataset)]
        return render_markdown(dataset, results_frame([*rows, *extra]))

    competing: dict[str, Any] = {"bg_far": 0.5, "competing_miss": 0.25}
    noise = rich_row("silero", 512, dataset="librivad-medium-8k", kind="noise", stratum="Babble")
    librivad = render("librivad-medium-8k", noise)
    openvad = render(
        "openvad-medium-tel",
        rich_row("silero", 512, dataset="openvad-medium-tel", kind="competing", stratum="competing", **competing),
    )
    assert "## AUC by noise" in librivad.splitlines()
    assert NOTE_LIBRIVAD_INTERVALS in librivad
    assert "## Competing talker" not in librivad
    for note in (NOTE_TASK_DIFFERENCE, NOTE_BG_FAR):
        assert note in openvad
        assert note not in librivad
    assert "## Competing talker" in openvad.splitlines()
    assert NOTE_LIBRIVAD_INTERVALS not in openvad


def test_markdown_boundary_table():
    boundary = {
        "onset_median_ms": 30.0, "onset_p90_ms": 80.0, "offset_median_ms": -10.0, "offset_p90_ms": 120.0,
        "missed_onset_share": 0.05, "missed_offset_share": 0.0132, "merged_onsets": 7, "premature_offsets": 3,
        "onsets_scored": 40, "offsets_scored": 38, "false_off_rate": 0.1234,
    }  # fmt: skip
    frame = results_frame([rich_row("silero", 512, **boundary), rich_row("pyannote", None, causal=False)])
    lines = render_markdown("librivad-medium", frame, order=["silero", "pyannote"]).splitlines()
    header = (
        "| System | Chunk (ms) | Threshold | Onset median (ms) | Onset p90 (ms) | Onsets scored "
        "| Offset median (ms) | Offset p90 (ms) | Offsets scored | Missed onsets | Missed offsets | Merged onsets "
        "| Premature offsets | False speech-offs (/s) |"
    )
    start = lines.index(header)
    assert (
        lines[start + 2]
        == "| Silero VAD 6.3 | 32 | 0.50 | 30 | 80 | 40 | -10 | 120 | 38 | 5.0% | 1.3% | 7 | 3 | 0.123 |"
    )
    assert lines[start + 3] == f"| pyannote (non-causal) | n/a | 0.50 |{' n/a |' * 11}"


def test_the_delay_table_tells_two_all_rows_of_a_system_apart_by_threshold():
    frame = results_frame(
        [
            rich_row("silero", 512, onset_median_ms=30.0),
            rich_row("silero", 512, threshold=0.42, threshold_source="dev", onset_median_ms=50.0),
        ]
    )
    lines = render_markdown("librivad-medium", frame, order=["silero"]).splitlines()
    start = lines.index("## Onset and offset delays")
    assert lines[start + 2].startswith("| System | Chunk (ms) | Threshold | Onset median (ms) |")
    assert lines[start + 4].startswith("| Silero VAD 6.3 | 32 | 0.50 | 30 |")
    assert lines[start + 5].startswith("| Silero VAD 6.3 | 32 | 0.42 (dev) | 50 |")


def test_the_counts_are_the_scored_counts_of_the_results(tmp_path):
    # a detector that never fires: every onset is scored, no offset is, so a swapped column would show
    files = librivad_files(("Noise1",), (0, 5), n_frames=60, masked=False)
    frame = run_and_score(tmp_path, "librivad-medium", files, never, make_row("silero"), resamples=20)
    everything = by_stratum(frame)[("all", "all")]
    assert (everything["onsets_scored"], everything["offsets_scored"]) == (4, 0)
    lines = render_markdown("librivad-medium", frame).splitlines()
    start = lines.index("## Onset and offset delays")
    header = [cell.strip() for cell in lines[start + 2].strip("|").split("|")]
    printed = [cell.strip() for cell in lines[start + 4].strip("|").split("|")]
    assert printed[0] == "Silero VAD 6.3"
    assert (printed[header.index("Onsets scored")], printed[header.index("Offsets scored")]) == ("4", "0")


def test_markdown_prints_a_point_without_an_interval():
    row = rich_row("silero", 512, auc=0.9, auc_lo=math.nan, auc_hi=math.nan)
    lines = render_markdown("librivad-medium", results_frame([row])).splitlines()
    printed = next(line for line in lines if line.startswith("| Silero VAD 6.3 |"))
    assert "| **0.900** |" in printed
    assert "nan" not in printed
    assert "**0.970** [0.963, 0.977]" in printed  # the other metrics keep their intervals


def test_markdown_has_one_table_per_stratum_kind():
    frame = results_frame(
        [
            rich_row("silero", 512),
            rich_row("silero", 512, kind="noise", stratum="Babble"),
            rich_row("silero", 512, kind="noise", stratum="Noise1"),
            rich_row("silero", 512, kind="snr_db", stratum="-5"),
        ]
    )
    lines = render_markdown("librivad-medium", frame).splitlines()
    for title in ("## AUC by noise", "## P_miss by noise", "## AUC by SNR (dB)", "## P_miss by SNR (dB)"):
        assert title in lines
    assert "| System | Chunk (ms) | Babble | Noise1 |" in lines
    assert "| Silero VAD 6.3 | 32 | **0.988** [0.981, 0.992] | **0.988** [0.981, 0.992] |" in lines
    assert "| Silero VAD 6.3 | 32 | **0.021** [0.018, 0.025] | **0.021** [0.018, 0.025] |" in lines


def test_the_stratum_tables_print_for_a_dataset_that_is_not_librivad():
    frame = results_frame(
        [
            rich_row("silero", 512, dataset="openvad-medium"),
            *(
                rich_row("silero", 512, dataset="openvad-medium", kind="style", stratum=v)
                for v in ("spontaneous", "read")
            ),
        ]
    )
    lines = render_markdown("openvad-medium", frame).splitlines()
    assert "## AUC by read or spontaneous" in lines
    assert "## P_miss by read or spontaneous" in lines
    assert "| System | Chunk (ms) | read | spontaneous |" in lines


def test_markdown_stratum_columns_are_in_their_own_order():
    # the values are strings, so a plain sort would put 10 before 5 and "concat" before "plain"
    frame = results_frame(
        [rich_row("silero", 512, kind="snr_db", stratum=v) for v in ("10", "5", "-5")]
        + [rich_row("silero", 512, kind="concat", stratum=v) for v in ("concat", "plain")]
    )
    lines = render_markdown("librivad-medium", frame).splitlines()
    assert "| System | Chunk (ms) | -5 | 5 | 10 |" in lines
    assert "| System | Chunk (ms) | plain | concat |" in lines


@pytest.fixture
def new_datasets(monkeypatch):
    """The datasets of lanes AVA, Simsamu and Picovoice, registered for the test only."""
    for name, condition in (("ava", "16k"), ("simsamu", "8k"), ("picovoice", "16k")):
        monkeypatch.setitem(DATASETS, name, Dataset(name, name, 16_000, condition, True, False))


def class_tables(dataset: str, values: tuple[str, ...]) -> list[str]:
    rows = [rich_row("silero", 512, dataset=dataset, kind="stratum", stratum=v) for v in values]
    return render_markdown(dataset, results_frame(rows)).splitlines()


def test_ava_tables_are_titled_by_class_in_the_class_order(new_datasets):
    lines = class_tables("ava", ("SPEECH_WITH_NOISE", "CLEAN_SPEECH", "SPEECH_WITH_MUSIC"))
    assert "## AUC by class" in lines
    assert "## P_miss by class" in lines
    assert "| System | Chunk (ms) | CLEAN_SPEECH | SPEECH_WITH_MUSIC | SPEECH_WITH_NOISE |" in lines


def test_simsamu_tables_are_titled_by_role_with_both_last(new_datasets):
    lines = class_tables("simsamu", ("both", "regulator", "caller"))
    assert "## AUC by role" in lines
    assert "## P_miss by role" in lines
    assert "| System | Chunk (ms) | caller | regulator | both |" in lines


def test_a_family_without_a_title_prints_the_kind_name(monkeypatch):
    monkeypatch.setitem(DATASETS, "other", Dataset("other", "other", 16_000, "16k", True, False))
    assert "## AUC by stratum" in class_tables("other", ("b", "a"))
    assert "| System | Chunk (ms) | a | b |" in class_tables("other", ("b", "a"))


def test_a_scored_class_dataset_prints_its_class_tables(tmp_path, new_datasets):
    frame = run_and_score(tmp_path, "ava", class_files(), perfect, make_row("silero"))
    lines = render_markdown("ava", frame).splitlines()
    assert "## AUC by class" in lines
    assert "| System | Chunk (ms) | both | x | y |" in lines  # plain string order


def test_two_tuned_thresholds_that_round_to_the_same_two_digits_print_apart():
    rows = [rich_row("silero", 512, threshold=t, threshold_source="dev") for t in (0.508, 0.512)]
    text = render_markdown("librivad-medium", results_frame(rows))
    assert "| 0.508 (dev) |" in text
    assert "| 0.512 (dev) |" in text


@pytest.mark.parametrize("dataset", ["librivad-medium", "librivad-medium-8k", "librivad-small", "openvad-medium"])
def test_the_reference_granularity_is_always_stated(dataset):
    text = render_markdown(dataset, results_frame([rich_row("silero", 512, dataset=dataset)]))
    assert text.count("Reference granularity: ") == 1
    assert ("CallHome is turn-level (pauses inside" in text) == (dataset == "openvad-medium")


def test_the_new_families_print_their_notes(new_datasets):
    notes = {"ava": NOTE_AVA, "simsamu": NOTE_SIMSAMU, "picovoice": NOTE_PICOVOICE}
    for name in (*notes, "librivad-medium", "openvad-medium"):
        text = render_markdown(name, results_frame([rich_row("silero", 512, dataset=name, resampler_delay_ms=2.0)]))
        assert [d for d, note in notes.items() if note in text] == ([name] if name in notes else []), name


def test_markdown_reports_the_competing_talker_stratum():
    competing: dict[str, Any] = {
        "bg_far": 0.5, "bg_far_lo": 0.4, "bg_far_hi": 0.6,
        "competing_miss": 0.25, "competing_miss_lo": 0.2, "competing_miss_hi": 0.3,
    }  # fmt: skip
    frame = results_frame(
        [
            rich_row("silero", 512, dataset="openvad-medium"),
            rich_row("silero", 512, dataset="openvad-medium", kind="competing", stratum="competing", **competing),
        ]
    )
    lines = render_markdown("openvad-medium", frame).splitlines()
    assert "## Competing talker" in lines
    assert "| System | Chunk (ms) | BG-FAR | P_miss on the dominant speaker (overlap) |" in lines
    assert "| Silero VAD 6.3 | 32 | **0.500** [0.400, 0.600] | **0.250** [0.200, 0.300] |" in lines


def test_notes_follow_the_dataset():
    def both(dataset: str) -> str:
        rows = [rich_row("silero", 512, dataset=dataset), rich_row("pyannote", None, causal=False, dataset=dataset)]
        return render_markdown(dataset, results_frame(rows))

    librivad, openvad = both("librivad-medium"), both("openvad-medium")
    assert NOTE_LIBRIVAD_INTERVALS in librivad
    for note in (NOTE_TASK_DIFFERENCE, NOTE_BG_FAR):
        assert note not in librivad
        assert note in openvad
    assert NOTE_LIBRIVAD_INTERVALS not in openvad
    assert NOTE_NON_CAUSAL in librivad
    assert NOTE_NON_CAUSAL in openvad
    assert NOTE_BOUNDARIES in librivad
    assert NOTE_BOUNDARIES in openvad
    causal_only = render_markdown("librivad-medium", results_frame([rich_row("silero", 512)]))
    assert NOTE_NON_CAUSAL not in causal_only


def test_winners_are_the_best_of_each_group_and_every_tie():
    values = [0.5, 0.9, 0.9, 0.7, 0.99, 0.2]
    groups = ["causal", "causal", "causal", "causal", "non-causal", "non-causal"]
    assert winners(values, groups, higher=True) == {1, 2, 4}
    assert winners(values, groups, higher=False) == {0, 5}


def test_winners_leave_out_floors_and_missing_values():
    assert winners([0.0, 0.3, None, math.nan, 0.2], [None, "causal", "causal", "causal", "causal"], higher=False) == {4}
    assert winners([None, math.nan], ["causal", "causal"], higher=True) == set()
    assert winners([], [], higher=True) == set()
    with pytest.raises(ValueError, match="argument"):
        winners([1.0], [], higher=True)


def bold_columns(lines: list[str], header: str) -> dict[str, list[str]]:
    """For each row of the table under `header`, `system chunk` -> the titles of its columns whose cell is bold."""
    titles = [cell.strip() for cell in header.strip("|").split("|")]
    out = {}
    for line in lines[lines.index(header) + 2 :]:
        if not line.startswith("| "):
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        out[f"{cells[0]} {cells[1]}"] = [
            title for title, cell in zip(titles, cells, strict=True) if cell.startswith("**")
        ]
    return out


def test_markdown_bolds_the_best_causal_and_the_best_non_causal_value_of_each_column():
    def row(system, chunk, auc, eer, p_miss, **extra):
        return rich_row(system, chunk, auc=auc, eer=eer, p_miss=p_miss, onset_median_ms=30.0, **extra)

    frame = results_frame(
        [
            row("silero", 512, 0.9010, 0.10, 0.05),
            row("silero", 320, 0.9020, 0.11, 0.06),  # both chunk sizes compete
            row("firered", 512, 0.9024, 0.10, 0.05),  # ties silero at 320 on the three decimals shown
            row("all-speech", 512, 0.99, 0.0, 0.0),  # a floor row never wins and never takes the win
            row("pyannote", None, 0.95, 0.08, 0.02, causal=False),
            row("librivad-vit", None, 0.97, 0.09, 0.02, causal=False),
        ]
    )
    lines = render_markdown(
        "librivad-medium", frame, order=["silero", "firered", "all-speech", "pyannote"]
    ).splitlines()
    bold = bold_columns(lines, MAIN_HEADER)
    shown = {"AUC", "AP", "EER", "minDCF", "P_miss", "P_FA", "F1", "DetER"}
    assert all(set(titles) <= shown for titles in bold.values())  # never the Threshold, Prior or Latency cells
    assert {k for k, v in bold.items() if "AUC" in v} == {
        "Silero VAD 6.3 20",
        "firered 32",
        "librivad-vit (non-causal) n/a",
    }
    assert {k for k, v in bold.items() if "EER" in v} == {
        "Silero VAD 6.3 32",
        "firered 32",
        "pyannote (non-causal) n/a",
    }
    assert {k for k, v in bold.items() if "P_miss" in v} == {
        "Silero VAD 6.3 32", "firered 32", "pyannote (non-causal) n/a", "librivad-vit (non-causal) n/a",
    }  # fmt: skip
    assert bold["all-speech 32"] == []
    assert not any("**" in line for line in lines[lines.index("## Onset and offset delays") :])  # Boundaries: none


def test_markdown_bolds_the_best_value_of_each_stratum_and_of_the_competing_talker_table():
    def row(system, stratum, auc, p_miss):
        return rich_row(system, 512, dataset="openvad-medium", kind="noise", stratum=stratum, auc=auc, p_miss=p_miss)

    def talker_row(system, bg_far, competing_miss):
        return rich_row(
            system, 512, dataset="openvad-medium", kind="competing", stratum="competing",
            bg_far=bg_far, competing_miss=competing_miss,
        )  # fmt: skip

    frame = results_frame(
        [
            row("silero", "Babble", 0.90, 0.20),
            row("firered", "Babble", 0.92, 0.30),
            row("silero", "Noise1", 0.95, 0.10),
            row("firered", "Noise1", 0.93, 0.05),
            row("all-speech", "Noise1", 0.99, 0.0),
            talker_row("silero", 0.6, 0.05),
            talker_row("firered", 0.5, 0.06),
            talker_row("all-speech", 0.0, 0.0),
        ]
    )
    lines = render_markdown("openvad-medium", frame).splitlines()
    auc = bold_columns(lines, "| System | Chunk (ms) | Babble | Noise1 |")
    assert auc == {"Silero VAD 6.3 32": ["Noise1"], "firered 32": ["Babble"], "all-speech 32": []}
    p_miss = bold_columns(lines[lines.index("## P_miss by noise") :], "| System | Chunk (ms) | Babble | Noise1 |")
    assert p_miss == {"Silero VAD 6.3 32": ["Babble"], "firered 32": ["Noise1"], "all-speech 32": []}
    talker = bold_columns(lines, "| System | Chunk (ms) | BG-FAR | P_miss on the dominant speaker (overlap) |")
    assert talker == {
        "Silero VAD 6.3 32": ["P_miss on the dominant speaker (overlap)"],
        "firered 32": ["BG-FAR"],
        "all-speech 32": [],
    }


def test_the_speed_table_bolds_the_lowest_rtf_of_the_rows_that_are_not_floors():
    rows = [make_row("silero"), make_row("firered"), make_row("all-speech")]
    write_timing("silero", 512, "silero-512")
    write_timing("firered", 512, "firered-512", rtf_mean=0.0100)
    write_timing("all-speech", 512, "all-speech-512", rtf_mean=0.0001)
    markdown = write_speed_results(rows, run_id_for, [512], predict_run_ids, order=["silero", "firered", "all-speech"])
    cells = {
        line.split(" | ")[0].removeprefix("| "): line.split(" | ")[2]
        for line in markdown.splitlines()
        if line.startswith("| ") and " 32 | " in line
    }
    assert cells == {
        "Silero VAD 6.3": "0.0123 ± 0.0004",
        "firered": "**0.0100** ± 0.0004",
        "all-speech": "0.0001 ± 0.0004",
    }


def test_a_stored_row_that_is_no_longer_a_system_is_rendered_after_the_known_ones():
    frame = results_frame([rich_row("gone", None, causal=False), rich_row("silero", 512)])
    lines = render_markdown("librivad-medium", frame, ["silero"]).splitlines()
    cells = [line.split(" | ")[0] for line in lines if line.startswith(("| Silero", "| gone"))]
    assert cells == ["| Silero VAD 6.3", "| gone (non-causal)"] * 2  # the main and the delay table


def test_markdown_states_the_resamples_it_was_given():
    frame = results_frame([rich_row("silero", 512)])
    assert "(1,000 resamples, seed 0)" in render_markdown("librivad-medium", frame)
    assert "(50 resamples, seed 0)" in render_markdown("librivad-medium", frame, resamples=50)
    assert "(50 resamples, seed 0)" in write_results("librivad-medium", [frame], resamples=50)


# speed table


def write_timing(system: str, chunk: int, run: str, runs: int = 10, **extra: Any) -> None:
    path = timing_dir() / system / str(chunk) / run / "timing.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    timing = {
        "runs": [
            {"core": 1 + i % 5, "seconds": 300.0, "wall_seconds": 301.0, "cpu_seconds": 300.0, "rtf": 0.0123,
             "push_ns_p50": 21000, "push_ns_p99": 40000, "push_ns_max": 900000}
            for i in range(runs)
        ],
        "rtf_mean": 0.0123, "rtf_std": 0.0004,
        "push_ns_p50": 21000, "push_ns_p99": 40000, "push_ns_max": 900000,
        "audio_seconds": 24480.0, "warmup_core": 1, "outputs_identical": True,
        "empty_detector_rtf_mean": 0.0001, "weights_bytes": 2_300_000, "algorithmic_latency_ms": 32.0,
        "co_running": "firered@512", "lane": 0, "load_average_at_start": [0.5, 0.4, 0.3],
        "governor": ["performance"], "boost": True, "system": system,
    }  # fmt: skip
    path.write_text(json.dumps(timing | extra))


def write_meta(system: str, run: str, chunk: int, peak_rss_mb: float) -> None:
    path = runs_dir() / system / run / "meta.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"chunk_samples": chunk, "peak_rss_mb": peak_rss_mb}))


def run_id_for(row, chunk):
    return f"{row.name}-{chunk}"


def predict_run_ids(row, chunk):
    """The current prediction runs: one per accuracy dataset."""
    return [f"{row.name}-{chunk}-a", f"{row.name}-{chunk}-b"]


def test_speed_frame_reads_timing_and_meta():
    rows = [make_row("silero"), make_row("pyannote", causal=False)]
    write_timing("silero", 512, "silero-512")
    write_timing("pyannote", 512, "pyannote-512")  # a non-causal row gets no speed figure whatever is on disk
    write_meta("silero", "silero-512-a", 512, 410)
    write_meta("silero", "silero-512-b", 512, 455.25)
    write_meta("silero", "stale", 512, 9999)  # a run of an older adapter, driver or manifest
    write_meta("silero", "silero-320-a", 320, 999)  # the other chunk size
    # the latency is the one the scorer stored for the current runs; the timing file holds the driver's, over every pair
    for dataset, run, latency in (("librivad-medium", "silero-512-a", 28.0), ("openvad-medium", "stale", 99.0)):
        write_results(dataset, [results_frame([rich_row("silero", 512, run_id=run, latency=latency)])])
    frame = speed_frame(rows, run_id_for, [512, 320], predict_run_ids)  # silero at 320 has no timing yet
    assert frame.height == 1
    row = frame.row(0, named=True)
    assert (row["system"], row["chunk_samples"], row["run_id"], row["n_runs"]) == ("silero", 512, "silero-512", 10)
    assert (row["rtf_mean"], row["rtf_std"]) == pytest.approx((0.0123, 0.0004))
    assert (row["push_p50_us"], row["push_p99_us"], row["push_max_us"]) == pytest.approx((21.0, 40.0, 900.0))
    assert (row["peak_rss_mb"], row["weights_bytes"], row["algorithmic_latency_ms"]) == (455.25, 2_300_000, 28.0)
    assert (row["governor"], row["boost"], row["co_running"], row["lane"]) == ("performance", "on", "firered@512", 0)


def test_a_row_without_weights_shows_n_a_not_zero_kib():
    write_timing("silero", 512, "silero-512", weights_bytes=None)
    markdown = write_speed_results([make_row("silero")], run_id_for, [512], predict_run_ids, order=["silero"])
    row = next(line for line in markdown.splitlines() if line.startswith("| Silero VAD 6.3 | 32 |")).split(" | ")
    assert row[7] == "n/a"
    assert pl.read_parquet(results_dir() / "speed.parquet")["weights_bytes"].to_list() == [None]


def test_speed_markdown_and_files():
    rows = [make_row("silero")]
    write_timing("silero", 512, "silero-512")
    write_timing("silero", 320, "silero-320", runs=5, co_running=None)
    markdown = write_speed_results(rows, run_id_for, [512, 320], predict_run_ids, order=["silero"])
    lines = markdown.splitlines()
    header = (
        "| System | Chunk (ms) | RTF (mean ± std) | Push p50 (µs) | Push p99 (µs) | Push max (µs) | Peak RSS (MB) "
        "| Weights (KiB) | Latency (ms) | Empty-detector RTF | Runs | Governor, boost | Co-running at start |"
    )
    start = lines.index(header)
    assert lines[start + 2] == (
        "| Silero VAD 6.3 | 32 | **0.0123** ± 0.0004 | 21.0 | 40.0 | 900.0 | n/a | 2246 | n/a | 0.0001 | 10 "
        "| performance, boost on | firered@512 |"
    )
    assert lines[start + 3].startswith("| Silero VAD 6.3 | 20 | ")
    assert lines[start + 3].endswith("| 5 | performance, boost on | none |")
    assert NOTE_FEWER_RUNS in markdown
    assert (results_dir() / "speed.md").read_text().strip() == markdown.strip()
    assert pl.read_parquet(results_dir() / "speed.parquet").height == 2


@pytest.mark.parametrize("runs", [10, 11])
def test_speed_markdown_has_no_fewer_runs_note_from_ten_runs_up(runs):
    write_timing("silero", 512, "silero-512", runs=runs)
    markdown = write_speed_results([make_row("silero")], run_id_for, [512], predict_run_ids, order=["silero"])
    assert NOTE_FEWER_RUNS not in markdown


def test_a_constant_system_is_scored_at_chance_with_a_point_interval(tmp_path):
    # every resample of units holds both classes and one operating point, so the AUC and the EER are points
    files = librivad_files(("Babble",), (0, 5))
    frame = run_and_score(
        tmp_path,
        "librivad-medium",
        files,
        lambda f: np.ones(len(f.labels), np.float32),
        make_row("silero"),
        resamples=20,
    )
    everything = by_stratum(frame)[("all", "all")]
    assert everything["auc"] == pytest.approx(0.5)
    assert everything["auc_lo"] == everything["auc_hi"] == pytest.approx(0.5)
    assert everything["eer"] == pytest.approx(0.5)
    assert everything["ap"] == pytest.approx(everything["prior"], abs=1e-12)
    assert (everything["p_miss"], everything["p_fa"]) == (0.0, 1.0)
