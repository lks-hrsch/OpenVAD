# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import math

import numpy as np
import pytest

from openvad_bench import boundaries
from openvad_bench.boundaries import boundary_delays, summarise_boundaries


def frames(called: str, reference: str) -> tuple[np.ndarray, np.ndarray]:
    """One character per 10 ms frame. `called`: '#' scores 0.9 (speech at threshold 0.5), '.' scores 0.1.
    `reference`: the labels, '0' non-speech, '1' speech, '2' masked."""
    assert len(called) == len(reference)
    scores = np.where(np.array(list(called)) == "#", 0.9, 0.1).astype(np.float32)
    return scores, np.array([int(c) for c in reference], dtype=np.uint8)


def delays(called: str, reference: str) -> dict:
    return boundary_delays(*frames(called, reference), 0.5)


def counts(r: dict) -> tuple[int, int, int, int, int, int]:
    """(segments, onsets_scored, missed_onsets, merged_onsets, offsets_scored, missed_offsets)"""
    return (
        r["segments"],
        r["onsets_scored"],
        r["missed_onsets"],
        r["merged_onsets"],
        r["offsets_scored"],
        r["missed_offsets"],
    )


# One speech segment: frames 30 to 49 (onset 30, offset 50) in a file of 80 frames.
REF = "0" * 30 + "1" * 20 + "0" * 30


def test_onset_and_offset_delays_are_called_minus_reference_in_ms():
    # Called on frames 33 to 51: onset 3 frames late, offset (first of 28 uncalled frames, 52) 2 frames late.
    r = delays("." * 33 + "#" * 19 + "." * 28, REF)
    assert r["onset_ms"] == [30.0]
    assert r["offset_ms"] == [20.0]
    assert counts(r) == (1, 1, 0, 0, 1, 0)


def test_a_threshold_hit_exactly_counts_as_called():
    scores = np.array([0.1] * 30 + [0.35] * 10 + [0.1] * 40, dtype=np.float32)
    labels = np.array([0] * 30 + [1] * 20 + [0] * 30, dtype=np.uint8)
    r = boundary_delays(scores, labels, 0.35)  # float32(0.35) is below the float64 0.35
    assert r["onset_ms"] == [0.0]
    assert r["offset_ms"] == [-100.0]


def test_a_run_needs_five_frames_to_count_as_an_onset():
    # A 4-frame run on frames 28 to 31 covers the onset (frame 30) but is too short; the onset comes from frame 33.
    assert delays("." * 28 + "#" * 4 + "." * 1 + "#" * 19 + "." * 28, REF)["onset_ms"] == [30.0]
    # A 5-frame run on frames 28 to 32 is a detection, 2 frames before the onset.
    assert delays("." * 28 + "#" * 5 + "." * 6 + "#" * 19 + "." * 22, REF)["onset_ms"] == [-20.0]


def test_a_detection_that_ends_before_the_onset_is_a_false_alarm_and_not_the_onset():
    # Frames 22 to 26 are called for 5 frames and the detector then stays silent through the whole segment: the
    # segment is missed, its offset is not scored, and nothing is premature.
    r = delays("." * 22 + "#" * 5 + "." * 53, REF)
    assert r["onset_ms"] == []
    assert r["offset_ms"] == []
    assert counts(r) == (1, 1, 1, 0, 0, 0)
    assert r["premature_offsets"] == 0
    # With a real detection from frame 33 the earlier false alarm is ignored.
    assert delays("." * 22 + "#" * 5 + "." * 6 + "#" * 19 + "." * 28, REF)["onset_ms"] == [30.0]


def test_early_onsets_are_negative_down_to_200_ms_before_the_reference():
    assert delays("." * 20 + "#" * 32 + "." * 28, REF)["onset_ms"] == [-100.0]
    # Frame 10 is the first frame of the window (200 ms before frame 30).
    r = delays("." * 10 + "#" * 42 + "." * 28, REF)
    assert r["onset_ms"] == [-200.0]
    assert r["merged_onsets"] == 0


def test_a_run_active_before_the_window_and_spanning_the_onset_is_a_merged_onset():
    r = delays("." * 9 + "#" * 43 + "." * 28, REF)  # the run starts on frame 9, 210 ms early
    assert r["onset_ms"] == []
    assert (r["merged_onsets"], r["missed_onsets"], r["onsets_scored"]) == (1, 0, 1)
    assert r["offset_ms"] == [20.0]  # the segment was detected, so its offset is still scored


def test_a_run_that_ends_before_the_onset_is_not_merged():
    # Frames 2 to 11 start before the window and stop long before the onset; the onset is the run from frame 33.
    r = delays("." * 2 + "#" * 10 + "." * 21 + "#" * 19 + "." * 28, REF)
    assert r["onset_ms"] == [30.0]
    assert r["merged_onsets"] == 0


@pytest.mark.parametrize(
    "called",
    [
        pytest.param("." * 80, id="silent"),
        pytest.param("." * 35 + "#" * 4 + "." * 41, id="four-frame run inside the segment"),
        pytest.param("." * 55 + "#" * 15 + "." * 10, id="run after the segment"),
    ],
)
def test_a_missed_onset_leaves_its_offset_unscored(called):
    r = delays(called, REF)
    assert r["onset_ms"] == []
    assert r["offset_ms"] == []
    assert counts(r) == (1, 1, 1, 0, 0, 0)


def test_a_run_may_start_inside_the_segment_and_run_past_its_end():
    r = delays("." * 48 + "#" * 10 + "." * 22, REF)  # starts on frame 48, 18 frames after the onset
    assert r["onset_ms"] == [180.0]
    assert r["offset_ms"] == [80.0]  # the detection ends on frame 58, so the drop starts there


def test_a_drop_needs_five_frames_to_count_as_an_offset():
    # Frames 52 to 55 are below the threshold for four frames only; the drop is the run from frame 70.
    r = delays("." * 33 + "#" * 19 + "." * 4 + "#" * 14 + "." * 20, "0" * 30 + "1" * 20 + "0" * 40)
    assert r["onset_ms"] == [30.0]
    assert r["offset_ms"] == [200.0]


def test_a_detection_that_never_drops_before_the_next_onset_is_a_missed_offset():
    # Two segments, 30..49 and 80..99. The detection holds from frame 33 to 89 and drops on frame 90.
    reference = "0" * 30 + "1" * 20 + "0" * 30 + "1" * 20 + "0" * 30
    r = delays("." * 33 + "#" * 57 + "." * 40, reference)
    assert r["onset_ms"] == [30.0]  # segment 1
    assert r["merged_onsets"] == 1  # segment 2: the run from frame 33 began before its window (frames 60 to 79)
    assert r["missed_offsets"] == 1  # segment 1: no drop between frame 50 and the next onset
    assert r["offset_ms"] == [-100.0]  # segment 2: the drop on frame 90 comes 100 ms before its offset (frame 100)
    assert counts(r) == (2, 2, 0, 1, 2, 1)


def test_a_short_gap_between_segments_clips_the_onset_window_at_the_previous_segment():
    # Segments 30..49 and 60..79 with a 10-frame gap, so the second window starts on frame 50, not 40. The detection
    # from frame 43 starts inside the first segment and is still on at the second onset: a merged onset, not a
    # found one at -170 ms.
    reference = "0" * 30 + "1" * 20 + "0" * 10 + "1" * 20 + "0" * 30
    r = delays("." * 43 + "#" * 57 + "." * 10, reference)
    assert r["onset_ms"] == [130.0]
    assert (r["merged_onsets"], r["missed_offsets"]) == (1, 1)
    assert r["offset_ms"] == [200.0]  # the drop on frame 100, 20 frames after the second offset


def test_the_onset_window_does_not_reach_back_into_the_previous_segment():
    # Segments 30..49 and 60..79. The first detection runs on frames 43 to 54 and ends in the gap, so it belongs to
    # segment 1 (onset +130, drop on frame 55 at +50); segment 2 is detected by the run from frame 66, not by the
    # frame-43 run that lies in segment 1's own tail (its window starts on frame 50, not 40).
    reference = "0" * 30 + "1" * 20 + "0" * 10 + "1" * 20 + "0" * 30
    r = delays("." * 43 + "#" * 12 + "." * 11 + "#" * 24 + "." * 20, reference)
    assert r["onset_ms"] == [130.0, 60.0]
    assert r["offset_ms"] == [50.0, 100.0]


def test_an_offset_cannot_precede_the_detection_of_its_segment():
    # The segment 0..9 is detected late, by the run on frames 6 to 19; the 6 uncalled frames before it are not a drop.
    r = delays("." * 6 + "#" * 14 + "." * 30, "1" * 10 + "0" * 40)
    assert r["onsets_scored"] == 0
    assert r["offset_ms"] == [100.0]


def test_two_ordinary_segments():
    reference = "0" * 30 + "1" * 20 + "0" * 30 + "1" * 20 + "0" * 30
    r = delays("." * 33 + "#" * 19 + "." * 31 + "#" * 19 + "." * 28, reference)
    assert r["onset_ms"] == [30.0, 30.0]
    assert r["offset_ms"] == [20.0, 20.0]


def test_a_drop_up_to_200_ms_before_the_offset_is_a_negative_offset():
    # Called on frames 33 to 44, then below for good: the drop on frame 45 is 5 frames before the offset (frame 50).
    r = delays("." * 33 + "#" * 12 + "." * 35, REF)
    assert r["offset_ms"] == [-50.0]


# One long segment, 30..99 (offset 100), in a file of 130 frames.
LONG = "0" * 30 + "1" * 70 + "0" * 30


def test_a_short_blip_does_not_end_an_early_drop():
    # Silent from frame 45 except a blip on frames 90 and 91: the detector stopped 550 ms early, and a call too short
    # to be a detection does not undo that.
    r = delays("." * 33 + "#" * 12 + "." * 45 + "##" + "." * 38, LONG)
    assert (r["premature_offsets"], r["offset_ms"]) == (1, [])


def test_only_a_detection_that_returns_before_the_offset_undoes_an_early_drop():
    head = "." * 33 + "#" * 12 + "." * 45  # silent from frame 45; the detector calls again on frame 90
    assert delays(head + "#" * 5 + "." * 35, LONG)["offset_ms"] == [-50.0]
    assert delays(head + "#" * 4 + "." * 36, LONG)["premature_offsets"] == 1
    # Back on frames 55 to 59 and silent again from frame 60: the last early drop is the one that counts.
    assert delays("." * 33 + "#" * 12 + "." * 10 + "#" * 5 + "." * 70, LONG)["premature_offsets"] == 1


# Called on frames 33 to 81: the drop on frame 82 is 180 ms before the offset (frame 100), inside the early window.
EARLY_DROP = "." * 33 + "#" * 49


def test_the_offset_is_the_drop_where_the_detector_turns_off_for_good():
    # Back on frames 90 to 100, so the drop on frame 82 is not the offset; the drop on frame 101 is.
    r = delays(EARLY_DROP + "." * 8 + "#" * 11 + "." * 29, LONG)
    assert (r["offset_ms"], r["premature_offsets"]) == ([10.0], 0)
    # Back on frame 90 and still on at the file end: it never turns off for good.
    r = delays(EARLY_DROP + "." * 8 + "#" * 40, LONG)
    assert (r["offset_ms"], r["missed_offsets"]) == ([], 1)


def test_only_a_detection_that_starts_before_the_offset_ends_a_drop_for_the_delay():
    assert delays(EARLY_DROP + "." * 17 + "#" * 10 + "." * 21, LONG)["offset_ms"] == [90.0]  # back on frame 99
    assert delays(EARLY_DROP + "." * 18 + "#" * 10 + "." * 20, LONG)["offset_ms"] == [-180.0]  # back on frame 100


def test_an_early_drop_inside_the_window_without_a_new_detection_gives_the_delay():
    assert delays(EARLY_DROP + "." * 5 + "#" * 4 + "." * 39, LONG)["offset_ms"] == [-180.0]  # 4 frames are no detection


@pytest.mark.parametrize("blip", [pytest.param("##", id="2-frame blip"), pytest.param("..", id="no blip")])
def test_a_blip_inside_a_drop_does_not_start_a_new_drop(blip):
    # Silent from frame 45, a real return on frames 90 to 109. With a blip on frames 80 and 81 the silence from frame 82
    # is still the drop of frame 45, so either way the offset is the drop on frame 110.
    r = delays("." * 33 + "#" * 12 + "." * 35 + blip + "." * 8 + "#" * 20 + "." * 20, LONG)
    assert (r["offset_ms"], r["premature_offsets"]) == ([100.0], 0)


def test_a_premature_offset_stands_when_the_detector_only_returns_after_the_segment():
    # Segment 30..69 (offset 70). The drop on frame 45 is 250 ms early and the next detection starts on frame 75, after
    # the offset, so the later drop on frame 90 (+200 ms) is not measured.
    r = delays("." * 33 + "#" * 12 + "." * 30 + "#" * 15 + "." * 10, "0" * 30 + "1" * 40 + "0" * 30)
    assert (r["premature_offsets"], r["offset_ms"]) == (1, [])


def test_a_drop_more_than_200_ms_before_the_offset_is_a_premature_offset():
    # Segment 30..69 (offset 70), called on frames 33 to 44 and below for good from frame 45, 250 ms early.
    reference = "0" * 30 + "1" * 40 + "0" * 30
    r = delays("." * 33 + "#" * 12 + "." * 55, reference)
    assert r["offset_ms"] == []
    assert r["missed_offsets"] == 0
    assert (r["premature_offsets"], r["offsets_scored"]) == (1, 1)
    # A drop on frame 50, exactly 200 ms early, is still an ordinary negative offset.
    assert delays("." * 33 + "#" * 17 + "." * 50, reference)["offset_ms"] == [-200.0]
    assert delays("." * 33 + "#" * 16 + "." * 51, reference)["premature_offsets"] == 1


def test_without_an_early_window_any_earlier_drop_is_premature(monkeypatch):
    monkeypatch.setattr(boundaries, "OFFSET_EARLY_FRAMES", 0)
    r = delays("." * 33 + "#" * 12 + "." * 35, REF)  # the drop on frame 45 now lies before the window start
    assert r["offset_ms"] == []
    assert r["premature_offsets"] == 1


def test_a_detection_held_from_before_the_segment_is_merged_and_its_offset_is_scored():
    r = delays("#" * 50 + "." * 30, REF)
    assert (r["merged_onsets"], r["offset_ms"]) == (1, [0.0])


def test_boundaries_next_to_masked_frames_are_not_scored():
    # Masked frames 30 to 34 precede the segment (35 to 54): its onset is not scored, its offset is.
    r = delays("." * 38 + "#" * 19 + "." * 28, "0" * 30 + "2" * 5 + "1" * 20 + "0" * 30)
    assert r["onset_ms"] == []
    assert counts(r) == (1, 0, 0, 0, 1, 0)
    assert r["offset_ms"] == [20.0]
    # Masked frames 50 to 54 follow the segment (30 to 49): its offset is not scored, its onset is.
    r = delays("." * 33 + "#" * 19 + "." * 28, "0" * 30 + "1" * 20 + "2" * 5 + "0" * 25)
    assert r["offset_ms"] == []
    assert counts(r) == (1, 1, 0, 0, 0, 0)
    assert r["onset_ms"] == [30.0]


def test_a_masked_frame_inside_speech_splits_it_into_two_segments_with_unscored_inner_edges():
    reference = "0" * 30 + "1" * 10 + "2" * 3 + "1" * 10 + "0" * 30
    r = delays("." * 33 + "#" * 40 + "." * 10, reference)
    assert r["segments"] == 2
    assert r["onsets_scored"] == 1  # only the first onset; the second is next to the masked frames
    assert r["offsets_scored"] == 1  # only the last offset


def test_segments_at_the_file_edges_are_not_scored_at_that_edge():
    # The segment starts the file: no onset; the offset (frame 20) is scored from the drop on frame 25.
    r = delays("#" * 25 + "." * 25, "1" * 20 + "0" * 30)
    assert r["onsets_scored"] == 0
    assert r["offset_ms"] == [50.0]
    # The segment ends the file: no offset; the onset is scored.
    r = delays("." * 33 + "#" * 17, "0" * 30 + "1" * 20)
    assert r["offsets_scored"] == 0
    assert r["onset_ms"] == [30.0]


def test_a_boundary_closer_than_five_frames_to_the_file_end_cannot_be_confirmed_and_is_not_scored():
    r = delays("." * 33 + "#" * 19 + "." * 1, "0" * 30 + "1" * 20 + "0" * 3)  # offset 3 frames before the end
    assert r["offsets_scored"] == 0
    assert r["onset_ms"] == [30.0]
    r = delays("." * 30 + "###", "0" * 30 + "1" * 3)  # onset 3 frames before the end
    assert counts(r) == (1, 0, 0, 0, 0, 0)
    # Five frames of tail are enough to score the offset, but a drop cut short by the end is not a drop.
    r = delays("." * 33 + "#" * 19 + "." * 3, "0" * 30 + "1" * 20 + "0" * 5)
    assert r["missed_offsets"] == 1
    r = delays("." * 33 + "#" * 17 + "." * 5, "0" * 30 + "1" * 20 + "0" * 5)
    assert r["offset_ms"] == [0.0]


# A false speech-off: a drop inside a segment that the output recovers before the segment ends.
ONE_DROP_REF = "0" * 20 + "1" * 40 + "0" * 100  # one segment, frames 20 to 59
ONE_DROP_CALLED = "." * 20 + "#" * 10 + "." * 10 + "#" * 20 + "." * 100  # detected 20 to 29, drop 30 to 39, back at 40


def test_a_recovered_drop_inside_a_segment_is_one_false_speech_off():
    r = delays(ONE_DROP_CALLED, ONE_DROP_REF)
    assert r["false_speech_offs"] == 1
    assert r["detected_speech_s"] == pytest.approx(0.4)
    called = "." * 20 + "#" * 10 + "." * 10 + "#" * 10 + "." * 10 + "#" * 20 + "." * 100
    r = delays(called, "0" * 20 + "1" * 60 + "0" * 100)
    assert (r["false_speech_offs"], r["detected_speech_s"]) == (2, pytest.approx(0.6))


def test_a_drop_before_the_onset_is_detected_is_not_a_false_speech_off():
    # a false alarm at 10 to 14, a drop across the onset (15 to 34), the late detection at 35 to 49
    r = delays("." * 10 + "#" * 5 + "." * 20 + "#" * 15 + "." * 30, REF)
    assert r["false_speech_offs"] == 0
    assert r["onset_ms"] == [50.0]


@pytest.mark.parametrize(
    "called",
    [
        "." * 20 + "#" * 10 + "." * 40 + "#" * 10 + "." * 80,  # the drop starts at 30 and is recovered only at 70
        "." * 20 + "#" * 30 + "." * 110,  # the drop starts at 50 and never recovers
    ],
)
def test_a_drop_cut_at_the_segment_end_is_not_a_false_speech_off(called):
    r = delays(called, ONE_DROP_REF)
    assert r["false_speech_offs"] == 0
    assert r["detected_speech_s"] == pytest.approx(0.4)


def test_a_drop_across_masked_frames_belongs_to_no_segment():
    # the drop starts at 50, the end of segment A, and the detection that settles B's onset ends only at 110
    r = delays("." * 20 + "#" * 30 + "." * 8 + "#" * 52, "0" * 20 + "1" * 30 + "2" * 10 + "1" * 30 + "0" * 20)
    assert r["segments"] == 2
    assert r["false_speech_offs"] == 0


def test_the_denominator_counts_only_detected_segments():
    # the second segment (frames 100 to 139) is silent: it is missed and adds no seconds
    reference = "0" * 20 + "1" * 40 + "0" * 40 + "1" * 40 + "0" * 20
    r = delays(ONE_DROP_CALLED, reference)
    assert (r["segments"], r["missed_onsets"]) == (2, 1)
    assert (r["false_speech_offs"], r["detected_speech_s"]) == (1, pytest.approx(0.4))
    assert summarise_boundaries([r])["false_off_rate"] == pytest.approx(2.5)


def test_a_file_without_speech_has_no_segments():
    r = delays("#" * 40 + "." * 40, "0" * 80)
    assert r["segments"] == 0
    assert r["onset_ms"] == []
    assert r["offset_ms"] == []
    assert counts(r) == (0, 0, 0, 0, 0, 0)


def test_counts_add_up_on_random_runs():
    # Runs of geometric length (labels about 15 frames, calls about 6), so that every outcome occurs.
    rng = np.random.default_rng(4)
    outcomes = [
        "onset_ms", "merged_onsets", "missed_onsets", "offset_ms", "missed_offsets", "premature_offsets",
        "false_speech_offs",
    ]  # fmt: skip
    seen = dict.fromkeys(outcomes, 0)
    for _ in range(200):
        n = int(rng.integers(20, 300))
        values = np.where(rng.random(n) < 0.1, 2, np.arange(n) % 2)
        labels = np.repeat(values, rng.geometric(1 / 15, n))[:n].astype(np.uint8)
        called = np.repeat(np.arange(n) % 2, rng.geometric(1 / 6, n))[:n]
        r = boundary_delays(np.where(called, 0.9, 0.1).astype(np.float32), labels, 0.5)
        assert len(r["onset_ms"]) + r["merged_onsets"] + r["missed_onsets"] == r["onsets_scored"]
        assert len(r["offset_ms"]) + r["missed_offsets"] + r["premature_offsets"] == r["offsets_scored"]
        assert r["onsets_scored"] <= r["segments"]
        assert r["offsets_scored"] <= r["segments"]
        assert r["false_speech_offs"] >= 0
        assert r["detected_speech_s"] <= (labels == 1).sum() * boundaries.FRAME_MS / 1000 + 1e-9  # float sums
        for key in outcomes:
            seen[key] += len(r[key]) if key.endswith("_ms") else r[key]
    assert all(seen.values()), seen


def test_summarise_pools_files():
    first = {
        "onset_ms": [10.0, 20.0, 30.0],
        "offset_ms": [0.0],
        "missed_onsets": 1,
        "merged_onsets": 0,
        "missed_offsets": 0,
        "premature_offsets": 0,
        "segments": 5,
        "onsets_scored": 4,
        "offsets_scored": 1,
        "false_speech_offs": 2,
        "detected_speech_s": 1.5,
    }
    second = {
        "onset_ms": [40.0, 50.0],
        "offset_ms": [],
        "missed_onsets": 0,
        "merged_onsets": 1,
        "missed_offsets": 1,
        "premature_offsets": 1,
        "segments": 4,
        "onsets_scored": 3,
        "offsets_scored": 2,
        "false_speech_offs": 1,
        "detected_speech_s": 0.5,
    }
    s = summarise_boundaries([first, second])
    assert (s["onset_median_ms"], s["onset_p90_ms"]) == (30.0, 46.0)  # the 90th percentile of 10..50 is 40 + 0.6 * 10
    assert (s["offset_median_ms"], s["offset_p90_ms"]) == (0.0, 0.0)
    assert (s["missed_onsets"], s["merged_onsets"], s["missed_offsets"], s["premature_offsets"]) == (1, 1, 1, 1)
    assert (s["segments"], s["onsets_scored"], s["offsets_scored"]) == (9, 7, 3)
    assert (s["false_speech_offs"], s["detected_speech_s"]) == (3, 2.0)
    assert s["false_off_rate"] == pytest.approx(1.5)
    assert s["missed_onset_share"] == pytest.approx(1 / 7)
    assert s["missed_offset_share"] == pytest.approx(1 / 3)


def test_summarise_of_nothing_is_nan():
    s = summarise_boundaries([])
    assert math.isnan(s["onset_median_ms"])
    assert math.isnan(s["missed_onset_share"])
    assert math.isnan(s["false_off_rate"])
    assert s["segments"] == 0


def test_inputs_are_checked():
    with pytest.raises(ValueError, match="equal shape"):
        boundary_delays(np.zeros(3, dtype=np.float32), np.zeros(4, dtype=np.uint8), 0.5)


def test_scores_that_are_not_floating_point_or_hold_nan_are_rejected():
    labels = np.zeros(3, dtype=np.uint8)
    with pytest.raises(TypeError, match="floating point"):
        boundary_delays(np.zeros(3, dtype=np.uint8), labels, 0.5)
    with pytest.raises(ValueError, match="NaN"):
        boundary_delays(np.array([0.1, np.nan, 0.1], dtype=np.float32), labels, 0.5)


def test_labels_other_than_uint8_0_1_2_are_rejected():
    scores = np.zeros(3, dtype=np.float32)
    with pytest.raises(TypeError, match="labels must be uint8, got int64"):
        boundary_delays(scores, np.array([0, 1, 0], dtype=np.int64), 0.5)
    with pytest.raises(ValueError, match="labels must be 0, 1 or 2"):
        boundary_delays(scores, np.array([0, 3, 0], dtype=np.uint8), 0.5)


@pytest.mark.parametrize(("threshold", "error"), [(math.nan, ValueError), (None, TypeError)])
def test_a_threshold_that_is_not_a_finite_number_is_an_error(threshold, error):
    with pytest.raises(error):
        boundary_delays(*frames("#" * 10, "1" * 10), threshold)
