# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Onset and offset delays of a detector against the reference speech segments, per file and pooled."""

import numpy as np

from openvad_bench.metrics import _called, _scored


FRAME_MS = 10


SUSTAIN_FRAMES = 5


ONSET_EARLY_FRAMES = 20


OFFSET_EARLY_FRAMES = 20


def _runs(flags: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and exclusive end of every maximal run of True."""
    edges = np.diff(np.concatenate(([0], flags.astype(np.int8), [0])))
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


def boundary_delays(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    """Boundary delays of one file in ms, negative when early. A frame is called speech when score >= threshold.

    A reference segment is a maximal run of label 1, so a masked frame ends it. A detection is a maximal run of at
    least SUSTAIN_FRAMES called frames and a drop the same for uncalled frames; a run is placed at its first frame.
    A drop lasts until the next detection: a shorter call neither ends it nor starts a new one.
    Onset: the first detection that ends after s and starts before e settles it. If it starts in the window
    [max(s - ONSET_EARLY_FRAMES, end of the previous segment), e) it gives the delay; if it starts before the window
    it is a merged onset; with no such detection the onset is missed (a detection that ends before s is a false alarm).
    Offset (only when the segment was detected): the delay comes from where the detector turns off for good, the first
    drop starting in [max(e - OFFSET_EARLY_FRAMES, s, end of the detection), next onset or file end) that no detection
    starting before e ends; without one the offset is missed. The offset is premature instead when the last drop
    starting earlier (after the detection) is not followed by a detection that starts before e. A boundary is scored
    only when the frame outside the segment is label 0 and at least SUSTAIN_FRAMES frames remain after it.
    A false speech-off is a drop inside a detected segment that a detection starting before e recovers; only a drop
    starting at or after the end of the detection that settled the onset counts. `detected_speech_s` is the seconds of
    the detected (found or merged) segments, the denominator of the rate.
    """
    _scored(scores, labels)  # checks only: the runs below need every frame, masked ones included
    n = labels.size
    called = _called(scores, threshold)
    ref_start, ref_end = _runs(labels == 1)
    up_start, up_end = _runs(called)
    down_start, down_end = _runs(~called)
    up_ok = (up_end - up_start) >= SUSTAIN_FRAMES
    down_ok = (down_end - down_start) >= SUSTAIN_FRAMES
    up_start, up_end = up_start[up_ok], up_end[up_ok]
    down_start = down_start[down_ok]
    # only the first drop after each detection: a call too short to be one neither ends a drop nor starts another
    down_start = down_start[np.diff(np.searchsorted(up_start, down_start), prepend=-1) > 0]
    out: dict = {
        "onset_ms": [],
        "offset_ms": [],
        "missed_onsets": 0,
        "merged_onsets": 0,
        "missed_offsets": 0,
        "premature_offsets": 0,
        "segments": int(ref_start.size),
        "onsets_scored": 0,
        "offsets_scored": 0,
        "false_speech_offs": 0,
        "detected_speech_s": 0.0,
    }
    for i in range(ref_start.size):
        s, e = int(ref_start[i]), int(ref_end[i])
        window_start = max(s - ONSET_EARLY_FRAMES, int(ref_end[i - 1]) if i else 0)
        next_start = int(ref_start[i + 1]) if i + 1 < ref_start.size else n
        on = np.flatnonzero((up_end > s) & (up_start < e))
        if on.size:
            detection_start, detection_end = int(up_start[on[0]]), int(up_end[on[0]])
            outcome = "merged" if detection_start < window_start else "found"
        else:
            detection_start, detection_end, outcome = -1, -1, "missed"
        if outcome != "missed":
            out["detected_speech_s"] += (e - s) * FRAME_MS / 1000
            for d in down_start[(down_start >= detection_end) & (down_start < e)]:
                k = np.searchsorted(up_start, d, side="right")  # the first detection that starts after the drop
                if k < up_start.size and up_start[k] < e:  # and starts before the reference offset
                    out["false_speech_offs"] += 1
        if s > 0 and labels[s - 1] == 0 and n - s >= SUSTAIN_FRAMES:
            out["onsets_scored"] += 1
            if outcome == "found":
                out["onset_ms"].append(float((detection_start - s) * FRAME_MS))
            else:
                out["merged_onsets" if outcome == "merged" else "missed_onsets"] += 1
        if outcome != "missed" and e < n and labels[e] == 0 and n - e >= SUSTAIN_FRAMES:
            out["offsets_scored"] += 1
            offset_window = max(e - OFFSET_EARLY_FRAMES, s)
            early = down_start[(down_start >= detection_end) & (down_start < offset_window)]
            last_up = up_start[up_start < e][-1]  # a drop before it was ended by a detection: not off for good
            drops = down_start[(down_start >= max(offset_window, detection_end, last_up)) & (down_start < next_start)]
            if early.size and not np.any((up_start > early[-1]) & (up_start < e)):
                out["premature_offsets"] += 1
            elif drops.size:
                out["offset_ms"].append(float((drops[0] - e) * FRAME_MS))
            else:
                out["missed_offsets"] += 1
    return out


_COUNTS = (
    "missed_onsets",
    "merged_onsets",
    "missed_offsets",
    "premature_offsets",
    "segments",
    "onsets_scored",
    "offsets_scored",
    "false_speech_offs",
)


def summarise_boundaries(results: list[dict]) -> dict:
    """Pool the `boundary_delays` of many files: median and p90 of the delays, summed counts and missed shares, and the
    false speech-offs per second of detected speech.

    A percentile of no delays, a share of no scored boundaries and a rate over no detected speech are NaN.
    """
    out: dict = {}
    for edge in ("onset", "offset"):
        delays = [d for r in results for d in r[f"{edge}_ms"]]
        for name, q in (("median", 50), ("p90", 90)):
            out[f"{edge}_{name}_ms"] = float(np.percentile(delays, q)) if delays else float("nan")
    for key in _COUNTS:
        out[key] = sum(r[key] for r in results)
    seconds = out["detected_speech_s"] = float(sum(r["detected_speech_s"] for r in results))
    out["false_off_rate"] = out["false_speech_offs"] / seconds if seconds else float("nan")
    for edge in ("onset", "offset"):
        scored = out[f"{edge}s_scored"]
        out[f"missed_{edge}_share"] = out[f"missed_{edge}s"] / scored if scored else float("nan")
    return out
