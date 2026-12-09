# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Where each pyannote segmentation frame goes on the 10 ms grid. No model, no weights."""

WIDTH = 991  # samples one output frame sees (the model's receptive field)
STEP = 270  # samples between output frames (the receptive field step, 16.875 ms)
GRID_HALF = 80  # half of a 10 ms grid frame
# Each 10 ms grid frame should get the model frame pyannote itself assigns to its time. pyannote stamps frame i at the
# middle of its receptive field, 270 i + 495.5 (Binarize, closest_frame), so the frame nearest a grid frame's centre c
# is the one with the nearest middle, and frames i and i + 1 swap at c = 270 i + 630.5. The driver's non-causal hold
# keys a grid frame by its end, c + 80, so frame i is stamped 270 i + 630 + 80 = 270 i + 710 (grid centres are whole
# samples: there is no tie).
END_OFFSET = (WIDTH + STEP) // 2 + GRID_HALF


def pairs(n_samples: int, probs) -> list[tuple[int, float]]:
    """Return (end_sample, prob) for the per-frame speech probabilities (one row per frame) of a file of n_samples.

    Output frame i is stamped with `270 i + 710`, clipped to the file length (see END_OFFSET). Frame i serves the grid
    ends in (270 i + 440, 270 i + 710]. Frames that serve none inside the file describe padding only and are dropped,
    so no pair lies beyond the file and only the last pair is clipped.
    """
    frames = max(1, -(-(n_samples - (END_OFFSET - STEP)) // STEP))  # the frames that serve a grid end inside the file
    if len(probs) < frames:
        raise RuntimeError(f"pyannote returned {len(probs)} frames for {n_samples} samples, expected at least {frames}")
    return [(min(n_samples, STEP * i + END_OFFSET), float(probs[i, 0])) for i in range(frames)]
