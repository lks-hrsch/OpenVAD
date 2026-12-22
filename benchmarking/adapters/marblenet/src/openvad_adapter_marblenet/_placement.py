# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Where each MarbleNet output frame goes on the 10 ms grid. No model, no weights."""

FRAME = 320  # 20 ms output frames: a stride-2 first convolution on 10 ms features


def pairs(n_samples: int, probs) -> list[tuple[int, float]]:
    """Return (end_sample, prob) for the model's per-frame speech probabilities of a file of n_samples.

    Output frame i describes samples [320 i, 320 (i + 1)), the interval NeMo's own binarization gives it. Its end_sample
    is that hop end, clipped to the file, so the driver's non-causal hold puts it on the grid frames of its hop. Only
    the hops that start inside the file are kept: the model returns n // 320 + 1 frames (two for inputs under 512
    samples, which are padded), and for n a multiple of 320 the last one starts at the file end.
    """
    frames = -(-n_samples // FRAME)
    if len(probs) < frames:
        raise RuntimeError(
            f"MarbleNet returned {len(probs)} frames for {n_samples} samples, expected at least {frames}"
        )
    return [(min(n_samples, FRAME * (i + 1)), float(probs[i])) for i in range(frames)]
