# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Where each LibriVAD ViT output frame goes on the 10 ms grid. No model, no weights."""

from ._mfcc import SHIFT, WINDOW


def pairs(n_samples: int, speech) -> list[tuple[int, float]]:
    """Return (end_sample, prob) for the per-frame speech probabilities of a file of n_samples.

    MFCC frame i covers samples [160 i, 160 i + 400), the window its upstream label is the majority of; its pair is
    stamped with that window's end `160 i + 400`, so the driver's hold puts it on grid frame i + 1, where the window is
    centred (README, "What a pair means"). Every window end lies inside the file; min() is a guard and never binds.
    """
    return [(min(n_samples, SHIFT * i + WINDOW), float(p)) for i, p in enumerate(speech)]
