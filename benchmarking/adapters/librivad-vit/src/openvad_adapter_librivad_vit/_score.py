# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The two scores of the LibriVAD ViT, each a probability of speech from the (frames, 2) logits.

The logit map is valid only where the real logits stay below about 100 in magnitude. In float32 it ties more as the
logit grows (the widest run of equal outputs is about 2e-6 wide near 0, 1.4e-4 near 40, 8.8 between 124.30 and 133.08,
and the run containing 100 is 0.26 wide) and it is exactly 1.0 from logit 133.084 (24 ln 2 times 8, because
`1 + exp(-x / 8)` rounds to 1). It never reaches 0.0 on the negative side before `exp` overflows near -710.

It is monotone within each of torch's two sigmoid loops, the vector loop for the full blocks of a call and the scalar
loop for its tail (the last n mod block frames). The loops differ by at most 1.2e-7, and at about 4 percent of the
points: 3.9 to 4.1 percent of 100,000 float32 class-1 logits drawn with `numpy.random.default_rng(0)`, uniform on
[-10, 10], [-40, 40] and [-150, 150] and normal with mean 0 and standard deviation 20 (torch 2.11.0, CPU wheel, AVX512
workstation; the largest difference measured was 1.19e-7). So equal or near-tied logits can swap at that seam.
"""

from collections.abc import Callable

import torch


LOGIT_SCALE = 8.0


def softmax_probability(logits: torch.Tensor) -> torch.Tensor:
    """The class-1 softmax probability, float32: the value the row librivad-vit produces."""
    return torch.softmax(logits, dim=-1)[:, 1]


def logit_probability(logits: torch.Tensor) -> torch.Tensor:
    """sigmoid(class-1 logit / 8), float32, 0.5 at 0: non-decreasing in the class-1 logit that upstream's AUC ranks by.

    Within each of torch's two sigmoid loops (module docstring); at the seam between a call's blocks and its tail,
    ties and swaps of at most 1.2e-7 can occur.
    """
    return torch.sigmoid(logits[:, 1] / LOGIT_SCALE)


_FUNCTIONS = {"softmax": softmax_probability, "logit": logit_probability}
SCORES = tuple(_FUNCTIONS)


def score_function(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
    """The score named in SCORES; a ValueError for any other name."""
    if name not in _FUNCTIONS:
        raise ValueError(f"unknown score {name!r}, expected one of {SCORES}")
    return _FUNCTIONS[name]
