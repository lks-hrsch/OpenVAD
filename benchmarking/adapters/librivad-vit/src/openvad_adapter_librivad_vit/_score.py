# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The two scores of the LibriVAD ViT, each a probability of speech from the (frames, 2) logits.

The logit map is valid only where the real logits stay below about 100 in magnitude. In float32 it ties more as the
logit grows (the widest run of equal outputs is about 2e-6 wide near 0, 1.4e-4 near 40, 0.26 around 100 and 8.8 between
124.30 and 133.08) and it is exactly 1.0 from logit 133.084 (24 ln 2 times 8, because `1 + exp(-x / 8)` rounds to 1).
It never reaches 0.0 on the negative side before `exp` overflows near -710.
"""

from collections.abc import Callable

import torch


LOGIT_SCALE = 8.0


def softmax_probability(logits: torch.Tensor) -> torch.Tensor:
    """The class-1 softmax probability, float32: the value the row librivad-vit has always produced."""
    return torch.softmax(logits, dim=-1)[:, 1]


def logit_probability(logits: torch.Tensor) -> torch.Tensor:
    """sigmoid(class-1 logit / 8), float32: monotone in the class-1 logit that upstream's AUC ranks by, 0.5 at 0."""
    return torch.sigmoid(logits[:, 1] / LOGIT_SCALE)


_FUNCTIONS = {"softmax": softmax_probability, "logit": logit_probability}
SCORES = tuple(_FUNCTIONS)


def score_function(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
    if name not in _FUNCTIONS:
        raise ValueError(f"unknown score {name!r}, expected one of {SCORES}")
    return _FUNCTIONS[name]
