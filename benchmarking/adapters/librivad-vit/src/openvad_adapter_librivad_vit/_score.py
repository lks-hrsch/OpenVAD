# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The score of the LibriVAD ViT: a probability of speech from the (frames, 2) logits."""

import torch


def softmax_probability(logits: torch.Tensor) -> torch.Tensor:
    """The class-1 softmax probability, float32."""
    return torch.softmax(logits, dim=-1)[:, 1]
