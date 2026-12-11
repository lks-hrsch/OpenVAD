# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The ViT's two scores and the float32 limits of the logit map: no model, no weights."""

import numpy as np
import pytest
import torch
from scipy.stats import spearmanr

from openvad_adapter_librivad_vit._score import SCORES, logit_probability, score_function, softmax_probability


def logits(l1) -> torch.Tensor:
    """(n, 2) float32 logits with class 0 at zero and the given class-1 logits."""
    out = torch.zeros(len(l1), 2)
    out[:, 1] = torch.as_tensor(np.asarray(l1, np.float32))
    return out


@pytest.fixture(params=["one at a time", "in full blocks"])
def mapped(request):
    """The logit probability of the given class-1 logits through each of torch's two sigmoid loops.

    torch evaluates the full blocks of a batch (32 elements on the AVX512 workstation, fewer on a narrower CPU) with a
    vector exp and the batch's tail one element at a time with the scalar exp; the two differ by one float32 step at
    about 4 percent of the points. A file's frames take both, so a limit of the map has to hold on each.
    """

    def run(*l1):
        if request.param == "one at a time":
            return np.array([logit_probability(logits([v])).item() for v in l1], np.float32)
        padded = np.resize(np.asarray(l1, np.float32), -(-len(l1) // 64) * 64)  # a multiple of every block size
        return logit_probability(logits(padded)).numpy()[: len(l1)]

    return run


def test_softmax_probability_is_the_class_1_softmax():
    x = torch.randn(1000, 2, generator=torch.Generator().manual_seed(0)) * 5
    got = softmax_probability(x)
    assert got.dtype == torch.float32
    assert torch.equal(got, torch.softmax(x, dim=-1)[:, 1])


def test_logit_probability_is_sigmoid_of_the_class_1_logit_over_8():
    # the class-0 logits differ and must not matter
    got = logit_probability(torch.tensor([[5.0, 0.0], [-3.0, 8.0]]))
    assert got.dtype == torch.float32
    assert got[0] == 0.5
    assert got[1] == torch.sigmoid(torch.tensor(1.0))


def test_logit_variant_ranks_like_the_class_1_logit():
    l1 = np.sort(np.clip(np.random.default_rng(0).normal(0, 20, 10_000), -40, 40).astype(np.float32))
    p = logit_probability(logits(l1)).numpy()
    assert (np.diff(p) >= 0).all()
    # Two logits tie when closer than the tie width, which reaches 1.4e-4 at 40 (module docstring), so not every
    # gap above 1e-4 separates.
    assert (np.diff(p)[np.diff(l1) > 2e-4] > 0).all()
    assert spearmanr(l1, p).statistic == pytest.approx(1.0, abs=1e-6)


def test_logit_map_is_strictly_increasing_on_integer_logits_to_100(mapped):
    assert (np.diff(mapped(*np.arange(-100, 101))) > 0).all()


def test_logit_map_does_not_saturate_below_125_and_does_at_140(mapped):
    below, above = mapped(125, 140)
    assert below < 1.0
    assert above == 1.0


def test_logit_map_ties_below_2e_6_and_not_at_1e_5(mapped):
    zero, tiny, small = mapped(0.0, 1e-7, 1e-5)
    assert zero == tiny
    assert zero != small


def test_an_unknown_score_name_is_refused():
    with pytest.raises(ValueError, match="sigmoid"):
        score_function("sigmoid")


def test_score_function_returns_the_named_function():
    assert SCORES == ("softmax", "logit")
    assert score_function("softmax") is softmax_probability
    assert score_function("logit") is logit_probability
