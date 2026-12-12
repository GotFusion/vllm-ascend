# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.e2e.nightly.single_node.ops.singlecard_ops.avsg_numerical_reference import (
    PROBES,
    check_selection,
    make_probe,
    reference_scores,
)

TOPK = 2048


@pytest.mark.parametrize("mode", ["fp8", "mxfp4", "mxfp8"])
@pytest.mark.parametrize("scenario", PROBES)
def test_cutoff_from_encoded_values(mode, scenario):
    probe = make_probe(mode, scenario, TOPK, heads=32)
    scores = reference_scores(probe)
    expected = torch.zeros_like(scores)
    expected[: TOPK - 1] = 2
    expected[TOPK - 1 : TOPK + 1] = torch.tensor(
        {
            "extreme_scales": (0.75, 1.0),
            "underflow": (0.0, 2.0**-26 if mode == "fp8" else 1.0),
            "one_ulp": (1.0, 1.0 + 2.0**-7),
            "tie": (1.0, 1.0),
        }[scenario]
    )
    torch.testing.assert_close(scores, expected, rtol=0, atol=0)
    torch.testing.assert_close(scores.bfloat16().float(), expected, rtol=0, atol=0)

    ordered = torch.arange(TOPK).flip(0)
    check_selection(scores[:TOPK], ordered, TOPK)
    if scenario == "tie":
        check_selection(scores, ordered, TOPK)
    else:
        with pytest.raises(AssertionError, match="higher-scoring"):
            check_selection(scores, ordered, TOPK)
    ordered[0] = TOPK
    check_selection(scores, ordered, TOPK)
    assert ordered[0] == TOPK  # Preserve LI order, including ties.


@pytest.mark.parametrize("invalid", [-1, 0, 2 * TOPK])
def test_reject_invalid_or_duplicate_indices_even_at_a_tie(invalid):
    ids = torch.arange(TOPK)
    ids[-1] = invalid
    with pytest.raises(AssertionError):
        check_selection(torch.ones(2 * TOPK), ids, TOPK)
