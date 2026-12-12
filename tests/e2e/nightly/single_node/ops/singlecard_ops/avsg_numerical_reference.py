# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deterministic Q=1 numerical probes for the Ascend 950 quantized indexer.

Only features 0 and 64 are nonzero. They land in separate Cube partials for
both MX formats. All nonzero final scores are exactly representable in BF16.
The finite-precision boundaries follow ops-transformer 8db197f6e, without
depending on its test suite or using device metadata to compute expectations.
"""

from typing import NamedTuple

import torch

PROBES = ("extreme_scales", "underflow", "one_ulp", "tie")
MX_BIAS = 127
SECOND_FEATURE = 64


class Probe(NamedTuple):
    query: torch.Tensor
    key: torch.Tensor
    weights: torch.Tensor
    query_scale: torch.Tensor
    key_scale: torch.Tensor


def _encode(values, mode):
    if mode != "mxfp4":
        return values.to(torch.float8_e4m3fn)
    # All used values are in {0, 1, 1.5, 2}. E2M1 encodes them as twice
    # their value. Only even features are populated (low nibble).
    return (values[..., ::2] * 2).to(torch.uint8)


def make_probe(mode, scenario, topk, heads):
    """Return logical-order inputs. Token topk competes with token topk-1."""
    if mode not in ("fp8", "mxfp4", "mxfp8") or scenario not in PROBES:
        raise ValueError(f"Unknown numerical probe: {mode}/{scenario}")
    length = 2 * topk
    q = torch.zeros(1, heads, 128, dtype=torch.float32)
    k = torch.zeros(length, 128, dtype=torch.float32)
    w = torch.zeros(1, heads, dtype=torch.float32)
    q[0, 0, 0] = 1
    k[: topk - 1, SECOND_FEATURE] = 2
    k[topk - 1, 0] = 1
    k[topk, SECOND_FEATURE] = 1
    if mode == "fp8":
        q[0, 1, SECOND_FEATURE] = 1
        w[0, :2] = 1
        qs, ks = torch.ones_like(w), torch.ones(length, dtype=torch.float32)
        if scenario == "extreme_scales":
            qs[0, 0], qs[0, 1] = 2.0**-126, 2.0**126
            ks.fill_(2.0**-126)
            ks[topk - 1] = 2.0**125
            k[topk - 1, 0] = 1.5
        elif scenario == "underflow":
            # The FP32 weight * query_scale rounds to zero before K scaling.
            # Folding the three factors together would incorrectly select topk-1.
            w[0, 0], qs[0, 0] = 2.0**-26, 2.0**-126
            ks[topk - 1], ks[topk] = 2.0**127, 2.0**-26
        elif scenario == "one_ulp":
            ks[topk] = 1 + 2.0**-7
    else:
        q[0, 0, SECOND_FEATURE] = 1
        w[0, 0] = 1
        qs = torch.full((1, heads, 2, 2), MX_BIAS, dtype=torch.uint8)
        ks = torch.full((length, 2, 2), MX_BIAS, dtype=torch.uint8)
        if scenario == "extreme_scales":
            # Exercise both finite endpoints of E8M0. Code 255 is NaN.
            qs[0, 0, :, 0] = torch.tensor([0, 254])
            ks[:, 0, 0], ks[:, 1, 0] = 254, 0
            ks[topk - 1, 0, 0] = 253
            k[topk - 1, 0] = 1.5
        elif scenario == "underflow":
            # Two separate partials of 1.5 * 2^-127 each flush to zero.
            # Combining before the FP32 accumulator would give 1.5 after weighting.
            qs[0, 0, :, 0] = MX_BIAS - 63
            ks[:, :, 0] = MX_BIAS - 63
            ks[topk - 1, :, 0] = MX_BIAS - 64
            k[topk - 1, [0, SECOND_FEATURE]] = 1.5
            w[0, 0] = 2.0**126
        elif scenario == "one_ulp":
            k[topk, 0] = 1
            ks[topk, 0, 0] = MX_BIAS - 7
        qs, ks = qs.view(torch.float8_e8m0fnu), ks.view(torch.float8_e8m0fnu)
    return Probe(_encode(q, mode), _encode(k, mode), w, qs, ks)


def reference_scores(probe):
    """Compute scores from the encoded inputs, independently of device Top-K."""
    q, k, w, qs, ks = probe
    if qs.dtype == torch.float32:
        # Each of the two active heads has one nonzero Q feature.
        dots = k.double() @ q[0, :2].double().T
        weighted_scale = (w[0, :2] * qs[0, :2]).double()
        return ((dots.relu() * weighted_scale).sum(-1) * ks.double()).float()

    def dequantize(data, scales):
        if data.dtype == torch.uint8:
            # Decode low nibbles using the positive E2M1 value table.
            table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
            values = table[data[..., :: SECOND_FEATURE // 2].long()]
        else:
            values = data.double()[..., ::SECOND_FEATURE]
        exponent = scales.view(torch.uint8)[..., :, 0].int() - MX_BIAS
        return torch.ldexp(values, exponent)

    products = dequantize(q[0, 0], qs[0, 0]) * dequantize(k, ks)
    acc = torch.zeros(len(k), dtype=torch.float32)
    for partial in products.unbind(-1):
        acc = (acc.double() + partial).float()
        acc[acc.abs() < torch.finfo(torch.float32).tiny] = 0
    return acc.relu() * w[0, 0]


def check_selection(scores, ordered, topk):
    """At a tie, allow either boundary token but keep the official order for Match."""
    ids = ordered.flatten().long()
    assert ids.numel() == topk and ids.unique().numel() == topk, "LI must return distinct tokens"
    assert ((ids >= 0) & (ids < len(scores))).all(), "LI token outside the visible history"
    selected = torch.zeros_like(scores, dtype=torch.bool)
    selected[ids] = True
    if len(scores) > topk:
        assert scores[selected].min() >= scores[~selected].max(), "LI dropped a strictly higher-scoring token"
