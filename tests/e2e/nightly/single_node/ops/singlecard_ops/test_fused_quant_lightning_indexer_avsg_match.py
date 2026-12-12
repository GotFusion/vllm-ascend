# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check fused quantized LI V2 against the official CANN indexer and replay AVSG on non-identity page tables.

Running this module directly on an idle 950 records eager NPU event timings for all six hot-cache cases.
"""

import json
import statistics
from importlib import import_module
from itertools import accumulate

import pytest
import torch

from vllm_ascend.device.device_config import is_950
from vllm_ascend.utils import bootstrap_custom_op_env

from .avsg_match_reference import assert_step_states, cpu_avsg_match
from .avsg_numerical_reference import PROBES, check_selection, make_probe, reference_scores

PAGE = 128
TOPK = 2048
HEADS = 32
DIM = 128
TOKEN_MASK = 0xFFFFFF
FP8 = 1
MXFP8 = 3
MXFP4 = 5
E8M0_BIAS = 127
QUANT_MODES = [pytest.param(FP8, id="fp8"), pytest.param(MXFP4, id="mxfp4"), pytest.param(MXFP8, id="mxfp8")]
CASES = [(1, 1, 4096), (8, 1, 4096), (1, 1, 8192), (8, 1, 8192), (1, 4, 8192), (8, 4, 8192)]
EXTENDED_CASES = [
    pytest.param(1, 1, 2048, 65536, 32, id="real_2k_b1_q1"),
    pytest.param(8, 1, 2048, 65536, 32, id="real_2k_b8_q1"),
    pytest.param(8, 2, 4096, 65536, 32, id="real_mtp1_4k_b8_q2"),
    pytest.param(4, 4, 16384, 131072, 32, id="real_128k_16k_b4_q4"),
    pytest.param(8, 1, 4096, 65536, 64, id="real_dsv32_4k_b8_q1"),
    pytest.param(8, 4, 8192, 65536, 64, id="real_dsv32_8k_b8_q4"),
    pytest.param(32, 4, 8192, 65536, 64, id="real_dsv32_8k_b32_q4"),
    pytest.param(4, 4, 8192, 131072, 64, id="real_dsv32_128k_8k_b4_q4"),
]

pytestmark = [
    pytest.mark.skipif(not is_950(), reason="FP8 LI + AVSG KVMatch requires Ascend 950"),
    pytest.mark.e2e_coverage(
        arch="", feature="sfa_dsa", parallel="", deploy="", hardware="A5", quantization="", graph_mode="eager"
    ),
]


def load_fused():
    bootstrap_custom_op_env()
    import_module("vllm_ascend.vllm_ascend_C")
    return torch.ops._C_ascend.npu_fused_quant_lightning_indexer_avsg_match


def physical_rows(pages, logical, page_size):
    return pages[logical // page_size].long() * page_size + logical % page_size


def quant_data(shape, mode, generator, dtype=torch.float32):
    if mode == MXFP4:
        # E2M1 encodes every 4-bit pattern. CANN consumes the even feature's nibble first.
        codes = torch.randint(16, shape, generator=generator, dtype=torch.uint8)
        return codes[..., 0::2] | (codes[..., 1::2] << 4)
    return torch.randn(shape, generator=generator, dtype=dtype).to(torch.float8_e4m3fn)


def scale_data(shape, mode, generator):
    if mode == FP8:
        return 0.9 + 0.2 * torch.rand(shape, generator=generator)
    # Two E8M0 exponents per 64 input features. Each applies to 32 adjacent features.
    return torch.randint(E8M0_BIAS - 1, E8M0_BIAS + 2, (*shape, DIM // 64, 2), generator=generator, dtype=torch.uint8)


class Case:
    def __init__(
        self,
        batch,
        lanes,
        capacity,
        length,
        steps,
        *,
        key_lengths=None,
        quant_mode=FP8,
        heads=HEADS,
        page_size=PAGE,
        topk=TOPK,
        query_spans=None,
        used_q=None,
        cmp_ratio=1,
        residual=None,
    ):
        self.batch = batch
        self.lanes = lanes
        self.bounds = list(accumulate(query_spans if query_spans is not None else [lanes] * batch, initial=0))
        self.used_q = None if used_q is None else torch.tensor(used_q, dtype=torch.int32, device="npu")
        self.residual = None if residual is None else torch.tensor(residual, dtype=torch.int32, device="npu")
        self.cmp_ratio = cmp_ratio
        self.capacity = capacity
        self.length = length
        self.page_size = page_size
        self.topk = topk
        self.heads = heads
        self.quant_mode = quant_mode
        self.verified_steps = 0
        self.fused = load_fused()
        generator = torch.Generator().manual_seed(1024)
        pages = batch * ((length + page_size - 1) // page_size)
        self.full_pages = torch.randperm(pages, dtype=torch.int32, generator=generator).view(batch, -1)
        self.hot_pages = torch.randperm(batch * capacity // page_size, dtype=torch.int32, generator=generator).view(
            batch, -1
        )
        self.full_table = self.full_pages.npu()
        self.hot_table = self.hot_pages.npu()
        self.q_prefix = torch.tensor(self.bounds, dtype=torch.int32, device="npu")
        self.key_lengths = [length] * batch if key_lengths is None else key_lengths
        self.k_lens = torch.tensor(self.key_lengths, dtype=torch.int32, device="npu")
        self.status = torch.full((batch, 2 * capacity), -1, dtype=torch.int32, device="npu")

        self.key = quant_data((pages, page_size, 1, DIM), quant_mode, generator, dtype=torch.bfloat16).npu()
        key_scale = scale_data((pages, page_size, 1), quant_mode, generator)
        # Ensure the MTP tail is selected so clearing uncommitted rows is observable.
        tail_scale = 32.0 if quant_mode == FP8 else E8M0_BIAS + 5
        for b, k_len in enumerate(self.key_lengths):
            tail = torch.arange(max(0, k_len - lanes), k_len)
            key_scale[self.full_pages[b, tail // page_size].long(), tail % page_size, :] = tail_scale
        scale_dtype = torch.float32 if quant_mode == FP8 else torch.float8_e8m0fnu
        self.key_scale = key_scale.view(scale_dtype).npu()
        shape = (self.bounds[-1], heads)
        self.query_scale = scale_data(shape, quant_mode, generator).view(scale_dtype).npu()
        self.weights = (0.5 + torch.rand(shape, generator=generator)).npu()
        self.queries = [quant_data((*shape, DIM), quant_mode, generator).npu() for _ in range(steps)]

    def run(self, query, query_lengths=None):
        return self.fused(
            query,
            self.key,
            self.weights,
            self.query_scale,
            self.key_scale,
            self.q_prefix if query_lengths is None else query_lengths,
            self.k_lens,
            self.full_table,
            self.hot_table,
            self.status,
            self.quant_mode,
            topk=self.topk,
            seqused_q=self.used_q,
            cmp_ratio=self.cmp_ratio,
            cmp_residual_k=self.residual,
        )

    def reference(self, query):
        # The gold operator is the upstream aclnnQuantLightningIndexerV2 used by the benchmark.
        # Rebuild its reference-only metadata here because rollback tests change the key lengths.
        import_module("cann_ops_transformer")
        ops = torch.ops.cann_ops_transformer
        common = dict(
            cu_seqlens_q=self.q_prefix,
            seqused_k=self.k_lens,
            max_seqlen_q=self.lanes,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=self.cmp_ratio,
            cmp_residual_k=self.residual,
            seqused_q=self.used_q,
        )
        metadata = ops.quant_lightning_indexer_metadata(
            self.heads,
            1,
            DIM,
            self.topk,
            self.quant_mode,
            batch_size=self.batch,
            max_seqlen_k=max(self.key_lengths),
            **common,
        )
        indices, _ = ops.quant_lightning_indexer(
            query,
            self.key,
            self.weights,
            self.query_scale,
            self.key_scale,
            self.topk,
            self.quant_mode,
            block_table=self.full_table,
            metadata=metadata,
            return_value=0,
            **common,
        )
        return indices

    def expected_match(self, ordered, before=None):
        return cpu_avsg_match(
            ordered,
            self.status.cpu() if before is None else before,
            self.full_pages,
            self.hot_pages,
            self.bounds,
            self.key_lengths,
            self.page_size,
            used_q=None if self.used_q is None else self.used_q.cpu(),
            cmp_ratio=self.cmp_ratio,
            residual=None if self.residual is None else self.residual.cpu(),
        )


def original_match(case, indices, state, width):
    if not hasattr(torch.ops.custom, "npu_avsg_match"):
        import_module("custom_ops")
    # AVSG mutates its indices. Extra columns contain the reserved invalid token.
    if width > indices.size(-1):
        pad = indices.new_full((*indices.shape[:-1], width - indices.size(-1)), -1)
        indices = torch.cat((indices, pad), dim=-1)
    hits, mapping, counts = torch.ops.custom.npu_avsg_match(
        case.hot_table,
        state,
        indices,
        case.full_table,
        case.k_lens,
        case.q_prefix[1:],
        selection_topk_block_size=1,
        kv_block_size=case.page_size,
    )
    return indices.cpu(), hits.cpu(), mapping.cpu(), counts.cpu()


def assert_original_outputs(outputs, original):
    slots, hits, mapping, counts = outputs
    raw_slots, raw_hits, raw_mapping, raw_counts = original
    width = slots.size(-1)
    torch.testing.assert_close(slots, raw_slots[..., :width])
    assert (raw_slots[..., width:] == -1).all()
    torch.testing.assert_close(hits, raw_hits)
    torch.testing.assert_close(counts, raw_counts)
    valid = torch.arange(width) < counts.unsqueeze(-1)
    torch.testing.assert_close(mapping[valid], raw_mapping[..., :width, :][valid])


def check_step(case, query, memory, match_state=None, *, expect_tail=True, original_width=None, reference_ids=None):
    ids = case.reference(query) if reference_ids is None else reference_ids
    ordered = ids.cpu()
    expected = ordered.long().view(-1, case.topk)
    before = case.status.cpu()
    cpu_reference = case.expected_match(ordered, before)
    slots, hits, plan, counts = (output.cpu() for output in case.run(query))
    fused_state = case.status.cpu()
    raw_state = None
    if match_state is not None:
        raw = original_match(case, ids, match_state, case.topk if original_width is None else original_width)
        assert_original_outputs((slots, hits, plan, counts), raw)
        raw_state = match_state.cpu()
    assert_step_states(fused_state, cpu_reference[-1], raw_state, before, case.verified_steps, case.topk)
    for actual, gold in zip((slots, hits, plan, counts), cpu_reference[:-1]):
        torch.testing.assert_close(actual, gold)
    rows = case.bounds[-1]
    assert slots.shape == (rows, 1, case.topk) and hits.shape == (case.batch,)
    assert plan.shape == (rows, 1, case.topk, 2) and counts.shape == (rows, 1)
    assert all(output.dtype == torch.int32 for output in (slots, hits, plan, counts))
    slots = slots.long().view(rows, case.topk)
    plan = plan.long().view(rows, case.topk, 2)
    counts = counts.flatten()
    status = fused_state.view(case.batch, case.capacity, 2)
    active_rows = case.used_q.cpu().tolist() if case.used_q is not None else None
    residuals = case.residual.cpu().tolist() if case.residual is not None else [0] * case.batch
    for b, (start, stop) in enumerate(zip(case.bounds, case.bounds[1:])):
        active = stop - start if active_rows is None else active_rows[b]
        length = case.key_lengths[b]
        original_length = length * case.cmp_ratio + residuals[b]
        hot = physical_rows(case.hot_pages[b], torch.arange(case.capacity), case.page_size)
        ids = expected[start:stop]
        valid = ids >= 0
        assert (slots[start:stop][~valid] == -1).all()
        assert ((slots[start:stop][valid] >= 0) & (slots[start:stop][valid] < case.capacity)).all()
        assert int(hits[b]) + int(counts[start:stop].sum()) == int(valid.sum())
        for lane, index in enumerate(range(start, stop)):
            visible = (
                min(length, max(0, (original_length - active + lane + 1) // case.cmp_ratio)) if lane < active else 0
            )
            assert int(valid[lane].sum()) == min(case.topk, visible)
            assert (ids[lane][valid[lane]] < visible).all()
            count = int(counts[index])
            assert 0 <= count <= min(case.topk, visible)
            src, dst = plan[index, :count].unbind(-1)
            source = physical_rows(case.full_pages[b], ids[lane][valid[lane]], case.page_size)
            assert len(src.unique()) == len(dst.unique()) == count
            assert torch.isin(src, source).all() and torch.isin(dst, hot).all()
            assert (plan[index, count:] == -1).all()
            memory[dst] = src

        # Check all active lanes after the last copy, including when multiple rows select the same token.
        torch.testing.assert_close(
            memory[hot[slots[start:stop][valid]]], physical_rows(case.full_pages[b], ids[valid], case.page_size)
        )
        if active == 0 or length == 0:
            continue
        tokens = status[b, :, 0] & TOKEN_MASK
        resident = tokens != TOKEN_MASK
        first_uncommitted = min(length, max(0, (original_length - active + 1) // case.cmp_ratio))
        assert (tokens[resident] < first_uncommitted).all()
        if expect_tail and first_uncommitted < length:
            assert (ids[valid] >= first_uncommitted).any()
        torch.testing.assert_close(
            memory[hot[resident]], physical_rows(case.full_pages[b], tokens[resident], case.page_size)
        )
        memory[hot[~resident]] = -1
    case.verified_steps += 1
    return hits


@pytest.mark.parametrize(("batch", "lanes", "capacity"), CASES)
@pytest.mark.parametrize("quant_mode", QUANT_MODES)
def test_persistent_match(batch, lanes, capacity, quant_mode):
    if not hasattr(torch.ops.custom, "npu_avsg_match"):
        import_module("custom_ops")
    case = Case(batch, lanes, capacity, length=64 * 1024, steps=3, quant_mode=quant_mode)
    match_state = case.status.clone()
    memory = torch.full((batch * capacity,), -1, dtype=torch.long)
    for step in (0, 0, 1, 2, 0):
        hits = check_step(case, case.queries[step], memory, match_state)
    assert (hits > 0).all()


@pytest.mark.parametrize(("batch", "lanes", "capacity", "length", "heads"), EXTENDED_CASES)
@pytest.mark.parametrize("quant_mode", QUANT_MODES)
def test_extended_decode_shapes(batch, lanes, capacity, length, heads, quant_mode):
    case = Case(batch, lanes, capacity, length, steps=2, quant_mode=quant_mode, heads=heads)
    memory = torch.full((batch * capacity,), -1, dtype=torch.long)
    # The original Match at 42eb92c overflows its UB for the 16K/128K/Q4 case.
    # check_step always compares the official LI output, CPU state and physical copy replay.
    match_state = None
    if capacity != 16384:
        if not hasattr(torch.ops.custom, "npu_avsg_match"):
            import_module("custom_ops")
        match_state = case.status.clone()
    for step in (0, 0, 1, 0):
        check_step(case, case.queries[step], memory, match_state)


@pytest.mark.parametrize("page_size", [16, 64, 1024], ids=["p16", "p64", "p1024"])
@pytest.mark.parametrize("quant_mode", QUANT_MODES)
def test_permuted_pages_odd_table_width(page_size, quant_mode):
    if not hasattr(torch.ops.custom, "npu_avsg_match"):
        import_module("custom_ops")
    # An odd number of pages with a partial last page. P16 and P64 need workspace
    # rounding beyond the physical table span to store complete score tiles.
    pages = TOPK // page_size + 1
    case = Case(2, 2, 4096, pages * page_size - 1, steps=2, page_size=page_size, quant_mode=quant_mode)
    assert case.full_table.shape[1] == pages and pages % 2
    for table in (case.full_pages, case.hot_pages):
        assert not torch.equal(table.flatten(), torch.arange(table.numel(), dtype=table.dtype))
    memory = torch.full((case.batch * case.capacity,), -1, dtype=torch.long)
    match_state = case.status.clone()
    for step in (0, 0, 1):
        check_step(case, case.queries[step], memory, match_state)


@pytest.mark.parametrize("heads", [16, 24], ids=["h16", "h24"])
@pytest.mark.parametrize("quant_mode", QUANT_MODES)
@pytest.mark.parametrize(("batch", "lanes"), [(1, 1), (4, 3), (8, 4)])
def test_small_query_head_counts(heads, quant_mode, batch, lanes):
    if not hasattr(torch.ops.custom, "npu_avsg_match"):
        import_module("custom_ops")
    case = Case(batch, lanes, 8192, 65536, steps=2, quant_mode=quant_mode, heads=heads)
    memory = torch.full((batch * case.capacity,), -1, dtype=torch.long)
    match_state = case.status.clone()
    for step in (0, 0, 1):
        check_step(case, case.queries[step], memory, match_state)


def install_topk_groups(case, starts):
    # A query selects exactly TOPK positive keys via one feature. Use even feature
    # indices so MXFP4's E2M1 +1 occupies the low nibble in its packed byte.
    packed = case.quant_mode == MXFP4
    one = 2 if packed else int(torch.tensor(1.0).to(torch.float8_e4m3fn).view(torch.uint8))
    key = torch.zeros(case.key.shape, dtype=torch.uint8)
    for group, start in enumerate(starts):
        ids = torch.arange(start, start + case.topk)
        key[
            case.full_pages[:, ids // case.page_size].long(), ids % case.page_size, 0, group if packed else 2 * group
        ] = one
    case.key = key.view(case.key.dtype).npu()
    for scale in (case.key_scale, case.query_scale):
        if case.quant_mode == FP8:
            scale.fill_(1)
        else:
            scale.view(torch.uint8).fill_(E8M0_BIAS)

    def query_for(lane_groups):
        query = torch.zeros((case.batch, case.lanes, case.heads, key.size(-1)), dtype=torch.uint8)
        for lane, group in enumerate(lane_groups):
            query[:, lane, :, group if packed else 2 * group] = one
        return query.flatten(0, 1).view(case.key.dtype).npu()

    return query_for


@pytest.mark.parametrize("batch", [1, 8])
@pytest.mark.parametrize("quant_mode", QUANT_MODES)
def test_full_2k_residency(batch, quant_mode):
    case = Case(batch, 1, TOPK, length=65536, steps=0, quant_mode=quant_mode)
    query_for = install_topk_groups(case, (0, TOPK // 2))
    memory = torch.full((batch * TOPK,), -1, dtype=torch.long)
    first, second = query_for((0,)), query_for((1,))
    for query, expected_hits in ((first, 0), (first, TOPK), (second, TOPK // 2)):
        hits = check_step(case, query, memory)
        assert (hits == expected_hits).all()


@pytest.mark.parametrize("quant_mode", QUANT_MODES)
def test_two_rows_protect_hits_before_eviction(quant_mode):
    case = Case(8, 2, 2 * TOPK, length=65536, steps=0, quant_mode=quant_mode)
    query_for = install_topk_groups(case, (0, TOPK, 2 * TOPK, case.length - TOPK))
    memory = torch.full((case.batch * case.capacity,), -1, dtype=torch.long)
    # Both cold rows select the same tokens: the second row reuses the first row's inserts.
    hits = check_step(case, query_for((0, 0)), memory, expect_tail=False)
    assert (hits == TOPK).all()
    case.status.fill_(-1)
    memory.fill_(-1)
    # With the pool filled by disjoint rows, the later row's old tokens must survive
    # a whole row of new misses in the earlier lane.
    for groups, expected_hits in (((0, 1), 0), ((0, 1), 2 * TOPK), ((2, 1), TOPK)):
        hits = check_step(case, query_for(groups), memory, expect_tail=False)
        assert (hits == expected_hits).all()

    # Make the final committed token resident, then roll back two keys. The
    # next step selects only old low tokens, so the stale record must be cleared
    # even though it was neither selected nor needed for a new allocation.
    case.status.fill_(-1)
    memory.fill_(-1)
    check_step(case, query_for((0, 3)), memory)
    old_tokens = case.status.cpu().view(case.batch, case.capacity, 2)[:, :, 0] & TOKEN_MASK
    assert (old_tokens == case.length - 2).any(dim=1).all()
    case.key_lengths = [case.length - 2] * case.batch
    case.k_lens.fill_(case.length - 2)
    check_step(case, query_for((0, 0)), memory, expect_tail=False)


@pytest.mark.parametrize("capacity", [4096, 8192])
def test_single_query_rollback_clears_resident_tail(capacity):
    length = 16 * 1024
    case = Case(batch=1, lanes=1, capacity=capacity, length=length, steps=1)
    # The last K keys win on step one. Two lower-scoring keys enter Top-K
    # after the caller rolls back the final two tokens on step two.
    logical = torch.arange(length - TOPK - 2, length)
    key = torch.zeros(case.key.shape, dtype=torch.bfloat16)
    scores = torch.ones(logical.shape, dtype=key.dtype)
    scores[:2] = 0.25
    key[case.full_pages[0, logical // case.page_size].long(), logical % case.page_size, 0, 0] = scores
    case.key = key.to(torch.float8_e4m3fn).npu()
    query = torch.ones(case.queries[0].shape, dtype=torch.bfloat16).to(torch.float8_e4m3fn).npu()
    memory = torch.full((capacity,), -1, dtype=torch.long)

    check_step(case, query, memory)
    old_tokens = case.status.cpu().view(capacity, 2)[:, 0] & TOKEN_MASK
    assert torch.isin(logical[-2:], old_tokens).all()
    case.key_lengths = [length - 2]
    case.k_lens.fill_(length - 2)
    check_step(case, query, memory)


@pytest.mark.parametrize(("batch", "lanes", "capacity"), [(1, 1, 4096), (8, 4, 8192)])
@pytest.mark.parametrize("quant_mode", QUANT_MODES)
def test_strided_pages_match_contiguous_outputs_and_state(batch, lanes, capacity, quant_mode):
    case = Case(batch, lanes, capacity, length=16 * 1024, steps=2, quant_mode=quant_mode)
    contiguous = case.key, case.key_scale

    def interleave_pages(tensor):
        # Initialize padding with distinguishable bytes, then address every other page at offset one.
        raw = tensor.view(torch.uint8)
        storage = raw.new_full((2 * raw.size(0) + 1, *raw.shape[1:]), 0)
        view = storage[1::2]
        view.copy_(raw)
        view = view.view(tensor.dtype)
        assert view.storage_offset() == tensor.stride(0) and view.stride(0) == 2 * tensor.stride(0)
        return view

    strided = tuple(interleave_pages(t) for t in contiguous)

    def replay(pages):
        case.key, case.key_scale = pages
        case.status.fill_(-1)
        steps = []
        for query in case.queries:
            # Feed the same offset, page strides and packed dtype to the official V2 call and the fused call.
            gold = case.expected_match(case.reference(query).cpu())
            outputs = case.run(query)
            actual = [value.cpu() for value in (*outputs, case.status)]
            for value, reference in zip(actual, gold):
                torch.testing.assert_close(value, reference)
            steps.append(actual)
        return steps

    baseline = replay(contiguous)
    layouts = [strided]
    if quant_mode in (MXFP4, MXFP8):
        # The fused loader selects a separate path when only K or only its MX scale has a page gap.
        layouts.extend([(strided[0], contiguous[1]), (contiguous[0], strided[1])])
    if quant_mode == MXFP4:
        # Both Torch carriers represent the same packed bytes. The adapter doubles D and the K page stride for ACL.
        layouts.append((strided[0].view(torch.float4_e2m1fn_x2), strided[1]))
    for key, scale in layouts:
        if quant_mode == MXFP4:
            case.queries = [query.view(key.dtype) for query in case.queries]
        for expected, actual in zip(baseline, replay((key, scale))):
            for expected_value, actual_value in zip(expected, actual):
                torch.testing.assert_close(actual_value, expected_value)


@pytest.mark.parametrize("position", [0, 1, -1], ids=["start", "interior", "end"])
def test_invalid_prefix_preserves_status(position):
    case = Case(2, 4, 8192, length=8192, steps=1)
    prefix = case.q_prefix.clone()
    _, valid_hits, _, _ = case.run(case.queries[0], prefix)
    assert (valid_hits.cpu() >= 0).all()
    before = case.status.cpu()
    prefix[position] += 1
    _, hits, _, counts = case.run(case.queries[0], prefix)
    assert (hits.cpu() == -1).all() and (counts.cpu() == -1).all()
    torch.testing.assert_close(case.status.cpu(), before)


def seed_victim_request(request, capacity, misses):
    """Place every resident at its unique first probe and return the expected pre-insertion state."""
    residue = torch.arange(capacity)
    # The lower half of residues occupy odd slots in request 0, even slots in requests 1 and 2.
    slot = (residue % TOPK) * 2 + ((residue < TOPK) if request == 0 else (residue >= TOPK)).long()
    token = residue.clone()
    token[misses:TOPK] += capacity
    age = torch.full_like(token, 8)
    if request == 0:
        token[:misses] = TOKEN_MASK
        age[:misses] = -1
        age[TOPK:] = 0  # Earlier even slots are expired but true empty slots take precedence.
    elif request == 1:
        token[-1], age[-1] = TOKEN_MASK, -1
        age[:misses] = 0  # One empty slot is insufficient. The first 65 expired slots are even.
    else:
        age[:misses] = 3  # Initial decay to 2, then three more decays before eviction.

    live = token != TOKEN_MASK
    home = residue * 2039 % capacity
    state = torch.full((capacity, 2), -1, dtype=torch.int32)
    state[slot, 0] = ((age << 24) | token).int()
    state[home[live], 1] = (((token[live] * capacity) & 0x7FFFFF) | slot[live]).int()

    extra_decays = 3 if request == 2 else 0
    final_age = (age - 1 - extra_decays).clamp_min(-2)
    final_age[misses:TOPK] = 8 - extra_decays  # Lookup refreshes hits before victim search.
    expected = state.clone()
    expected[slot, 0] = ((final_age << 24) | token).int()
    return state, expected, slot[:TOPK]


def test_victim_scan_precedence_and_aging():
    capacity, misses = 4096, 65
    case = Case(batch=3, lanes=1, capacity=capacity, length=capacity + TOPK, steps=1)
    # Only the last K logical keys have positive scores. Within-set order is immaterial.
    key = torch.zeros(case.key.shape, dtype=torch.bfloat16)
    key[case.full_pages[:, capacity // case.page_size :].long(), :, 0, 0] = 1
    case.key = key.to(torch.float8_e4m3fn).npu()
    query = torch.ones(case.queries[0].shape, dtype=torch.bfloat16).to(torch.float8_e4m3fn).npu()
    fixtures = [seed_victim_request(b, capacity, misses) for b in range(case.batch)]
    case.status.copy_(torch.stack([s for s, _, _ in fixtures]).reshape_as(case.status).npu())

    slots, hits, plan, counts = (out.cpu() for out in case.run(query))
    final = case.status.cpu().view(case.batch, capacity, 2)
    assert (hits == TOPK - misses).all() and (counts == misses).all()
    for b, (_, expected, resident_slots) in enumerate(fixtures):
        row = slots[b, 0].long()
        victims = resident_slots[:misses]
        torch.testing.assert_close(row.sort().values, resident_slots.sort().values)
        torch.testing.assert_close(row[torch.isin(row, victims)], victims)
        src, dst = plan[b, 0, :misses].long().unbind(-1)
        torch.testing.assert_close(dst, physical_rows(case.hot_pages[b], victims, case.page_size))
        assert (plan[b, 0, misses:] == -1).all()

        # All 65 misses are in the same physical page, so its address gives their logical order.
        missing = torch.arange(capacity, capacity + misses)
        source = physical_rows(case.full_pages[b], missing, case.page_size)
        torch.testing.assert_close(src.sort().values, source.sort().values)
        inserted = capacity + src - source[0]
        expected[victims, 0] = ((8 << 24) | inserted).int()
        expected[inserted * 2039 % capacity, 1] = (((inserted * capacity) & 0x7FFFFF) | victims).int()
        torch.testing.assert_close(final[b], expected)


@pytest.mark.parametrize("lanes", [1, 4])
def test_ragged_key_tiles_keep_order_and_state(lanes):
    # Uneven requests exercise the first/last tile of each score producer.
    # The first request's earliest query sees exactly one full top-k.
    lengths = [TOPK + lanes - 1, 8191, 8193, 32767, 65533]
    case = Case(len(lengths), lanes, 8192, length=max(lengths), steps=2, key_lengths=lengths)
    memory = torch.full((case.batch * case.capacity,), -1, dtype=torch.long)
    for query in (case.queries[0], case.queries[1], case.queries[0]):
        check_step(case, query, memory)


@pytest.mark.parametrize(("batch", "lanes", "length"), [(1, 1, 4095), (1, 4, 8191), (33, 1, 2049)])
def test_unsplit_short_prefix_keeps_order_and_state(batch, lanes, length):
    # Include a batch with more requests than Cube groups and a single visible top-k per row.
    case = Case(batch, lanes, 8192, length=length, steps=1)
    memory = torch.full((batch * case.capacity,), -1, dtype=torch.long)
    check_step(case, case.queries[0], memory)
    hits = check_step(case, case.queries[0], memory)
    assert (hits > 0).all()


@pytest.mark.parametrize("invalid", ["q_end", "key_too_long", "negative_key"])
def test_bad_lengths_preserve_status(invalid):
    case = Case(batch=8, lanes=1, capacity=4096, length=16 * 1024, steps=1)
    case.run(case.queries[0])
    before = case.status.clone()
    assert (before != -1).any()
    if invalid == "q_end":
        case.q_prefix[1] = -1
    elif invalid == "key_too_long":
        case.k_lens[-1] = case.length + 1
    else:
        case.k_lens[0] = -1
    _, hits, _, counts = case.run(case.queries[0])
    assert (hits.cpu() == -1).all() and (counts.cpu() == -1).all()
    assert torch.equal(case.status.cpu(), before.cpu())


@pytest.mark.parametrize("quant_mode", QUANT_MODES)
@pytest.mark.parametrize("explicit_used", [False, True], ids=["prefix_only", "padded"])
def test_ragged_query_padding_and_short_keys(quant_mode, explicit_used):
    spans = [2, 0, 4, 3, 1, 4, 2]
    short_lengths = [0, TOPK, TOPK - 7, 0, TOPK - 1, TOPK, 0]
    used_q = [2, 0, 3, 0, 1, 4, 1]
    case = Case(
        len(spans),
        4,
        8192,
        TOPK + 1,
        steps=2,
        query_spans=spans,
        quant_mode=quant_mode,
        used_q=spans if explicit_used else None,
    )
    memory = torch.full((case.batch * case.capacity,), -1, dtype=torch.long)
    check_step(case, case.queries[0], memory, expect_tail=False)
    before = case.status.cpu()
    case.key_lengths = short_lengths
    case.k_lens.copy_(torch.tensor(short_lengths, dtype=torch.int32))
    if explicit_used:
        case.used_q.copy_(torch.tensor(used_q, dtype=torch.int32))
    for step in (1, 1, 0):
        check_step(case, case.queries[step], memory, expect_tail=False)
        torch.testing.assert_close(case.status.cpu()[[0, 1, 3, 6]], before[[0, 1, 3, 6]])
    if explicit_used:
        # Test an all-padding batch with populated state and allocated physical rows.
        before = case.status.cpu()
        case.used_q.zero_()
        slots, hits, mapping, counts = (x.cpu() for x in case.run(case.queries[0]))
        assert (slots == -1).all() and (mapping == -1).all() and (hits == 0).all() and (counts == 0).all()
        torch.testing.assert_close(case.status.cpu(), before)

    # Restore active queries and empty every KV sequence. No status word should age.
    if explicit_used:
        case.used_q.copy_(torch.tensor(used_q, dtype=torch.int32))
    case.k_lens.zero_()
    before = case.status.cpu()
    slots, hits, mapping, counts = (x.cpu() for x in case.run(case.queries[0]))
    assert (slots == -1).all() and (mapping == -1).all() and (hits == 0).all() and (counts == 0).all()
    torch.testing.assert_close(case.status.cpu(), before)


@pytest.mark.parametrize("quant_mode", QUANT_MODES)
@pytest.mark.parametrize(
    "original_length",
    [
        pytest.param(65536, id="real_dsv4_cmp4_b8_q4"),
        pytest.param(65537, id="cmp4_residual_one"),
        pytest.param(65539, id="real_unaligned_cmp4_b8_q4"),
    ],
)
def test_compressed_decode_preserves_row_units(quant_mode, original_length):
    # Both the cold pages and cache records address compressed KV rows.
    length, remainder = divmod(original_length, 4)
    case = Case(8, 4, 8192, length, steps=2, quant_mode=quant_mode, heads=64, cmp_ratio=4, residual=[remainder] * 8)
    memory = torch.full((case.batch * case.capacity,), -1, dtype=torch.long)
    for step in (0, 0, 1, 0):
        check_step(case, case.queries[step], memory)


@pytest.mark.parametrize(
    "invalid", ["negative_used", "above_span", "above_capacity", "negative_residual", "large_residual"]
)
@pytest.mark.parametrize("quant_mode", QUANT_MODES)
def test_invalid_optional_values_preserve_status(invalid, quant_mode):
    # The first physical span fits five rows. At most two can be active with a 4K cache and topk=2048.
    case = Case(
        2,
        5,
        4096,
        TOPK,
        steps=1,
        query_spans=[5, 1],
        used_q=[2, 1],
        cmp_ratio=4,
        residual=[0, 3],
        quant_mode=quant_mode,
    )
    _, hits, _, _ = case.run(case.queries[0])
    assert (hits.cpu() >= 0).all()
    before = case.status.cpu()
    assert (before != -1).any()
    if invalid == "negative_used":
        case.used_q[0] = -1
    elif invalid == "above_span":
        case.used_q[1] = 2
    elif invalid == "above_capacity":
        case.used_q[0] = 3
    else:
        case.residual[1] = -1 if invalid == "negative_residual" else 4
    _, hits, _, counts = case.run(case.queries[0])
    assert (hits.cpu() == -1).all() and (counts.cpu() == -1).all()
    torch.testing.assert_close(case.status.cpu(), before)


@pytest.mark.parametrize("quant_mode", QUANT_MODES)
def test_ragged_decode_multiple_query_tiles(quant_mode):
    # Three, five, and six active rows cover query tiles beyond the previous Q4 bound.
    # The final request has two physical padding rows; use the independent Match for this 16K cache.
    spans = [3, 5, 8]
    case = Case(
        3,
        8,
        16384,
        8193,
        steps=2,
        query_spans=spans,
        used_q=[3, 5, 6],
        key_lengths=[TOPK - 1, 8193, TOPK + 1],
        quant_mode=quant_mode,
    )
    memory = torch.full((case.batch * case.capacity,), -1, dtype=torch.long)
    for query in case.queries:
        check_step(case, query, memory)
    before = case.status.cpu()
    # Eight physical rows fit in the pool, but eight active Top-K rows exceed the Match UB budget.
    case.used_q[-1] = 8
    _, hits, _, counts = case.run(case.queries[0])
    assert (hits.cpu() == -1).all() and (counts.cpu() == -1).all()
    torch.testing.assert_close(case.status.cpu(), before)


@pytest.mark.parametrize("quant_mode", QUANT_MODES)
def test_split_batch_with_empty_padded_and_short_rows(quant_mode):
    # A long request enables score stripes. The same batch contains an empty K,
    # a partially valid top-k, one physical padding row, and a zero physical span.
    case = Case(
        4,
        2,
        4096,
        65536,
        steps=2,
        query_spans=[2, 2, 0, 1],
        used_q=[1, 2, 0, 1],
        key_lengths=[TOPK - 7, 65536, 8192, 0],
        quant_mode=quant_mode,
    )
    memory = torch.full((case.batch * case.capacity,), -1, dtype=torch.long)
    for query in case.queries:
        check_step(case, query, memory)


@pytest.mark.parametrize("quant_mode", QUANT_MODES)
@pytest.mark.parametrize(
    ("topk", "lanes", "capacity", "length", "page_size"),
    [
        pytest.param(64, 14, 2048, 4097, 1024, id="k64_q14_p1024"),
        pytest.param(128, 4, 2048, 65536, 128, id="k128_native_original"),
        pytest.param(1024, 2, 2048, 65536, 128, id="k1024_native_original"),
        pytest.param(192, 4, 2048, 65536, 128, id="k192_dense_and_striped"),
        pytest.param(320, 2, 2048, 2041, 128, id="k320_q2"),
        pytest.param(1984, 1, 2048, 65536, 128, id="k1984_q1"),
        pytest.param(2112, 1, 4096, 8193, 128, id="k2112_q1"),
        pytest.param(4096, 1, 4096, 8193, 128, id="k4096_q1"),
    ],
)
def test_topk_width_and_query_capacity(quant_mode, topk, lanes, capacity, length, page_size):
    # Compare the independent AVSG kernel on its dense K<=2048 contract.
    # Q14 and wider K also exercise a partially valid mask against the CPU state machine.
    compare_original = lanes < 14 and topk <= TOPK
    lengths = [topk + lanes if compare_original else topk - 7, length]
    case = Case(
        2, lanes, capacity, length, steps=2, quant_mode=quant_mode, topk=topk, key_lengths=lengths, page_size=page_size
    )
    memory = torch.full((case.batch * capacity,), -1, dtype=torch.long)
    match_state = None
    if compare_original:
        if not hasattr(torch.ops.custom, "npu_avsg_match"):
            import_module("custom_ops")
        match_state = case.status.clone()
    # The pinned original ages in whole K-sized chunks. Round only its reference input
    # width upward to a divisor of C; unchanged valid indices drive both state trajectories.
    original_width = 1 << (topk - 1).bit_length() if compare_original else None
    for step in (0, 0, 1):
        check_step(case, case.queries[step], memory, match_state, original_width=original_width)
    if lanes == 14:
        # The 15th row fits the 2K cache at K=64, but exceeds the decode row limit.
        outside = Case(1, 15, capacity, length, steps=1, quant_mode=quant_mode, topk=topk, used_q=[14])
        _, hits, _, _ = outside.run(outside.queries[0])
        assert hits.cpu()[0] >= 0
        before = outside.status.cpu()
        outside.used_q[0] = 15
        _, hits, _, counts = outside.run(outside.queries[0])
        assert (hits.cpu() == -1).all() and (counts.cpu() == -1).all()
        torch.testing.assert_close(outside.status.cpu(), before)


@pytest.mark.parametrize(("topk", "lanes"), [(192, 4), (320, 2), (1984, 1)])
def test_original_partial_chunk_state(topk, lanes, record_property):
    # Cold IDs 0..K-1 occupy only the first K slots. Every untouched tail record
    # should age from ff:ffffff to fe:ffffff, independently of LI tie ordering.
    capacity = 2048
    case = Case(1, lanes, capacity, 8192, steps=0, topk=topk)
    query = install_topk_groups(case, (0,))([0] * lanes)
    ids = case.reference(query)
    before = case.status.cpu()
    cpu = case.expected_match(ids.cpu(), before)
    original_state = case.status.clone()
    raw = original_match(case, ids, original_state, topk)
    outputs = tuple(value.cpu() for value in case.run(query))
    assert_original_outputs(outputs, raw)
    for actual, expected in zip(outputs, cpu[:-1]):
        torch.testing.assert_close(actual, expected)
    fused = case.status.cpu()
    assert_step_states(fused, cpu[-1], None, before, 0, topk)
    tail = capacity - capacity % topk
    aged_empty = -(1 << 24) - 1
    assert (cpu[-1][:, 2 * tail :: 2] == aged_empty).all()
    raw_state = original_state.cpu()
    if torch.equal(raw_state, cpu[-1]):
        record_property("original_partial_chunk", "all slots aged")
    else:
        # 42eb92c skips precisely the tail word0s. Verify every other word
        # (including all bucket entries), as well as both values at every differing slot.
        original_42eb92c = cpu[-1].clone()
        original_42eb92c[:, 2 * tail :: 2] = -1
        torch.testing.assert_close(raw_state, original_42eb92c)
        record_property("original_partial_chunk", f"slots {tail}..{capacity - 1}: raw -1, fused/cpu {aged_empty}")


@pytest.mark.parametrize("lanes", [1, 4])
@pytest.mark.parametrize("quant_mode", QUANT_MODES)
def test_tied_and_critical_scores(quant_mode, lanes):
    batch, capacity, length = 2, 8192, 8192
    case = Case(batch, lanes, capacity, length, steps=2, quant_mode=quant_mode)
    pages = case.key.size(0)
    idx = torch.arange(length)
    mod8 = idx % 8
    tail_mask = idx >= (length - lanes)
    if quant_mode == MXFP4:
        query_vals = torch.full((batch * lanes, HEADS, DIM // 2), 0x22, dtype=torch.uint8, device="npu")
        vals = torch.where((idx % 2) == 0, torch.tensor(0x00, dtype=torch.uint8), torch.tensor(0xAA, dtype=torch.uint8))
        vals = torch.where((mod8 == 1) | (mod8 == 2), torch.tensor(0x22, dtype=torch.uint8), vals)
        vals = torch.where((mod8 == 0) | tail_mask, torch.tensor(0x44, dtype=torch.uint8), vals)
        key_cpu = torch.empty((pages, PAGE, 1, DIM // 2), dtype=torch.uint8)
        key_cpu[case.full_pages.long().reshape(-1)] = (
            vals.view(1, length // PAGE, PAGE, 1, 1)
            .expand(batch, -1, -1, 1, DIM // 2)
            .reshape(pages, PAGE, 1, DIM // 2)
        )
    else:
        query_vals = torch.ones((batch * lanes, HEADS, DIM), dtype=torch.float32).to(torch.float8_e4m3fn).npu()
        vals = torch.where((idx % 2) == 0, torch.tensor(0.0), torch.tensor(-1.0))
        vals = torch.where((mod8 == 1) | (mod8 == 2), torch.tensor(1.0), vals)
        vals = torch.where((mod8 == 0) | tail_mask, torch.tensor(2.0), vals).to(torch.float8_e4m3fn)
        key_cpu = torch.empty((pages, PAGE, 1, DIM), dtype=torch.float8_e4m3fn)
        key_cpu[case.full_pages.long().reshape(-1)] = (
            vals.view(1, length // PAGE, PAGE, 1, 1).expand(batch, -1, -1, 1, DIM).reshape(pages, PAGE, 1, DIM)
        )

    case.key = key_cpu.npu()
    if quant_mode == FP8:
        case.key_scale = torch.ones_like(case.key_scale)
        case.query_scale = torch.ones_like(case.query_scale)
    else:
        case.key_scale = torch.full(case.key_scale.shape, E8M0_BIAS, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
        case.query_scale = (
            torch.full(case.query_scale.shape, E8M0_BIAS, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
        )
    case.weights = torch.ones_like(case.weights)
    case.queries = [query_vals.clone() for _ in range(2)]

    if not hasattr(torch.ops.custom, "npu_avsg_match"):
        import_module("custom_ops")
    memory = torch.full((batch * capacity,), -1, dtype=torch.long)
    match_state = case.status.clone()
    for query in case.queries:
        check_step(case, query, memory, match_state=match_state)


@pytest.mark.parametrize("quant_mode", QUANT_MODES)
@pytest.mark.parametrize("scenario", PROBES)
def test_numerical_boundary(quant_mode, scenario):
    mode = {FP8: "fp8", MXFP4: "mxfp4", MXFP8: "mxfp8"}[quant_mode]
    probe = make_probe(mode, scenario, TOPK, HEADS)
    scores = reference_scores(probe)
    case = Case(1, 1, 2 * TOPK, length=len(scores), steps=0, quant_mode=quant_mode)
    physical_order = case.full_pages[0].argsort()

    def paged(data):
        # Byte indexing also works on CPUs without float8 advanced indexing.
        pages = data.reshape(-1, PAGE, 1, *data.shape[1:])
        return pages.view(torch.uint8)[physical_order].view(data.dtype).npu()

    case.key = paged(probe.key)
    case.key_scale = paged(probe.key_scale)
    case.weights, case.query_scale = probe.weights.npu(), probe.query_scale.npu()
    query = probe.query.npu()
    memory = torch.full((case.capacity,), -1, dtype=torch.long)
    # Start with the old boundary in cache, expose its challenger, then replay warm.
    resident = set()
    for length in (TOPK, len(scores), len(scores)):
        case.key_lengths = [length]
        case.k_lens.fill_(length)
        ordered = case.reference(query).cpu()
        check_selection(scores[:length], ordered, TOPK)
        hits = check_step(case, query, memory, reference_ids=ordered)
        selected = set(ordered.flatten().tolist())
        assert hits.tolist() == [len(selected & resident)]
        resident.update(selected)
        winner = ordered[ordered >= TOPK - 1].item()
        print(f"AVSG_NUMERIC {mode} {scenario} step={case.verified_steps} K={length} winner={winner} hits={hits[0]}")


def benchmark():
    if not is_950():
        raise RuntimeError("A 950 device is required for NPU event timing")
    for batch, lanes, capacity in CASES:
        case = Case(batch, lanes, capacity, length=64 * 1024, steps=12)
        for query in case.queries:
            case.run(query)
        torch.npu.synchronize()
        events = []
        for i in range(48):
            query = case.queries[i % len(case.queries)]
            start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            start.record()
            _, hits, _, counts = case.run(query)
            end.record()
            events.append((start, end))
        torch.npu.synchronize()
        assert (hits.cpu() >= 0).all() and (counts.cpu() >= 0).all()
        samples = [start.elapsed_time(end) * 1000 for start, end in events]
        print(
            json.dumps(
                {
                    "batch": batch,
                    "queries": lanes,
                    "capacity": capacity,
                    "steady_p50_us": statistics.median(samples),
                    "samples_us": samples,
                }
            )
        )


if __name__ == "__main__":
    benchmark()
