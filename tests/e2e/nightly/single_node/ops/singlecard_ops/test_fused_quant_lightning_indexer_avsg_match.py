# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check fused quantized LI V2 against the official CANN indexer and replay AVSG on non-identity page tables.

Running this module directly on an idle 950 records eager NPU event timings for all six hot-cache cases.
"""

import json
import statistics
from importlib import import_module

import pytest
import torch

from vllm_ascend.device.device_config import is_950
from vllm_ascend.utils import bootstrap_custom_op_env

from .avsg_match_reference import cpu_avsg_match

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
        arch="", feature="", parallel="", deploy="", hardware="A5", quantization="fp8", graph_mode="eager"
    ),
]


def load_fused():
    bootstrap_custom_op_env()
    import_module("vllm_ascend.vllm_ascend_C")
    return torch.ops._C_ascend.npu_fused_quant_lightning_indexer_avsg_match


def physical_rows(pages, logical):
    return pages[logical // PAGE].long() * PAGE + logical % PAGE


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
    def __init__(self, batch, lanes, capacity, length, steps, *, key_lengths=None, quant_mode=FP8, heads=HEADS):
        self.batch = batch
        self.lanes = lanes
        self.capacity = capacity
        self.length = length
        self.heads = heads
        self.quant_mode = quant_mode
        self.fused = load_fused()
        generator = torch.Generator().manual_seed(1024)
        pages = batch * ((length + PAGE - 1) // PAGE)
        self.full_pages = torch.randperm(pages, dtype=torch.int32, generator=generator).view(batch, -1)
        self.hot_pages = torch.randperm(batch * capacity // PAGE, dtype=torch.int32, generator=generator).view(
            batch, -1
        )
        self.full_table = self.full_pages.npu()
        self.hot_table = self.hot_pages.npu()
        self.q_prefix = torch.arange(0, batch * lanes + 1, lanes, dtype=torch.int32).npu()
        self.key_lengths = [length] * batch if key_lengths is None else key_lengths
        self.k_lens = torch.tensor(self.key_lengths, dtype=torch.int32, device="npu")
        self.status = torch.full((batch, 2 * capacity), -1, dtype=torch.int32, device="npu")

        self.key = quant_data((pages, PAGE, 1, DIM), quant_mode, generator, dtype=torch.bfloat16).npu()
        key_scale = scale_data((pages, PAGE, 1), quant_mode, generator)
        # Ensure the MTP tail is selected so clearing uncommitted rows is observable.
        tail_scale = 32.0 if quant_mode == FP8 else E8M0_BIAS + 5
        for b, k_len in enumerate(self.key_lengths):
            tail = torch.arange(k_len - lanes, k_len)
            key_scale[self.full_pages[b, tail // PAGE].long(), tail % PAGE, :] = tail_scale
        scale_dtype = torch.float32 if quant_mode == FP8 else torch.float8_e8m0fnu
        self.key_scale = key_scale.view(scale_dtype).npu()
        shape = (batch * lanes, heads)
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
            cmp_ratio=1,
        )
        metadata = ops.quant_lightning_indexer_metadata(
            self.heads,
            1,
            DIM,
            TOPK,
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
            TOPK,
            self.quant_mode,
            block_table=self.full_table,
            metadata=metadata,
            return_value=0,
            **common,
        )
        return indices

    def expected_match(self, ordered):
        return cpu_avsg_match(
            ordered, self.status.cpu(), self.full_pages, self.hot_pages, self.q_prefix.cpu(), self.key_lengths, PAGE
        )


def check_step(case, query, memory, match_state=None, *, expect_tail=True):
    ids = case.reference(query)
    ordered = ids.cpu()
    expected = ordered.long().reshape(case.batch, case.lanes, TOPK)
    cpu_reference = case.expected_match(ordered)
    slots, hits, plan, counts = (output.cpu() for output in case.run(query))
    if match_state is not None:
        # Original AVSG overwrites IDs with slots and only defines the valid prefix of each copy plan.
        gold_hits, gold_plan, gold_counts = torch.ops.custom.npu_avsg_match(
            case.hot_table,
            match_state,
            ids,
            case.full_table,
            case.k_lens,
            case.q_prefix[1:],
            selection_topk_block_size=1,
            kv_block_size=PAGE,
        )
        torch.testing.assert_close(slots, ids.cpu())
        torch.testing.assert_close(hits, gold_hits.cpu())
        torch.testing.assert_close(counts, gold_counts.cpu())
        valid_pairs = torch.arange(TOPK) < counts.unsqueeze(-1)
        torch.testing.assert_close(plan[valid_pairs], gold_plan.cpu()[valid_pairs])
        torch.testing.assert_close(case.status.cpu(), match_state.cpu())
    for actual, gold in zip((slots, hits, plan, counts, case.status.cpu()), cpu_reference):
        torch.testing.assert_close(actual, gold)
    rows = case.batch * case.lanes
    assert slots.shape == (rows, 1, TOPK) and hits.shape == (case.batch,)
    assert plan.shape == (rows, 1, TOPK, 2) and counts.shape == (rows, 1)
    assert all(output.dtype == torch.int32 for output in (slots, hits, plan, counts))
    slots = slots.long().reshape_as(expected)
    plan = plan.long().reshape(case.batch, case.lanes, TOPK, 2)
    counts = counts.reshape(case.batch, case.lanes)
    assert ((slots >= 0) & (slots < case.capacity)).all()
    assert ((counts >= 0) & (counts <= TOPK)).all()
    assert torch.equal(hits, case.lanes * TOPK - counts.sum(dim=-1))
    status = case.status.cpu().view(case.batch, case.capacity, 2)
    for b in range(case.batch):
        hot = physical_rows(case.hot_pages[b], torch.arange(case.capacity))
        expected_source = physical_rows(case.full_pages[b], expected[b])
        for lane in range(case.lanes):
            count = int(counts[b, lane])
            src, dst = plan[b, lane, :count].unbind(-1)
            assert len(src.unique()) == len(dst.unique()) == count
            assert torch.isin(src, expected_source[lane]).all()
            assert torch.isin(dst, hot).all()
            assert (plan[b, lane, count:] == -1).all()
            memory[dst] = src

        # Check all lanes *after* the last write: a later lane must not evict an earlier lane's top-k.
        actual_source = memory[hot[slots[b]]]
        torch.testing.assert_close(actual_source, expected_source)
        tokens = status[b, :, 0] & TOKEN_MASK
        valid = tokens != TOKEN_MASK
        last_committed = case.key_lengths[b] - case.lanes
        assert (tokens[valid] <= last_committed).all()
        if expect_tail and case.lanes > 1:
            assert (expected[b] > last_committed).any()
        torch.testing.assert_close(memory[hot[valid]], physical_rows(case.full_pages[b], tokens[valid]))
        memory[hot[~valid]] = -1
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


def install_topk_groups(case, starts):
    # A query selects exactly TOPK positive keys via one feature. Use even feature
    # indices so MXFP4's E2M1 +1 occupies the low nibble in its packed byte.
    packed = case.quant_mode == MXFP4
    one = 2 if packed else int(torch.tensor(1.0).to(torch.float8_e4m3fn).view(torch.uint8))
    key = torch.zeros(case.key.shape, dtype=torch.uint8)
    for group, start in enumerate(starts):
        ids = torch.arange(start, start + TOPK)
        key[case.full_pages[:, ids // PAGE].long(), ids % PAGE, 0, group if packed else 2 * group] = one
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
    query_for = install_topk_groups(case, (0, TOPK, 2 * TOPK))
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
    key[case.full_pages[0, logical // PAGE].long(), logical % PAGE, 0, 0] = scores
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
    key[case.full_pages[:, capacity // PAGE :].long(), :, 0, 0] = 1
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
        torch.testing.assert_close(dst, physical_rows(case.hot_pages[b], victims))
        assert (plan[b, 0, misses:] == -1).all()

        # All 65 misses are in the same physical page, so its address gives their logical order.
        missing = torch.arange(capacity, capacity + misses)
        source = physical_rows(case.full_pages[b], missing)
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


@pytest.mark.parametrize("invalid", ["q_end", "key_too_long", "key_too_short"])
def test_bad_lengths_preserve_status(invalid):
    case = Case(batch=8, lanes=1, capacity=4096, length=16 * 1024, steps=1)
    case.run(case.queries[0])
    before = case.status.clone()
    assert (before != -1).any()
    if invalid == "q_end":
        case.q_prefix[1] = case.q_prefix[0]
    elif invalid == "key_too_long":
        case.k_lens[-1] = case.length + 1
    else:
        case.k_lens[0] = TOPK - 1
    _, hits, _, counts = case.run(case.queries[0])
    assert (hits.cpu() == -1).all() and (counts.cpu() == -1).all()
    assert torch.equal(case.status.cpu(), before.cpu())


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
