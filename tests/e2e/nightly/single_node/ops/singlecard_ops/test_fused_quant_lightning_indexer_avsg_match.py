# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check fused FP8 LI + AVSG against official LI and a CPU replay of its physical copy plan.

Running this module directly on an idle 950 records eager NPU event timings for all six hot-cache cases.
"""

import json
import statistics
from importlib import import_module

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import is_950
from vllm_ascend.utils import bootstrap_custom_op_env

PAGE = 128
TOPK = 2048
HEADS = 32
DIM = 128
TOKEN_MASK = 0xFFFFFF
CASES = [(1, 1, 4096), (8, 1, 4096), (1, 1, 8192), (8, 1, 8192), (1, 4, 8192), (8, 4, 8192)]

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


class Case:
    def __init__(self, batch, lanes, capacity, length, steps, *, key_lengths=None):
        self.batch = batch
        self.lanes = lanes
        self.capacity = capacity
        self.length = length
        self.fused = load_fused()
        generator = torch.Generator().manual_seed(1024)
        pages = batch * ((length + PAGE - 1) // PAGE)
        self.full_pages = torch.randperm(pages, dtype=torch.int32, generator=generator).view(batch, -1)
        self.hot_pages = torch.randperm(batch * capacity // PAGE, dtype=torch.int32, generator=generator).view(
            batch, -1
        )
        self.full_table = self.full_pages.npu()
        self.hot_table = self.hot_pages.npu()
        self.q_ends = torch.arange(lanes, batch * lanes + 1, lanes, dtype=torch.int32).npu()
        self.key_lengths = [length] * batch if key_lengths is None else key_lengths
        self.k_lens = torch.tensor(self.key_lengths, dtype=torch.int32, device="npu")
        self.status = torch.full((batch, 2 * capacity), -1, dtype=torch.int32, device="npu")

        key = torch.randn((pages, PAGE, 1, DIM), generator=generator, dtype=torch.bfloat16)
        self.key = key.to(torch.float8_e4m3fn).npu()
        key_scale = 0.9 + 0.2 * torch.rand((pages, PAGE, 1), generator=generator)
        # Ensure the MTP tail is selected so clearing uncommitted rows is observable.
        for b, k_len in enumerate(self.key_lengths):
            tail = torch.arange(k_len - lanes, k_len)
            key_scale[self.full_pages[b, tail // PAGE].long(), tail % PAGE, :] = 32.0
        self.key_scale = key_scale.npu()
        shape = (batch * lanes, HEADS)
        self.query_scale = (0.9 + 0.2 * torch.rand(shape, generator=generator)).npu()
        self.weights = (0.5 + torch.rand(shape, generator=generator)).bfloat16().npu()
        self.queries = [
            torch.randn((*shape, DIM), generator=generator).to(torch.float8_e4m3fn).npu() for _ in range(steps)
        ]

    def run(self, query, query_lengths=None):
        return self.fused(
            query,
            self.key,
            self.weights,
            self.query_scale,
            self.key_scale,
            self.q_ends if query_lengths is None else query_lengths,
            self.k_lens,
            self.full_table,
            self.hot_table,
            self.status,
        )

    def reference(self, query):
        indices = torch_npu.npu_quant_lightning_indexer(
            query=query,
            key=self.key,
            weights=self.weights,
            query_dequant_scale=self.query_scale,
            key_dequant_scale=self.key_scale,
            actual_seq_lengths_query=self.q_ends,
            actual_seq_lengths_key=self.k_lens,
            block_table=self.full_table,
            query_quant_mode=0,
            key_quant_mode=0,
            layout_query="TND",
            layout_key="PA_BSND",
            sparse_count=TOPK,
            sparse_mode=3,
        )
        if isinstance(indices, (tuple, list)):
            indices = indices[0]
        return indices.cpu().long().reshape(self.batch, self.lanes, TOPK)


def check_step(case, query, memory):
    expected = case.reference(query)
    slots, hits, plan, counts = (output.cpu() for output in case.run(query))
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
        if case.lanes > 1:
            assert (expected[b] > last_committed).any()
        torch.testing.assert_close(memory[hot[valid]], physical_rows(case.full_pages[b], tokens[valid]))
        memory[hot[~valid]] = -1
    return hits


@pytest.mark.parametrize(("batch", "lanes", "capacity"), CASES)
def test_persistent_match(batch, lanes, capacity):
    case = Case(batch, lanes, capacity, length=16 * 1024, steps=2)
    memory = torch.full((batch * capacity,), -1, dtype=torch.long)
    check_step(case, case.queries[0], memory)
    hits = check_step(case, case.queries[0], memory)
    assert (hits > 0).all()
    check_step(case, case.queries[1], memory)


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
def test_query_prefix_replays_legacy_outputs_and_state(batch, lanes, capacity):
    case = Case(batch, lanes, capacity, length=8192, steps=2)
    prefix = torch.cat([case.q_ends.new_zeros(1), case.q_ends])

    def replay(lengths):
        case.status.fill_(-1)
        steps = []
        for query in case.queries:
            outputs = case.run(query, lengths)
            steps.append([value.cpu() for value in (*outputs, case.status)])
        return steps

    for expected, actual in zip(replay(case.q_ends), replay(prefix)):
        for legacy_value, prefix_value in zip(expected, actual):
            torch.testing.assert_close(prefix_value, legacy_value)


@pytest.mark.parametrize("position", [0, 1, -1], ids=["start", "interior", "end"])
def test_invalid_prefix_preserves_status(position):
    case = Case(2, 4, 8192, length=8192, steps=1)
    prefix = torch.cat([case.q_ends.new_zeros(1), case.q_ends])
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
    # Short prefixes use the original score schedule. On a 32-Cube 950DT,
    # 33 requests also exercise the single-query GM handoff between workers.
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
        case.q_ends[1] = case.q_ends[0]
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
