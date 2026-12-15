# SPDX-License-Identifier: Apache-2.0
"""CPU contract vectors for Q1 G -> main KV -> HIXL -> KVGather. All addresses are synthetic."""

import json
import struct
from pathlib import Path

import pytest
import torch

from tests.e2e.nightly.single_node.ops.singlecard_ops.avsg_match_reference import cpu_avsg_match

PAGE = 128
TOPK = 2048
TOKEN_MASK = 0x00FFFFFF
WIDTHS = {"kv": 1024, "rope": 128}
NO_PACKET = (0, -1, 0, 0)


@pytest.fixture
def case():
    return json.loads(Path(__file__).with_name("avsg_deinterleave_v1.json").read_text())


def _check_layout(pool):
    """Check the test manifest before using any simulated memory."""
    if (pool["version"], pool["row_space"], pool["transport"]) != (1, "main_physical", "kvgather_read"):
        raise ValueError("unsupported pool")
    if (pool["dtype"], pool["page_rows"], pool["stripe_rows"]) != ("bfloat16", PAGE, PAGE):
        raise ValueError("unsupported layout")
    targets = pool["targets"]
    if not 1 <= len(targets) <= 16 or len({t["peer"] for t in targets}) != len(targets):
        raise ValueError("invalid targets")
    rows = pool["rows_per_target"]
    if rows <= 0 or rows % PAGE:
        raise ValueError("partial stripe")
    if len({layer["id"] for layer in pool["layers"]}) != len(pool["layers"]):
        raise ValueError("duplicate layer")
    for target in targets:
        intervals = []
        for bank, width in WIDTHS.items():
            layout = pool["banks"][bank]
            if (layout["row_bytes"], layout["stride_bytes"], layout["page_bytes"]) != (width, width, PAGE * width):
                raise ValueError("unsupported stride")
            region = target[bank]
            if not region["channel"] or region["access"] != "rw":
                raise ValueError("missing channel or permission")
            base = region["base"]
            limit = base + region["bytes"]
            for layer in pool["layers"]:
                start = base + layer[f"{bank}_offset"]
                end = start + rows * width
                if not 0 < base <= start < end <= limit <= (1 << 63) - 1:
                    raise ValueError("outside registration")
                if any(start < prev_end and prev_start < end for prev_start, prev_end in intervals):
                    raise ValueError("aliased layer or bank")
                intervals.append((start, end))


def _payload(generation, layer, bank, token):
    marker = struct.pack("<4I", generation, layer, WIDTHS[bank], token)
    return marker * (WIDTHS[bank] // len(marker))


def _write_pool(pool, main_pages):
    # Populate each peer in local row order. Invert the main page table here
    # so that the writer never uses the reader's address calculation.
    page_to_logical = {physical: logical for logical, physical in enumerate(main_pages)}
    memory = {}
    for layer in pool["layers"]:
        for dev, target in enumerate(pool["targets"]):
            for row in range(pool["rows_per_target"]):
                stripe = row // PAGE * len(pool["targets"]) + dev
                token = page_to_logical[stripe] * PAGE + row % PAGE
                for bank, width in WIDTHS.items():
                    addr = target[bank]["base"] + layer[f"{bank}_offset"] + row * width
                    memory[target["peer"], addr] = _payload(pool["generation"], layer["id"], bank, token)
    return memory


def _bridge(mapping, count, candidate, hot_base, main_pages, key_length, pool_rows):
    """Expand one Q1 row. Only the valid miss prefix may be inspected."""
    if not 0 <= count <= TOPK:
        raise ValueError("invalid count")
    kidx = [-1] * TOPK
    destinations = []
    for i in range(count):
        dst = int(mapping[i, 1])
        slot = dst - hot_base
        if not 0 <= slot < candidate.numel() // 2:
            raise ValueError("invalid destination")
        token = int(candidate[2 * slot]) & TOKEN_MASK
        if token >= key_length or token // PAGE >= len(main_pages) or token == TOKEN_MASK:
            raise ValueError("invalid token")
        page = main_pages[token // PAGE]
        if not 0 <= page < pool_rows // PAGE:
            raise ValueError("invalid page")
        kidx[i] = page * PAGE + token % PAGE
        destinations.append(dst)
    if len(set(destinations)) != count:
        raise ValueError("duplicate destination")
    return kidx, destinations


def _packet(pool, layer, bank, kidx):
    if kidx == -1:
        return NO_PACKET
    targets = pool["targets"]
    if not 0 <= kidx < pool["rows_per_target"] * len(targets):
        raise ValueError("outside pool")
    stripe, inner = divmod(kidx, pool["stripe_rows"])
    block, dev = divmod(stripe, len(targets))
    layout = pool["banks"][bank]
    base = targets[dev][bank]["base"] + layer[f"{bank}_offset"]
    return base + block * layout["page_bytes"] + inner * layout["stride_bytes"], dev, layout["row_bytes"], 1


def _gather(pool, layer, destinations, packets, memory, hot, sequence, ready):
    """Model the publication boundary using staging and byte strings."""
    if ready != (pool["generation"], layer["id"], sequence):
        raise ValueError("stale write")
    # Validate the whole plan before the first read, including matching peer
    # and peer-local row across banks.
    reads = []
    for i, dst in enumerate(destinations):
        location = set()
        for bank, width in WIDTHS.items():
            rva, dev, length, count = packets[bank][i]
            if count != 1 or length != width or not 0 <= dev < len(pool["targets"]):
                raise ValueError("invalid packet")
            target = pool["targets"][dev]
            offset = rva - target[bank]["base"] - layer[f"{bank}_offset"]
            row, remainder = divmod(offset, width)
            if not 0 <= row < pool["rows_per_target"] or remainder:
                raise ValueError("invalid address")
            location.add((dev, row))
            reads.append((bank, dst, target["peer"], rva))
        if len(location) != 1:
            raise ValueError("bank mismatch")
    if any(p != NO_PACKET for bank in WIDTHS for p in packets[bank][len(destinations) :]):
        raise ValueError("dirty tail")
    staged = {}
    for bank, dst, peer, rva in reads:
        data = memory[peer, rva]
        if len(data) != WIDTHS[bank]:
            raise ValueError("incomplete read")
        staged[bank, dst] = data
    hot.update(staged)


@pytest.mark.parametrize("capacity", [4096, 8192])
def test_q1_write_match_translate_and_refill(case, capacity):
    pool, request = case["deinterleave"], case["request"]
    _check_layout(pool)
    rows = pool["rows_per_target"] * len(pool["targets"])

    def page_table(prefix):
        return prefix + list(range(len(prefix), rows // PAGE))

    main = page_table(request["main_page_prefix"])
    index = torch.tensor([page_table(request["index_page_prefix"])], dtype=torch.int32)
    memory = _write_pool(pool, main)
    hot_base = request["hot_region"] * capacity
    hot_pages = torch.arange(hot_base // PAGE, (hot_base + capacity) // PAGE, dtype=torch.int32)[None]
    for layer in pool["layers"]:
        hot = {}
        state = torch.empty((1, 2 * capacity), dtype=torch.int32)
        bound_owner = None
        prefix = request["first_tokens"]
        # The last pool token replaces 1023, which hashes to the same slot at both capacities.
        replaced = (rows - 1) % capacity
        tokens = prefix + [i for i in range(TOPK) if i not in prefix and i != replaced]
        for step, expected_misses in enumerate((TOPK, 1, 0, TOPK)):
            # Reuse the same request ID and hot region for a new lifetime in the last step.
            owner = (request["owner"], request["owner_generation"] + int(step == 3))
            if owner != bound_owner:
                state.fill_(-1)
                bound_owner = owner
            if step == 1:
                tokens[request["replace_position"]] = request["new_token"]
            slots, hits, mapping, counts, candidate = cpu_avsg_match(
                torch.tensor([tokens], dtype=torch.int32), state, index, hot_pages, [0, 1], [rows], PAGE
            )
            count = int(counts[0, 0])
            assert count == expected_misses and int(hits[0]) == TOPK - count
            # A valid-looking dirty tail must not create any extra reads.
            mapping[0, 0, count:] = 0
            kidx, destinations = _bridge(mapping[0, 0], count, candidate[0], hot_base, main, rows, rows)
            packets = {bank: [_packet(pool, layer, bank, k) for k in kidx] for bank in WIDTHS}
            if step == 0:
                assert mapping[0, 0, 0].tolist() == [257, hot_base]
                assert kidx[:5] == [641, 0, 256, 511, 9215]
                assert [item[1] for item in packets["kv"][:5]] == [1, 0, 2, 3, 3]
                assert packets["kv"][0] == (6174147584 + layer["kv_offset"], 1, 1024, 1)
                assert packets["rope"][0] == (9932128384 + layer["rope_offset"], 1, 128, 1)
            ready = pool["generation"], layer["id"], step
            _gather(pool, layer, destinations, packets, memory, hot, step, ready)
            state = candidate
            for token, slot in zip(tokens, slots[0, 0].tolist()):
                for bank in WIDTHS:
                    assert hot[bank, hot_base + slot] == _payload(pool["generation"], layer["id"], bank, token)


@pytest.mark.parametrize(
    ("path", "value", "reason"),
    [
        (("row_space",), "remapped", "unsupported pool"),
        (("targets", 2, "peer"), "peer-3", "invalid targets"),
        (("banks", "kv", "stride_bytes"), 512, "unsupported stride"),
        (("targets", 0, "rope", "access"), "w", "permission"),
        (("targets", 1, "kv", "channel"), "", "channel"),
        (("targets", 3, "rope", "bytes"), 589823, "outside registration"),
        (("layers", 1, "kv_offset"), 0, "aliased layer"),
    ],
)
def test_reject_layout(case, path, value, reason):
    pool = case["deinterleave"]
    entry = pool
    for key in path[:-1]:
        entry = entry[key]
    entry[path[-1]] = value
    with pytest.raises(ValueError, match=reason):
        _check_layout(pool)


@pytest.mark.parametrize("count", [-1, TOPK + 1])
def test_bad_count_never_reads_undefined_outputs(count):
    with pytest.raises(ValueError, match="invalid count"):
        _bridge(None, count, None, 0, None, 0, 0)


def test_short_request_can_address_a_high_physical_page():
    mapping = torch.tensor([[257, 8192]], dtype=torch.int32)
    candidate = torch.tensor([(8 << 24) | 129, -1], dtype=torch.int32)
    kidx, destinations = _bridge(mapping, 1, candidate, 8192, [0, 5], 130, 1024)
    assert kidx[0] == 641 and destinations == [8192]
    with pytest.raises(ValueError, match="invalid token"):
        _bridge(mapping, 1, candidate, 8192, [0, 5], 129, 1024)
    with pytest.raises(ValueError, match="invalid page"):
        _bridge(mapping, 1, candidate, 8192, [0, 8], 130, 1024)


@pytest.mark.parametrize("kidx", [-2, 9216, 9217, 2**63 - 1])
def test_reject_bad_pool_rows(case, kidx):
    pool = case["deinterleave"]
    with pytest.raises(ValueError, match="outside pool"):
        _packet(pool, pool["layers"][0], "kv", kidx)


def test_bad_second_bank_aborts_before_any_read(case):
    pool = case["deinterleave"]
    layer = pool["layers"][0]
    packets = {bank: [_packet(pool, layer, bank, 0)] for bank in WIDTHS}
    packets["rope"][0] = _packet(pool, layer, "rope", PAGE)
    with pytest.raises(ValueError, match="bank mismatch"):
        _gather(pool, layer, [0], packets, None, {}, 0, (pool["generation"], layer["id"], 0))


def test_failed_read_does_not_publish_either_bank(case):
    pool = case["deinterleave"]
    layer = pool["layers"][0]
    packets = {bank: [_packet(pool, layer, bank, 0)] for bank in WIDTHS}
    peer = pool["targets"][0]["peer"]
    memory = {(peer, packets[bank][0][0]): bytes(width) for bank, width in WIDTHS.items()}
    previous = {(bank, 0): b"old" for bank in WIDTHS}
    hot = previous.copy()
    generation = pool["generation"]
    for stale in [(generation - 1, 0, 1), (generation, 1, 1), (generation, 0, 0)]:
        with pytest.raises(ValueError, match="stale write"):
            _gather(pool, layer, [0], packets, memory, hot, 1, stale)
        assert hot == previous
    memory[peer, packets["rope"][0][0]] = b""
    with pytest.raises(ValueError, match="incomplete read"):
        _gather(pool, layer, [0], packets, memory, hot, 1, (generation, layer["id"], 1))
    assert hot == previous
