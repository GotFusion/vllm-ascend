# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU replay of AVSG decode, including both packed state words and the committed MTP boundary."""

import numpy as np
import torch

TOKEN_MASK = 0x00FFFFFF
FINGERPRINT_MASK = 0x007FFFFF
RECORD_SHIFT = 24
LIVE = 8 << RECORD_SHIFT
HASH_MULTIPLIER = 2039
STRIDE_MULTIPLIER = 7
PROBES = 4
SCATTER_GROUP = 32


def _age(state):
    """Decrement the first word's lifetime and clamp both signed high bytes at -2."""
    lifetimes = state >> RECORD_SHIFT
    lifetimes[:, 0] -= 1
    state[:] = (np.maximum(lifetimes, -2) << RECORD_SHIFT) | (state & TOKEN_MASK)


def _probe(tokens, state, *, insert):
    capacity = len(state)
    buckets = (tokens * HASH_MULTIPLIER) & (capacity - 1)
    stride = ((tokens * STRIDE_MULTIPLIER) & (capacity - 2)) + 1
    for attempt in range(PROBES):
        entries = state[buckets, 1]
        slots = entries & (capacity - 1)
        records = state[slots, 0]
        residents = records & TOKEN_MASK
        if insert:
            stored = entries & (TOKEN_MASK ^ (capacity - 1))
            expected = (residents * capacity) & FINGERPRINT_MASK
            found = (records < 0) | (stored != expected)
        else:
            found = (residents == tokens) & (tokens >= 0)
        if attempt + 1 < PROBES:
            buckets = np.where(found, buckets, (buckets + stride) & (capacity - 1))
    return (buckets if insert else slots), found


def _victims(state, count):
    vacant = np.flatnonzero((state[:, 0] & TOKEN_MASK) == TOKEN_MASK)
    if len(vacant) >= count:
        return vacant[:count]
    while True:
        expired = np.flatnonzero(state[:, 0] < 0)
        if len(expired) >= count:
            return expired[:count]
        _age(state)


def _scatter_buckets(table, buckets, entries):
    # Tested on Ascend 950DT with CANN 9.3. The Scatter API specifies no winner
    # for repeated offsets. This build favors the latest 32-element group and
    # the earliest lane of that group. Positions are in the compacted write list.
    group, lane = np.divmod(np.arange(len(buckets)), SCATTER_GROUP)
    priority = group * SCATTER_GROUP + (SCATTER_GROUP - 1 - lane)
    winner = np.full(table.shape, -1, dtype=priority.dtype)
    np.maximum.at(winner, buckets, priority)
    chosen = priority == winner[buckets]
    table[buckets[chosen]] = entries[chosen]


def _match_request(tokens, state, length, first_uncommitted, cold, hot, page_size, slots, mapping, counts):
    capacity = len(state)
    _age(state)
    # Protect all rows against eviction before the first request-local allocation.
    for row in tokens:
        resident, hit = _probe(row, state, insert=False)
        state[resident[hit], 0] = LIVE | row[hit]

    hits = 0
    for t, row in enumerate(tokens):
        resident, hit = _probe(row, state, insert=False)
        hits += int(hit.sum())
        slots[t, hit] = resident[hit]
        missing = (row >= 0) & ~hit
        miss_ids = row[missing]
        count = len(miss_ids)
        counts[t] = count
        if count == 0:
            continue
        allocated = miss_ids if length <= capacity else _victims(state, count)
        # Probe every missing token against the same pre-insertion table.
        buckets, writable = _probe(miss_ids, state, insert=True)
        slots[t, missing] = allocated
        state[allocated, 0] = LIVE | miss_ids
        entries = ((miss_ids[writable] * capacity) & FINGERPRINT_MASK) | allocated[writable]
        _scatter_buckets(state[:, 1], buckets[writable], entries)
        mapping[t, :count, 0] = cold[miss_ids // page_size] * page_size + miss_ids % page_size
        mapping[t, :count, 1] = hot[allocated // page_size] * page_size + allocated % page_size

    resident = state[:, 0] & TOKEN_MASK
    uncommitted = (resident != TOKEN_MASK) & (resident >= first_uncommitted)
    state[uncommitted, 0] = TOKEN_MASK
    return hits


def cpu_avsg_match(
    indices,
    status,
    full_pages,
    hot_pages,
    cu_seqlens_q,
    key_lengths,
    page_size,
    *,
    used_q=None,
    cmp_ratio=1,
    residual=None,
):
    """Replay one step on CPU; return slots, hits, mapping, counts and a new persistent status tensor."""
    rows = indices.numpy().reshape(len(indices), -1)
    batch = len(status)
    state = status.numpy().copy().reshape(batch, -1, 2)
    slots = np.full(rows.shape, -1, dtype=np.int32)
    mapping = np.full((*rows.shape, 2), -1, dtype=np.int32)
    counts = np.zeros(len(rows), dtype=np.int32)
    hits = np.zeros(batch, dtype=np.int32)
    bounds = np.asarray(cu_seqlens_q)
    for b in range(batch):
        active = int(bounds[b + 1] - bounds[b] if used_q is None else used_q[b])
        length = int(key_lengths[b])
        if active == 0 or length == 0:
            continue
        span = slice(bounds[b], bounds[b] + active)
        # Token IDs and physical copy rows use compressed units; causal rollback is specified in original tokens.
        physical_length = length * cmp_ratio + (0 if residual is None else int(residual[b]))
        first_uncommitted = min(length, max(0, (physical_length - active + 1) // cmp_ratio))
        hits[b] = _match_request(
            rows[span],
            state[b],
            length,
            first_uncommitted,
            full_pages[b].numpy(),
            hot_pages[b].numpy(),
            page_size,
            slots[span],
            mapping[span],
            counts[span],
        )
    outputs = slots[:, None], hits, mapping[:, None], counts[:, None], state.reshape(batch, -1)
    return tuple(torch.from_numpy(value) for value in outputs)


def assert_step_states(fused, cpu, original, before, verified_steps, topk):
    """On the first differing word, show all sources and how many prior steps fully matched."""

    def describe(error):
        sources = {"cpu": cpu, "fused": fused}
        if original is not None:
            sources["original"] = original
        if any(value.shape != cpu.shape for value in sources.values()):
            return error
        diffs = {name: value != cpu for name, value in sources.items() if name != "cpu"}
        different = torch.stack(tuple(diffs.values())).any(dim=0)
        where = different.nonzero()
        if not len(where):
            return error
        request, offset = where[0].tolist()
        slot, word = divmod(offset, 2)
        values = {"before": before, **sources}
        at_slot = " ".join(
            f"{name}={int(value[request, offset])} (0x{int(value[request, offset]) & 0xFFFFFFFF:08x})"
            for name, value in values.items()
        )
        counts = ", ".join(f"{name} vs cpu={int(diff.sum())}" for name, diff in diffs.items())
        if original is not None:
            counts += f", fused vs original={int((fused != original).sum())}"
        return (
            f"AVSG step {verified_steps + 1} ({verified_steps} prior steps verified), topk={topk}, "
            f"first difference at request={request} slot={slot} word={word}: {at_slot}; "
            f"differing words: {counts}\n{error}"
        )

    torch.testing.assert_close(fused, cpu, msg=describe)
    if original is not None:
        torch.testing.assert_close(original, cpu, msg=describe)
