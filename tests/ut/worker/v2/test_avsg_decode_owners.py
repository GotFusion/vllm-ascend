# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import numpy as np
import pytest

from vllm_ascend.worker.v2.model_states.avsg import AvsgDecodeOwners


def batch(ids, positions, scheduled=None, prefilling=None):
    n = len(ids)
    scheduled = np.ones(n, dtype=np.int32) if scheduled is None else np.asarray(scheduled)
    return SimpleNamespace(
        req_ids=ids,
        num_reqs=n,
        num_tokens=int(scheduled.sum()),
        num_scheduled_tokens=scheduled,
        num_computed_tokens_np=np.asarray(positions),
        num_computed_prefill_tokens_np=np.zeros(n, dtype=np.int32),
        prefill_len_np=np.zeros(n, dtype=np.int32),
        is_prefilling_np=np.zeros(n, dtype=bool) if prefilling is None else np.asarray(prefilling),
    )


def test_decode_owner_tracks_request_across_reorder_rollback_and_id_reuse():
    owners = AvsgDecodeOwners()
    a, b = owners.prepare(batch(["a", "b"], [101, 80]), eager=True, dummy=False)
    assert a != b
    assert owners.prepare(batch(["b", "a"], [81, 102]), eager=True, dummy=False) == (b, a)
    rolled_back, b2 = owners.prepare(batch(["a", "b"], [100, 82]), eager=True, dummy=False)
    assert rolled_back > max(a, b) and b2 == b
    owners.remove_request("a")
    (replacement,) = owners.prepare(batch(["a"], [101]), eager=True, dummy=False)
    assert replacement > rolled_back


@pytest.mark.parametrize("prompt_chunk", [1, 64])
def test_mixed_prefill_preserves_only_the_continuing_decode_request(prompt_chunk):
    owners = AvsgDecodeOwners()
    a, b = owners.prepare(batch(["a", "b"], [90, 100]), eager=True, dummy=False)
    owners.remove_request("a")
    mixed = batch(["b", "c"], [101, 0], [1, prompt_chunk], [False, True])
    assert owners.prepare(mixed, eager=True, dummy=False) is None
    continued, c = owners.prepare(batch(["b", "c"], [102, prompt_chunk]), eager=True, dummy=False)
    assert continued == b and c not in (a, b)


def test_rewound_decode_request_in_mixed_batch_starts_a_new_generation():
    owners = AvsgDecodeOwners()
    (original,) = owners.prepare(batch(["b"], [100]), eager=True, dummy=False)
    mixed = batch(["c", "b"], [0, 88], [10, 1], [True, False])
    assert owners.prepare(mixed, eager=True, dummy=False) is None
    (resumed,) = owners.prepare(batch(["b"], [89]), eager=True, dummy=False)
    assert resumed != original


@pytest.mark.parametrize(
    ("scheduled", "prefilling", "eager"),
    [
        ([2, 0], [False, False], True),
        ([1, 2], [False, False], True),
        ([1, 1], [False, False], False),
    ],
)
def test_incompatible_real_batch_expires_its_hot_state(scheduled, prefilling, eager):
    owners = AvsgDecodeOwners()
    previous = owners.prepare(batch(["a", "b"], [1, 3]), eager=True, dummy=False)
    assert owners.prepare(batch(["a", "b"], [2, 4], scheduled, prefilling), eager=eager, dummy=False) is None
    current = owners.prepare(batch(["a", "b"], [2, 4]), eager=True, dummy=False)
    assert min(current) > max(previous)


def test_dummy_preserves_live_owner_and_failed_forward_requires_new_owner():
    owners = AvsgDecodeOwners()
    initial = owners.prepare(batch(["a"], [11]), eager=True, dummy=False)
    assert owners.prepare(batch(["a"], [0]), eager=False, dummy=True) is None
    assert owners.prepare(batch(["a"], [12]), eager=True, dummy=False) == initial
    owners.invalidate()
    assert owners.prepare(batch(["a"], [13]), eager=True, dummy=False) != initial


def test_pd_prompt_tail_classified_as_decode_for_dispatch_is_still_prefill():
    owners = AvsgDecodeOwners()
    old = owners.prepare(batch(["decode", "pd-prompt-tail"], [31, 62]), eager=True, dummy=False)
    prompt_tail = batch(["decode", "pd-prompt-tail"], [32, 63])
    prompt_tail.prefill_len_np[:] = [16, 64]
    prompt_tail.num_computed_prefill_tokens_np[:] = [16, 63]
    assert owners.prepare(prompt_tail, eager=True, dummy=False) is None
    current = owners.prepare(batch(["decode", "pd-prompt-tail"], [33, 64]), eager=True, dummy=False)
    assert current[0] == old[0] and current[1] != old[1]


@pytest.mark.parametrize("size", [0, 129])
def test_decode_batch_outside_kernel_bounds(size):
    owners = AvsgDecodeOwners()
    assert owners.prepare(batch([str(row) for row in range(size)], [1] * size), eager=True, dummy=False) is None
