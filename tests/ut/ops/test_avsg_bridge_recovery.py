# SPDX-License-Identifier: Apache-2.0
"""Exercise consecutive Q1 steps on one allocation. The cross-repository replay uses the same trace."""

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import pytest
import torch

from tests.ut.ops import test_avsg_kidx_bridge as harness

K = harness.K
TILE = 320
OWNERS = (("a", 3), ("b", 4))


class Snapshot(NamedTuple):
    label: str
    error: int
    src: list[int]
    dst: list[int]


def read_manifest():
    return json.loads(Path(__file__).with_name("avsg_deinterleave_v1.json").read_text())


@pytest.fixture(scope="module")
def api():
    return harness.load_bridge()


@pytest.fixture(scope="module")
def launch(tmp_path_factory):
    return harness.compile_bridge(tmp_path_factory.mktemp("avsg_recovery"))


def replay(api, launch, capacity, mapped):
    """Follow every injected failure immediately with a fresh, valid step, without resetting out."""
    manifest = read_manifest()
    calls = 0

    def dispatch(*args):
        nonlocal calls
        calls += 1
        if label != "skipped":
            launch(*args)

    bridge = api.prepare_bridge(manifest, batch=2, capacity=capacity, device="cpu", launch=dispatch, tile=TILE)
    pointers = tuple(t.data_ptr() for t in bridge.out)
    errors = {
        "negative": (3, K),
        "overflow": (3, K),
        "duplicate": (3, K + 1),
        "bad-dst": (3, K),
        "owner-hit": (3, K),
        "overlapping-owners": (3, K),
        "missing-page": (4, K),
        "past-end": (4, K),
        "old-pool": (5, -1),
        "old-owner": (5, -1),
        "old-ready": (5, -1),
        "repeated-step": (5, -1),
        "skipped": (5, -1),
    }
    if not mapped:
        errors["empty-slot"] = (4, K)
    labels = ["initial", "all-hit", "mixed"]
    for fault in errors:
        labels.extend((fault, "recovery"))

    for seq, label in enumerate(labels, 1):
        args = harness.make_inputs(capacity=capacity)
        mapping, counts = args["mapping"], args["counts"]
        # Alternate pages so that accepting pre-failure output cannot pass a recovery.
        page = 5 + (seq // 2) % 2
        source = page * harness.PAGE + 1
        args["main_table"][0, 1] = page
        if mapped:
            mapping[0, 0, 0, 0] = source
            mapping[1, 0, 0, 0] = 0
        current = api.StepTag(bridge.pool, 1, seq, OWNERS)
        regions = torch.tensor([2, 0], dtype=torch.int32)
        ready = current
        if label in ("all-hit", "skipped", "owner-hit"):
            counts.zero_()
            mapping.fill_(-123)
            if label == "owner-hit":
                regions[1] = 1  # Contiguous and in range, but bound to another request.
        elif label == "mixed":
            counts[0] = 0
            mapping[0].fill_(-123)
        elif label in ("negative", "overflow"):
            counts[1] = -1 if label == "negative" else K + 1
        elif label == "duplicate":
            counts[1] = 2
            mapping[1, 0, 1] = mapping[1, 0, 0]
        elif label == "bad-dst":
            mapping[1, 0, 0, 1] = capacity
        elif label == "overlapping-owners":
            args["hot_table"][1].copy_(args["hot_table"][0])
            regions[1] = 2
        elif label in ("missing-page", "past-end"):
            bad = -1 if label == "missing-page" else bridge.pool.rows
            if mapped:
                mapping[1, 0, 0, 0] = bad
            else:
                args["main_table"][1, 0] = bad // harness.PAGE
        elif label == "empty-slot":
            args["candidate"][1, 0] = -1
        elif label == "old-pool":
            pool = deepcopy(manifest["deinterleave"])
            pool["generation"] -= 1
            current = ready = replace(current, pool=api.PoolBinding.bind(pool))
        elif label == "old-owner":
            ready = replace(current, owners=(("a", 2), OWNERS[1]))
        elif label == "old-ready":
            ready = replace(current, sequence=seq - 1)
        elif label == "repeated-step":
            current = ready = replace(current, sequence=seq - 1)

        step = api.BridgeStep(current, ready, regions)
        before = calls
        if mapped:
            out = bridge.from_main(mapping, counts, args["hot_table"], step=step)
        else:
            out = bridge.from_indexer(**args, step=step)
        error, first = errors.get(label, (0, -1))
        assert calls - before == int(error != 5 or label == "skipped"), label
        assert (int(out.error[0]), int(out.first_i[0])) == (error, first), label
        assert out is bridge.out and tuple(t.data_ptr() for t in out) == pointers
        expected_src = [-1] * bridge.padded
        expected_dst = [-1] * bridge.padded
        if not error and label != "all-hit":
            if label != "mixed":
                expected_src[0], expected_dst[0] = source, 2 * capacity + 7
            expected_src[K], expected_dst[K] = 0, 0
        src, dst = out.src_kidx.tolist(), out.dst.tolist()
        assert src == expected_src and dst == expected_dst, label
        yield Snapshot(label, error, src, dst)


@pytest.mark.parametrize("capacity", [4096, 8192])
@pytest.mark.parametrize("mapped", [False, True], ids=["indexer", "main"])
def test_recovery(api, launch, capacity, mapped):
    trace = list(replay(api, launch, capacity, mapped))
    assert len(trace) == (29 if mapped else 31)
    for i, failed in enumerate(trace):
        if failed.error:
            assert trace[i + 1].label == "recovery" and not trace[i + 1].error


@pytest.mark.parametrize("bank", ["kv", "rope"])
def test_layer_exceeds_registered_range_by_one_byte(api, bank):
    pool = read_manifest()["deinterleave"]
    pool["layers"][1][f"{bank}_offset"] += 1
    with pytest.raises(ValueError, match="outside registration"):
        api.PoolBinding.bind(pool)


@pytest.mark.parametrize("change", ["pool_id", "order", "channel", "base", "layer", "no-ready"])
def test_reject_changed_binding_and_recover(api, launch, change):
    manifest = read_manifest()
    bridge = api.prepare_bridge(manifest, batch=2, capacity=4096, device="cpu", launch=launch)
    pool = manifest["deinterleave"]
    # Mutating the original object must not mutate the identity frozen at binding time.
    if change == "pool_id":
        pool["pool_id"] = "different"
    elif change == "order":
        pool["targets"].reverse()
    elif change == "channel":
        pool["targets"][0]["kv"]["channel"] = "replacement"
    elif change == "base":
        pool["targets"][0]["kv"]["base"] = 1 << 45
    tag = api.StepTag(api.PoolBinding.bind(pool), 1, 9, OWNERS)
    ready = replace(tag, layer=0) if change == "layer" else tag
    regions = torch.tensor([2, 0], dtype=torch.int32)
    step = api.BridgeStep(tag, None if change == "no-ready" else ready, regions)
    args = harness.make_inputs()
    out = bridge.from_indexer(**args, step=step)
    assert int(out.error[0]) == 5 and (out.src_kidx == -1).all() and (out.dst == -1).all()
    current = api.StepTag(bridge.pool, 1, 10, OWNERS)
    out = bridge.from_indexer(**args, step=api.BridgeStep(current, current, regions))
    assert int(out.error[0]) == 0 and out.src_kidx[::K].tolist() == [641, 0]


@pytest.mark.parametrize("owners", [(), (("a", 0),), (("a", 1), ("a", 2)), (("", 1),), (("a", True),)])
def test_invalid_owner_binding(api, owners):
    with pytest.raises(ValueError, match="owner"):
        api.StepTag(api.PoolBinding.bind(read_manifest()["deinterleave"]), 1, 9, owners)


def test_reject_unregistered_layer(api):
    with pytest.raises(ValueError, match="layer"):
        api.StepTag(api.PoolBinding.bind(read_manifest()["deinterleave"]), 2, 9, OWNERS)


def test_launcher_raises_after_write(api, launch):
    def fail_once(*args):
        launch(*args)
        if fail:
            raise RuntimeError("submission failed")

    bridge = api.prepare_bridge(read_manifest(), batch=2, capacity=4096, device="cpu", launch=fail_once)
    args = harness.make_inputs()
    fail = True
    with pytest.raises(RuntimeError, match="submission failed"):
        bridge.from_indexer(**args)
    out = bridge.out
    assert int(out.error[0]) == 5 and (out.src_kidx == -1).all() and (out.dst == -1).all()
    fail = False
    assert bridge.from_indexer(**args) is out
    assert int(out.error[0]) == 0 and out.src_kidx[::K].tolist() == [641, 0]


@pytest.mark.parametrize("capacity", [4096, 8192])
def test_retry_miss_from_committed_status(api, launch, capacity):
    """Model publication with the original Match reference and a private candidate."""
    bridge = api.prepare_bridge(read_manifest(), batch=1, capacity=capacity, device="cpu", launch=launch, tile=TILE)
    committed = torch.full((1, 2 * capacity), -1, dtype=torch.int32)
    tokens = torch.arange(K, dtype=torch.int32)[None]
    pages = torch.arange(4096 // harness.PAGE, dtype=torch.int32)[None]
    hot = torch.arange(capacity // harness.PAGE, dtype=torch.int32)[None]
    regions = torch.tensor([0], dtype=torch.int32)
    lengths = torch.tensor([4096], dtype=torch.int32)
    for seq, misses in enumerate((K, 0, 1, 1, 0)):
        if seq == 2:
            tokens[0, 17] = 3000
        _, hits, mapping, counts, candidate = harness.reference.cpu_avsg_match(
            tokens, committed, pages, hot, [0, 1], lengths, harness.PAGE
        )
        assert int(counts[0, 0]) == misses and int(hits[0]) == K - misses
        main = pages.clone()
        if seq == 2:
            main[0, 3000 // harness.PAGE] = -1
        tag = api.StepTag(bridge.pool, 0, seq, OWNERS[:1])
        result = bridge.from_indexer(
            mapping,
            counts,
            hot,
            candidate=candidate,
            main_table=main,
            seqused_k=lengths,
            step=api.BridgeStep(tag, tag, regions),
        )
        if seq == 2:
            assert int(result.error[0]) == 4 and (result.src_kidx == -1).all()
            assert not torch.equal(candidate, committed)
            continue  # Discard the failing candidate. The next step must still miss token 3000.
        assert result.error.tolist() == [0] and result.first_i.tolist() == [-1]
        assert (result.src_kidx[misses:] == -1).all() and (result.dst[misses:] == -1).all()
        if seq == 3:
            assert int(result.src_kidx[0]) == 3000 and int(result.dst[0]) == 3000
        committed.copy_(candidate)


def test_guarded_bucket_cannot_drop_step(api, launch):
    bridge = api.prepare_bridge(read_manifest(), batch=2, capacity=4096, device="cpu", launch=launch)
    args = harness.make_inputs()
    tag = api.StepTag(bridge.pool, 0, 1, OWNERS)
    regions = torch.tensor([2, 0], dtype=torch.int32)
    assert bridge.out.error.tolist() == [5]
    bridge.from_indexer(**args, step=api.BridgeStep(tag, tag, regions))
    assert bridge.out.error.tolist() == [0]
    with pytest.raises(ValueError, match="missing live bridge step"):
        bridge.from_indexer(**args)
    assert bridge.out.error.tolist() == [5] and (bridge.out.src_kidx == -1).all()


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_region_tensor_contract(api, launch, device):
    bridge = api.prepare_bridge(read_manifest(), batch=2, capacity=4096, device=device, launch=launch)
    args = harness.make_inputs(device)
    tag = api.StepTag(bridge.pool, 0, 1, OWNERS)
    with pytest.raises(ValueError, match="hot_regions"):
        bridge.from_indexer(**args, step=api.BridgeStep(tag, tag, torch.zeros(2, device=device)))
    with pytest.raises(ValueError, match="overlap"):
        bridge.from_indexer(**args, step=api.BridgeStep(tag, tag, bridge.out.dst[:2]))
