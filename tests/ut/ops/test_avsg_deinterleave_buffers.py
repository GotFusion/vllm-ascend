# SPDX-License-Identifier: Apache-2.0
"""CPU lifetime checks without HIXL headers. The cross-repo replay uses the real metadata builder."""

import importlib.util
import sys
import weakref
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tests.ut.ops import test_avsg_kidx_bridge as harness
from tests.ut.ops.test_avsg_bridge_recovery import OWNERS, read_manifest

CONTEXT = 0x1234
STREAM = 0x100004000
HEADER = 69632


def load_buffers():
    directory = harness.ROOT / "vllm_ascend/attention"
    spec = importlib.util.spec_from_file_location(
        "avsg_buffers_ut", directory / "avsg_deinterleave_buffers.py", submodule_search_locations=[str(directory)]
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {spec.name: module}):
        spec.loader.exec_module(module)
        return module, sys.modules[f"{spec.name}.avsg_deinterleave"]


@pytest.fixture(scope="module")
def api():
    return load_buffers()


@pytest.fixture(scope="module")
def launch(tmp_path_factory):
    return harness.compile_bridge(tmp_path_factory.mktemp("resident"))


@pytest.fixture
def key(api):
    return api[0].Bucket(1, 2, 4096, 1, STREAM, tile=320)


def step(api, pool, key, seq):
    tag = api[1].StepTag(pool.binding, key.layer, seq, OWNERS)
    return api[1].BridgeStep(tag, tag, torch.tensor([2, 0], dtype=torch.int32))


def acquire(api, pool, key, seq):
    return pool.acquire(key, step(api, pool, key, seq), context=CONTEXT)


def finish(pool, ticket):
    pool.complete(ticket, "kv")
    pool.complete(ticket, "rope")
    pool.release(ticket)


@pytest.fixture
def fake_metadata(api, monkeypatch):
    buffers = api[0]

    class FakeMetadata:
        def __init__(self, path):
            self.calls = 0

        def build(self, layout, layer, name, stream, bridge, lengths):
            self.calls += 1
            aux = torch.zeros(HEADER + 32 * bridge.padded, dtype=torch.uint8)
            views = aux[HEADER:].view(torch.int64).view(4, bridge.padded)
            return buffers.BankBuffers(aux, torch.zeros_like(lengths), *views, (stream, 0, 0, 0))

    monkeypatch.setattr(buffers, "KidxMetadata", FakeMetadata)


@pytest.fixture
def pool(api, launch, fake_metadata):
    return api[0].ResidentPool(read_manifest(), device="cpu", context=CONTEXT, launch=launch, metadata_library=None)


@pytest.fixture
def checked_pool(api, launch, fake_metadata):
    return api[0].ResidentPool(
        read_manifest(),
        device="cpu",
        context=CONTEXT,
        launch=launch,
        metadata_library=None,
        translate_and_check=lambda *_: None,
    )


def test_disabled_or_empty(api, key):
    with patch.object(api[0], "KidxMetadata") as loader, patch.object(torch, "empty") as allocate:
        for manifest, batch in (({}, 2), (read_manifest(), 0)):
            pool = api[0].ResidentPool(manifest, device="cpu", context=CONTEXT, launch=None, metadata_library=None)
            assert not pool.reserve(replace(key, batch=batch))
            assert pool.close()
        loader.assert_not_called()
        allocate.assert_not_called()


@pytest.mark.parametrize("first", ["kv", "rope"])
def test_final_consumer_before_reuse(api, pool, key, first):
    assert pool.reserve(key)
    ticket = acquire(api, pool, key, 1)
    with pytest.raises(ValueError):
        pool.complete(ticket, first)
    slot = pool.run_bridge(ticket, mapped=False, **harness.make_inputs())
    layout = slot.layout()
    assert slot.reset_block is None
    assert slot.bridge.padded == 4160
    assert slot.bridge.out.src_kidx[0] == 641 and slot.bridge.out.src_kidx[harness.K] == 0
    for bank in (slot.kv, slot.rope):
        bank.cnt.fill_(1)
        bank.local.fill_(42)
    for value in slot.state:
        value.fill_(1)
    pool.complete(ticket, first)
    assert pool.reserve(key)
    with pytest.raises(RuntimeError, match="in flight"):
        acquire(api, pool, key, 2)
    with pytest.raises(RuntimeError, match="already started"):
        pool.run_bridge(ticket, mapped=False, **harness.make_inputs())
    with pytest.raises(ValueError):
        pool.complete(ticket, first)
    with pytest.raises(RuntimeError, match="safe"):
        pool.release(ticket)
    assert slot.kv.cnt.all() and slot.rope.local.eq(42).all()
    pool.complete(ticket, "rope" if first == "kv" else "kv")
    with pytest.raises(RuntimeError):
        acquire(api, pool, key, 2)  # Both done, batch result still in use.
    pool.release(ticket)
    fresh = acquire(api, pool, key, 2)
    for stale in (ticket, replace(fresh)):
        with pytest.raises(ValueError, match="stale"):
            pool.complete(stale, first)
    inputs = harness.make_inputs()
    inputs["counts"].zero_()
    with patch.object(torch, "empty", side_effect=AssertionError("reallocated during reuse")):
        assert pool.run_bridge(fresh, mapped=False, **inputs) is slot
    assert pool._metadata.calls == 2 and slot.layout() == layout
    assert slot.bridge.out.error == 0
    assert slot.bridge.out.src_kidx.eq(-1).all() and slot.bridge.out.dst.eq(-1).all()
    assert [int(x[0]) for x in slot.state] == [0, 0, -1, 0]
    for bank in (slot.kv, slot.rope):
        assert not bank.cnt.any() and not bank.local.any()
    finish(pool, fresh)
    assert pool.close()


@pytest.mark.parametrize(
    "change",
    [
        dict(stream=STREAM + 1),
        dict(lane=1),
        dict(quant_mode=3),
        dict(quant_mode=5),
        dict(capacity=8192),
        dict(layer=0),
        dict(tile=256),
    ],
)
def test_separate_storage_and_layer_sequence(api, pool, key, change):
    other = replace(key, **change)
    pool.reserve(key)
    pool.reserve(other)
    first = acquire(api, pool, key, 1)
    a = pool.run_bridge(first, mapped=False, **harness.make_inputs())
    a.kv.cnt.fill_(17)
    if other.layer == key.layer:
        with pytest.raises(ValueError, match="sequence"):
            acquire(api, pool, other, 1)
    second = acquire(api, pool, other, 1 if other.layer != key.layer else 2)
    b = pool.run_bridge(second, mapped=False, **harness.make_inputs(capacity=other.capacity))
    assert {t.data_ptr() for t in a.allocations()}.isdisjoint(t.data_ptr() for t in b.allocations())
    assert a.kv.cnt.eq(17).all()
    finish(pool, second)
    with pytest.raises(RuntimeError):
        acquire(api, pool, key, 3)
    finish(pool, first)
    assert pool.close()


@pytest.mark.parametrize("reason", ["no-submit", "partial", "timeout", "exception"])
def test_quarantine_preserves_first_failure(api, pool, key, reason):
    pool.reserve(key)
    ticket = acquire(api, pool, key, 1)
    if reason == "exception":
        with pytest.raises(ValueError, match="counts"):
            pool.run_bridge(ticket, mapped=False, **{**harness.make_inputs(), "counts": torch.zeros(1)})
    else:
        if reason != "no-submit":
            buf = pool.run_bridge(ticket, mapped=False, **harness.make_inputs())
            buf.state.error.fill_(8)
            buf.state.first_i.fill_(77)
            if reason == "partial":
                pool.complete(ticket, "kv")
        pool.quarantine(ticket)
    with pytest.raises(ValueError):
        pool.complete(ticket, "rope")
    with pytest.raises(RuntimeError):
        pool.release(ticket)
    with pytest.raises(RuntimeError):
        acquire(api, pool, key, 2)
    if reason in ("timeout", "partial"):
        assert buf.state.error == 8 and buf.state.first_i == 77 and buf.state.publish == 0
    pool.drained(ticket)
    with pytest.raises(ValueError, match="sequence"):
        acquire(api, pool, key, 1)
    new = acquire(api, pool, key, 2)
    with pytest.raises(ValueError, match="stale"):
        pool.drained(ticket)
    with pytest.raises(RuntimeError):
        pool.drained(new)
    result = pool.run_bridge(new, mapped=False, **harness.make_inputs())
    assert result.state.error == 0 and result.state.first_i == -1
    finish(pool, new)
    assert pool.close()


def test_retirement(api, pool, key):
    pool.reserve(key)
    other = replace(key, lane=1)
    pool.reserve(other)
    first = acquire(api, pool, key, 1)
    pool.run_bridge(first, mapped=False, **harness.make_inputs())
    second = acquire(api, pool, other, 2)
    assert not pool.close()
    with pytest.raises(RuntimeError, match="retiring"):
        pool.run_bridge(second, mapped=False, **harness.make_inputs())
    pool.quarantine(second)
    finish(pool, first)
    assert not pool.close()
    pool.drained(second)
    assert pool.close() and pool.close()
    with pytest.raises(RuntimeError, match="retiring"):
        pool.reserve(key)
    with pytest.raises(RuntimeError, match="retiring"):
        acquire(api, pool, key, 3)
    with pytest.raises(ValueError, match="stale"):
        pool.release(first)


@pytest.mark.parametrize("wrong_device", [False, True])
def test_reject_wrong_stream_before_initialization(api, pool, key, wrong_device):
    current = SimpleNamespace(
        device=torch.device("meta" if wrong_device else "cpu"),
        npu_stream=key.stream if wrong_device else key.stream + 1,
    )
    with (
        patch.object(pool, "_current_stream", return_value=current),
        patch.object(api[0], "prepare_bridge") as prepare,
        pytest.raises(ValueError, match="device and stream"),
    ):
        pool.reserve(key)
    prepare.assert_not_called()
    assert pool.close()


@pytest.mark.parametrize("wrong_device", [False, True])
def test_reject_stream_switch_before_reset(api, pool, key, wrong_device):
    owner = SimpleNamespace(device=torch.device("cpu"), npu_stream=key.stream, stream_id=7)
    with patch.object(pool, "_current_stream", return_value=owner):
        pool.reserve(key)
        # Subsequent steps can read the logical id, but must not query the raw handle.
        del owner.npu_stream
        first = acquire(api, pool, key, 1)
        buffers = pool.run_bridge(first, mapped=False, **harness.make_inputs())
        finish(pool, first)
        buffers.kv.cnt.fill_(1)
        buffers.state.error.fill_(8)
        ticket = acquire(api, pool, key, 2)
        other = SimpleNamespace(
            device=torch.device("meta") if wrong_device else owner.device,
            stream_id=owner.stream_id if wrong_device else owner.stream_id + 1,
        )
        with (
            patch.object(pool, "_current_stream", return_value=other),
            pytest.raises(RuntimeError, match="device or stream"),
        ):
            pool.run_bridge(ticket, mapped=False, **harness.make_inputs())
        assert buffers.kv.cnt.eq(1).all() and buffers.state.error == 8
        with pytest.raises(RuntimeError, match="safe"):
            pool.release(ticket)
        pool.drained(ticket)
        recovered = acquire(api, pool, key, 3)
        pool.run_bridge(recovered, mapped=False, **harness.make_inputs())
        assert not buffers.kv.cnt.any() and buffers.state.error == 0
        finish(pool, recovered)
    assert pool.close()


def test_binding_and_context(api, pool, key):
    pool.reserve(key)
    current = step(api, pool, key, 1)
    with pytest.raises(ValueError, match="context"):
        pool.acquire(key, current, context=CONTEXT + 1)
    pool_layout = read_manifest()["deinterleave"]
    pool_layout["generation"] += 1
    stale = replace(current.current, pool=api[0].PoolBinding.bind(pool_layout))
    for tag in (stale, replace(current.current, layer=0), replace(current.current, owners=OWNERS[:1])):
        with pytest.raises(ValueError, match="stale"):
            pool.acquire(key, current._replace(current=tag, ready=tag), context=CONTEXT)
    with pytest.raises(ValueError, match="stale"):
        pool.acquire(key, current._replace(ready=None), context=CONTEXT)
    ticket = acquire(api, pool, key, 1)
    pool.quarantine(ticket)
    pool.drained(ticket)
    assert pool.close()


@pytest.mark.parametrize(
    "change",
    [
        dict(stream=0),
        dict(stream=2**64),
        dict(layer=True),
        dict(quant_mode=2),
        dict(batch=2.0),
        dict(tile=False),
        dict(lane=-1),
    ],
)
def test_invalid_key(key, change):
    with pytest.raises(ValueError):
        replace(key, **change)


@pytest.mark.parametrize("other_lane", [False, True])
@pytest.mark.parametrize("padding", [False, True])
def test_no_input_alias_before_reset(api, pool, checked_pool, key, other_lane, padding):
    if padding:
        pool = checked_pool
    pool.reserve(key)
    first = acquire(api, pool, key, 1)
    buffers = pool.run_bridge(first, mapped=False, **harness.make_inputs())
    buffers.kv.cnt.fill_(1)
    if other_lane:
        target = replace(key, lane=1)
        pool.reserve(target)
    else:
        finish(pool, first)
        target = key
    second = acquire(api, pool, target, 2)
    args = harness.make_inputs()
    if padding:
        # Separate storage covering only padding, so overlap with the live views cannot catch it.
        block = buffers.reset_block
        block.fill_(17)
        args["counts"] = torch.frombuffer(block.numpy(), dtype=torch.int32, offset=4, count=2).view(2, 1)
    else:
        args["counts"] = buffers.kv.cnt.view(torch.int32)[:2].view(2, 1)
    with pytest.raises(ValueError, match="aliases"):
        pool.run_bridge(second, mapped=False, **args)
    assert buffers.kv.cnt.eq(1).all()
    if padding:
        assert block.eq(17).all()
    pool.drained(second)
    if other_lane:
        finish(pool, first)
    assert pool.close()


@pytest.mark.parametrize("field", ["src_kidx", "phase", "error", "publish", "partials"])
def test_changed_address_retires_pool(api, pool, checked_pool, key, field):
    if field != "src_kidx":
        pool = checked_pool
    pool.reserve(key)
    first = acquire(api, pool, key, 1)
    buffers = pool.run_bridge(first, mapped=False, **harness.make_inputs())
    finish(pool, first)
    if field == "src_kidx":
        view = buffers.bridge.out.src_kidx
    else:
        buffers.reset_block.fill_(17)
        view = buffers.partials if field == "partials" else getattr(buffers.state, field)
    view.set_(torch.empty_like(view))
    second = acquire(api, pool, key, 2)
    with pytest.raises(RuntimeError, match="storage changed"):
        pool.run_bridge(second, mapped=False, **harness.make_inputs())
    if field != "src_kidx":
        assert buffers.reset_block.eq(17).all()
    pool.drained(second)
    with pytest.raises(RuntimeError, match="retiring"):
        pool.reserve(key)
    assert pool.close()


@pytest.mark.parametrize("cross_slot", [False, True])
def test_reject_aliased_banks_before_install(api, pool, key, cross_slot):
    pool.reserve(key)
    first = acquire(api, pool, key, 1)
    live = pool.run_bridge(first, mapped=False, **harness.make_inputs())
    target = replace(key, lane=1)
    build = pool._metadata.build
    same_local = live.kv.local if cross_slot else torch.zeros_like(live.kv.local)

    def alias(*args):
        return build(*args)._replace(local=same_local)

    with patch.object(pool._metadata, "build", side_effect=alias), pytest.raises(ValueError, match="overlapping"):
        pool.reserve(target)
    with pytest.raises(RuntimeError, match="not reserved"):
        acquire(api, pool, target, 2)
    assert pool.reserve(target)
    finish(pool, first)
    assert pool.close()


@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("failure", [False, True])
def test_inputs_survive_until_release_or_drain(api, pool, key, mapped, failure):
    pool.reserve(key)
    ticket = acquire(api, pool, key, 1)
    inputs = harness.make_inputs()
    if mapped:
        inputs = {name: inputs[name] for name in ("mapping", "counts", "hot_table")}
    refs = [weakref.ref(tensor) for tensor in inputs.values()]
    pool.run_bridge(ticket, mapped=mapped, **inputs)
    del inputs
    pool.complete(ticket, "kv")
    assert all(ref() is not None for ref in refs)
    if failure:
        pool.quarantine(ticket)
        assert not pool.close()
        assert all(ref() is not None for ref in refs)
        pool.drained(ticket)
    else:
        pool.complete(ticket, "rope")
        assert all(ref() is not None for ref in refs)
        pool.release(ticket)
    assert all(ref() is None for ref in refs)
    assert pool.close()


@pytest.mark.parametrize("checked", [False, True])
def test_shutdown_releases_allocations_only_after_drain(api, pool, checked_pool, key, checked):
    if checked:
        pool = checked_pool
    pool.reserve(key)
    ticket = acquire(api, pool, key, 1)
    buffers = pool.run_bridge(ticket, mapped=False, **harness.make_inputs())
    refs = [weakref.ref(t) for t in buffers.allocations()]
    del buffers
    pool.quarantine(ticket)
    assert not pool.close()
    assert all(ref() is not None for ref in refs)
    pool.drained(ticket)
    assert pool.close()
    assert all(ref() is None for ref in refs)


def test_dual_bank_launcher_reuse_and_partial_failure(api, fake_metadata, key, launch):
    manifest = read_manifest()
    layer = next(item for item in manifest["deinterleave"]["layers"] if item["id"] == key.layer)
    expected = [
        [target[name]["base"] + layer[f"{name}_offset"] for target in manifest["deinterleave"]["targets"]]
        for name in ("kv", "rope")
    ]
    submitted = []

    def translate(buffers, mapping, counts, regions):
        assert buffers.bases.dtype == torch.int64 and buffers.bases.tolist() == expected
        block, state = buffers.reset_block, buffers.state
        assert block.shape == (35, 8) and block.dtype == torch.int64 and block.data_ptr() % 64 == 0
        owners = [t for t in buffers.allocations() if t.untyped_storage() == block.untyped_storage()]
        assert len(owners) == 1 and owners[0] is block
        for i, field in enumerate((state.phase, state.error, state.publish)):
            assert field.dtype == torch.int32 and field.data_ptr() == block[i].data_ptr()
        assert buffers.partials.shape == (32, 8) and buffers.partials.data_ptr() == block[3].data_ptr()
        assert not block.any() and state.first_i == -1
        assert mapping is inputs["mapping"] and counts is inputs["counts"] and regions is ticket.step.hot_regions
        assert not buffers.state.publish and buffers.bridge.out.src_kidx.eq(-1).all()
        for bank in (buffers.kv, buffers.rope):
            assert bank.dev.eq(-2).all() and bank.cnt.eq(0).all()
        block.fill_(-1)
        state.first_i.fill_(77)
        submitted.append(buffers.bases.data_ptr())
        buffers.kv.dev.fill_(-1)
        if len(submitted) == 2:
            raise RuntimeError("second bank failed")
        buffers.rope.dev.fill_(-1)

    checked = api[0].ResidentPool(
        manifest, device="cpu", context=CONTEXT, launch=launch, metadata_library=None, translate_and_check=translate
    )
    manifest["deinterleave"]["targets"].reverse()
    checked.reserve(key)
    inputs = harness.make_inputs()
    inputs["counts"].zero_()
    for seq in range(1, 4):
        ticket = acquire(api, checked, key, seq)
        if seq == 2:
            with pytest.raises(RuntimeError, match="second bank failed"):
                checked.run_bridge(ticket, mapped=False, **inputs)
            with pytest.raises(RuntimeError, match="safe"):
                checked.release(ticket)
            checked.drained(ticket)
        else:
            checked.run_bridge(ticket, mapped=False, **inputs)
            finish(checked, ticket)
    assert len(submitted) == 3 and len(set(submitted)) == 1
    assert checked.close()
