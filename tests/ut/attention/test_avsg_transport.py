# SPDX-License-Identifier: Apache-2.0
"""Exercise the serving adapter with CPU tensors and an in-memory URMA peer."""

import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.e2e.nightly.single_node.ops.singlecard_ops.avsg_match_reference import cpu_avsg_match
from vllm_ascend.attention.avsg_decode import AvsgQ1Selection, shared_decode_sources
from vllm_ascend.attention.avsg_transport import AvsgTransport


class MemoryPeer:
    def __init__(self):
        self.session = Mock()
        self.session.bind_staging.side_effect = self.bind_staging
        self.session.prepare_layer.side_effect = self.prepare_layer
        self.session.prepare_graph_write.side_effect = self.prepare_write
        self.session.prepare_graph_copy.side_effect = self.prepare_read
        self.session.check_graph_copy.side_effect = self.check
        self.rows = {}
        self.failure = None

    def bind_staging(self, layer_id, source, kv, rope, selection_blocks):
        self.selection = kv[:selection_blocks], rope[:selection_blocks]
        self.source = kv[selection_blocks:], rope[selection_blocks:]
        return *self.selection, *self.source

    def prepare_layer(self, layer_id, remote):
        self.base = remote.kv_base
        self.slots = remote.blocks * remote.block_size
        self.rows[self.base] = (
            torch.zeros(self.slots, remote.kv_dim),
            torch.zeros(self.slots, remote.rope_dim),
        )

    def prepare_write(self, *, layer_id, source, mapping_capacity, workspace=None):
        kv, rope = self.source
        return rope, kv, self.base, None, None, torch.zeros(1), self.slots

    def prepare_read(self, *, layer_id, mapping_capacity, workspace=None):
        kv, rope = self.selection
        return rope, kv, self.base, None, None, torch.zeros(1)

    def transfer(self, direction, rope, kv, q, mapping, count, base, scratch, seen, status, *args):
        assert mapping.dtype == count.dtype == q.dtype == torch.int32
        active_groups = int(q[-1]) * count.shape[-1]
        assert active_groups <= count.numel()
        pairs = mapping.reshape(-1, mapping.shape[-2], 2)
        remote_kv, remote_rope = self.rows[base]
        local_kv, local_rope = kv.flatten(0, 1), rope.flatten(0, 1)
        for group, length in enumerate(count.flatten()[:active_groups]):
            for remote, local in pairs[group, :length].tolist():
                assert remote >= 0 and local >= 0
                if direction == "write":
                    remote_kv[remote].copy_(local_kv[local])
                    remote_rope[remote].copy_(local_rope[local])
                else:
                    local_kv[local].copy_(remote_kv[remote])
                    local_rope[local].copy_(remote_rope[remote])
        status.fill_(int(self.failure == direction))

    @staticmethod
    def check(status):
        if status.item():
            raise RuntimeError("peer reported a failed transfer")


@pytest.fixture
def transport(tmp_path, monkeypatch, request):
    yield from _transport(tmp_path, monkeypatch, getattr(request, "param", 4))


def _transport(tmp_path, monkeypatch, max_tokens, shared=False):
    peer = MemoryPeer()
    # Load the vendored wire-format validator without importing its NPU extension.
    package = ModuleType("avsg_urma")
    monkeypatch.setitem(sys.modules, "avsg_urma", package)
    spec = importlib.util.spec_from_file_location(
        "avsg_urma.protocol", Path(__file__).resolve().parents[3] / "csrc/avsg_urma/avsg_urma/protocol.py"
    )
    protocol = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, protocol)
    spec.loader.exec_module(protocol)
    package.RemoteCache = protocol.RemoteCache
    package.AvsgUrmaSession = Mock(return_value=peer.session)
    ops = torch.ops.avsg_urma
    monkeypatch.setattr(ops, "write_graph_", lambda *args: peer.transfer("write", *args), raising=False)
    monkeypatch.setattr(ops, "copy_graph_", lambda *args: peer.transfer("read", *args), raising=False)
    manifest = {}
    layers = (2, 3, 4) if shared else (0, 3)
    for layer in layers:
        base = (layer + 1) * 8192
        manifest[str(layer)] = protocol.RemoteCache(
            kv_base=base,
            kv_bytes=1024,
            blocks=2,
            block_size=128,
            kv_dim=2,
            kv_stride0=512,
            kv_stride1=4,
            dtype="float16",
            rope_base=base + 2048,
            rope_bytes=512,
            rope_dim=1,
            rope_stride0=256,
            rope_stride1=2,
        ).to_dict()
    (tmp_path / "layers.json").write_text(json.dumps(manifest))
    (tmp_path / "rank2.json").write_text(
        json.dumps(
            {
                "local_engine": "model",
                "peer_engine": "cache",
                "local_comm_res": {},
                "remote_manifest": "layers.json",
            }
        )
    )
    adapter = AvsgTransport(
        endpoint_file=str(tmp_path / "rank{rank}.json"),
        rank=2,
        device=torch.device("cpu", 0),
        layer_ids=layers,
        block_size=128,
        kv_dim=2,
        rope_dim=1,
        max_tokens=max_tokens,
        dtype=torch.float16,
        decode_layer_ids=(2,) if shared else layers,
        shared_sources={3: 2, 4: 2} if shared else None,
        max_decode_requests=8,
    )
    yield adapter, peer
    adapter.close()


def paged_cache():
    # Both real cache components are strided views into a paged allocation.
    packed = torch.arange(256 * 3, dtype=torch.float16).reshape(2, 128, 1, 3)
    return packed[..., :2], packed[..., 2:]


@pytest.fixture(params=[4096, 8192])
def shared_transport(tmp_path, monkeypatch, request):
    monkeypatch.setattr(sys.modules[AvsgTransport.__module__], "AVSG_SELECTION_TOKENS", request.param)
    yield from _transport(tmp_path, monkeypatch, 8, shared=True)


def test_static_shared_layers_follow_the_latest_eligible_local_indexer():
    buffer = torch.empty(8, 2048, dtype=torch.int32)

    def layer(number, skip=False, dynamic=False, fused=True, table=buffer):
        return SimpleNamespace(
            avsg_layer_id=number,
            topk_indices_buffer=table,
            skip_topk=skip,
            use_index_cache=True,
            has_indexer=not skip or dynamic,
            supports_fused_decode=not skip and fused,
        )

    layers = [
        layer(0, skip=True),
        layer(1),
        layer(2),
        layer(3, skip=True),
        layer(4, skip=True),
        layer(5, skip=True, dynamic=True),
        layer(6, skip=True, table=buffer.clone()),
        layer(7, fused=False),
        layer(8, skip=True),
    ]
    assert shared_decode_sources(layers[::-1]) == {3: 2, 4: 2}


def test_shared_decode_budget_only_adds_readers_payloads(shared_transport, monkeypatch):
    adapter, _ = shared_transport
    reserved = adapter.set_decode_budget(1 << 30, 16384)
    assert adapter.decode_capacity == 8
    adapter.set_decode_budget(reserved - 1, 16384)
    assert adapter.decode_capacity == 7
    slots = adapter.selection_block_table.numel() * adapter.block_size
    # Two readers, eight rows, each with 2 KV and 1 RoPE fp16 values per slot.
    monkeypatch.setattr(adapter, "_shared_sources", {})
    assert reserved - adapter.set_decode_budget(1 << 30, 16384) == 2 * 8 * slots * 3 * torch.float16.itemsize


def test_shared_rows_reuse_only_misses_and_keep_layer_payloads_separate(shared_transport):
    adapter, peer = shared_transport
    adapter.set_decode_budget(1 << 30, 16384)
    kv, rope = paged_cache()
    for layer in (2, 3, 4):
        adapter.publish_received(layer, kv.flatten(0, 2) + layer, rope.flatten(0, 2) - layer, torch.arange(256))

    def step(owners, tokens, expected_misses):
        batch = adapter.prepare_decode(2, owners)
        size = len(owners)
        indices = torch.full((size, 1, 2048), -1, dtype=torch.int32)
        indices[:, 0, : len(tokens)] = torch.tensor(tokens)
        pages = torch.tensor([[0, 1]], dtype=torch.int32).expand(size, -1)
        ends = torch.arange(size + 1, dtype=torch.int32)
        slots, _, mapping, counts, batch.status = cpu_avsg_match(
            indices, batch.status, pages, batch.table, ends, [256] * size, 128
        )
        assert counts.flatten().tolist() == expected_misses
        selection = AvsgQ1Selection(slots, mapping, counts, batch)
        addresses = set()
        for layer in (2, 3, 4):
            if layer != 2:
                assert adapter.get_shared_selection(layer, owners) is selection
            # Reader 3 stores its two logical pages in the opposite order.
            table = pages.flip(1) if layer == 3 else pages
            pairs = selection.main_kv_mapping(table, 128)
            selected = adapter.gather_decode(layer, batch, ends[1:], pairs, counts)
            if layer == 2:
                adapter.publish_selection(2, owners, selection)
            assert adapter.get_shared_selection(layer, owners) is None
            remote = peer.rows[(layer + 1) * 8192]
            physical = [token ^ 128 if layer == 3 else token for token in tokens]
            dest = batch.table[:, :1] * 128 + slots[:, 0, : len(tokens)]
            for hot, source in zip(selected, remote):
                addresses.add(hot.data_ptr())
                torch.testing.assert_close(
                    hot.flatten(0, 2)[dest.long()].float(), source[physical].expand(size, -1, -1)
                )
        assert len(addresses) == 6

    step((1,), [7, 128], [2])
    step((1, 2, 3, 4, 5, 6, 7, 8), [7, 128], [0] + [2] * 7)
    step((8, 1), [128, 7], [0, 0])
    step((8, 9), [7, 11], [1, 2])


def test_shared_plan_is_step_scoped_and_incomplete_group_restarts_cold(shared_transport):
    adapter, peer = shared_transport
    adapter.set_decode_budget(1 << 30, 16384)
    owners = (9,)
    batch = adapter.prepare_decode(2, owners)
    batch.status[0, 0] = 123
    q = torch.ones(1, dtype=torch.int32)
    pairs = q.new_tensor([[[[1, 0]]]])
    counts = q.view(1, 1)
    plan = AvsgQ1Selection(q.new_zeros((1, 1, 1)), pairs, counts, batch)
    adapter.gather_decode(2, batch, q, pairs, counts)
    adapter.publish_selection(2, owners, plan)
    adapter.gather_decode(3, batch, q, pairs, counts)
    # Layer 4 never consumed the first step. Equal generations are not a step ID.
    next_owners = tuple([9])
    assert adapter.get_shared_selection(4, next_owners) is None
    retry = adapter.prepare_decode(2, next_owners)
    assert (retry.status == -1).all()
    assert adapter.get_shared_selection(4, owners) is None
    plan.batch = retry
    adapter.gather_decode(2, retry, q, pairs, counts)
    adapter.publish_selection(2, next_owners, plan)
    peer.failure = "read"
    with pytest.raises(RuntimeError, match="failed transfer"):
        adapter.gather_decode(4, retry, q, pairs, counts)
    assert adapter.get_shared_selection(4, next_owners) is None
    with pytest.raises(RuntimeError, match="closed"):
        adapter.prepare_decode(2, next_owners)


def test_decode_hot_rows_follow_request_lifetime_and_layer(transport):
    adapter, peer = transport
    a, b, replacement = object(), object(), object()
    assert adapter.prepare_decode(0, [a]) is None
    adapter.set_decode_budget(1 << 30, 8192)
    assert adapter.decode_capacity == 4
    first = adapter.prepare_decode(0, [a])
    first.status[0, 0] = 97
    zero = torch.zeros((1, 1), dtype=torch.int32)
    old_kv, old_rope = adapter.gather_decode(0, first, zero[0] + 1, zero.new_full((1, 1, 1, 2), -1), zero)
    assert old_kv.shape[0] == old_rope.shape[0] == adapter.selection_block_table.shape[1]
    assert adapter.prepare_decode(0, [b, a]).status[:, 0].tolist() == [-1, 97]
    a, b = object(), object()
    q = torch.tensor([1, 2], dtype=torch.int32)
    counts = torch.ones((2, 1), dtype=torch.int32)
    kv, rope = paged_cache()
    for layer, sign in ((0, 1), (3, -1)):
        adapter.publish(layer, sign * kv, sign * rope, torch.tensor([5, 7]))
        batch = adapter.prepare_decode(layer, [a, b])
        assert (batch.status == -1).all()
        destinations = batch.table[:, 0] * adapter.block_size + 17
        mapping = torch.stack((q.new_tensor([5, 7]), destinations), dim=-1).view(2, 1, 1, 2)
        batch.status[:, 0] = torch.tensor([31 + layer, 41 + layer])
        selected = adapter.gather_decode(layer, batch, q, mapping, counts)
        for hot, reference in zip(selected, (kv, rope)):
            torch.testing.assert_close(hot.flatten(0, 1)[destinations.long()], sign * reference.flatten(0, 1)[[5, 7]])

    # Ordinary prefill can overwrite registered selection while both decode layers remain live.
    adapter.gather(3, q[:1], q.new_tensor([[[[5, 0]]]]), counts[:1])
    for layer, sign in ((0, 1), (3, -1)):
        batch = adapter.prepare_decode(layer, [b, a])
        assert batch.status[:, 0].tolist() == [41 + layer, 31 + layer]
        destinations = batch.table[:, 0] * adapter.block_size + 17
        selected = adapter.gather_decode(layer, batch, q, mapping.fill_(-1), counts.zero_())
        for hot, reference in zip(selected, (kv, rope)):
            torch.testing.assert_close(hot.flatten(0, 1)[destinations.long()], sign * reference.flatten(0, 1)[[7, 5]])
        batch = adapter.prepare_decode(layer, [replacement, b])
        assert (batch.status[0] == -1).all()
        assert batch.status[1, 0] == 41 + layer
    assert peer.session.bind_staging.call_count == 1


@pytest.mark.parametrize("transport", [5], indirect=True)
def test_decode_reads_span_registered_capacity_and_poison_on_failure(transport):
    adapter, peer = transport
    owners = [object() for _ in range(5)]
    adapter.set_decode_budget(1 << 30, 8192)
    assert adapter.decode_capacity == 5
    assert adapter.prepare_decode(0, owners + [object()]) is None
    with pytest.raises(ValueError, match="distinct owner"):
        adapter.prepare_decode(0, [owners[0], owners[0]])
    batch = adapter.prepare_decode(0, owners)
    q = torch.arange(1, 6, dtype=torch.int32)
    kv, rope = paged_cache()
    adapter.publish(0, kv, rope, q)
    mapping = torch.full((5, 1, 2048, 2), -1, dtype=torch.int32)
    destinations = batch.table[:, 0] * adapter.block_size + q
    mapping[:, 0, 0] = torch.stack((q, destinations), dim=-1)
    counts = torch.ones((5, 1), dtype=torch.int32)
    selected = adapter.gather_decode(0, batch, q, mapping, counts)
    for hot, reference in zip(selected, (kv, rope)):
        torch.testing.assert_close(hot.flatten(0, 1)[destinations.long()], reference.flatten(0, 1)[q.long()])
    registered_rows = peer.selection[0].shape[0] * adapter.block_size
    requests_per_read = registered_rows // mapping.shape[-2]
    assert peer.session.check_graph_copy.call_count == 1 + math.ceil(len(owners) / requests_per_read)
    batch.status.fill_(99)
    peer.failure = "read"
    with pytest.raises(RuntimeError, match="failed transfer"):
        adapter.gather_decode(0, batch, q, mapping, counts)
    with pytest.raises(RuntimeError, match="closed"):
        adapter.prepare_decode(0, owners)


def test_publish_and_gather_permuted_rows(transport):
    adapter, peer = transport
    kv, rope = paged_cache()
    slots = torch.tensor([129, -1, 2, 7])
    adapter.publish(0, kv, rope, slots)
    adapter.publish(3, -kv, -rope, slots)
    q = torch.tensor([1, 2], dtype=torch.int32)
    pairs = torch.tensor([[[[7, 6], [129, 131], [-1, -1]]], [[[2, 1], [-1, -1], [-1, -1]]]], dtype=torch.int32)
    counts = torch.tensor([[2], [1]], dtype=torch.int32)
    for layer, sign in ((0, 1), (3, -1)):
        selected_kv, selected_rope = adapter.gather(layer, q, pairs, counts)
        assert selected_kv.ndim == selected_rope.ndim == 4
        for selected, source in ((selected_kv, kv), (selected_rope, rope)):
            torch.testing.assert_close(selected.flatten(0, 1)[[6, 131, 1]], sign * source.flatten(0, 1)[[7, 129, 2]])
    assert peer.session.check_graph_copy.call_count == 4
    for remote_kv, remote_rope in peer.rows.values():
        assert remote_kv.count_nonzero() == 6
        assert remote_rope.count_nonzero() == 3


def test_padding_only_batch_preserves_remote_cache(transport):
    adapter, peer = transport
    kv, rope = paged_cache()
    adapter.publish(0, kv, rope, torch.tensor([-1, -1]))
    peer.session.check_graph_copy.assert_not_called()
    for remote_kv, remote_rope in peer.rows.values():
        assert remote_kv.count_nonzero() == remote_rope.count_nonzero() == 0


def test_publish_step_without_local_history(transport):
    adapter, peer = transport
    assert adapter.remote_block_capacity == 2
    kv, rope = adapter.staging_cache
    assert kv.shape == (1, 128, 1, 2)
    assert rope.shape == (1, 128, 1, 1)
    remote_slots = torch.tensor([255, -1, 128, 3])
    assert adapter.staging_slots(remote_slots).tolist() == [0, -1, 2, 3]
    for layer in (0, 3):
        kv.flatten(0, 1)[:4].copy_(torch.arange(8).reshape(4, 1, 2) + layer)
        rope.flatten(0, 1)[:4].copy_(torch.arange(4).reshape(4, 1, 1) + layer)
        adapter.publish_staged(layer, remote_slots)
    for layer in (0, 3):
        remote_kv, remote_rope = peer.rows[(layer + 1) * 8192]
        assert remote_kv[[255, 128, 3]].tolist() == [[layer, layer + 1], [layer + 4, layer + 5], [layer + 6, layer + 7]]
        assert remote_rope[[255, 128, 3], 0].tolist() == [layer, layer + 2, layer + 3]

    # Reuse step row 0 for a new token. A request can still gather the old
    # prefix in slot 255 after the layer and request occupying staging changed.
    kv.flatten(0, 1)[0].fill_(40)
    rope.flatten(0, 1)[0].fill_(50)
    adapter.publish_staged(0, torch.tensor([4]))
    selected_kv, selected_rope = adapter.gather(
        0,
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([[[[255, 0], [4, 2]]]], dtype=torch.int32),
        torch.tensor([[2]], dtype=torch.int32),
    )
    assert selected_kv.flatten(0, 1)[[0, 2], 0].tolist() == [[0, 1], [40, 40]]
    assert selected_rope.flatten(0, 1)[[0, 2], 0, 0].tolist() == [0, 50]
    assert kv.flatten(0, 1)[0, 0].tolist() == [40, 40]
    with pytest.raises(ValueError, match="capacity"):
        adapter.publish_staged(0, torch.ones(5, dtype=torch.int32))


@pytest.mark.parametrize("direction", ["write", "read"])
def test_failed_transfer_is_reported(transport, direction):
    adapter, peer = transport
    kv, rope = paged_cache()
    peer.failure = direction
    with pytest.raises(RuntimeError, match="failed transfer"):
        if direction == "write":
            adapter.publish(0, kv, rope, torch.tensor([2]))
        else:
            adapter.gather(
                0,
                torch.ones(1, dtype=torch.int32),
                torch.tensor([[[[2, 0]]]], dtype=torch.int32),
                torch.ones((1, 1), dtype=torch.int32),
            )
    peer.session.close.assert_called_once()
    with pytest.raises(RuntimeError, match="closed"):
        adapter.publish(0, kv, rope, torch.tensor([2]))


def test_pd_page_larger_than_decode_batch_preserves_prefix_and_layers(transport):
    adapter, peer = transport
    source_kv, source_rope = paged_cache()
    # A previously cached prefix belongs to page 0; import a new suffix into
    # page 1 using many small WRITE batches (the serving capacity is four).
    adapter.publish(0, source_kv, source_rope, torch.tensor([1, 2]))
    kv, rope = source_kv.flatten(0, 2)[128:], source_rope.flatten(0, 2)[128:]
    slots = torch.arange(255, 127, -1)
    for layer, sign in ((0, 1), (3, -1)):
        adapter.publish_received(layer, sign * kv, sign * rope, slots)
        received_kv, received_rope = peer.rows[(layer + 1) * 8192]
        torch.testing.assert_close(received_kv[slots], (sign * kv).float())
        torch.testing.assert_close(received_rope[slots], (sign * rope).float())
    torch.testing.assert_close(peer.rows[8192][0][[1, 2]], source_kv.flatten(0, 2)[[1, 2]].float())
    assert peer.session.check_graph_copy.call_count == 65


@pytest.mark.parametrize("bad_slot", [-1, 256, 2**32])
def test_pd_validates_entire_page_before_first_write(transport, bad_slot):
    adapter, peer = transport
    kv, rope = paged_cache()
    with pytest.raises(ValueError, match="destination slots"):
        adapter.publish_received(0, kv.flatten(0, 2)[:5], rope.flatten(0, 2)[:5], torch.tensor([1, 2, 3, 4, bad_slot]))
    peer.session.check_graph_copy.assert_not_called()


def test_pd_write_failure_stops_page_and_poison_transport(transport):
    adapter, peer = transport
    kv, rope = paged_cache()
    peer.failure = "write"
    with pytest.raises(RuntimeError, match="failed transfer"):
        adapter.publish_received(0, kv.flatten(0, 2)[:8], rope.flatten(0, 2)[:8], torch.arange(8))
    peer.session.check_graph_copy.assert_called_once()
    peer.session.close.assert_called_once()
    with pytest.raises(RuntimeError, match="closed"):
        adapter.publish_received(0, kv.flatten(0, 2)[:8], rope.flatten(0, 2)[:8], torch.arange(8))


def test_pd_rejects_layout_mismatch(transport):
    adapter, peer = transport
    kv, rope = paged_cache()
    with pytest.raises(ValueError, match="matching KV/RoPE"):
        adapter.publish_received(0, kv.flatten(0, 2)[:8], rope.flatten(0, 2)[:7], torch.arange(8))
    with pytest.raises(ValueError, match="no layer"):
        adapter.publish_received(1, kv.flatten(0, 2)[:8], rope.flatten(0, 2)[:8], torch.arange(8))
    peer.session.check_graph_copy.assert_not_called()
