# SPDX-License-Identifier: Apache-2.0
"""One eager worker's connection to its GLM sparse KV cache in peer HBM."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm_ascend.attention.avsg_decode import AvsgQ1Selection

# Match uses the same power-of-two selection pool as the GLM recipe.
AVSG_SELECTION_TOKENS = 8192
AVSG_DECODE_TOPK = 2048
AVSG_MAX_DECODE_BATCH = 128


@dataclass
class AvsgDecodeBatch:
    """G's per-request hot page tables and writable status for one invocation."""

    table: torch.Tensor
    status: torch.Tensor
    rows: torch.Tensor


@dataclass
class _DecodeLayer:
    kv: torch.Tensor
    rope: torch.Tensor
    status: torch.Tensor
    owners: list[object | None]


class AvsgTransport:
    """A worker serializes layers and requests on its current compute stream."""

    def __init__(
        self,
        endpoint_file: str,
        rank: int,
        device: torch.device,
        layer_ids: Sequence[int],
        block_size: int,
        kv_dim: int,
        rope_dim: int,
        max_tokens: int,
        dtype: torch.dtype,
        decode_layer_ids: Sequence[int] = (),
        max_decode_requests: int = 0,
        shared_sources: dict[int, int] | None = None,
    ) -> None:
        # The native extension depends on the worker's NPU runtime and patched HIXL.
        from avsg_urma import AvsgUrmaSession, RemoteCache
        from avsg_urma.protocol import descriptor_bytes, graph_bitmap_words

        path = Path(endpoint_file.replace("{rank}", str(rank)))
        endpoint = json.loads(path.read_text(encoding="utf-8"))
        manifest = json.loads((path.parent / endpoint["remote_manifest"]).read_text(encoding="utf-8"))
        remote = {layer: RemoteCache(**manifest[str(layer)]) for layer in layer_ids}
        if not remote or any(
            layout.blocks * layout.block_size > torch.iinfo(torch.int32).max
            or (layout.block_size, layout.kv_dim, layout.rope_dim, layout.dtype)
            != (block_size, kv_dim, rope_dim, str(dtype).removeprefix("torch."))
            for layout in remote.values()
        ):
            raise ValueError("AVSG remote manifest must match the GLM layers, cache dtype and page layout")
        self._remote_blocks = {layer: layout.blocks for layer, layout in remote.items()}
        self._block_size = block_size
        self._max_tokens = max_tokens
        self._decode_layer_ids = frozenset(decode_layer_ids)
        if not self._decode_layer_ids.issubset(remote):
            raise ValueError("AVSG decode requires local layers")
        self._shared_sources = dict(shared_sources or {})
        self._consumers: dict[int, list[int]] = {}
        for reader, writer in self._shared_sources.items():
            if reader not in remote or reader in self._decode_layer_ids or writer not in self._decode_layer_ids:
                raise ValueError("AVSG shared decode requires a local reader and fused writer")
            self._consumers.setdefault(writer, []).append(reader)
        self._pending: dict[int, tuple[tuple[int, ...], AvsgQ1Selection]] = {}
        self._shared_hot: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._max_decode_requests = min(max_decode_requests, max_tokens, AVSG_MAX_DECODE_BATCH)
        self.decode_capacity = 0
        self._decode_layers: dict[int, _DecodeLayer] = {}
        selection_blocks = AVSG_SELECTION_TOKENS // block_size
        source_blocks = (max_tokens + block_size - 1) // block_size
        # HIXL pairs the two registered regions with the peer's KV and RoPE banks.
        # Disjoint views keep read results and unpublished step rows independent.
        buffer_blocks = selection_blocks + source_blocks
        kv_buffer = torch.empty((buffer_blocks, block_size, kv_dim), device=device, dtype=dtype)
        rope_buffer = torch.empty((buffer_blocks, block_size, rope_dim), device=device, dtype=dtype)
        self._step_rows = torch.arange(max_tokens, device=device, dtype=torch.int32)
        self.selection_block_table = torch.arange(selection_blocks, device=device, dtype=torch.int32).unsqueeze(0)
        self._one_query = torch.ones(1, device=device, dtype=torch.int32)
        channels = endpoint.get("channels", 1)
        capacity = max(AVSG_SELECTION_TOKENS, max_tokens)
        slots = max(AVSG_SELECTION_TOKENS, max(self._remote_blocks.values()) * block_size)
        workspace = (
            torch.empty(descriptor_bytes(capacity, True), device=device, dtype=torch.uint8),
            torch.empty(graph_bitmap_words(slots, channels), device=device, dtype=torch.int32),
        )
        self._reads = {}
        self._writes = {}
        self._closed = False
        self._session = AvsgUrmaSession(
            local_engine=endpoint["local_engine"],
            device=device.index,
            local_comm_res=json.dumps(endpoint["local_comm_res"]),
            channels=channels,
        )
        try:
            # Register each local allocation once. Each context then pairs that
            # allocation with a different layer's remote base addresses.
            _, _, self._source_kv, self._source_rope = self._session.bind_staging(
                0, "step", kv_buffer, rope_buffer, selection_blocks
            )
            self._session.connect(endpoint["peer_engine"], timeout_ms=endpoint.get("timeout_ms", 30000))
            for layer, layout in remote.items():
                self._session.prepare_layer(0, layout)
                self._reads[layer] = self._session.prepare_graph_copy(
                    layer_id=0, mapping_capacity=AVSG_SELECTION_TOKENS, workspace=workspace
                )
                self._writes[layer] = self._session.prepare_graph_write(
                    layer_id=0, source="step", mapping_capacity=max_tokens, workspace=workspace
                )
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if not self._closed:
            self._pending.clear()
            self._session.close()
            self._closed = True

    @property
    def block_size(self) -> int:
        return self._block_size

    @property
    def remote_block_capacity(self) -> int:
        """Number of physical kernel pages available to every main-KV layer on this worker."""
        return min(self._remote_blocks.values())

    @property
    def staging_cache(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Paged views of the WRITE buffers shared across layers for this scheduler step."""
        return self._source_kv.unsqueeze(2), self._source_rope.unsqueeze(2)

    def set_decode_budget(self, available_bytes: int, max_model_len: int) -> int:
        """Return the reserved bytes for lazy hot slabs, their growth and decode workspace."""
        if not self._decode_layer_ids or not self._max_decode_requests:
            return 0
        status_bytes = 2 * AVSG_SELECTION_TOKENS * torch.int32.itemsize
        item_bytes = self._source_kv.element_size()
        kv_dim, rope_dim = self._source_kv.shape[-1], self._source_rope.shape[-1]
        payload_bytes = AVSG_SELECTION_TOKENS * (kv_dim + rope_dim) * item_bytes
        hot_bytes = payload_bytes + status_bytes
        # Temporary batch status, mapping/indices and the larger of the two miss payload copies.
        step_bytes = status_bytes + AVSG_DECODE_TOPK * (max(kv_dim, rope_dim) * item_bytes + 64)
        # The dummy memory profile skips fused decode. G's tiling uses up to 64
        # cubes, four query rows per tile, FP16 scores and two FP16/INT32 merge tiles.
        max_cubes, tile_rows = 64, 4
        score_stride = ((max_model_len + 127) // 128) * 128
        kernel_bytes = max_cubes * tile_rows * (score_stride * 2 + 2 * AVSG_DECODE_TOPK * 6)
        # Reserve runtime scratch for the CANN call in addition to its score/merge data.
        kernel_bytes += 32 * 1024**2
        # Growing one layer may briefly keep its previous (at most B-1 rows) allocation alive.
        row_bytes = (len(self._decode_layer_ids) + 1) * hot_bytes + step_bytes
        # Readers have independent payloads but no second copy of the hash state.
        row_bytes += len(self._shared_sources) * payload_bytes
        self.decode_capacity = min(
            self._max_decode_requests, max(0, available_bytes - kernel_bytes + hot_bytes) // row_bytes
        )
        return kernel_bytes + self.decode_capacity * row_bytes - hot_bytes if self.decode_capacity else 0

    def prepare_decode(self, layer_id: int, owners: Sequence[object]) -> AvsgDecodeBatch | None:
        """Assign stable hot rows to request lifetimes; absent owners may be evicted."""
        if self._closed:
            raise RuntimeError("AVSG transport is closed")
        if layer_id not in self._decode_layer_ids or not 0 < len(owners) <= self.decode_capacity:
            return None
        active = set(owners)
        if None in active or len(active) != len(owners):
            raise ValueError("AVSG decode requires one distinct owner per request")
        layer = self._decode_layers.get(layer_id)
        # An interrupted forward may have filled only part of a group. No later
        # step can treat those destinations as hits until every reader is cold.
        for reader in self._consumers.get(layer_id, ()):
            if self._pending.pop(reader, None) is not None and layer is not None:
                layer.owners[:] = [None] * len(layer.owners)
        if layer is None or len(owners) > len(layer.owners):
            old_size = len(layer.owners) if layer is not None else 0
            size = min(self.decode_capacity, max(len(owners), 2 * old_size))
            blocks = size * self.selection_block_table.shape[1]
            expanded = _DecodeLayer(
                self._source_kv.new_empty((blocks, self._block_size, 1, self._source_kv.shape[-1])),
                self._source_rope.new_empty((blocks, self._block_size, 1, self._source_rope.shape[-1])),
                self._step_rows.new_empty((size, 2 * AVSG_SELECTION_TOKENS)),
                [None] * size,
            )
            if layer is not None:
                for new, old in ((expanded.kv, layer.kv), (expanded.rope, layer.rope), (expanded.status, layer.status)):
                    new[: old.shape[0]].copy_(old)
                expanded.owners[:old_size] = layer.owners
            layer = expanded
            self._decode_layers[layer_id] = layer
        resident = {owner: row for row, owner in enumerate(layer.owners) if owner in active}
        free = (row for row, owner in enumerate(layer.owners) if owner not in active)
        rows = []
        for owner in owners:
            row = resident.get(owner)
            if row is None:
                row = next(free)
                layer.owners[row] = owner
                layer.status[row].fill_(-1)
            rows.append(row)
        row_ids = torch.tensor(rows, device=layer.status.device, dtype=torch.long)
        table = row_ids.int().unsqueeze(1) * self.selection_block_table.shape[1] + self.selection_block_table
        return AvsgDecodeBatch(table, layer.status.index_select(0, row_ids), row_ids)

    def publish_selection(self, layer_id: int, owners: tuple[int, ...], selection: AvsgQ1Selection) -> None:
        """Publish only after the writer has successfully read its own misses."""
        for reader in self._consumers.get(layer_id, ()):
            self._pending[reader] = owners, selection

    def get_shared_selection(self, layer_id: int, owners: tuple[int, ...]) -> AvsgQ1Selection | None:
        # ModelState shares one fresh tuple across layers per forward. Equal
        # request generations on the next step must never reuse an old plan.
        pending = self._pending.get(layer_id)
        return pending[1] if pending is not None and pending[0] is owners else None

    def _reader_hot(self, layer_id: int, writer: _DecodeLayer) -> tuple[torch.Tensor, torch.Tensor]:
        hot = self._shared_hot.get(layer_id)
        # Match the writer's allocated rows, including retained high rows when B shrinks.
        if hot is None or hot[0].shape != writer.kv.shape:
            expanded = torch.empty_like(writer.kv), torch.empty_like(writer.rope)
            if hot is not None:
                for new, old in zip(expanded, hot):
                    new[: old.shape[0]].copy_(old)
            hot = self._shared_hot[layer_id] = expanded
        return hot

    def gather_decode(
        self, layer_id: int, batch: AvsgDecodeBatch, q_lens: torch.Tensor, mapping: torch.Tensor, counts: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read this step's misses into registered staging, then publish the new hot state."""
        if self._closed:
            raise RuntimeError("AVSG transport is closed")
        writer_id = self._shared_sources.get(layer_id, layer_id)
        layer = self._decode_layers[writer_id]
        batch_size, _, topk, _ = mapping.shape
        if topk > AVSG_DECODE_TOPK or topk == 0 or mapping.shape != (batch.rows.numel(), 1, topk, 2):
            raise ValueError("AVSG decode expects Q=1 mapping with at most 2048 entries per request")
        rows_per_read = AVSG_SELECTION_TOKENS // topk
        try:
            if writer_id == layer_id:
                hot = layer.kv, layer.rope
            else:
                pending = self._pending.get(layer_id)
                if pending is None or pending[1].batch is not batch:
                    raise RuntimeError("AVSG shared decode requires the current writer's batch")
                hot = self._reader_hot(layer_id, layer)
            for start in range(0, batch_size, rows_per_read):
                stop = min(start + rows_per_read, batch_size)
                pairs = mapping[start:stop, 0]
                lengths = counts[start:stop]
                # Keep the registered buffer shared with prefill. URMA writes a dense
                # span per request, while SFA reads G's persistent layer-local destinations.
                staged = torch.arange((stop - start) * topk, device=pairs.device, dtype=torch.int32).view(-1, topk)
                compact = torch.stack((pairs[..., 0], staged), dim=-1).unsqueeze(1)
                selected = self.gather(layer_id, q_lens[start:stop] - start, compact, lengths)
                valid = (staged[0] < lengths).reshape(-1).nonzero().flatten()
                destinations = pairs[..., 1].reshape(-1).index_select(0, valid).long()
                for target, source in zip(hot, selected):
                    target.flatten(0, 1).index_copy_(0, destinations, source.flatten(0, 1).index_select(0, valid))
            if writer_id == layer_id:
                layer.status.index_copy_(0, batch.rows, batch.status)
            else:
                del self._pending[layer_id]
        except Exception:
            self.close()
            raise
        return hot

    def staging_slots(self, slots: torch.Tensor) -> torch.Tensor:
        """Map remote slot IDs to step-local row numbers, retaining padding holes."""
        if slots.numel() > self._max_tokens:
            raise ValueError("AVSG batch exceeds registered WRITE capacity")
        rows = self._step_rows[: slots.numel()].view_as(slots).to(slots.dtype)
        return torch.where(slots >= 0, rows, -1)

    def publish_staged(self, layer_id: int, slots: torch.Tensor) -> None:
        """Write fresh rows from the registered step cache into their physical slots on the peer."""
        if self._closed:
            raise RuntimeError("AVSG transport is closed")
        slots = slots.reshape(-1)
        if slots.numel() > self._max_tokens:
            raise ValueError("AVSG batch exceeds registered WRITE capacity")
        local = (slots >= 0).nonzero().flatten()
        count = local.numel()
        if not count:
            return
        mapping = torch.stack((slots[local].int(), local.int()), dim=-1).view(1, 1, count, 2)
        counts = torch.full((1, 1), count, device=slots.device, dtype=torch.int32)
        src_rope, src_kv, context, scratch, seen, status, remote_slots = self._writes[layer_id]
        try:
            torch.ops.avsg_urma.write_graph_(
                src_rope, src_kv, self._one_query, mapping, counts, context, scratch, seen, status, remote_slots
            )
            self._session.check_graph_copy(status)
        except Exception:
            self.close()
            raise

    def publish(self, layer_id: int, kv: torch.Tensor, rope: torch.Tensor, slots: torch.Tensor) -> None:
        """Publish from a caller-owned paged reference cache, e.g. for two-endpoint parity checks."""
        if self._closed:
            raise RuntimeError("AVSG transport is closed")
        if kv.shape[:3] != (kv.shape[0], self._block_size, 1) or rope.shape[:3] != kv.shape[:3]:
            raise ValueError("AVSG requires separate paged KV and RoPE tensors with one cache head")
        if kv.shape[0] > self._remote_blocks[layer_id]:
            raise ValueError(f"AVSG peer layer {layer_id} needs at least {kv.shape[0]} physical blocks")
        slots = slots.reshape(-1)
        if slots.numel() > self._max_tokens:
            raise ValueError("AVSG batch exceeds registered WRITE capacity")
        local = (slots >= 0).nonzero().flatten()
        valid = slots[local].long()
        blocks, offsets = valid // self._block_size, valid % self._block_size
        for staging, cache in zip(self.staging_cache, (kv, rope)):
            staging.flatten(0, 1).index_copy_(0, local, cache[blocks, offsets])
        self.publish_staged(layer_id, slots)

    def publish_received(self, layer_id: int, kv: torch.Tensor, rope: torch.Tensor, slots: torch.Tensor) -> None:
        """Import a PD ingress page on the model thread before acknowledging its producer.

        The connector owns the bounded ingress tensors. The source page can be
        larger than a Decode step (e.g. 128 rows versus 60 scheduled tokens), so
        reuse the registered WRITE source in checked, synchronous chunks.
        """
        if self._closed:
            raise RuntimeError("AVSG transport is closed")
        if layer_id not in self._writes:
            raise ValueError(f"AVSG peer has no layer {layer_id}")
        if (
            slots.ndim != 1
            or slots.dtype not in (torch.int32, torch.int64)
            or kv.shape != (slots.numel(), self._source_kv.shape[-1])
            or rope.shape != (slots.numel(), self._source_rope.shape[-1])
            or any(t.dtype != self._source_kv.dtype or t.device != self._source_kv.device for t in (kv, rope))
            or slots.device != self._source_kv.device
        ):
            raise ValueError("AVSG PD ingress requires matching KV/RoPE rows and integer slots on the worker device")
        # PD is an admission path, outside attention's hot loop. Validate before
        # publishing any rows, rather than allowing a partial invalid transfer.
        if torch.any((slots < 0) | (slots >= self._remote_blocks[layer_id] * self._block_size)):
            raise ValueError("AVSG PD destination slots exceed the peer cache")
        for start in range(0, slots.numel(), self._max_tokens):
            end = min(start + self._max_tokens, slots.numel())
            self._source_kv.flatten(0, 1)[: end - start].copy_(kv[start:end])
            self._source_rope.flatten(0, 1)[: end - start].copy_(rope[start:end])
            self.publish_staged(layer_id, slots[start:end])

    def gather(
        self, layer_id: int, q_lens: torch.Tensor, mapping: torch.Tensor, counts: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._closed:
            raise RuntimeError("AVSG transport is closed")
        rope, kv, context, scratch, seen, status = self._reads[layer_id]
        try:
            torch.ops.avsg_urma.copy_graph_(rope, kv, q_lens, mapping, counts, context, scratch, seen, status, None)
            self._session.check_graph_copy(status)
        except Exception:
            self.close()
            raise
        return kv.unsqueeze(2), rope.unsqueeze(2)
