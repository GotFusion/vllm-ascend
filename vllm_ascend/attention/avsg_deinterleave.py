# SPDX-License-Identifier: Apache-2.0
"""Private Q=1 bridge between G and the two HIXL translations.

Construct once per in-flight bucket. The owner supplies the stream-aware
launcher and must finish consuming both banks before reusing the outputs.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NamedTuple

import torch

from .avsg_deinterleave_layout import PAGE_ROWS, PoolBinding

TOPK = 2048
MAX_BATCH = 128
MAX_TILE = 320
MAX_PAGES = 0xFFFFFF // PAGE_ROWS
DMA_ALIGNMENT = 32
STALE = 5


@dataclass(frozen=True)
class StepTag:
    """Pool snapshot, layer, write sequence and ordered (request ID, generation) owners."""

    pool: PoolBinding
    layer: int
    sequence: int
    owners: tuple[tuple[str, int], ...]

    def __post_init__(self):
        if type(self.layer) is not int or self.layer not in self.pool.layers:
            raise ValueError("unregistered layer")
        if type(self.sequence) is not int or self.sequence < 0:
            raise ValueError("invalid step sequence")
        if not isinstance(self.owners, tuple) or not self.owners:
            raise ValueError("missing owners")
        seen = set()
        for owner in self.owners:
            if not isinstance(owner, tuple) or len(owner) != 2:
                raise ValueError("invalid owner binding")
            name, generation = owner
            if not isinstance(name, str) or not name.strip() or name in seen:
                raise ValueError("invalid or duplicate owner")
            if type(generation) is not int or generation <= 0:
                raise ValueError("invalid owner generation")
            seen.add(name)


class BridgeStep(NamedTuple):
    current: StepTag
    ready: StepTag | None
    hot_regions: torch.Tensor  # Scheduler binding in request order, independent of G's hot table.


class BridgeOutputs(NamedTuple):
    src_kidx: torch.Tensor
    dst: torch.Tensor
    error: torch.Tensor
    first_i: torch.Tensor

    def invalidate(self):
        # No host reads. A skipped dispatch must never look like a successful all-hit step.
        self.error.fill_(STALE)
        self.first_i.fill_(-1)
        self.src_kidx.fill_(-1)
        self.dst.fill_(-1)


def _check_tensor(name, tensor, shape, device, dtype=torch.int32, *, paged=False):
    if not isinstance(tensor, torch.Tensor) or tensor.shape != shape or tensor.dtype != dtype:
        raise ValueError(f"{name} must be {dtype} {shape}")
    if tensor.device != device or tensor.layout != torch.strided or tensor.is_neg():
        raise ValueError(f"{name} must be a strided tensor on device {device}")
    if paged:
        # A [:batch, :width] view of a preallocated table can have row gaps.
        if tensor.stride(1) != 1 or not shape[1] <= tensor.stride(0) <= 0xFFFFFFFF:
            raise ValueError("invalid main_table stride")
    elif not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _check_buffers(outputs: BridgeOutputs, inputs):
    # Meta tensors have no pointer. Storage identity also catches dtype views.
    # On real devices compare byte ranges too, including separately wrapped memory.
    writes = []
    for tensor in (*outputs, *inputs):
        storage = tensor.untyped_storage()
        start = tensor.storage_offset() * tensor.element_size() if tensor.is_meta else tensor.data_ptr()
        if not tensor.is_meta and not start:
            raise ValueError("missing bridge storage")
        if start % tensor.element_size():
            raise ValueError("misaligned bridge tensor")
        if tensor is outputs.src_kidx and start % DMA_ALIGNMENT:
            raise ValueError("src_kidx must be 32-byte aligned for HIXL")
        elements = tensor.numel()
        if not tensor.is_contiguous():  # Only the main table can have row gaps.
            elements = (tensor.size(0) - 1) * tensor.stride(0) + tensor.size(1)
        end = start + elements * tensor.element_size()
        for other, begin, stop in writes:
            if (not tensor.is_meta or storage is other) and start < stop and begin < end:
                raise ValueError("bridge tensors must not overlap")
        if len(writes) < len(outputs):
            writes.append((storage, start, end))


@dataclass(frozen=True)
class Q1Bridge:
    batch: int
    capacity: int
    pool: PoolBinding
    tile: int
    padded: int
    device: torch.device
    out: BridgeOutputs
    launch: Callable | None
    _last_sequence: dict[int, int] = field(default_factory=dict, init=False, repr=False, compare=False)

    @property
    def pool_rows(self) -> int:
        return self.pool.rows

    def _accept_step(self, step: BridgeStep) -> bool:
        tag = step.current
        if tag.pool != self.pool or len(tag.owners) != self.batch or step.ready != tag:
            return False
        if tag.sequence <= self._last_sequence.get(tag.layer, -1):
            return False
        # A dispatched step consumes its sequence even on failure. Never reissue old work.
        self._last_sequence[tag.layer] = tag.sequence
        return True

    def from_indexer(
        self, mapping, counts, hot_table, *, candidate, main_table, seqused_k, step: BridgeStep | None = None
    ) -> BridgeOutputs:
        """Translate G's compact miss destinations using the private post-G status."""
        if not isinstance(main_table, torch.Tensor) or main_table.ndim != 2 or not 1 <= main_table.size(1) <= MAX_PAGES:
            raise ValueError("invalid main_table width")
        _check_tensor("main_table", main_table, (self.batch, main_table.size(1)), self.device, paged=True)
        _check_tensor("candidate", candidate, (self.batch, 2 * self.capacity), self.device)
        _check_tensor("seqused_k", seqused_k, (self.batch,), self.device)
        return self._run(mapping, counts, hot_table, candidate, main_table, seqused_k, step)

    def from_main(self, mapping, counts, hot_table, *, step: BridgeStep | None = None) -> BridgeOutputs:
        """Consume a verified main_kv_mapping result without a second page lookup."""
        return self._run(mapping, counts, hot_table, None, None, None, step)

    def _run(self, mapping, counts, hot_table, candidate, main_table, lengths, step):
        _check_tensor("mapping", mapping, (self.batch, 1, TOPK, 2), self.device)
        _check_tensor("counts", counts, (self.batch, 1), self.device)
        _check_tensor("hot_table", hot_table, (self.batch, self.capacity // PAGE_ROWS), self.device)
        _check_tensor("src_kidx", self.out.src_kidx, (self.padded,), self.device, torch.int64)
        _check_tensor("dst", self.out.dst, (self.padded,), self.device)
        _check_tensor("error", self.out.error, (1,), self.device)
        _check_tensor("first_i", self.out.first_i, (1,), self.device, torch.int64)
        regions = None
        if step is not None:
            regions = step.hot_regions
            _check_tensor("hot_regions", regions, (self.batch,), self.device)
        inputs = (mapping, counts, hot_table, candidate, main_table, lengths, regions)
        _check_buffers(self.out, (t for t in inputs if t is not None))
        if self.device.type == "meta":
            return self.out
        # Validate output aliases before writing anything. Only the standalone CPU
        # contract tests may omit the scheduler and registration context.
        self.out.invalidate()
        if step is None:
            if self.device.type != "cpu" or self._last_sequence:
                raise ValueError("missing live bridge step")
        elif not self._accept_step(step):
            return self.out
        width, stride = (main_table.size(1), main_table.stride(0)) if main_table is not None else (0, 0)
        try:
            self.launch(*inputs, *self.out, self.batch, self.capacity, width, stride, self.pool_rows, self.padded)
        except Exception:
            self.out.invalidate()
            raise
        return self.out


def prepare_bridge(
    manifest: dict, *, batch: int, capacity: int, device, launch=None, tile: int | None = None
) -> Q1Bridge | None:
    """Only a complete v1 manifest enables the bridge. Empty buckets skip the chain."""
    if not isinstance(manifest, dict):
        raise ValueError("expected a transport manifest")
    if "deinterleave" not in manifest:
        return None
    pool = PoolBinding.bind(manifest["deinterleave"])
    if type(batch) is not int or not 0 <= batch <= MAX_BATCH:
        raise ValueError("invalid Q1 batch")
    if type(capacity) is not int or capacity not in (4096, 8192):
        raise ValueError("invalid hot capacity")
    if batch == 0:
        return None
    # K=2048 makes ceil(M/32) a multiple of four.
    if tile is None:
        tile = min(256, batch * TOPK // 32)
    if type(tile) is not int or not 0 < tile <= MAX_TILE or tile % 4:
        raise ValueError("invalid tile")
    padded = (batch * TOPK + tile - 1) // tile * tile
    device = torch.device(device)
    if device.type not in ("cpu", "meta", "npu"):
        raise ValueError("unsupported bridge device")
    if device.type != "meta" and not callable(launch):
        raise ValueError("a bridge launcher is required")
    out = BridgeOutputs(
        torch.empty(padded, device=device, dtype=torch.int64),
        torch.empty(padded, device=device, dtype=torch.int32),
        torch.empty(1, device=device, dtype=torch.int32),
        torch.empty(1, device=device, dtype=torch.int64),
    )
    if device.type != "meta":
        out.invalidate()
    return Q1Bridge(batch, capacity, pool, tile, padded, out.src_kidx.device, out, launch)
