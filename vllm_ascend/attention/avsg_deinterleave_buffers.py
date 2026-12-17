# SPDX-License-Identifier: Apache-2.0
"""Scheduler-owned, fixed-address Q1 translation buffers. No implicit waits or completion polling."""

from bisect import bisect_left
from copy import deepcopy
from dataclasses import dataclass, field
from typing import NamedTuple

import torch

from .avsg_deinterleave import BridgeStep, Q1Bridge, prepare_bridge
from .avsg_deinterleave_layout import PoolBinding
from .avsg_kidx_metadata import BankBuffers, KidxMetadata

_BANKS = frozenset(("kv", "rope"))
_QUANT_MODES = (1, 3, 5)
_MAX_POINTER = (1 << 64) - 1
_UNWRITTEN_PEER = -2  # Distinct from a correctly translated invalid lane (-1).
_CHECK_PARTS = 32
_CHECK_WORDS = 8  # int64 words per AIV. Keep each writer on its own cache line.
_VERDICT_LINES = 3  # phase, error and publish have independent reset-to-zero fields.


@dataclass(frozen=True)
class Bucket:
    """The session fixes the device, context and registered layout. Each lane owns one slot."""

    layer: int
    batch: int
    capacity: int
    quant_mode: int
    stream: int
    tile: int | None = None
    lane: int = 0

    def __post_init__(self):
        # bool and float keys can otherwise compare equal to an existing integer key.
        fields = (self.layer, self.batch, self.capacity, self.quant_mode, self.stream, self.lane)
        if any(type(x) is not int for x in fields):
            raise ValueError("expected integer bucket fields")
        if self.quant_mode not in _QUANT_MODES or not 0 < self.stream <= _MAX_POINTER or self.lane < 0:
            raise ValueError("invalid Q1 bucket")
        if self.tile is not None and type(self.tile) is not int:
            raise ValueError("invalid tile")


class BatchState(NamedTuple):
    phase: torch.Tensor
    error: torch.Tensor
    first_i: torch.Tensor
    publish: torch.Tensor

    def reset(self):
        self.publish.zero_()
        self.phase.zero_()
        self.error.zero_()
        self.first_i.fill_(-1)


def _checked_state(first_i: torch.Tensor) -> tuple[BatchState, torch.Tensor, torch.Tensor]:
    # One fill covers the zero-valued verdict fields and all precheck writers.
    # Keep each field on its own line and first_i separate for its -1 sentinel.
    block = torch.zeros((_VERDICT_LINES + _CHECK_PARTS, _CHECK_WORDS), dtype=torch.int64, device=first_i.device)
    if block.data_ptr() % (_CHECK_WORDS * block.element_size()):
        raise ValueError("precheck storage must be cache-line aligned")
    phase, error, publish = (row[:1] for row in block[:_VERDICT_LINES].view(torch.int32))
    return BatchState(phase, error, first_i, publish), block[_VERDICT_LINES:], block


class ResidentBuffers(NamedTuple):
    bridge: Q1Bridge
    lengths: torch.Tensor
    kv: BankBuffers
    rope: BankBuffers
    state: BatchState
    bases: torch.Tensor | None = None
    partials: torch.Tensor | None = None
    row_partials: torch.Tensor | None = None
    reset_block: torch.Tensor | None = None

    def reset(self):
        if self.reset_block is None:
            self.state.reset()
        else:
            self.reset_block.zero_()  # A skipped shard must not reuse an old success.
            self.state.first_i.fill_(-1)
        if self.row_partials is not None:
            self.row_partials.zero_()
        for bank in (self.kv, self.rope):
            # A missed launch cannot reuse last step's packets. The translation
            # overwrites the remaining columns, including the aligned tail.
            bank.cnt.zero_()
            bank.local.zero_()
            if self.bases is not None:
                # Detect a skipped bank even on two consecutive all-hit steps.
                bank.dev.fill_(_UNWRITTEN_PEER)

    def allocations(self):
        # Table views and the shared kidx/len are accounted for exactly once.
        yield from self.bridge.out
        yield self.lengths
        for bank in (self.kv, self.rope):
            yield bank.aux
            yield bank.local
        if self.reset_block is None:
            yield from self.state
        else:
            yield self.reset_block
            yield self.state.first_i
        if self.bases is not None:
            yield self.bases
        if self.row_partials is not None:
            yield self.row_partials

    def layout(self):
        # HIXL records contain raw pointers. Even a same-shaped Tensor.set_
        # would otherwise silently detach a view from the installed records.
        views = (*self.allocations(), *self.kv.tables, *self.rope.tables)
        if self.reset_block is not None:
            views += (self.state.phase, self.state.error, self.state.publish, self.partials)
        return tuple((t.data_ptr(), t.shape, t.stride(), t.dtype, t.device) for t in views)


@dataclass(frozen=True, eq=False)
class Ticket:
    bucket: Bucket
    step: BridgeStep


@dataclass
class _Slot:
    buffers: ResidentBuffers
    layout: tuple
    stream_id: int | None
    ticket: Ticket | None = None
    inputs: tuple[torch.Tensor, ...] = ()
    started: bool = False
    quarantined: bool = False
    completed: set[str] = field(default_factory=set)

    def reclaim(self):
        self.ticket = None
        self.inputs = ()
        self.started = False
        self.quarantined = False
        self.completed.clear()


class ResidentPool:
    """One device/context and registration snapshot. Serialize operations on the scheduler.

    Forward final-consumer notifications to that owner. A launch return or an
    object going out of scope is never a completion. Keep the pool until close succeeds.
    """

    def __init__(self, manifest: dict, *, device, context: int, launch, metadata_library, translate_and_check=None):
        if not isinstance(manifest, dict) or type(context) is not int or not 0 < context <= _MAX_POINTER:
            raise ValueError("invalid manifest or context")
        self._manifest = {"deinterleave": deepcopy(manifest["deinterleave"])} if "deinterleave" in manifest else {}
        self._device = torch.device(device)
        if self._device.type not in ("cpu", "npu") or (self._device.type == "npu" and self._device.index is None):
            raise ValueError("resident buffers require a concrete device")
        self._context = context
        self._launch = launch
        if translate_and_check is not None and not callable(translate_and_check):
            raise TypeError("expected a dual-bank launcher")
        self._translate_and_check = translate_and_check
        self._library = metadata_library
        self._metadata = None
        self._slots: dict[Bucket, _Slot] = {}
        self._spans: list[tuple[int, int]] = []
        self._last_sequence: dict[int, int] = {}
        self._closing = False
        self._binding = PoolBinding.bind(self._manifest["deinterleave"]) if self._manifest else None

    @property
    def binding(self) -> PoolBinding | None:
        return self._binding

    def _current_stream(self):
        return torch.npu.current_stream() if self._device.type == "npu" else None

    def _bind_rows(self, bridge):
        # The standalone bridge and CPU replay do not use a multi-block launcher.
        return bridge, None

    def reserve(self, key: Bucket) -> bool:
        """Allocate once per graph bucket, stream and lane, before any work is submitted."""
        if self._closing:
            raise RuntimeError("pool is retiring")
        if key in self._slots:
            return True
        if self.binding is None:
            return False
        if key.layer not in self.binding.layers:
            raise ValueError("unregistered layer")
        # Reading the raw ACL stream may drain the host queue. Bind it once,
        # before the first allocation or upload, never during step submission.
        stream = self._current_stream() if key.batch else None
        if stream is not None and (stream.device != self._device or stream.npu_stream != key.stream):
            raise ValueError("reserve on the bucket's device and stream")
        bridge = prepare_bridge(
            self._manifest,
            batch=key.batch,
            capacity=key.capacity,
            device=self._device,
            launch=self._launch,
            tile=key.tile,
        )
        if bridge is None:
            return False
        bridge, row_partials = self._bind_rows(bridge)
        if self._metadata is None:
            self._metadata = KidxMetadata(self._library)
        pool = self._manifest["deinterleave"]
        layer = next(layer for layer in pool["layers"] if layer["id"] == key.layer)
        lengths = torch.zeros_like(bridge.out.src_kidx)
        kv = self._metadata.build(pool, layer, "kv", key.stream, bridge, lengths)
        rope = self._metadata.build(pool, layer, "rope", key.stream, bridge, lengths)
        first_i = torch.full_like(bridge.out.first_i, -1)
        bases = None
        partials = None
        reset_block = None
        if self._translate_and_check is None:
            state = BatchState(
                torch.zeros_like(bridge.out.error),
                torch.zeros_like(bridge.out.error),
                first_i,
                torch.zeros_like(bridge.out.error),
            )
        else:
            # Use the registration snapshot, independently of both HIXL tiling images.
            bases = torch.tensor(
                [[t[name]["base"] + layer[f"{name}_offset"] for t in pool["targets"]] for name in ("kv", "rope")],
                dtype=torch.int64,
                device=self._device,
            )
            state, partials, reset_block = _checked_state(first_i)
        buffers = ResidentBuffers(bridge, lengths, kv, rope, state, bases, partials, row_partials, reset_block)
        slot = _Slot(buffers, buffers.layout(), stream.stream_id if stream is not None else None)
        self._register(buffers)
        self._slots[key] = slot
        return True

    def _register(self, new: ResidentBuffers):
        # PrepareLaunch validates one bank. Check both banks and all other live slots here.
        spans = self._spans.copy()
        for tensor in new.allocations():
            start = tensor.data_ptr()
            spans.append((start, start + tensor.nbytes))
        spans.sort()
        if any(end > start for (_, end), (start, _) in zip(spans, spans[1:])):
            raise ValueError("overlapping resident buffers")
        self._spans = spans

    def _check_inputs(self, tensors, device):
        # Check before clearing cnt/local. A view into a different in-flight
        # lane is equally unsafe. Include row gaps of non-contiguous page tables.
        for tensor in tensors:
            if not isinstance(tensor, torch.Tensor) or tensor.device != device or not tensor.numel():
                continue
            storage = tensor.untyped_storage()
            begin = storage.data_ptr()
            index = bisect_left(self._spans, (begin + storage.nbytes(),))
            if index and self._spans[index - 1][1] > begin:
                raise ValueError("input aliases resident storage")

    def acquire(self, key: Bucket, step: BridgeStep, *, context: int) -> Ticket:
        if type(context) is not int or context != self._context:
            raise ValueError("wrong device context")
        if self._closing or key not in self._slots:
            raise RuntimeError("pool is retiring or bucket was not reserved")
        slot = self._slots[key]
        if slot.ticket is not None:
            raise RuntimeError("bucket still in flight")
        tag = step.current
        if tag.pool != self.binding or tag.layer != key.layer or len(tag.owners) != key.batch or step.ready != tag:
            raise ValueError("stale registration, layer or ready tag")
        if tag.sequence <= self._last_sequence.get(key.layer, -1):
            raise ValueError("stale layer sequence")
        # A failed step also consumes its sequence across all streams and lanes.
        self._last_sequence[key.layer] = tag.sequence
        slot.ticket = Ticket(key, step)
        return slot.ticket

    def _active(self, ticket: Ticket) -> _Slot:
        slot = self._slots.get(ticket.bucket)
        if slot is None or slot.ticket is not ticket:
            raise ValueError("stale or foreign ticket")
        return slot

    def run_bridge(self, ticket: Ticket, *, mapped: bool, **inputs) -> ResidentBuffers:
        """Start once on the owning stream. M2 invalidates and fills the entire kidx and dst."""
        slot = self._active(ticket)
        if self._closing or slot.started or slot.quarantined:
            raise RuntimeError("pool retiring, step already started or quarantined")
        buffers = slot.buffers
        slot.started = True
        try:
            if type(mapped) is not bool:
                raise ValueError("expected an explicit bridge path")
            if slot.stream_id is not None:
                stream = self._current_stream()
                if stream is None or stream.device != self._device or stream.stream_id != slot.stream_id:
                    raise RuntimeError("bridge submitted on a different device or stream")
            if buffers.layout() != slot.layout:
                self._closing = True
                raise RuntimeError("resident storage changed, rebuild the pool")
            # Queued launches may retain only raw pointers, even on partial failure.
            # The ticket owns hot_regions. Keep the other inputs until release or drain.
            slot.inputs = tuple(inputs.values())
            self._check_inputs((*slot.inputs, ticket.step.hot_regions), buffers.bridge.device)
            buffers.reset()
            run = buffers.bridge.from_main if mapped else buffers.bridge.from_indexer
            run(step=ticket.step, **inputs)
            if self._translate_and_check is not None:
                self._translate_and_check(buffers, inputs["mapping"], inputs["counts"], ticket.step.hot_regions)
        except Exception:
            slot.quarantined = True
            raise
        return buffers

    def complete(self, ticket: Ticket, bank: str):
        """Acknowledge the last consumer of one bank, including all of its chunks."""
        slot = self._active(ticket)
        if not slot.started or slot.quarantined or bank not in _BANKS or bank in slot.completed:
            raise ValueError("unexpected bank completion")
        slot.completed.add(bank)

    def release(self, ticket: Ticket):
        """Caller has consumed the batch result. This never grants permission to publish."""
        slot = self._active(ticket)
        if slot.quarantined or slot.completed != _BANKS:
            raise RuntimeError("not safe to reuse")
        slot.reclaim()

    def quarantine(self, ticket: Ticket):
        """Stop normal reclamation after partial submission, asynchronous failure or timeout."""
        self._active(ticket).quarantined = True

    def drained(self, ticket: Ticket):
        """Caller has read the failure and verified all outstanding accesses have ended."""
        slot = self._active(ticket)
        if not slot.quarantined:
            raise RuntimeError("drain requires a quarantined step")
        slot.reclaim()

    def close(self) -> bool:
        """Reject new work immediately. Retry after final consumers or explicit drain."""
        self._closing = True
        if any(slot.ticket is not None for slot in self._slots.values()):
            return False
        self._slots.clear()
        self._spans.clear()
        self._metadata = None
        return True
