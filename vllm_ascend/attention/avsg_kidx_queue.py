# SPDX-License-Identifier: Apache-2.0
"""Private Q1 launcher. No HIXL or device dependency is loaded on the original G path."""

import ctypes
from ctypes import POINTER, Structure, byref, c_char_p, c_int32, c_uint32, c_void_p
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch

from .avsg_deinterleave_buffers import ResidentBuffers, ResidentPool
from .avsg_kidx_metadata import _Launch

_BRIDGE_ARGS = 11
_CHECK_ARGS = 15
_MAX_ROW_WRITERS = 32
_ROW_WORDS = 8


class _BridgeCall(Structure):
    _fields_ = [("args", c_void_p * (_BRIDGE_ARGS + 1))] + [
        (field, c_uint32) for field in ("batch", "capacity", "width", "stride", "rows", "padded")
    ]


class _CheckCall(Structure):
    _fields_ = [("args", c_void_p * _CHECK_ARGS)] + [
        (field, c_uint32) for field in ("batch", "capacity", "padded", "targets", "rows_per_target")
    ]


def _check(code, stage):
    if code:
        raise RuntimeError(f"AVSG {stage} failed (Host error {code})")


class _Queue:
    """C ABI for the optional Torch queue. ResidentPool owns every tensor referenced here."""

    def __init__(self, queue_library, hixl_library):
        if not Path(queue_library).is_absolute() or not Path(hixl_library).is_absolute():
            raise ValueError("expected absolute AVSG and HIXL library paths")
        lib = ctypes.CDLL(str(queue_library))
        lib.AvsgHixlOpen.argtypes = [c_char_p, POINTER(c_void_p)]
        lib.AvsgHixlClose.argtypes = [POINTER(c_void_p)]
        lib.AvsgQueueBridgeV2.argtypes = [POINTER(_BridgeCall)]
        lib.AvsgQueueBanksV2.argtypes = [c_void_p, c_void_p, POINTER(_Launch), POINTER(_Launch), POINTER(_CheckCall)]
        lib.AvsgHixlOpen.restype = lib.AvsgQueueBridgeV2.restype = lib.AvsgQueueBanksV2.restype = c_int32
        lib.AvsgHixlClose.restype = None
        self.lib = lib
        self.handle = c_void_p()
        _check(lib.AvsgHixlOpen(bytes(Path(hixl_library)), byref(self.handle)), "HIXL open")

    def bridge(self, *args, scratch=None):
        tensors, sizes = args[:_BRIDGE_ARGS], args[_BRIDGE_ARGS:]
        call = _BridgeCall(tuple(t.data_ptr() if t is not None else None for t in (*tensors, scratch)), *sizes)
        _check(self.lib.AvsgQueueBridgeV2(byref(call)), "bridge enqueue")

    def translate(self, buffers: ResidentBuffers, mapping, counts, regions):
        bridge = buffers.bridge
        src, dst, error, first = bridge.out
        kv, rope = buffers.kv, buffers.rope
        stream, *a = kv.launch
        other, *b = rope.launch
        if stream != other or buffers.bases is None or buffers.partials is None:
            raise ValueError("missing checked buffers or inconsistent bank streams")
        targets = buffers.bases.size(1)
        # rva starts the four contiguous int64 columns in each validated aux image.
        tensors = (
            counts,
            src,
            dst,
            mapping,
            regions,
            error,
            first,
            kv.rva,
            rope.rva,
            buffers.bases,
            *buffers.state,
            buffers.partials,
        )
        call = _CheckCall(
            tuple(t.data_ptr() for t in tensors),
            bridge.batch,
            bridge.capacity,
            bridge.padded,
            targets,
            bridge.pool_rows // targets,
        )
        _check(
            self.lib.AvsgQueueBanksV2(self.handle, stream, byref(_Launch(*a)), byref(_Launch(*b)), byref(call)),
            "translation enqueue",
        )

    def close(self):
        if self.handle.value:
            self.lib.AvsgHixlClose(byref(self.handle))


class QueuedResidentPool(ResidentPool):
    """Q1 bridge, KV/RoPE translation and precheck only. Never issues READ or publishes status."""

    def __init__(self, manifest, *, device, context, queue_library, hixl_library):
        self._queue = None
        self._queue_path = queue_library
        self._hixl_path = hixl_library
        super().__init__(
            manifest,
            device=device,
            context=context,
            launch=self._bridge,
            metadata_library=queue_library,
            translate_and_check=self._translate,
        )
        if self._device.type != "npu":
            raise ValueError("the asynchronous queue requires an NPU")

    def reserve(self, key):
        if not self._closing and self.binding is not None and key.batch and self._queue is None:
            self._queue = _Queue(self._queue_path, self._hixl_path)
        return super().reserve(key)

    def _bridge(self, *args):
        self._queue.bridge(*args)

    def _bind_rows(self, bridge):
        if bridge.batch == 1:
            return bridge, None
        shape = (min(bridge.batch, _MAX_ROW_WRITERS), _ROW_WORDS)
        scratch = torch.empty(shape, dtype=torch.int64, device=bridge.device)
        if scratch.data_ptr() % (_ROW_WORDS * scratch.element_size()):
            raise ValueError("row scratch must be cache-line aligned")
        return replace(bridge, launch=partial(self._queue.bridge, scratch=scratch)), scratch

    def _translate(self, *args):
        self._queue.translate(*args)

    def close(self) -> bool:
        if not super().close():
            return False
        if self._queue is not None:
            self._queue.close()
        return True
