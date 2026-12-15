# SPDX-License-Identifier: Apache-2.0
"""Initialization-only binding to the SDK-isolated AVSG metadata builder."""

import ctypes
from ctypes import POINTER, Structure, byref, c_int32, c_uint32, c_uint64, c_void_p
from pathlib import Path
from typing import NamedTuple

import torch

from .avsg_deinterleave import TOPK, Q1Bridge


class _Bank(Structure):
    # Mirror only avsg_kidx_metadata.h. HIXL's Tiling and IO stay in C++.
    _fields_ = [
        ("stream", c_void_p),
        ("bases", POINTER(c_uint64)),
        ("aux", c_uint64),
        ("indices", c_uint64),
        ("lengths", c_uint64),
        ("local", c_uint64),
        ("targets", c_uint32),
        ("rows_per_target", c_uint32),
        ("row_bytes", c_uint32),
        ("num_addr", c_uint32),
        ("tile", c_uint32),
    ]


class _Launch(Structure):
    _fields_ = [("io", c_uint64), ("tiling", c_uint64), ("blocks", c_uint32)]


class BankBuffers(NamedTuple):
    aux: torch.Tensor
    local: torch.Tensor
    rva: torch.Tensor
    dev: torch.Tensor
    pkt_len: torch.Tensor
    cnt: torch.Tensor
    launch: tuple[int, int, int, int]  # stream, IO, Tiling, blocks

    @property
    def tables(self):
        return self.rva, self.dev, self.pkt_len, self.cnt


class KidxMetadata:
    """Use the same builder for CPU images and device initialization before capture."""

    def __init__(self, path: str | Path):
        if not Path(path).is_absolute():
            raise ValueError("expected an absolute metadata library path")
        lib = ctypes.CDLL(str(path))
        self._size = lib.AvsgKidxAuxBytes
        self._size.argtypes = [c_uint32]
        self._size.restype = c_uint64
        self._init = lib.AvsgKidxInit
        self._init.argtypes = [POINTER(_Bank), c_void_p, c_uint64, POINTER(_Launch)]
        self._init.restype = c_int32

    def build(self, pool, layer, name, stream, bridge: Q1Bridge, lengths: torch.Tensor) -> BankBuffers:
        """Called once per bank with a validated, frozen pool and layer."""
        count = len(pool["targets"])
        offset = layer[f"{name}_offset"]
        bases = (c_uint64 * count)(*(t[name]["base"] + offset for t in pool["targets"]))
        size = self._size(bridge.padded)
        if not size:
            raise ValueError("invalid padded table length")
        image = torch.empty(size, dtype=torch.uint8, device="cpu")
        aux = image if bridge.device.type == "cpu" else torch.empty_like(image, device=bridge.device)
        local = torch.zeros_like(lengths)
        bank = _Bank(
            stream,
            bases,
            aux.data_ptr(),
            bridge.out.src_kidx.data_ptr(),
            lengths.data_ptr(),
            local.data_ptr(),
            count,
            pool["rows_per_target"],
            pool["banks"][name]["row_bytes"],
            bridge.batch * TOPK,
            bridge.tile,
        )
        launch = _Launch()
        code = self._init(byref(bank), image.data_ptr(), size, byref(launch))
        if code:
            raise ValueError(f"failed to prepare {name} HIXL metadata (Host error {code})")
        if aux is not image:
            aux.copy_(image)
        # v2 maxPkt=1 ends in four adjacent int64 columns. Views own no extra storage.
        tables = aux.view(torch.int64)[-4 * bridge.padded :].view(4, bridge.padded)
        return BankBuffers(aux, local, *tables.unbind(), (stream, launch.io, launch.tiling, launch.blocks))
