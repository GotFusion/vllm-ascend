# SPDX-License-Identifier: Apache-2.0
"""Serial CPU replay of the sharded precheck and reduction. No concurrency or device cache model."""

import ctypes
import subprocess
from pathlib import Path

import numpy as np
import pytest

OP = Path(__file__).resolve().parents[3] / "csrc/attention/fused_quant_lightning_indexer_avsg_match"
BATCH, TOPK, CAPACITY = 2, 2048, 4096
STRIPE, ROWS, TILE = 128, 512, 320
PADDED = (BATCH * TOPK + TILE - 1) // TILE * TILE
INPUT, ADDRESS, STALE = 3, 4, 5
SHARDS, PARTIAL_WORDS = 32, 8
BLOCKS = range(SHARDS)


@pytest.fixture(scope="module")
def precheck(tmp_path_factory):
    lib = tmp_path_factory.mktemp("avsg_precheck") / "precheck.so"
    subprocess.run(
        [
            "c++",
            "-x",
            "c++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-attributes",
            "-fsanitize=undefined",
            "-fsanitize-undefined-trap-on-error",
            "-shared",
            "-fPIC",
            f"-I{OP / 'tests/bridge_stub'}",
            f"-I{OP / 'deinterleave'}",
            "-",
            "-o",
            lib,
        ],
        input=(
            b'#include "avsg_kidx_precheck.asc"\n'
            b'extern "C" void SelectBlock(unsigned i) { AscendC::ReplayBlock() = i; }\n'
        ),
        check=True,
    )
    kernels = ctypes.CDLL(str(lib))
    kernels.SelectBlock.argtypes = [ctypes.c_uint]
    kernels.AvsgKidxPrecheck.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_uint32] * 5
    kernels.AvsgKidxFinish.argtypes = [ctypes.c_void_p] * 5
    for fn in (kernels.SelectBlock, kernels.AvsgKidxPrecheck, kernels.AvsgKidxFinish):
        fn.restype = None
    return kernels


class Batch:
    def __init__(self, targets):
        self.counts = np.zeros(BATCH, np.int32)
        self.src = np.empty(PADDED, np.int64)
        self.dst = np.empty(PADDED, np.int32)
        self.mapping = np.full((BATCH, 1, TOPK, 2), -123, np.int32)
        self.regions = np.array([2, 0], np.int32)
        self.bridge_error = np.zeros(1, np.int32)
        self.bridge_first = np.full(1, -1, np.int64)
        self.kv, self.rope = np.empty((2, 4, PADDED), np.int64)
        # Nonuniform gaps above the 32-bit address range.
        peer = np.arange(1, targets + 1, dtype=np.int64)
        self.bases = np.stack((peer**2 + 10, peer**2 + 1000)) << 32
        self.state = tuple(np.zeros(1, dtype) for dtype in (np.int32, np.int32, np.int64, np.int32))
        self.partials = np.empty((SHARDS, PARTIAL_WORDS), np.int64)
        self.populate()

    def populate(self, *, all_hit=False):
        self.bridge_error.fill(0)
        self.bridge_first.fill(-1)
        self.counts.fill(0)
        self.src.fill(-1)
        self.dst.fill(-1)
        for bank in (self.kv, self.rope):
            bank[:] = np.array([0, -1, 0, 0])[:, None]
        if all_hit:
            return
        self.counts[:] = (2, 1)
        targets = self.bases.shape[1]
        # Start from peer-local coordinates and reconstruct the original global row.
        for i, peer, local in ((0, 0, 0), (1, 1, STRIPE), (TOPK, targets - 1, ROWS - 1)):
            stripe, inner = divmod(local, STRIPE)
            self.src[i] = (stripe * targets + peer) * STRIPE + inner
            self.dst[i] = self.regions[i // TOPK] * CAPACITY + i % TOPK
            self.mapping.reshape(-1, 2)[i, 1] = self.dst[i]
            self.kv[:, i] = self.bases[0, peer] + local * 1024, peer, 1024, 1
            self.rope[:, i] = self.bases[1, peer] + local * 128, peer, 128, 1

    def check(self, kernels, error=0, first=-1, *, initial=(0, 0, -1, 0), phase=2, order=BLOCKS):
        for field, value in zip(self.state, initial):
            field.fill(value)
        self.partials.fill(0)
        args = (
            self.counts,
            self.src,
            self.dst,
            self.mapping,
            self.regions,
            self.bridge_error,
            self.bridge_first,
            self.kv,
            self.rope,
            self.bases,
            self.partials,
        )
        pointers = [a.ctypes.data for a in args]
        for block in order:
            kernels.SelectBlock(block)
            kernels.AvsgKidxPrecheck(*pointers, BATCH, CAPACITY, PADDED, self.bases.shape[1], ROWS)
        kernels.SelectBlock(0)
        kernels.AvsgKidxFinish(self.partials.ctypes.data, *(field.ctypes.data for field in self.state))
        assert tuple(field[0] for field in self.state) == (phase, error, first, 0)


@pytest.mark.parametrize("targets", [4, 8, 12])
def test_dual_bank_recovery(precheck, targets):
    batch = Batch(targets)
    batch.check(precheck)
    batch.rope[0, TOPK] -= 128  # Valid peer and alignment, wrong local row.
    batch.check(precheck, ADDRESS, TOPK)
    batch.bridge_error[0], batch.bridge_first[0] = INPUT, 1
    batch.counts[0] = -1
    batch.check(precheck, INPUT, 1)
    batch.populate(all_hit=True)
    batch.check(precheck)
    batch.kv[1, :] = -2  # Missed translation on an all-hit step.
    batch.check(precheck, STALE, 0)
    batch.populate()
    batch.check(precheck)


@pytest.mark.parametrize("count", [-1, TOPK + 1])
def test_reject_invalid_prefix_before_reading_mapping(precheck, count):
    batch = Batch(4)
    batch.counts[1] = count
    batch.dst[0] = -1
    batch.check(precheck, INPUT, TOPK)


@pytest.mark.parametrize("field", ["mapping", "owner"])
def test_bad_destination(precheck, field):
    batch = Batch(8)
    if field == "mapping":
        batch.mapping[1, 0, 0, 1] += 1
    else:
        batch.regions[1] += 1
    batch.check(precheck, INPUT, TOPK)


@pytest.mark.parametrize("bank", ["kv", "rope"])
@pytest.mark.parametrize(
    "column,index,value,error",
    [(0, 1, 0, ADDRESS), (1, TOPK, 0, ADDRESS), (2, 0, 1, ADDRESS), (3, 1, 0, STALE), (1, PADDED - 1, -2, STALE)],
)
def test_bad_packet_or_stale_tail(precheck, bank, column, index, value, error):
    batch = Batch(12)
    getattr(batch, bank)[column, index] = value
    batch.check(precheck, error, index)


def test_preserve_prior_error_and_clear_publish(precheck):
    batch = Batch(4)
    batch.bridge_error[0] = INPUT
    batch.check(precheck, 2, 17, initial=(1, 2, 17, 1), phase=1)


@pytest.mark.parametrize("field", ["src", "dst"])
def test_dirty_padding(precheck, field):
    batch = Batch(8)
    getattr(batch, field)[-1] = 0
    batch.check(precheck, STALE, PADDED - 1)


@pytest.mark.parametrize("source", [-1, 4 * ROWS, np.iinfo(np.int64).max])
def test_source_outside_registered_rows(precheck, source):
    batch = Batch(4)
    batch.src[TOPK] = source
    batch.check(precheck, ADDRESS, TOPK)


@pytest.mark.parametrize("stride", [1, -1, 7])
def test_first_error_independent_of_shard_order(precheck, stride):
    batch = Batch(8)
    batch.rope[0, 1] -= 128
    batch.mapping[1, 0, 0, 1] += 1
    batch.kv[1, -1] = -2
    order = [(SHARDS - 1 + i * stride) % SHARDS for i in BLOCKS]
    batch.check(precheck, ADDRESS, 1, order=order)


@pytest.mark.parametrize("missing", [0, SHARDS // 2, SHARDS - 1])
def test_missing_shard_cannot_reuse_previous_success(precheck, missing):
    batch = Batch(4)
    batch.populate(all_hit=True)
    batch.check(precheck)
    batch.check(precheck, STALE, order=[i for i in BLOCKS if i != missing])
    batch.check(precheck)
