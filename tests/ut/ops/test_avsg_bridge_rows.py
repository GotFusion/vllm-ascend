# SPDX-License-Identifier: Apache-2.0
"""Serial CPU replay of row shards against the original Q1 kernel, without a cache or concurrency model."""

import ctypes
import subprocess

import pytest
import torch

from tests.ut.ops import test_avsg_bridge_recovery as recovery
from tests.ut.ops import test_avsg_kidx_bridge as harness

MAX_BLOCKS, RECORD_WORDS = 32, 8
INPUT, STALE = 3, 5
K = harness.K


@pytest.fixture(scope="module")
def serial(tmp_path_factory):
    return harness.compile_bridge(tmp_path_factory.mktemp("single_bridge"))


@pytest.fixture(scope="module")
def kernels(tmp_path_factory):
    lib = tmp_path_factory.mktemp("row_bridge") / "rows.so"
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
            f"-I{harness.OP / 'tests/bridge_stub'}",
            f"-I{harness.OP / 'deinterleave'}",
            "-",
            "-o",
            lib,
        ],
        input=(
            b'#include "avsg_kidx_rows.asc"\nextern "C" void SelectBlock(unsigned i) { AscendC::ReplayBlock() = i; }\n'
        ),
        check=True,
    )
    ops = ctypes.CDLL(str(lib))
    ops.SelectBlock.argtypes = [ctypes.c_uint]
    ops.AvsgKidxBridgeRows.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_uint32] * 6
    ops.AvsgKidxBridgeFinish.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_uint32] * 2
    for fn in (ops.SelectBlock, ops.AvsgKidxBridgeRows, ops.AvsgKidxBridgeFinish):
        fn.restype = None
    return ops


def row_launcher(kernels, batch):
    blocks = min(batch, MAX_BLOCKS)
    partials = torch.empty((blocks, RECORD_WORDS), dtype=torch.int64)

    def run(*args, skip=None):
        pointers = [t.data_ptr() if t is not None else None for t in args[:11]]
        sizes = args[11:]
        assert sizes[0] == batch
        partials.zero_()
        for block in reversed(range(blocks)):
            if block != skip:
                kernels.SelectBlock(block)
                kernels.AvsgKidxBridgeRows(*pointers, partials.data_ptr(), *sizes)
        kernels.SelectBlock(0)
        kernels.AvsgKidxBridgeFinish(*pointers[7:], partials.data_ptr(), batch, sizes[-1])

    return run


@pytest.mark.parametrize("capacity", [4096, 8192])
@pytest.mark.parametrize("mapped", [False, True], ids=["indexer", "main"])
def test_rows_match_single_through_faults(serial, kernels, capacity, mapped):
    api = harness.load_bridge()
    expected = recovery.replay(api, serial, capacity, mapped)
    actual = recovery.replay(api, row_launcher(kernels, 2), capacity, mapped)
    for left, right in zip(expected, actual, strict=True):
        assert left == right, left.label


@pytest.mark.parametrize("batch", [8, MAX_BLOCKS + 1])
def test_full_prefix_missing_block_and_first_error(serial, kernels, batch):
    capacity = harness.CAPACITY
    padded = (batch * K + recovery.TILE - 1) // recovery.TILE * recovery.TILE
    regions = torch.arange(batch, dtype=torch.int32)
    hot = torch.arange(batch * capacity // harness.PAGE, dtype=torch.int32).view(batch, -1)
    mapping = torch.empty((batch, 1, K, 2), dtype=torch.int32)
    mapping[:, 0, :, 0] = torch.arange(K, dtype=torch.int32)
    mapping[:, 0, :, 1] = regions[:, None] * capacity + mapping[:, 0, :, 0]
    counts = torch.full((batch,), K, dtype=torch.int32)
    sizes = batch, capacity, 0, 0, K, padded
    inputs = mapping, counts, hot, None, None, None, regions
    out = tuple(
        torch.full((n,), 99, dtype=t)
        for n, t in ((padded, torch.int64), (padded, torch.int32), (1, torch.int32), (1, torch.int64))
    )
    expected = tuple(torch.empty_like(t) for t in out)
    rows = row_launcher(kernels, batch)

    def compare(code, first):
        serial(*inputs, *expected, *sizes)
        rows(*inputs, *out, *sizes)
        assert all(torch.equal(a, b) for a, b in zip(out, expected))
        assert (out[2].item(), out[3].item()) == (code, first)

    compare(0, -1)
    rows(*inputs, *out, *sizes, skip=1)
    assert (out[2].item(), out[3].item()) == (STALE, -1)
    assert out[0].eq(-1).all() and out[1].eq(-1).all()
    compare(0, -1)
    # With 33 requests, block zero visits row 32. Row 1 must still win.
    mapping[-1, 0, 0, 0] = -1
    mapping[1, 0, 1, 1] = mapping[1, 0, 0, 1]
    compare(INPUT, K + 1)
    counts[-1] = -1
    # No row may read mapping when a later count is invalid, even in a different block.
    inputs = (None, *inputs[1:])
    compare(INPUT, (batch - 1) * K)
    counts.zero_()
    compare(0, -1)
