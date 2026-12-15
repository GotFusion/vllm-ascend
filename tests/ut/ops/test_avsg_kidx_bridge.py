# SPDX-License-Identifier: Apache-2.0
"""Run the standalone bridge source with CPU pointers. No CANN or vLLM runtime."""

import ctypes
import importlib.util
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch

from tests.ut.ops import test_avsg_deinterleave_contract as reference

ROOT = Path(__file__).resolve().parents[3]
OP = ROOT / "csrc/attention/fused_quant_lightning_indexer_avsg_match"
PAGE, K = reference.PAGE, reference.TOPK
CAPACITY = 4096


@pytest.fixture(scope="module")
def api():
    return load_bridge()


def load_bridge():
    # Load this private package in isolation to avoid the plugin's vLLM bootstrap.
    directory = ROOT / "vllm_ascend/attention"
    spec = importlib.util.spec_from_file_location(
        "avsg_bridge_ut", directory / "avsg_deinterleave.py", submodule_search_locations=[str(directory)]
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {spec.name: module}):
        spec.loader.exec_module(module)
    return module


@pytest.fixture
def manifest():
    return json.loads(Path(__file__).with_name("avsg_deinterleave_v1.json").read_text())


@pytest.fixture(scope="module")
def launch(tmp_path_factory):
    return compile_bridge(tmp_path_factory.mktemp("avsg_bridge"))


def compile_bridge(build):
    # Only scalar GM access is replayed. This stub makes no claims about cache visibility.
    (build / "kernel_operator.h").write_text(
        """#include <cstdint>
#define __aicore__
#define __global__
#define __gm__
using GM_ADDR = uint8_t*;
namespace AscendC {
constexpr unsigned GetBlockIdx() { return 0; }
template<class T> struct GlobalTensor {
    T* p;
    void SetGlobalBuffer(T* base, unsigned) { p = base; }
    void SetValue(unsigned i, T value) { p[i] = value; }
};
enum class CacheLine { ENTIRE_DATA_CACHE };
enum class DcciDst { CACHELINE_OUT };
template<class T, CacheLine, DcciDst> void DataCacheCleanAndInvalid(GlobalTensor<T>) {}
}
"""
    )
    lib = build / "bridge.so"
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
            f"-I{build}",
            OP / "deinterleave/avsg_kidx_bridge.asc",
            "-o",
            lib,
        ],
        check=True,
    )
    kernel = ctypes.CDLL(str(lib)).AvsgKidxBridge
    kernel.restype = None
    kernel.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_uint32] * 6

    def run(*args):
        buffers, sizes = args[:10], args[10:]
        assert all(t is None or t.device.type == "cpu" for t in buffers)
        kernel(*(t.data_ptr() if t is not None else None for t in buffers), *sizes)

    return run


def make_inputs(device="cpu"):
    # Reordered owners, padded main page table, poisoned hash words and Indexer sources.
    hot = torch.arange(CAPACITY // PAGE, dtype=torch.int32, device=device)
    hot = torch.stack((hot + 2 * (CAPACITY // PAGE), hot))
    mapping = torch.full((2, 1, K, 2), -1, dtype=torch.int32, device=device)
    mapping[0, 0, 0, 0] = 257
    mapping[0, 0, 0, 1] = 2 * CAPACITY + 7
    mapping[1, 0, 0, 1] = 0
    candidate = torch.full((2, CAPACITY * 2), -1, dtype=torch.int32, device=device)
    candidate[0, 14] = (1 << 24) | 129
    candidate[1, 0] = 0
    return dict(
        mapping=mapping,
        counts=torch.ones((2, 1), dtype=torch.int32, device=device),
        hot_table=hot,
        candidate=candidate,
        main_table=torch.tensor([[0, 5, -1], [0, 1, -1]], dtype=torch.int32, device=device)[:, :2],
        seqused_k=torch.tensor([130, 1], dtype=torch.int32, device=device),
    )


@pytest.mark.parametrize("capacity", [4096, 8192])
def test_two_banks_both_entry_points(api, manifest, capacity, launch, monkeypatch):
    # Keep the original M0-1 byte writer, Match, row oracle and two-bank consumer.
    bridge = api.prepare_bridge(manifest, batch=1, capacity=capacity, device="cpu", launch=launch, tile=320)
    assert bridge.padded == 2240
    saved = tuple(t.data_ptr() for t in bridge.out)
    oracle = reference._bridge

    def compare(mapping, count, candidate, hot_base, main_pages, key_length, pool_rows):
        sources, targets = oracle(mapping, count, candidate, hot_base, main_pages, key_length, pool_rows)
        mapping = mapping.view(1, 1, K, 2)
        counts = torch.tensor([[count]], dtype=torch.int32)
        hot = torch.arange(hot_base // PAGE, (hot_base + capacity) // PAGE, dtype=torch.int32)[None]
        out = bridge.from_indexer(
            mapping,
            counts,
            hot,
            candidate=candidate[None],
            main_table=torch.tensor([main_pages], dtype=torch.int32),
            seqused_k=torch.tensor([key_length], dtype=torch.int32),
        )
        assert out.error.tolist() == [0] and out.first_i.tolist() == [-1]
        assert out.src_kidx.tolist() == sources + [-1] * (bridge.padded - K)
        assert out.dst.tolist() == targets + [-1] * (bridge.padded - count)
        # Feed a main-table result back in. No status or pages are available on this route.
        main = mapping.clone()
        main[0, 0, :, 0] = torch.tensor(sources, dtype=torch.int32)
        expected = tuple(t.clone() for t in out)
        for t in out:
            t.fill_(99)
        result = bridge.from_main(main, counts, hot)
        assert tuple(t.data_ptr() for t in result) == saved
        assert all(torch.equal(a, b) for a, b in zip(result, expected))
        return result.src_kidx[:K].tolist(), result.dst[:count].tolist()

    monkeypatch.setattr(reference, "_bridge", compare)
    reference.test_q1_write_match_translate_and_refill(manifest, capacity)


def test_reordered_owners_and_high_page(api, manifest, launch):
    bridge = api.prepare_bridge(manifest, batch=2, capacity=CAPACITY, device="cpu", launch=launch)
    args = make_inputs()
    before = {name: value.clone() for name, value in args.items()}
    out = bridge.from_indexer(**args)
    assert (bridge.tile, bridge.padded) == (128, 2 * K)
    assert out.src_kidx[::K].tolist() == [641, 0]
    assert out.dst[::K].tolist() == [2 * CAPACITY + 7, 0]
    assert (out.src_kidx.view(2, K)[:, 1:] == -1).all()
    assert (out.dst.view(2, K)[:, 1:] == -1).all()
    assert all(torch.equal(value, before[name]) for name, value in args.items())


@pytest.mark.parametrize(
    "name,index,bad,code,position",
    [
        ("counts", (1, 0), -1, 3, K),
        ("counts", (0, 0), K + 1, 3, 0),
        ("hot_table", (1, 1), 42, 3, K),
        ("mapping", (1, 0, 0, 1), -1, 3, K),
        ("candidate", (1, 0), -1, 4, K),
        ("main_table", (0, 1), 72, 4, 0),
        ("main_table", (0, 1), 1 << 25, 4, 0),
        ("seqused_k", 0, 129, 4, 0),
    ],
)
def test_batch_rejection(api, manifest, launch, name, index, bad, code, position):
    bridge = api.prepare_bridge(manifest, batch=2, capacity=CAPACITY, device="cpu", launch=launch)
    args = make_inputs()
    args[name][index] = bad
    for t in bridge.out:
        t.fill_(99)
    out = bridge.from_indexer(**args)
    assert out.error.tolist() == [code] and out.first_i.tolist() == [position]
    assert (out.src_kidx == -1).all() and (out.dst == -1).all()


def test_disabled_empty_and_missing_launcher(api, manifest):
    launch = Mock()
    with patch.object(torch, "empty", side_effect=AssertionError("unexpected allocation")):
        assert api.prepare_bridge({"peer": "legacy"}, batch=1, capacity=CAPACITY, device="cpu", launch=launch) is None
        assert api.prepare_bridge(manifest, batch=0, capacity=CAPACITY, device="cpu", launch=launch) is None
        with pytest.raises(ValueError, match="launcher"):
            api.prepare_bridge(manifest, batch=1, capacity=CAPACITY, device="cpu")
        for invalid in (None, {}, False, "v1"):
            with pytest.raises(ValueError, match="fields"):
                api.prepare_bridge({"deinterleave": invalid}, batch=1, capacity=CAPACITY, device="cpu", launch=launch)
    launch.assert_not_called()


@pytest.mark.parametrize("missing", ["version", "generation", "banks", "targets", "pool_id", "transport"])
def test_incomplete_manifest(api, manifest, missing):
    del manifest["deinterleave"][missing]
    with pytest.raises(ValueError, match="fields"):
        api.prepare_bridge(manifest, batch=1, capacity=CAPACITY, device="meta")


@pytest.mark.parametrize(
    "key,value",
    [
        ("version", True),
        ("generation", 1.0),
        ("pool_id", " "),
        ("layers", []),
        ("targets", []),
        ("rows_per_target", 1 << 30),
        ("stripe_rows", 64),
        ("extra", 0),
    ],
)
def test_strict_manifest(api, manifest, key, value):
    manifest["deinterleave"][key] = value
    with pytest.raises(ValueError):
        api.prepare_bridge(manifest, batch=1, capacity=CAPACITY, device="meta")


@pytest.mark.parametrize("key,value", [("capacity", 2048), ("batch", 129), ("tile", 324), ("tile", 5), ("tile", 0)])
def test_invalid_bucket(api, manifest, key, value):
    kwargs = dict(batch=2, capacity=CAPACITY, device="meta")
    kwargs[key] = value
    with pytest.raises(ValueError):
        api.prepare_bridge(manifest, **kwargs)


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_tensor_contract(api, manifest, device):
    launch = Mock()
    bridge = api.prepare_bridge(manifest, batch=2, capacity=CAPACITY, device=device, launch=launch)
    args = make_inputs(device)
    if device == "meta":
        out = bridge.from_indexer(**args)
        assert out is bridge.from_main(args["mapping"], args["counts"], args["hot_table"])
        assert [(t.shape, t.dtype) for t in out] == [
            ((2 * K,), torch.int64),
            ((2 * K,), torch.int32),
            ((1,), torch.int32),
            ((1,), torch.int64),
        ]
    for name, tensor in args.items():
        with pytest.raises(ValueError, match=name):
            bridge.from_indexer(**{**args, name: tensor.long()})
        with pytest.raises(ValueError, match=name):
            bridge.from_indexer(**{**args, name: tensor[:1]})
        with pytest.raises(ValueError, match="device"):
            bridge.from_indexer(**{**args, name: torch.empty_like(tensor, device="meta" if device == "cpu" else "cpu")})
        with pytest.raises(ValueError, match="stride|contiguous"):
            bridge.from_indexer(**{**args, name: tensor[:1].expand_as(tensor)})
    for name, tensor in bridge.out._asdict().items():
        with pytest.raises(ValueError, match=name):
            replace(bridge, out=bridge.out._replace(**{name: tensor.float()})).from_indexer(**args)
    with pytest.raises(ValueError, match="overlap"):
        bridge.from_indexer(**{**args, "counts": bridge.out.dst[2:4, None]})
    with pytest.raises(ValueError, match="overlap"):
        replace(bridge, out=bridge.out._replace(error=bridge.out.src_kidx.view(torch.int32)[1:2])).from_indexer(**args)
    unaligned = torch.empty(bridge.padded + 1, dtype=torch.int64, device=device)[1:]
    with pytest.raises(ValueError, match="aligned"):
        replace(bridge, out=bridge.out._replace(src_kidx=unaligned)).from_indexer(**args)
    launch.assert_not_called()


def test_unaligned_input(api, manifest):
    launch = Mock()
    bridge = api.prepare_bridge(manifest, batch=2, capacity=CAPACITY, device="cpu", launch=launch)
    args = make_inputs()
    args["counts"] = torch.frombuffer(bytearray(9), dtype=torch.int32, offset=1).view(2, 1)
    with pytest.raises(ValueError, match="misaligned"):
        bridge.from_indexer(**args)
    launch.assert_not_called()


def test_short_main_table_even_on_hit(api, manifest, launch):
    bridge = api.prepare_bridge(manifest, batch=2, capacity=CAPACITY, device="cpu", launch=launch)
    args = make_inputs()
    args["main_table"] = args["main_table"][:, :1]
    args["counts"].zero_()
    out = bridge.from_indexer(**args)
    assert out.error.tolist() == [3] and out.first_i.tolist() == [0]
    assert (out.src_kidx == -1).all()


def test_largest_bucket_already_mapped(api, manifest, launch):
    batch, capacity = 128, 8192
    bridge = api.prepare_bridge(manifest, batch=batch, capacity=capacity, device="cpu", launch=launch)
    assert bridge.padded == batch * K and bridge.tile == 256
    mapping = torch.zeros((batch, 1, K, 2), dtype=torch.int32)
    counts = torch.full((batch, 1), K, dtype=torch.int32)
    # Use the final slot in each region and repeat physical sources across owners.
    hot = torch.arange(batch * capacity // PAGE, dtype=torch.int32).reshape(batch, -1).flip(0)
    mapping[:, 0, :, 0] = torch.arange(K)
    mapping[:, 0, :, 1] = hot[:, :1] * PAGE + capacity - 1 - torch.arange(K)
    out = bridge.from_main(mapping, counts, hot)
    assert out.error.tolist() == [0]
    assert torch.equal(out.src_kidx, mapping[..., 0].flatten().long())
    assert torch.equal(out.dst, mapping[..., 1].flatten())
    mapping[-1, 0, -1, 1] = mapping[-1, 0, -2, 1]
    assert bridge.from_main(mapping, counts, hot) is out
    assert out.error.tolist() == [3] and out.first_i.tolist() == [batch * K - 1]
    assert (out.src_kidx == -1).all() and (out.dst == -1).all()


def test_signed_row_limit(api, manifest, launch):
    pool = manifest["deinterleave"]
    # Distinct peers may have the same virtual addresses. Exercise the inclusive int32 maximum row.
    pool["layers"] = pool["layers"][:1]
    pool["rows_per_target"] = 1 << 29
    for target in pool["targets"]:
        target["kv"].update(base=1 << 42, bytes=1 << 39)
        target["rope"].update(base=1 << 43, bytes=1 << 36)
    bridge = api.prepare_bridge(manifest, batch=2, capacity=CAPACITY, device="cpu", launch=launch)
    args = make_inputs()
    args["main_table"][0, 1] = (1 << 24) - 1
    args["candidate"][0, 14] = 255
    args["seqused_k"][0] = 256
    out = bridge.from_indexer(**args)
    assert out.error.tolist() == [0] and int(out.src_kidx[0]) == (1 << 31) - 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("extra", 0),
        ("base", 1 << 63),
        ("bytes", 0),
        ("access", "w"),
        ("channel", ""),
    ],
)
def test_invalid_registration(api, manifest, field, value):
    manifest["deinterleave"]["targets"][0]["kv"][field] = value
    with pytest.raises(ValueError):
        api.prepare_bridge(manifest, batch=1, capacity=CAPACITY, device="meta")
