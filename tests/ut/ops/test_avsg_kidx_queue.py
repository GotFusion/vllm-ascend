# SPDX-License-Identifier: Apache-2.0
"""Check C record packing and delayed submission without Torch NPU, CANN or HIXL."""

import importlib.util
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tests.ut.ops.test_avsg_deinterleave_buffers import STREAM
from tests.ut.ops.test_avsg_kidx_bridge import OP, ROOT


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    directory = ROOT / "vllm_ascend/attention"
    spec = importlib.util.spec_from_file_location(
        "avsg_queue_ut", directory / "avsg_kidx_queue.py", submodule_search_locations=[str(directory)]
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {spec.name: module}):
        spec.loader.exec_module(module)

    build = tmp_path_factory.mktemp("queue")
    for header in (
        "c10/util/Exception.h",
        "torch_npu/csrc/core/npu/NPUStream.h",
        "torch_npu/csrc/framework/OpCommand.h",
    ):
        path = build / header
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    lib = build / "queue.so"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fPIC",
            "-shared",
            "-fsanitize=undefined",
            "-fsanitize-undefined-trap-on-error",
            f"-I{build}",
            f"-I{OP / 'deinterleave/host'}",
            OP / "tests/hixl_host/queue_stub.cpp",
            "-o",
            lib,
        ],
        check=True,
    )
    return module, lib


def make_step(stream=STREAM, blocks=13):
    def scalar(value=0, dtype=torch.int32):
        return torch.tensor([value], dtype=dtype)

    def bank(offset):
        return SimpleNamespace(rva=scalar(), launch=(stream, offset + 66560, offset + 65536, blocks))

    out = (scalar(), scalar(), scalar(5), scalar(-1, torch.int64))
    return SimpleNamespace(
        bridge=SimpleNamespace(batch=2, capacity=4096, padded=4160, pool_rows=2048, out=out),
        kv=bank(0),
        rope=bank(131072),
        bases=torch.zeros((2, 4), dtype=torch.int64),
        partials=torch.zeros((32, 8), dtype=torch.int64),
        state=(scalar(), scalar(), scalar(-1, torch.int64), scalar()),
    )


@pytest.mark.parametrize("fail_at,trace", [(0, 1234), (2, -12), (3, -123)])
def test_queued_records_outlive_python_call(api, fail_at, trace):
    module, lib = api
    queue = module._Queue(lib, lib)
    batch = make_step()
    mapping, counts, hot, regions = torch.zeros((4, 1), dtype=torch.int32).unbind()
    scratch = torch.zeros((2, 8), dtype=torch.int64)
    queue.bridge(
        mapping, counts, hot, None, None, None, regions, *batch.bridge.out, 2, 4096, 0, 0, 2048, 4160, scratch=scratch
    )
    queue.translate(batch, mapping, counts, regions)
    assert batch.bridge.out[2] == 5
    assert queue.lib.Replay(fail_at) == trace
    assert batch.bridge.out[2] == 0 and batch.state[0] == (0 if fail_at else 2)
    assert batch.state[3] == 0
    queue.close()
    assert not queue.handle.value


def test_reject_invalid_bank_and_wrong_consumer_stream(api):
    module, lib = api
    queue = module._Queue(lib, lib)
    t = torch.zeros(1)
    with pytest.raises(RuntimeError, match="Host error 1"):
        queue.translate(make_step(blocks=0), t, t, t)
    assert queue.lib.Replay(0) == 0
    batch = make_step(STREAM + 1)
    queue.translate(batch, t, t, t)
    # Callback rejects the changed stream before issuing either bank.
    assert queue.lib.Replay(0) == -1 and batch.state[0] == 0
    queue.close()
