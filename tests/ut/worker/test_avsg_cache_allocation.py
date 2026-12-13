# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.core.kv_cache_utils import get_kv_cache_config_from_groups
from vllm.v1.kv_cache_interface import KVCacheGroupSpec, UniformTypeKVCacheSpecs
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention.avsg_transport import AvsgTransport
from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
    get_avsg_cache_block_limit,
)
from vllm_ascend.worker import worker as worker_module
from vllm_ascend.worker.v2 import attn_utils, utils


@pytest.fixture(params=[torch.bfloat16, torch.int8])
def cache_specs(request):
    # Two main layers share one logical indexer; each manager page spans two kernel pages.
    main = AscendMLAAttentionSpec(
        block_size=256, num_kv_heads=1, head_size=576, dtype=torch.bfloat16, store_on_peer=True
    )
    indexer = AscendSFAIndexerCacheSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=128,
        dtype=request.param,
        scale_dim=int(request.param == torch.int8),
        scale_dtype=torch.float16,
    )
    specs = {"main.0": main, "main.1": main, "indexer.0": indexer}
    group = KVCacheGroupSpec(list(specs), UniformTypeKVCacheSpecs(block_size=256, kv_cache_specs=specs))
    return specs, group


@pytest.mark.parametrize(("indexer_budget_blocks", "peer_pages", "limit"), [(9, 7, 3), (2, 9, 2)])
@pytest.mark.parametrize("pd", [False, True])
def test_worker_sizes_logical_pool_and_guards_overrides(
    monkeypatch, cache_specs, indexer_budget_blocks, peer_pages, limit, pd
):
    specs, group = cache_specs
    cache_config = SimpleNamespace(
        num_gpu_blocks_override=None, get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBHNC
    )
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            attention_config=SimpleNamespace(hisparse_config=None),
            cache_config=cache_config,
            kv_transfer_config=SimpleNamespace() if pd else None,
            model_config=SimpleNamespace(max_model_len=8192),
        ),
        cache_config=cache_config,
        _avsg_endpoint_file="peer.json",
        avsg_transport=SimpleNamespace(
            remote_block_capacity=peer_pages, block_size=128, set_decode_budget=Mock(return_value=0), decode_capacity=0
        ),
        get_kv_cache_spec=lambda: specs,
    )
    monkeypatch.setattr(worker_module, "get_kv_cache_groups", lambda *_: [group])
    device_bytes = indexer_budget_blocks * specs["indexer.0"].page_size_bytes
    if pd:
        # One page of main KV plus int64 row offsets/destination slots is
        # allocated at connector registration, after memory profiling.
        device_bytes += specs["main.0"].page_size_bytes + 2 * specs["main.0"].block_size * torch.int64.itemsize
    scale = worker_module.NPUWorker._scale_kv_cache_memory_for_multi_group
    assert scale(worker, device_bytes) == limit * sum(spec.page_size_bytes for spec in specs.values())
    worker.avsg_transport.set_decode_budget.assert_called_with(
        (indexer_budget_blocks - limit) * specs["indexer.0"].page_size_bytes, 8192
    )
    cache_config.num_gpu_blocks_override = 1
    scale(worker, device_bytes)
    worker.avsg_transport.set_decode_budget.assert_called_with(
        (indexer_budget_blocks - 1) * specs["indexer.0"].page_size_bytes, 8192
    )
    cache_config.num_gpu_blocks_override = limit + 1
    with pytest.raises(ValueError, match="local indexer and peer permit"):
        scale(worker, device_bytes)


def test_peer_only_pipeline_rank_and_final_plan_guard(cache_specs):
    main = cache_specs[0]["main.0"]
    groups = [KVCacheGroupSpec(["main.0"], main)]
    assert get_avsg_cache_block_limit(groups, peer_blocks=7, kernel_block_size=128, device_bytes=0) == 3
    worker = SimpleNamespace(
        _avsg_endpoint_file="peer.json", avsg_transport=SimpleNamespace(remote_block_capacity=7, block_size=128)
    )
    with pytest.raises(ValueError, match="peer holds 3"):
        worker_module.NPUWorker.initialize_from_config(worker, SimpleNamespace(kv_cache_groups=groups, num_blocks=4))


def test_decode_auto_budget_shares_local_indexer_space_and_respects_override(monkeypatch, cache_specs):
    specs, group = cache_specs
    transport = object.__new__(AvsgTransport)
    transport._decode_layer_ids = {0, 1}
    transport._max_decode_requests = 2
    transport._block_size = 128
    transport._remote_blocks = {0: 100_000, 1: 100_000}
    transport._source_kv = torch.empty((1, 128, 512), dtype=torch.bfloat16)
    transport._source_rope = torch.empty((1, 128, 64), dtype=torch.bfloat16)
    cache_config = SimpleNamespace(num_gpu_blocks_override=None)
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(kv_transfer_config=None, model_config=SimpleNamespace(max_model_len=8192)),
        cache_config=cache_config,
        _avsg_endpoint_file="endpoint.json",
        avsg_transport=transport,
        get_kv_cache_spec=lambda: specs,
    )
    monkeypatch.setattr(worker_module, "get_kv_cache_groups", lambda *_: [group])
    budget = 1024**3
    scale = worker_module.NPUWorker._scale_kv_cache_memory_for_multi_group
    page_bytes = specs["indexer.0"].page_size_bytes
    logical_page = sum(spec.page_size_bytes for spec in specs.values())
    blocks = scale(worker, budget) // logical_page
    assert transport.decode_capacity == 2
    assert 1 + 8192 // 256 <= blocks < budget // page_bytes
    cache_config.num_gpu_blocks_override = budget // page_bytes
    assert scale(worker, budget) // logical_page == cache_config.num_gpu_blocks_override
    assert transport.decode_capacity == 0


@pytest.mark.parametrize("num_blocks", [2, 7])
def test_only_indexer_storage_grows_with_logical_block_count(monkeypatch, cache_specs, num_blocks):
    specs, group = cache_specs
    logical_bytes = num_blocks * sum(spec.page_size_bytes for spec in specs.values())
    runtime = SimpleNamespace(
        additional_config={},
        kv_transfer_config=None,
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBHNC,
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    plan = get_kv_cache_config_from_groups(runtime, [group], logical_bytes)
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: runtime)
    monkeypatch.setattr(attn_utils, "_get_attention_kv_cache_dims", lambda *_: (512, 64))
    raw = attn_utils._allocate_kv_cache(plan, shared_layers={}, device=torch.device("cpu"))
    backend = SimpleNamespace(get_kv_cache_shape=lambda *shape: shape)
    groups = [
        SimpleNamespace(
            kv_cache_group_id=0, kv_cache_spec=spec, layer_names=[name], kernel_block_size=None, backend=backend
        )
        for name, spec in specs.items()
    ]
    caches = attn_utils._reshape_kv_cache_v2(groups, raw, "auto", [128], {}, plan)
    assert plan.num_blocks == num_blocks
    for name in ("main.0", "main.1"):
        kv, rope = caches[name]
        assert kv.shape == (0, 128, 1, 512) and rope.shape == (0, 128, 1, 64)
        assert kv.untyped_storage().nbytes() == rope.untyped_storage().nbytes() == 0
    indexer_spec = specs["indexer.0"]
    key, *scales = caches["indexer.0"]
    assert key.shape == (num_blocks, 256, 1, 128)
    assert key.dtype == indexer_spec.dtype
    assert key.untyped_storage().nbytes() == num_blocks * indexer_spec.page_size_bytes
    assert len(scales) == indexer_spec.scale_dim
    if scales:
        assert scales[0].shape == (num_blocks, 256, 1, 1)
        assert scales[0].dtype == torch.float16
        assert key.untyped_storage().data_ptr() == scales[0].untyped_storage().data_ptr()


def test_zeroer_skips_remote_main_cache_and_keeps_indexer(monkeypatch, cache_specs):
    @dataclass
    class Group:
        layer_names: list[str]

    seen = []

    class RecordingZeroer:
        def __init__(self, device, *, attn_groups_iter, static_forward_context, **kwargs):
            for group in attn_groups_iter:
                for name in group.layer_names:
                    assert static_forward_context[name].kv_cache.numel() > 0
                    seen.append(name)

    monkeypatch.setattr(utils, "KVBlockZeroer", RecordingZeroer)
    utils.AscendV2KVBlockZeroer(
        torch.device("cpu"),
        [Group(["main.0", "main.1"]), Group(["indexer.0"])],
        [128],
        {
            "main.0": SimpleNamespace(kv_cache=(torch.empty(0, 128, 1, 512), torch.empty(0, 128, 1, 64))),
            "main.1": SimpleNamespace(kv_cache=(torch.empty(0, 128, 1, 512), torch.empty(0, 128, 1, 64))),
            "indexer.0": SimpleNamespace(kv_cache=(torch.zeros(2, 128, 1, 128),)),
        },
        num_blocks=2,
    )
    assert seen == ["indexer.0"]


@pytest.mark.parametrize(
    "missing", [None, "npu_avsg_match", "npu_sparse_flash_attention", "npu_fused_quant_lightning_indexer_avsg_match"]
)
def test_avsg_worker_loads_required_kernels_with_general_custom_ops_disabled(monkeypatch, missing):
    from vllm_ascend.attention import avsg_transport
    from vllm_ascend.attention.sfa_avsg import AscendAvsgSFAImpl

    layer = object.__new__(AscendAvsgSFAImpl)
    layer.avsg_layer_id = 0
    layer.topk_indices_buffer = None
    # Only layers that can produce quantized fused selections require G at startup.
    eligible = missing == "npu_fused_quant_lightning_indexer_avsg_match"
    monkeypatch.setattr(AscendAvsgSFAImpl, "supports_fused_decode", property(lambda _: eligible))
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={"attn": SimpleNamespace(impl=layer)}),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64), dtype=torch.bfloat16
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=1, max_num_seqs=1),
    )
    worker = SimpleNamespace(
        vllm_config=config, device="npu:0", parallel_config=None, model_runner=SimpleNamespace(model_memory_usage=0)
    )
    ops = SimpleNamespace()
    checked = []

    def import_extension(name):
        assert name == "vllm_ascend.vllm_ascend_C"
        for op_name in ("npu_avsg_match", "npu_sparse_flash_attention"):

            def has_kernel(key, name=op_name):
                checked.append((name, key))
                return name != missing

            setattr(ops, op_name, SimpleNamespace(default=SimpleNamespace(has_kernel_for_dispatch_key=has_kernel)))
        return SimpleNamespace(__file__="test-extension.so")

    monkeypatch.setattr(worker_module, "enable_custom_op", lambda: False)
    monkeypatch.setattr(worker_module.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(worker_module, "import_module", import_extension)
    monkeypatch.setattr(torch.ops, "_C_ascend", ops)
    monkeypatch.setattr(torch.npu, "memory_allocated", lambda _: 0)
    monkeypatch.setattr(worker_module, "get_global_rank", lambda _: 0)
    monkeypatch.setattr(avsg_transport, "AvsgTransport", lambda **kwargs: kwargs)
    if missing is not None:
        with pytest.raises(RuntimeError, match=missing):
            worker_module.NPUWorker._init_avsg_transport(worker, "endpoint.json")
    else:
        worker_module.NPUWorker._init_avsg_transport(worker, "endpoint.json")
        assert layer.avsg_transport["layer_ids"] == [0]
        assert checked == [
            (name, torch._C.DispatchKey.PrivateUse1) for name in ("npu_avsg_match", "npu_sparse_flash_attention")
        ]
