# SPDX-License-Identifier: Apache-2.0
"""Single-950 G and SFA decode parity. Use a local cold cache in place of the URMA peer."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu

from vllm_ascend.attention.avsg_decode import AvsgQ1Selection
from vllm_ascend.attention.avsg_transport import AVSG_SELECTION_TOKENS, AvsgTransport
from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.attention.sfa_avsg import AscendAvsgSFAImpl
from vllm_ascend.device.device_config import is_950

from .test_fused_quant_lightning_indexer_avsg_match import DIM, FP8, MXFP4, PAGE, Case

pytestmark = [
    pytest.mark.skipif(not is_950(), reason="G + SFA decode requires Ascend 950"),
    pytest.mark.e2e_coverage(
        arch="", feature="sfa_dsa", parallel="", deploy="", hardware="A5", quantization="", graph_mode="eager"
    ),
]


@pytest.mark.parametrize("storage_page", [PAGE, 2 * PAGE])
@pytest.mark.parametrize("mode", [FP8, MXFP4], ids=["fp8", "mxfp4"])
def test_two_requests_reuse_and_reset_hot_kv(monkeypatch, mode, storage_page):
    case = Case(2, 1, AVSG_SELECTION_TOKENS, length=256, steps=1, quant_mode=mode)
    generator = torch.Generator().manual_seed(524)
    indexer = AscendSFAIndexerBackend.__new__(AscendSFAIndexerBackend)
    torch.nn.Module.__init__(indexer)
    indexer.n_head, indexer.head_dim, indexer.topk_tokens = case.heads, DIM, case.topk
    indexer.enable_sparse_li_c8, indexer.enable_sparse_li_c4 = mode == FP8, mode == MXFP4
    indexer.c8_k_cache_dtype, indexer.c8_k_scale_cache_dtype = torch.float8_e4m3fn, torch.float32
    indexer.c4_k_op_dtype, indexer.c4_k_scale_cache_dtype = torch_npu.float4_e2m1fn_x2, torch.float8_e8m0fnu
    key_scale = case.key_scale.unsqueeze(2) if mode == FP8 else case.key_scale
    key = case.key.view(-1, storage_page, *case.key.shape[2:])
    key_scale = key_scale.view(-1, storage_page, *key_scale.shape[2:])
    indexer.k_cache = SimpleNamespace(kv_cache=(key, key_scale))
    indexer.q_hadamard = torch.eye(DIM, dtype=torch.bfloat16).npu()
    projected_q = torch.randn(2, case.heads, DIM, generator=generator, dtype=torch.bfloat16).npu()
    quant_q, q_scale = indexer._quantize_li_tensor(projected_q)
    cold = tuple(torch.randn(4, PAGE, 1, dim, dtype=torch.bfloat16, generator=generator) for dim in (512, 64))
    main_pages = case.full_pages.roll(1, dims=1)  # Main KV and index K use different physical page IDs.
    main_table = main_pages.npu()
    query = tuple(torch.randn(2, 64, dim, dtype=torch.bfloat16, generator=generator) for dim in (512, 64))
    q_nope, q_rope = (value.npu() for value in query)

    # Bypass endpoint registration only. Row ownership, hot storage, post-READ
    # scatter, status commit, page translation and the batched SFA call are real.
    transport = object.__new__(AvsgTransport)
    transport._block_size = PAGE
    transport._closed = False
    monkeypatch.setattr(transport, "close", lambda: None)
    transport._decode_layer_ids = {0}
    transport._max_decode_requests = 2
    transport._decode_layers = {}
    transport._step_rows = case.q_prefix
    transport.selection_block_table = torch.arange(AVSG_SELECTION_TOKENS // PAGE, dtype=torch.int32).npu()[None, :]
    staging = tuple(t.new_empty((AVSG_SELECTION_TOKENS // PAGE, PAGE, 1, t.size(-1)), device="npu") for t in cold)
    transport._source_kv, transport._source_rope = (t.squeeze(2) for t in staging)
    transport.set_decode_budget(1024**3, 256)

    def read(layer_id, q_ends, pairs, counts):
        valid = torch.arange(pairs.size(2), device=pairs.device) < counts
        sources, destinations = pairs[:, 0][valid].long().unbind(-1)
        for source, target in zip(device_cold, staging):
            target.flatten(0, 1).index_copy_(0, destinations, source.flatten(0, 1).index_select(0, sources))
        return staging

    monkeypatch.setattr(transport, "gather", read)
    impl = SimpleNamespace(avsg_transport=transport, avsg_layer_id=0, scale=1 / 24)
    metadata = SimpleNamespace(offload_dummy=False, num_actual_tokens=2, block_size=PAGE, block_table=main_table)
    a, b, replacement = object(), object(), object()
    steps = [((a, b), (129, 131), (0, 0)), ((a, b), (130, 132), (129, 131)), ((replacement, b), (129, 133), (0, 132))]
    for owners, lengths, expected_hits in steps:
        if owners[0] is replacement:
            # New request, recycled physical pages, observably different payload.
            for tensor in cold:
                tensor[main_pages[0].long()] += 1
        device_cold = tuple(t.npu() for t in cold)
        batch = transport.prepare_decode(0, owners)
        case.k_lens = case.k_lens.new_tensor(lengths)
        slots, hits, mapping, counts = indexer.select_avsg_q1(
            quant_q, case.weights, q_scale, case.q_prefix, case.k_lens, case.full_table, batch.table, batch.status
        )
        assert hits.cpu().tolist() == list(expected_hits)
        assert counts.flatten().cpu().tolist() == [length - hit for length, hit in zip(lengths, expected_hits)]
        output = (
            AscendAvsgSFAImpl._execute_sparse_flash_attention_process(
                impl,
                q_nope,
                q_rope,
                (),
                AvsgQ1Selection(slots, mapping, counts, batch),
                metadata,
                case.q_prefix[1:],
                case.k_lens,
            )
            .float()
            .cpu()
        )
        # At these lengths every visible token fits in top-k. Dense CPU
        # attention over the request's original pages is an independent oracle.
        for row, length in enumerate(lengths):
            key, rope = (t[main_pages[row].long()].reshape(-1, t.size(-1))[:length].float() for t in cold)
            logits = (query[0][row].float() @ key.T + query[1][row].float() @ rope.T) * impl.scale
            torch.testing.assert_close(output[row], logits.softmax(-1) @ key, atol=0.03, rtol=0.01)
