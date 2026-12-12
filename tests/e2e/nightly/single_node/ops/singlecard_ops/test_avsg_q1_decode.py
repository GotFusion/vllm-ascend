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

from .test_fused_quant_lightning_indexer_avsg_match import DIM, FP8, MXFP4, PAGE, TOPK, Case, install_topk_groups

pytestmark = [
    pytest.mark.skipif(not is_950(), reason="G + SFA decode requires Ascend 950"),
    pytest.mark.e2e_coverage(
        arch="", feature="sfa_dsa", parallel="", deploy="", hardware="A5", quantization="", graph_mode="eager"
    ),
]


def make_indexer(case, storage_page):
    mode = case.quant_mode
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
    return indexer


def make_attention(monkeypatch, case, cold):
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
    transport.set_decode_budget(1024**3, case.length)

    def read(layer_id, q_ends, pairs, counts):
        valid = torch.arange(pairs.size(2), device=pairs.device) < counts
        sources, destinations = pairs[:, 0][valid].long().unbind(-1)
        for source, target in zip(cold, staging):
            target.flatten(0, 1).index_copy_(0, destinations, source.flatten(0, 1).index_select(0, sources))
        return staging

    monkeypatch.setattr(transport, "gather", read)
    impl = object.__new__(AscendAvsgSFAImpl)
    impl.avsg_transport, impl.avsg_layer_id, impl.scale = transport, 0, 1 / 24
    impl.topk_indices_buffer = case.q_prefix.new_empty((case.batch, case.topk))
    return impl


@pytest.mark.parametrize(
    ("storage_page", "history"),
    [(PAGE, 256), (2 * PAGE, 256), (2 * PAGE, TOPK + 2 * PAGE), (2 * PAGE, AVSG_SELECTION_TOKENS + 2 * PAGE)],
)
@pytest.mark.parametrize("mode", [FP8, MXFP4], ids=["fp8", "mxfp4"])
def test_two_requests_reuse_and_reset_hot_kv(monkeypatch, mode, storage_page, history):
    sparse = history > TOPK
    case = Case(2, 1, AVSG_SELECTION_TOKENS, length=history + 2 * PAGE if sparse else history, steps=0, quant_mode=mode)
    generator = torch.Generator().manual_seed(524)
    if sparse:
        # Exactly TOPK positive keys, with the selected range shifting by one page.
        starts = (history - TOPK - PAGE, history - TOPK)
        install_topk_groups(case, starts)
    indexer = make_indexer(case, storage_page)
    projected_q = torch.randn(2, case.heads, DIM, generator=generator, dtype=torch.bfloat16)
    main_pages = case.full_pages.roll(1, dims=1)  # Main KV and index K use different physical page IDs.
    main_table = main_pages.npu()
    cold = tuple(
        torch.randn(main_pages.numel(), PAGE, 1, dim, dtype=torch.bfloat16, generator=generator) for dim in (512, 64)
    )
    query = tuple(torch.randn(2, 64, dim, dtype=torch.bfloat16, generator=generator) for dim in (512, 64))
    q_nope, q_rope = (value.npu() for value in query)
    device_cold = tuple(t.npu() for t in cold)
    impl = make_attention(monkeypatch, case, device_cold)
    metadata = SimpleNamespace(offload_dummy=False, num_actual_tokens=2, block_size=PAGE, block_table=main_table)
    a, b, replacement = object(), object(), object()
    steps = [((a, b), (129, 131), (0, 0)), ((a, b), (130, 132), (129, 131)), ((replacement, b), (129, 133), (0, 132))]
    if sparse:
        overlap = TOPK - PAGE
        steps = [
            ((a, b), (history, history + 1), (0, 0)),
            ((a, b), (history + 1, history + 2), (overlap, overlap)),
            ((replacement, b), (history, history + 3), (0, TOPK)),
        ]
    for step, (owners, lengths, expected_hits) in enumerate(steps):
        selected_starts = [0, 0]
        if sparse:
            projected_q.zero_()
            for row in range(case.batch):
                group = row if step == 0 else 1 - row
                projected_q[row, :, 2 * group] = 1
                selected_starts[row] = starts[group]
        quant_q, q_scale = indexer._quantize_li_tensor(projected_q.npu())
        if owners[0] is replacement:
            # New request, recycled physical pages, observably different payload.
            for tensor, device_tensor in zip(cold, device_cold):
                tensor[main_pages[0].long()] += 1
                device_tensor.copy_(tensor)
        batch = impl.avsg_transport.prepare_decode(0, owners)
        case.k_lens = case.k_lens.new_tensor(lengths)
        slots, hits, mapping, counts = indexer.select_avsg_q1(
            quant_q, case.weights, q_scale, case.q_prefix, case.k_lens, case.full_table, batch.table, batch.status
        )
        assert hits.cpu().tolist() == list(expected_hits)
        assert counts.flatten().cpu().tolist() == [
            min(length, TOPK) - hit for length, hit in zip(lengths, expected_hits)
        ]
        selection = AvsgQ1Selection(slots, mapping, counts, batch)
        impl._update_indexcache_topk_indices(selection)
        shared = impl._get_indexcache_topk_indices(case.batch)
        torch.testing.assert_close(shared, selection.logical_indices())
        if history > case.capacity:
            # A shared layer must see IDs that cannot be represented as hot slots.
            assert slots.cpu().max() < case.capacity <= shared.cpu().max()
        output = (
            impl._execute_sparse_flash_attention_process(
                q_nope,
                q_rope,
                (),
                selection,
                metadata,
                case.q_prefix[1:],
                case.k_lens,
            )
            .float()
            .cpu()
        )
        # The selected IDs are known independently of G's slot assignment and tie order.
        for row, length in enumerate(lengths):
            start = selected_starts[row]
            stop = start + min(length, TOPK)
            ids = shared[row, 0].cpu()
            assert ids[ids >= 0].sort().values.tolist() == list(range(start, stop))
            key, rope = (t[main_pages[row].long()].reshape(-1, t.size(-1))[start:stop].float() for t in cold)
            logits = (query[0][row].float() @ key.T + query[1][row].float() @ rope.T) * impl.scale
            torch.testing.assert_close(output[row], logits.softmax(-1) @ key, atol=0.03, rtol=0.01)
