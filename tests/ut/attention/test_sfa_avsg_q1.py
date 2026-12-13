# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from vllm_ascend.attention.avsg_decode import AvsgQ1Selection
from vllm_ascend.attention.indexer import AscendSFAIndexerMetadata
from vllm_ascend.attention.sfa_avsg import AscendAvsgSFAImpl
from vllm_ascend.device.device_op import DeviceOperator


def test_batch_select_copy_and_attend_use_each_caches_own_pages():
    impl = object.__new__(AscendAvsgSFAImpl)
    impl.avsg_layer_id = 3
    impl.skip_topk = False
    indexer = Mock(avsg_q1_quant_mode=1, n_head=32, head_dim=128)
    impl.indexer = SimpleNamespace(impl=indexer)
    impl.avsg_transport = Mock()
    impl.topk_indices_buffer = torch.empty((2, 2), dtype=torch.int32)
    ends = torch.tensor([0, 1, 2], dtype=torch.int32)
    lengths = torch.tensor([200, 3], dtype=torch.int32)
    main_table = torch.tensor([[2, 5], [0, 1]], dtype=torch.int32)
    main = SimpleNamespace(
        avsg_decode_owners=(8, 4),
        block_size=128,
        seq_lens_cpu=lengths,
        query_start_loc=ends,
        block_table=main_table,
        num_actual_tokens=2,
        offload_dummy=False,
    )
    index_table = torch.tensor([[7, 1, 0], [9, 2, 0]], dtype=torch.int32)
    metadata = AscendSFAIndexerMetadata(
        2,
        torch.arange(2),
        lengths,
        ends[1:],
        index_table,
        None,
        None,
        block_size=128,
        actual_seq_lengths_key=lengths,
    )
    hot = SimpleNamespace(
        table=torch.tensor([[1], [0]], dtype=torch.int32),
        status=torch.full((2, 256), -1, dtype=torch.int32),
    )
    impl.avsg_transport.prepare_decode.return_value = hot

    def fused(query, weights, scale, offsets, used, cold_table, hot_table, status):
        assert offsets is ends and used is lengths and hot_table is hot.table and status is hot.status
        torch.testing.assert_close(cold_table, index_table[:, :2])
        status[0, 14] = 129
        status[1, 24] = 2
        slots = torch.tensor([[[7, -1]], [[12, -1]]], dtype=torch.int32)
        mapping = torch.tensor([[[[129, 135], [-1, -1]]], [[[1154, 12], [-1, -1]]]], dtype=torch.int32)
        return slots, None, mapping, torch.ones((2, 1), dtype=torch.int32)

    indexer.select_avsg_q1.side_effect = fused
    local = impl._prepare_indexer_metadata(metadata, main)
    assert metadata.topk_selector is None
    selected = local.topk_selector(None, None, indexer, local, None)
    indexer.select_avsg_q1.assert_called_once()
    impl.avsg_transport.prepare_decode.assert_called_once_with(3, (8, 4))
    impl._update_indexcache_topk_indices(selected)
    assert impl.topk_indices_buffer.tolist() == [[129, -1], [2, -1]]

    query = torch.ones(3, 1, 1)  # Include an alignment row after the live batch.
    with patch.object(DeviceOperator, "execute_sparse_flash_attention_process") as sfa:
        sfa.return_value = (2 * query[:2], None, None)
        output = impl._execute_sparse_flash_attention_process(query, query, (), selected, main, ends[1:], lengths)
    assert output.flatten().tolist() == [2, 2, 0]
    copy = impl.avsg_transport.gather_decode.call_args.args
    assert copy[0] == 3 and copy[1] is hot
    assert copy[2].tolist() == [1, 2] and copy[3][:, 0, 0].tolist() == [[641, 135], [2, 12]]
    assert copy[4] is selected.counts
    sfa.assert_called_once()
    assert sfa.call_args.args[4] is selected.slots
    assert sfa.call_args.args[7].tolist() == [128, 128]
    assert sfa.call_args.kwargs["block_table"] is hot.table

    main.avsg_decode_owners = None
    assert impl._prepare_indexer_metadata(metadata, main) is metadata
    assert impl.avsg_transport.prepare_decode.call_count == 1


def test_shared_decode_reuses_slots_and_misses_but_reads_each_layers_own_kv():
    owners = (8,)
    query = torch.ones(1, 1, 1)
    ends = torch.tensor([1], dtype=torch.int32)
    lengths = torch.tensor([200], dtype=torch.int32)
    batch = SimpleNamespace(
        table=torch.tensor([[1]], dtype=torch.int32),
        status=torch.full((1, 256), -1, dtype=torch.int32),
    )
    # Slot 5 is a hit. Only token 129 needs loading into slot 7 on hot page 1.
    batch.status[0, 10] = 8
    batch.status[0, 14] = 129
    selection = AvsgQ1Selection(
        torch.tensor([[[5, 7]]], dtype=torch.int32),
        torch.tensor([[[[897, 135], [-1, -1]]]], dtype=torch.int32),
        torch.ones((1, 1), dtype=torch.int32),
        batch,
    )
    logical = selection.logical_indices()
    transport = Mock()
    transport.get_shared_selection.side_effect = lambda layer, step: transport.publish_selection.call_args.args[2]
    caches = {layer: (query * layer, query * -layer) for layer in (2, 3, 4)}
    transport.gather_decode.side_effect = lambda layer, *args: caches[layer]
    with (
        patch.object(torch.ops._C_ascend, "npu_avsg_match", create=True) as match,
        patch.object(DeviceOperator, "execute_sparse_flash_attention_process") as sfa,
    ):
        sfa.return_value = (query, None, None)
        for layer, page in ((2, 9), (3, 6), (4, 3)):
            impl = object.__new__(AscendAvsgSFAImpl)
            impl.avsg_layer_id = layer
            impl.skip_topk = layer != 2
            impl.avsg_transport = transport
            metadata = SimpleNamespace(
                avsg_decode_owners=owners,
                block_size=128,
                block_table=torch.tensor([[0, page]], dtype=torch.int32),
                num_actual_tokens=1,
                offload_dummy=False,
            )
            topk = logical if impl.skip_topk else selection
            impl._execute_sparse_flash_attention_process(query, query, (), topk, metadata, ends, lengths)
            dst_layer, hot, _, mapping, counts = transport.gather_decode.call_args.args
            assert dst_layer == layer and hot is batch and counts is selection.counts
            assert mapping.tolist() == [[[[page * 128 + 1, 135], [-1, -1]]]]
            assert sfa.call_args.args[3] is caches[layer] and sfa.call_args.args[4] is selection.slots
            assert sfa.call_args.kwargs["block_table"] is batch.table
    transport.publish_selection.assert_called_once_with(2, owners, selection)
    assert transport.publish_selection.call_args.args[1] is owners
    assert [call.args[0] for call in transport.get_shared_selection.call_args_list] == [3, 4]
    assert all(call.args[1] is owners for call in transport.get_shared_selection.call_args_list)
    assert transport.gather_decode.call_count == sfa.call_count == 3
    match.assert_not_called()
