// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <c10/core/DeviceGuard.h>
#include <tuple>
#include "acl/acl_base_rt.h"

namespace vllm_ascend::avsg {

inline std::tuple<at::Tensor, at::Tensor, at::Tensor> prepare_standalone_avsg_match_outputs(
    const at::Tensor& selection_kv_block_table, const at::Tensor& selection_kv_block_status,
    const at::Tensor& selection_topk_indices, const at::Tensor& full_kv_block_table,
    const at::Tensor& full_kv_actual_seq, const at::Tensor& full_q_actual_seq,
    int64_t selection_topk_block_size, int64_t kv_block_size)
{
    (void)selection_kv_block_table;
    (void)selection_kv_block_status;
    (void)full_kv_block_table;
    (void)full_q_actual_seq;
    (void)selection_topk_block_size;
    (void)kv_block_size;
    constexpr int64_t kCopyMappingFields = 2;
    constexpr int64_t kMappingAlignEntries = 4;

    c10::SmallVector<int64_t, 8> count_shape;
    for (int64_t dim = 0; dim + 1 < selection_topk_indices.dim(); ++dim) {
        count_shape.push_back(selection_topk_indices.size(dim));
    }
    c10::SmallVector<int64_t, 8> mapping_shape = count_shape;
    const int64_t topk = selection_topk_indices.size(-1);
    const int64_t aligned_topk =
        (topk + kMappingAlignEntries - 1) / kMappingAlignEntries * kMappingAlignEntries;
    mapping_shape.push_back(aligned_topk);
    mapping_shape.push_back(kCopyMappingFields);

    const auto int_opts = selection_topk_indices.options().dtype(at::kInt);
    return std::make_tuple(
        at::empty(full_kv_actual_seq.sizes(), int_opts),
        at::empty(mapping_shape, int_opts),
        at::empty(count_shape, int_opts));
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor> npu_avsg_match(
    const at::Tensor& selection_kv_block_table, const at::Tensor& selection_kv_block_status,
    const at::Tensor& selection_topk_indices, const at::Tensor& full_kv_block_table,
    const at::Tensor& full_kv_actual_seq, const at::Tensor& full_q_actual_seq,
    int64_t selection_topk_block_size, int64_t kv_block_size)
{
    const c10::DeviceGuard guard(selection_topk_indices.device());
    auto outputs = prepare_standalone_avsg_match_outputs(
        selection_kv_block_table, selection_kv_block_status, selection_topk_indices,
        full_kv_block_table, full_kv_actual_seq, full_q_actual_seq,
        selection_topk_block_size, kv_block_size);
    EXEC_NPU_CMD(aclnnVllmAscendAvsgMatch,
                 selection_kv_block_table, selection_kv_block_status, selection_topk_indices,
                 full_kv_block_table, full_kv_actual_seq, full_q_actual_seq,
                 selection_topk_block_size, kv_block_size,
                 std::get<0>(outputs), std::get<1>(outputs), std::get<2>(outputs));
    return outputs;
}

}  // namespace vllm_ascend::avsg
