// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <c10/core/DeviceGuard.h>
#include "avsg_match_outputs.h"

namespace vllm_ascend::avsg {

inline std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> fused_quant_lightning_indexer_avsg_match(
    const at::Tensor &query, const at::Tensor &key, const at::Tensor &weights,
    const at::Tensor &query_dequant_scale, const at::Tensor &key_dequant_scale,
    const at::Tensor &cu_seqlens_q, const at::Tensor &seqused_k,
    const at::Tensor &block_table, const at::Tensor &hot_block_table, const at::Tensor &status, int64_t quant_mode,
    const c10::optional<at::Tensor> &seqused_q, const c10::optional<at::Tensor> &cmp_residual_k, int64_t topk,
    int64_t mask_mode, int64_t cmp_ratio, int64_t selection_topk_block_size, bool clear_mtp_tail)
{
    const c10::DeviceGuard guard(query.device());
    auto outputs = prepare_avsg_match_outputs(query, key, weights, query_dequant_scale, key_dequant_scale,
                                             cu_seqlens_q, seqused_k, block_table, hot_block_table, status, quant_mode,
                                             seqused_q, cmp_residual_k, topk, mask_mode, cmp_ratio,
                                             selection_topk_block_size, clear_mtp_tail);
    auto &[slots, hits, mapping, counts] = outputs;
    const int64_t key_stride = key.stride(0);
    const int64_t scale_stride = key_dequant_scale.stride(0);
    EXEC_NPU_CMD(aclnnFusedQuantLightningIndexerAvsgMatch, query, key, weights,
                 query_dequant_scale, key_dequant_scale, cu_seqlens_q, seqused_k, block_table, hot_block_table,
                 status, seqused_q, cmp_residual_k, quant_mode, topk, mask_mode, cmp_ratio, selection_topk_block_size,
                 clear_mtp_tail, key_stride, scale_stride, slots, hits, mapping, counts);
    return outputs;
}

}  // namespace vllm_ascend::avsg
