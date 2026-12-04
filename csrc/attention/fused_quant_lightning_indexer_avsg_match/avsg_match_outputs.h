// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>
#include <cstdint>
#include <tuple>

#include "op_host/avsg_fused_contract.h"

namespace vllm_ascend::avsg {

constexpr char kFusedQuantIndexerMatchSchema[] =
    "npu_fused_quant_lightning_indexer_avsg_match(Tensor query, Tensor key, Tensor weights, "
    "Tensor query_dequant_scale, Tensor key_dequant_scale, Tensor cu_seqlens_q, Tensor seqused_k, "
    "Tensor block_table, Tensor hot_block_table, Tensor(a!) status, int quant_mode=1, *, "
    "Tensor? seqused_q=None, Tensor? cmp_residual_k=None, int topk=2048, int mask_mode=3, "
    "int cmp_ratio=1, int selection_topk_block_size=1, bool clear_mtp_tail=True) "
    "-> (Tensor slots, Tensor hits, Tensor mapping, Tensor counts)";

// Both inputs describe device memory. Compare addresses only. For strided
// pages, test the first page ending after the start of the contiguous status.
inline void CheckStatusOverlap(const at::Tensor& status, const at::Tensor& input, bool paged)
{
    const auto begin = reinterpret_cast<uintptr_t>(input.const_data_ptr());
    const auto state = reinterpret_cast<uintptr_t>(status.const_data_ptr());
    const auto stateEnd = state + status.nbytes();
    const size_t pages = paged ? input.size(0) : 1;
    const size_t pageBytes = input.nbytes() / pages;
    const size_t stride = paged ? input.stride(0) * input.element_size() : pageBytes;
    if (stateEnd <= begin || state >= begin + (pages - 1) * stride + pageBytes) {
        return;
    }
    const size_t first = state < begin + pageBytes ? 0 : (state - begin - pageBytes) / stride + 1;
    TORCH_CHECK(first >= pages || begin + first * stride >= stateEnd, "status must not overlap any input tensor");
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> prepare_avsg_match_outputs(
    const at::Tensor &query, const at::Tensor &key, const at::Tensor &weights,
    const at::Tensor &query_dequant_scale, const at::Tensor &key_dequant_scale,
    const at::Tensor &cu_seqlens_q, const at::Tensor &seqused_k,
    const at::Tensor &block_table, const at::Tensor &hot_block_table, const at::Tensor &status, int64_t quant_mode,
    const c10::optional<at::Tensor> &seqused_q, const c10::optional<at::Tensor> &cmp_residual_k, int64_t topk,
    int64_t mask_mode, int64_t cmp_ratio, int64_t selection_topk_block_size, bool clear_mtp_tail)
{
    using namespace avsg_match;
    TORCH_CHECK(SupportedDecodeAttrs(quant_mode, topk, mask_mode, cmp_ratio, selection_topk_block_size, clear_mtp_tail),
                "supported attributes are quant_mode=1/3/5, topk multiple of 64 in [64,8192], mask_mode=3, cmp_ratio=1/4, "
                "selection_topk_block_size=1, clear_mtp_tail=True");
    TORCH_CHECK(cmp_residual_k.has_value() == (cmp_ratio == 4),
                "cmp_residual_k is required for cmp_ratio=4 and must be None for cmp_ratio=1");
    const bool packed = quant_mode == kMxFp4;
    if (packed) {
        for (const auto* tensor : {&query, &key}) {
            TORCH_CHECK(tensor->scalar_type() == at::kByte || tensor->scalar_type() == at::ScalarType::Float4_e2m1fn_x2,
                        "MXFP4 expects uint8 or float4_e2m1fn_x2 packed carriers");
        }
    } else {
        TORCH_CHECK(query.scalar_type() == at::kFloat8_e4m3fn && key.scalar_type() == at::kFloat8_e4m3fn,
                    "query and key must have FP8 E4M3FN dtype");
    }
    const int64_t width = packed ? kDim / kPackedElements : kDim;
    TORCH_CHECK(query.dim() == 3 && SupportedHeads(query.size(1)) && query.size(2) == width,
                "query must have shape [T,H,", width, "] with H=16, 24, 32 or 64");
    const auto heads = query.size(1);
    TORCH_CHECK(key.dim() == 4 && key.size(0) > 0 && SupportedPageSize(key.size(1)) &&
                key.size(2) == 1 && key.size(3) == width, "key must have shape [pages,P,1,", width, "] and power-of-two P in [16,1024]");
    const auto pageSize = key.size(1);
    TORCH_CHECK(weights.scalar_type() == at::kFloat && weights.sizes() == query.sizes().slice(0, 2),
                "weights must be FP32 [T,H]");
    if (IsMx(quant_mode)) {
        TORCH_CHECK(query_dequant_scale.scalar_type() == at::kFloat8_e8m0fnu &&
                    key_dequant_scale.scalar_type() == at::kFloat8_e8m0fnu, "MX scales must have E8M0 dtype");
        TORCH_CHECK(query_dequant_scale.sizes().equals({query.size(0), heads, kMxScalePairs, kPackedElements}) &&
                    key_dequant_scale.sizes().equals({key.size(0), pageSize, 1, kMxScalePairs, kPackedElements}),
                    "MX scales must have shapes [T,H,D/64,2] and [pages,P,1,D/64,2]");
        TORCH_CHECK(query_dequant_scale.storage_offset() % kPackedElements == 0 &&
                    key_dequant_scale.storage_offset() % kPackedElements == 0 &&
                    key_dequant_scale.stride(0) % kPackedElements == 0,
                    "MX scale offsets and K scale page strides must be aligned to E8M0 pairs");
    } else {
        TORCH_CHECK(query_dequant_scale.scalar_type() == at::kFloat && query_dequant_scale.sizes() == weights.sizes(),
                    "query_dequant_scale must be FP32 [T,H]");
        TORCH_CHECK(key_dequant_scale.scalar_type() == at::kFloat &&
                    key_dequant_scale.sizes() == key.sizes().slice(0, 3), "key_dequant_scale must be FP32 [pages,P,1]");
    }

    for (const auto *tensor : {&cu_seqlens_q, &seqused_k, &block_table,
                               &hot_block_table, &status}) {
        TORCH_CHECK(tensor->scalar_type() == at::kInt, "lengths, page tables and status must be int32");
    }
    TORCH_CHECK(seqused_k.dim() == 1 && seqused_k.numel() > 0,
                "key lengths must have shape [B] with B > 0");
    const int64_t batch = seqused_k.size(0);
    TORCH_CHECK(batch <= kMaxBatch, "batch exceeds the V2 scheduler limit of 128");
    TORCH_CHECK(cu_seqlens_q.dim() == 1 && cu_seqlens_q.numel() == batch + 1,
                "cu_seqlens_q must have shape [B+1] (prefix starting at zero)");
    const int64_t rows = query.size(0);
    TORCH_CHECK(hot_block_table.dim() == 2 && hot_block_table.size(0) == batch,
                "hot_block_table must have shape [B,hot_pages]");
    const int64_t hot_pages = hot_block_table.size(1);
    TORCH_CHECK(SupportedDecodeShape(rows, batch, hot_pages, pageSize, seqused_q.has_value(), topk),
                "unsupported row count or hot cache capacity (expected 2K/4K/8K/16K slots)");
    TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) == batch &&
                block_table.size(1) > 0 && block_table.size(1) <= kInvalidToken / pageSize &&
                rows * block_table.size(1) <= UINT32_MAX,
                "full block table width must be positive and fit AVSG token and page offsets");
    TORCH_CHECK(status.dim() == 2 && status.size(0) == batch && status.size(1) == 2 * hot_pages * pageSize,
                "status must have shape [B,2*capacity]");
    TORCH_CHECK(key.size(0) <= (int64_t(INT32_MAX) + 1) / pageSize, "physical row IDs must fit int32");
    const auto maxUsed = MaxUsedQueries(k950UsableUbBytes, rows, block_table.size(1), hot_pages * pageSize,
                                        quant_mode, heads, pageSize, topk);
    TORCH_CHECK(maxUsed > 0 && (seqused_q || rows <= batch * maxUsed),
                "950DT UB budget exceeded for this hot cache, full block table and query rows");
    for (auto* optional : {&seqused_q, &cmp_residual_k}) {
        if (!optional->has_value()) continue;
        const auto& tensor = optional->value();
        TORCH_CHECK(tensor.scalar_type() == at::kInt && tensor.dim() == 1 && tensor.size(0) == batch &&
                    tensor.device() == query.device() && tensor.is_contiguous(),
                    "optional lengths must be contiguous int32 [B] on the query device");
        if (!query.is_meta()) CheckStatusOverlap(status, tensor, false);
    }
    for (const auto *tensor : {&query, &key, &weights, &query_dequant_scale, &key_dequant_scale,
                               &cu_seqlens_q, &seqused_k, &block_table, &hot_block_table, &status}) {
        TORCH_CHECK(tensor->device() == query.device(), "all inputs must be on the same device");
        const bool paged = tensor == &key || tensor == &key_dequant_scale;
        if (paged) {
            int64_t page_elements = 1;
            for (int64_t axis = tensor->dim() - 1; axis > 0; --axis) {
                TORCH_CHECK(tensor->size(axis) == 1 || tensor->stride(axis) == page_elements,
                            "key and key_dequant_scale require contiguous page contents");
                page_elements *= tensor->size(axis);
            }
            TORCH_CHECK(tensor->stride(0) >= page_elements && tensor->stride(0) <= UINT32_MAX,
                        "key and key_dequant_scale require contiguous page contents and non-overlapping pages");
        } else {
            TORCH_CHECK(tensor->is_contiguous(), "query, weights, query scale, lengths, tables and status must be contiguous");
        }
        if (tensor != &status && !query.is_meta()) {
            CheckStatusOverlap(status, *tensor, paged);
        }
    }

    auto options = query.options().dtype(at::kInt);
    auto slots = at::empty({rows, 1, topk}, options);
    auto hits = at::empty({batch}, options);
    auto mapping = at::empty({rows, 1, topk, 2}, options);
    auto counts = at::empty({rows, 1}, options);
    return {slots, hits, mapping, counts};
}

}  // namespace vllm_ascend::avsg
