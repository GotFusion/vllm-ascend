// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include "../op_kernel/avsg_ub_budget.h"

// Static bounds shared by the Torch adapter and CANN tiling.
namespace avsg_match {
constexpr int64_t kPage = 128;
constexpr bool SupportedHeads(int64_t heads) { return heads == 32 || heads == 64; }
constexpr int64_t kDim = 128;
constexpr int64_t kMaxBatch = 128; // avsg_v2::kMaxBatch
constexpr int64_t kMaxCubes = 64; // avsg_v2::kMaxCubes
constexpr int64_t kInvalidToken = 0x00ffffff;
constexpr int64_t kFp8 = 1;
constexpr int64_t kMxFp8 = 3;
constexpr int64_t kMxFp4 = 5;
constexpr int64_t kPackedElements = 2;
constexpr int64_t kMxScaleGroup = 32;
constexpr int64_t kMxScalePairs = kDim / (kMxScaleGroup * kPackedElements);
constexpr bool IsMx(int64_t mode) { return mode == kMxFp8 || mode == kMxFp4; }
constexpr int64_t kCausalMask = 3;

// Each request's complete set of ordered rows must fit even when disjoint.
// Compare the table width before multiplying an untrusted dimension by the page size.
constexpr bool SupportedDecodeShape(int64_t rows, int64_t batch, int64_t hotPages)
{
    constexpr int64_t pagesPerTopK = kTopK / kPage;
    return (rows == batch && (hotPages == pagesPerTopK || hotPages == 2 * pagesPerTopK ||
                              hotPages == 4 * pagesPerTopK)) ||
           (rows == 2 * batch && hotPages == 2 * pagesPerTopK) ||
           (rows == 4 * batch && (hotPages == 4 * pagesPerTopK || hotPages == 8 * pagesPerTopK));
}

constexpr UbBudget ModeUbBudget(uint64_t usable, uint64_t fullPages, uint64_t capacity, uint64_t queries,
                                int64_t mode, uint64_t heads = 32)
{
    return DecodeUbBudget(usable, fullPages, capacity, queries, mode == kMxFp4 ? sizeof(uint16_t) : sizeof(float),
                          IsMx(mode), heads);
}

constexpr bool SupportedDecodeAttrs(int64_t quantMode, int64_t topk, int64_t mask, int64_t compression,
                              int64_t selectionBlock, bool clearTail)
{
    return (quantMode == kFp8 || IsMx(quantMode)) && topk == kTopK && mask == kCausalMask && compression == 1 &&
           selectionBlock == 1 && clearTail;
}
} // namespace avsg_match
