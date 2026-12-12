// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include "../op_kernel/avsg_ub_budget.h"

// Static bounds shared by the Torch adapter and CANN tiling.
namespace avsg_match {
constexpr bool SupportedPageSize(int64_t tokens)
{
    return tokens >= 16 && tokens <= 1024 && (tokens & (tokens - 1)) == 0;
}

// Match addresses the shared full and hot page geometry with a shift and a mask.
constexpr uint32_t PageShift(uint32_t tokens)
{
    uint32_t bits = 0;
    while (tokens > 1) {
        tokens >>= 1;
        ++bits;
    }
    return bits;
}
constexpr bool SupportedHeads(int64_t heads) { return heads == 16 || heads == 24 || heads == 32 || heads == 64; }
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
constexpr int64_t kSmallestHotCache = 2048;
constexpr uint32_t kMaxQueryRows = 14; // avsg_v2::kMaxDecodeRows
constexpr bool SupportedTopK(int64_t topk) { return topk >= 64 && topk <= 8192 && topk % 64 == 0; }

// T is the number of physical TND rows. With padding only used rows need slots.
constexpr bool SupportedDecodeShape(int64_t rows, int64_t batch, int64_t hotPages, int64_t pageSize,
                                    bool padded = false, int64_t topk = kTopK)
{
    if (!SupportedTopK(topk) || !SupportedPageSize(pageSize) || batch <= 0 || batch > kMaxBatch || rows <= 0 ||
        rows > UINT32_MAX / (2 * topk)) {
        return false;
    }
    const int64_t minHotPages = kSmallestHotCache / pageSize;
    if (hotPages != minHotPages && hotPages != 2 * minHotPages &&
        hotPages != 4 * minHotPages && hotPages != 8 * minHotPages) {
        return false;
    }
    const int64_t capacity = hotPages * pageSize;
    return capacity >= topk && (padded || rows <= batch * (capacity / topk));
}

constexpr UbBudget ModeUbBudget(uint64_t usable, uint64_t fullPages, uint64_t capacity, uint64_t queries,
                                int64_t mode, uint64_t heads = 32, uint64_t pageSize = 128, uint32_t topk = kTopK)
{
    return DecodeUbBudget(usable, fullPages, capacity, queries, mode == kMxFp4 ? sizeof(uint16_t) : sizeof(float),
                          IsMx(mode), heads, pageSize, topk);
}

// Per-request lengths live on the device. Advertise the largest usable row
// count for this allocation, then check each actual request before any writes.
inline uint32_t MaxUsedQueries(uint64_t ub, int64_t rows, uint64_t fullPages, uint64_t capacity,
                               int64_t mode, uint64_t heads, uint64_t pageSize, uint32_t topk = kTopK)
{
    uint32_t queries = capacity / topk;
    if (queries > kMaxQueryRows) queries = kMaxQueryRows;
    if (rows < queries) queries = static_cast<uint32_t>(rows);
    while (queries && !ModeUbBudget(ub, fullPages, capacity, queries, mode, heads, pageSize, topk).Fits(ub)) {
        --queries;
    }
    return queries;
}

constexpr bool SupportedDecodeAttrs(int64_t quantMode, int64_t topk, int64_t mask, int64_t compression,
                              int64_t selectionBlock, bool clearTail)
{
    return (quantMode == kFp8 || IsMx(quantMode)) && SupportedTopK(topk) && mask == kCausalMask && (compression == 1 || compression == 4) &&
           selectionBlock == 1 && clearTail;
}
} // namespace avsg_match
