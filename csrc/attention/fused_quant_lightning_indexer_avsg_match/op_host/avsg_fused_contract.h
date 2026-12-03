// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

// Static bounds shared by the Torch adapter and CANN tiling.
namespace avsg_match {
constexpr int64_t kPage = 128;
constexpr int64_t kTopK = 2048;
constexpr int64_t kHeads = 32;
constexpr int64_t kDim = 128;
constexpr int64_t kSmallCache = 4096;
constexpr int64_t kLargeCache = 8192;
constexpr int64_t kMaxBatch = 128; // avsg_v2::kMaxBatch
constexpr int64_t kMaxCubes = 64; // avsg_v2::kMaxCubes
constexpr int64_t kInvalidToken = 0x00ffffff;
constexpr int64_t kFp8 = 1;
constexpr int64_t kCausalMask = 3;
constexpr uint64_t kArch35UbBytes = 256 * 1024;

constexpr uint64_t Align32(uint64_t count)
{
    return (count + 31) / 32 * 32;
}

// One request is matched at a time on its assigned AIV. In a retained-row
// build all Q rows remain live during eviction; GM needs only one input row.
// Keep the conservative Phase 1 vector scratch bound until other K/C are enabled.
constexpr uint64_t MatchUbBytes(uint64_t fullPages, uint64_t capacity, uint64_t queries)
{
    constexpr uint64_t scratchBytesPerEntry = 64;
    return 32 + queries * kTopK * sizeof(int32_t) + Align32(sizeof(int32_t)) +
           Align32(queries * sizeof(int32_t)) + capacity * 2 * sizeof(int32_t) +
           (Align32(fullPages) + Align32(capacity / kPage)) * sizeof(int32_t) + kTopK * scratchBytesPerEntry;
}

constexpr bool Fp8DecodeAttrs(int64_t quantMode, int64_t topk, int64_t mask, int64_t compression,
                              int64_t selectionBlock, bool clearTail)
{
    return quantMode == kFp8 && topk == kTopK && mask == kCausalMask && compression == 1 &&
           selectionBlock == 1 && clearTail;
}
} // namespace avsg_match
