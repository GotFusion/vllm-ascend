// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include "../op_kernel/avsg_ub_budget.h"

// Static bounds shared by the Torch adapter and CANN tiling.
namespace avsg_match {
constexpr int64_t kPage = 128;
constexpr int64_t kHeads = 32;
constexpr int64_t kDim = 128;
constexpr int64_t kSmallCache = 4096;
constexpr int64_t kLargeCache = 8192;
constexpr int64_t kMaxBatch = 128; // avsg_v2::kMaxBatch
constexpr int64_t kMaxCubes = 64; // avsg_v2::kMaxCubes
constexpr int64_t kInvalidToken = 0x00ffffff;
constexpr int64_t kFp8 = 1;
constexpr int64_t kCausalMask = 3;
constexpr bool Fp8DecodeAttrs(int64_t quantMode, int64_t topk, int64_t mask, int64_t compression,
                              int64_t selectionBlock, bool clearTail)
{
    return quantMode == kFp8 && topk == kTopK && mask == kCausalMask && compression == 1 &&
           selectionBlock == 1 && clearTail;
}
} // namespace avsg_match
