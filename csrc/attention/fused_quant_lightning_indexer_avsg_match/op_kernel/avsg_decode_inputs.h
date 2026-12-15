/*
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 * See ../LICENSE.
 */
#pragma once

#include <stdint.h>

#if defined(__CCE_AICORE__)
#define AVSG_DECODE_INLINE __aicore__ inline
#else
#define AVSG_DECODE_INLINE inline
#endif

namespace avsg_v2 {

// Explicit standalone OPP builds override the production key and scale policies.
#if defined(AVSG_TEST_CACHE_HINT)
static_assert(AVSG_TEST_CACHE_HINT >= 0 && AVSG_TEST_CACHE_HINT <= 3, "cache hint mask must be 0, 1, 2 or 3");
constexpr int kCacheHintOverride = AVSG_TEST_CACHE_HINT;
#else
constexpr int kCacheHintOverride = -1;
#endif
constexpr bool kDisableKeyScaleL2 = kCacheHintOverride >= 0 && (kCacheHintOverride & 2) != 0;

struct DecodeInputs {
    bool valid;
    bool disableKeyL2;
    bool allQ1;
};

// For a full four-page window, stop at the first gap and keep its page ID for the next run.
template <class Table>
AVSG_DECODE_INLINE uint32_t ContiguousPagesOfFour(Table& table, uint64_t first, uint32_t phys,
                                                 uint32_t& nextPhys)
{
    nextPhys = static_cast<uint32_t>(table.GetValue(first + 1));
    if (nextPhys != phys + 1) {
        return 1;
    }
    nextPhys = static_cast<uint32_t>(table.GetValue(first + 2));
    if (nextPhys != phys + 2) {
        return 2;
    }
    nextPhys = static_cast<uint32_t>(table.GetValue(first + 3));
    return nextPhys == phys + 3 ? 4 : 3;
}

// All MIX participants validate the same lengths before their first handshake.
// Reuse each actual K read to select the FP8 Cube policy and guard MX single-pass key L2 bypass.
template <bool PlainFp8, class Lengths, class Shape>
AVSG_DECODE_INLINE DecodeInputs InspectDecodeInputs(const Lengths& lengths, const Shape& shape)
{
    constexpr uint32_t emptyAvsgToken = 0x00ffffffU;
    constexpr uint32_t profiledKeys = 64 * 1024;
    constexpr uint32_t profiledBatch16 = 16, profiledBatch32 = 32;
    constexpr uint32_t profiledPageSize = 128, keyFeatures = 128;
    constexpr uint32_t singlePassTopkBound = 6144;
    constexpr uint32_t singlePassRowsSmallTopk = 4, singlePassRowsLargeTopk = 2;
    if (shape.bSize == 0 || lengths.Prefix(0) != 0 || (shape.cmpRatio != 1 && shape.cmpRatio != 4) ||
        (lengths.cmpResidualK != nullptr) != (shape.cmpRatio == 4)) {
        return {};
    }

    bool disableKeyL2 = kCacheHintOverride >= 0 && (kCacheHintOverride & 1) != 0;
    const uint32_t rows = shape.tSize / shape.bSize;
    if constexpr (PlainFp8 && kCacheHintOverride < 0) {
        disableKeyL2 = (shape.bSize == profiledBatch16 || shape.bSize == profiledBatch32) && (rows == 1 || rows == 4) &&
                       shape.sparseCount == 2048 && shape.cmpRatio == 1 && shape.gSize == 32 && shape.blockSize == profiledPageSize &&
                       shape.keyStride0 == profiledPageSize * keyFeatures &&
                       shape.keyDequantScaleStride0 == profiledPageSize;
    }
    if constexpr (!PlainFp8 && kCacheHintOverride < 0) {
        disableKeyL2 = true;
    }
    bool allQ1 = true;
    int32_t first = 0;
    for (uint32_t b = 0; b < shape.bSize; ++b) {
        const int32_t end = lengths.Prefix(b + 1);
        if (end < first || uint32_t(end) > shape.tSize) {
            return {};
        }
        const uint32_t span = end - first;
        const uint32_t used = lengths.seqUsedQ ? static_cast<uint32_t>(lengths.UsedQ(b)) : span;
        const uint32_t keys = static_cast<uint32_t>(lengths.UsedK(b));
        if (used > span || used > shape.maxSeqlenQ || uint64_t(used) * shape.sparseCount > shape.capacity ||
            keys > shape.s2Size || keys > emptyAvsgToken ||
            (lengths.cmpResidualK && uint32_t(lengths.Residual(b)) >= shape.cmpRatio)) {
            return {};
        }
        if constexpr (PlainFp8 && kCacheHintOverride < 0) {
            disableKeyL2 = disableKeyL2 && keys == profiledKeys && span == rows && used == rows;
        }
        if constexpr (!PlainFp8 && kCacheHintOverride < 0) {
            const uint32_t singlePassRows =
                shape.sparseCount > singlePassTopkBound ? singlePassRowsLargeTopk : singlePassRowsSmallTopk;
            disableKeyL2 = disableKeyL2 && used <= singlePassRows;
        }
        allQ1 = allQ1 && used == 1;
        first = end;
    }
    return uint32_t(first) == shape.tSize ? DecodeInputs{true, disableKeyL2, allQ1} : DecodeInputs{};
}

} // namespace avsg_v2
#undef AVSG_DECODE_INLINE
