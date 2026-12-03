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
};

// All MIX participants validate the same lengths before their first handshake.
// Reuse each actual K read to select the FP8 Cube policy for the measured shapes.
template <bool PlainFp8, class Lengths, class Shape>
AVSG_DECODE_INLINE DecodeInputs InspectDecodeInputs(const Lengths& lengths, const Shape& shape)
{
    constexpr uint32_t emptyAvsgToken = 0x00ffffffU;
    constexpr uint32_t profiledKeys = 64 * 1024;
    constexpr uint32_t profiledBatch16 = 16, profiledBatch32 = 32;
    constexpr uint32_t pageTokens = 128, keyFeatures = 128;
    const uint32_t rows = shape.maxSeqlenQ;
    if (lengths.Prefix(0) != 0 || rows * shape.sparseCount > shape.capacity ||
        lengths.seqUsedQ != nullptr || lengths.cmpResidualK != nullptr) {
        return {};
    }

    bool disableKeyL2 = kCacheHintOverride >= 0 && (kCacheHintOverride & 1) != 0;
    if constexpr (PlainFp8 && kCacheHintOverride < 0) {
        disableKeyL2 = (shape.bSize == profiledBatch16 || shape.bSize == profiledBatch32) && (rows == 1 || rows == 4) &&
                       shape.keyStride0 == pageTokens * keyFeatures && shape.keyDequantScaleStride0 == pageTokens;
    }
    const uint32_t minKeys = shape.sparseCount + rows - 1;
    for (uint32_t b = 0; b < shape.bSize; ++b) {
        const uint32_t keys = static_cast<uint32_t>(lengths.UsedK(b));
        if (lengths.Prefix(b + 1) != int32_t((b + 1) * rows) || keys < minKeys ||
            keys > shape.s2Size || keys > emptyAvsgToken) {
            return {};
        }
        if constexpr (PlainFp8 && kCacheHintOverride < 0) {
            disableKeyL2 = disableKeyL2 && keys == profiledKeys;
        }
    }
    return {true, disableKeyL2};
}

} // namespace avsg_v2
#undef AVSG_DECODE_INLINE
