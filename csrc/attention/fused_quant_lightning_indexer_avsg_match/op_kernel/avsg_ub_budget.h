// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

#if defined(__CCE_AICORE__)
#define AVSG_UB_CONSTEXPR __aicore__ constexpr
#else
#define AVSG_UB_CONSTEXPR constexpr
#endif

namespace avsg_match {
constexpr uint32_t kTopK = 2048;
constexpr uint32_t kUbBlock = 32;
constexpr uint32_t k950UsableUbBytes = 248 * 1024;
constexpr uint32_t kRadixBins = 256;

// Scratch for the three radix histograms and the gather-control words.
constexpr uint64_t kTopkFixedBytes = (3 * kRadixBins + 64) * sizeof(uint32_t);
constexpr uint64_t kLdFixedBytes = kTopkFixedBytes + 64 * (4 + 2 + 2); // index, score and value output padding

AVSG_UB_CONSTEXPR uint64_t Align32(uint64_t n) { return (n + kUbBlock - 1) / kUbBlock * kUbBlock; }
AVSG_UB_CONSTEXPR uint64_t Larger(uint64_t a, uint64_t b) { return a > b ? a : b; }

AVSG_UB_CONSTEXPR uint64_t RadixAlignedTopK(uint64_t topk)
{
    return (topk + kRadixBins - 1) / kRadixBins * kRadixBins;
}

// Match the V2 score/merge window for each sparseCount specialization.
AVSG_UB_CONSTEXPR uint32_t ScoreTrunkElements(uint32_t topk)
{
    if (topk <= 2048) return 16384;
    if (topk <= 3072) return 12288;
    if (topk <= 4096) return 8192;
    if (topk <= 5120) return 4096;
    return topk <= 6144 ? 2048 : 12288;
}

AVSG_UB_CONSTEXPR uint64_t RowReservation(uint64_t retainedRows, uint64_t topk = kTopK)
{
    return retainedRows == 0 ? 0 : retainedRows * topk * sizeof(int32_t) + kUbBlock;
}

// An H64 FP8 score tile leaves less UB than one retained row.
// Keep the upstream sorting window and exchange H64 indices through GM.
AVSG_UB_CONSTEXPR bool MayRetainRows(uint64_t heads) { return heads < 64; }

// InitVectorScratch uses two Vector lanes and 128 scores per tile; K > 6K halves the M tile.
AVSG_UB_CONSTEXPR uint64_t VectorScratchBytes(uint64_t qkBytes, bool cubeScales, uint64_t heads, uint32_t topk = kTopK)
{
    constexpr uint64_t tile = 128, bankStride = 512;
    const uint64_t laneRows = topk > 6144 ? 1 : 2;
    const auto aligned = RadixAlignedTopK(topk);
    const uint64_t fixpipe = 2 * laneRows * heads * tile * qkBytes;
    const uint64_t aivWeights = 2 * 2 * laneRows * bankStride;
    const uint64_t aivScales = cubeScales ? 0 : 2 * tile * 16 * sizeof(float) + 2 * laneRows * bankStride;
    const uint64_t vecScores = 2 * laneRows * tile * sizeof(uint16_t);
    const uint64_t merge = (aligned + ScoreTrunkElements(topk)) * sizeof(uint16_t);
    const uint64_t outputs = aligned * (sizeof(uint32_t) + sizeof(uint16_t)) + 2 * 256;
    const uint64_t topkScratch = kTopkFixedBytes + aligned * sizeof(uint32_t) + merge;
    return fixpipe + aivWeights + aivScales + vecScores + merge + outputs + topkScratch;
}

AVSG_UB_CONSTEXPR uint64_t LdScratchBytes(uint32_t trunk, uint32_t topk = kTopK)
{
    // Sum the six simultaneous allocations in QLIV2Vector::InitLdScratch.
    return 20 * RadixAlignedTopK(topk) + kLdFixedBytes + 8 * uint64_t(trunk);
}

AVSG_UB_CONSTEXPR uint32_t LdTrunkElements(uint64_t usableUb, uint64_t retainedRows, uint32_t topk = kTopK)
{
    const uint64_t reserved = RowReservation(retainedRows, topk);
    const uint64_t baseline = usableUb < k950UsableUbBytes ? usableUb : k950UsableUbBytes;
    if (baseline < reserved) return 0;
    const uint64_t scratch = usableUb - reserved;
    const uint64_t target = baseline - retainedRows * topk * sizeof(int32_t);
    const uint64_t available = scratch < target ? scratch : target;
    if (available < LdScratchBytes(RadixAlignedTopK(topk), topk)) return 0; // one complete LD shard must fit
    return uint32_t((available - LdScratchBytes(0, topk)) / (8 * kRadixBins) * kRadixBins);
}

AVSG_UB_CONSTEXPR uint64_t LdPeakBytes(uint64_t usableUb, uint64_t retainedRows, uint32_t topk = kTopK)
{
    const auto trunk = LdTrunkElements(usableUb, retainedRows, topk);
    return RowReservation(retainedRows, topk) + LdScratchBytes(trunk ? trunk : RadixAlignedTopK(topk), topk);
}

// Resident allocations are followed by the peak of two mutually exclusive
// cursor branches in StageOne. The victim scan can emit the whole status;
// hash insertion holds two masks and eight int32 arrays through fingerprinting.
AVSG_UB_CONSTEXPR uint64_t MatchUbBytes(uint64_t fullPages, uint64_t capacity, uint64_t queries,
                                      uint64_t pageSize = 128, uint32_t topk = kTopK)
{
    const uint64_t resident = kUbBlock + queries * topk * sizeof(int32_t) +
        Align32(sizeof(int32_t)) + Align32(queries * sizeof(int32_t)) + capacity * 2 * sizeof(int32_t) +
        (Align32(fullPages) + Align32(capacity / pageSize)) * sizeof(int32_t);
    const uint64_t victimScan = topk + capacity * sizeof(int32_t);
    const uint64_t insert = 2 * topk + 8 * topk * sizeof(int32_t);
    return resident + Larger(victimScan, insert);
}

struct UbBudget {
    uint64_t li, ld, match;
    AVSG_UB_CONSTEXPR bool Fits(uint64_t usable) const { return li <= usable && ld <= usable && match <= usable; }
};

AVSG_UB_CONSTEXPR UbBudget DecodeUbBudget(uint64_t usable, uint64_t fullPages, uint64_t capacity, uint64_t queries,
                                           uint64_t qkBytes, bool cubeScales, uint64_t heads = 32,
                                           uint64_t pageSize = 128, uint32_t topk = kTopK)
{
    const uint64_t retained = MayRetainRows(heads) ? queries : 0;
    return {VectorScratchBytes(qkBytes, cubeScales, heads, topk) + RowReservation(retained, topk),
            Larger(LdPeakBytes(usable, 0, topk), LdPeakBytes(usable, retained, topk)),
            MatchUbBytes(fullPages, capacity, queries, pageSize, topk)};
}
} // namespace avsg_match

#undef AVSG_UB_CONSTEXPR
