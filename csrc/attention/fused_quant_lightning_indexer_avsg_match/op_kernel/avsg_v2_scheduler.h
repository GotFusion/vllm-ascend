// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

#include "avsg_ub_budget.h"

// The same scalar code runs on the Cube, both Vector lanes, and a host simulator.
// Device callers supply an accessor for GM lengths; the scheduler never stores a GM pointer.
#if defined(__CCE_AICORE__)
#define AVSG_SCHED_INLINE __aicore__ inline
#else
#define AVSG_SCHED_INLINE inline
#endif

namespace avsg_v2 {

constexpr uint32_t kS2Base = 128;
constexpr uint32_t kStripeKeys = 16 * kS2Base;
constexpr uint32_t kMaxCubes = 64;
constexpr uint32_t kMaxBatch = 128;
constexpr uint32_t kMaxDecodeRows = 14;
constexpr uint32_t kDefaultStripeTopkMultiplier = 4;
enum class StripeDecision { DefaultProfile, RelaxExactQ1, DynamicShape };
struct StripePolicy {
    uint32_t topkMultiplier = kDefaultStripeTopkMultiplier;
    bool useProfiledFp8Tiers = false;
    StripeDecision decision = StripeDecision::DefaultProfile;
};

template <bool PlainFp8> AVSG_SCHED_INLINE StripePolicy QuantizedStripePolicy()
{
#if defined(AVSG_TEST_STRIPE_TOPK_MULTIPLIER)
    static_assert(AVSG_TEST_STRIPE_TOPK_MULTIPLIER >= 0 && AVSG_TEST_STRIPE_TOPK_MULTIPLIER <= 32,
                  "test stripe multiplier must be between 0 (LongDecode) and 32");
    return {AVSG_TEST_STRIPE_TOPK_MULTIPLIER, false, StripeDecision::RelaxExactQ1};
#else
    // Only vary the FP8 Q1 decision. The profiled Q4 exception and MX cutoff stay intact.
    StripePolicy policy{kDefaultStripeTopkMultiplier, PlainFp8, StripeDecision::DefaultProfile};
    if constexpr (PlainFp8) {
#if defined(AVSG_STRIPE_DECISION_DYNAMIC)
        policy.decision = StripeDecision::DynamicShape;
#elif defined(AVSG_STRIPE_DECISION_RELAX)
        policy.decision = StripeDecision::RelaxExactQ1;
#endif
    }
    return policy;
#endif
}

enum class Tier { ScoreStripe, LongDecode };
enum class Q4Mode { ParallelRows, RetainFour };

struct Config {
    uint32_t batch, rows, gSize, topk, aicNum, cmpRatio;
    Q4Mode q4Mode = Q4Mode::ParallelRows;
    StripePolicy stripePolicy{};
};

// Instantiate Pointer with const int32_t* on the host or const __gm__ int32_t*
// on the device. Shape checks and the sizes of these GM tensors belong to tiling.
template <class Pointer>
struct SequenceLengths {
    Pointer cuSeqLensQ, seqUsedK, seqUsedQ = nullptr, cmpResidualK = nullptr;
    AVSG_SCHED_INLINE int32_t Prefix(uint32_t b) const { return cuSeqLensQ[b]; }
    AVSG_SCHED_INLINE int32_t UsedQ(uint32_t b) const { return seqUsedQ ? seqUsedQ[b] : Prefix(b + 1) - Prefix(b); }
    AVSG_SCHED_INLINE int32_t UsedK(uint32_t b) const { return seqUsedK[b]; }
    AVSG_SCHED_INLINE int32_t Residual(uint32_t b) const { return cmpResidualK ? cmpResidualK[b] : 0; }
};

// These are the post-decoding, inclusive coordinates consumed by QLIV2Preload
// (ops-transformer@9bbc6210, lightning_indexer_v2_base_arch35.h).
struct SplitCoreInfo {
    uint32_t s2Start = 0, s2End = 0, bN2Start = 0, bN2End = 0, gS1Start = 0, gS1End = 0;
    // FP8 Preload derives per-tile isNeedLD from the clipped S2 loop range.
    bool isLD = false, isCoreEnable = false;
};
struct LdSplitCoreInfo {
    bool isLdCoreEnable = false;
    uint32_t saveWorkSpaceIdx = 0, bn2Idx = 0, bIdx = 0, n2Idx = 0, mIdx = 0;
    uint32_t workspaceIdx = 0, workspaceNum = 0, mStart = 0, mNum = 0;
    uint64_t indiceOutCoreOffset = 0;
};

struct StripePlan {
    uint32_t batch = 0, firstKey = 0, endKey = 0, firstCube = 0, cubeCount = 0;
    uint64_t scoreOffset = 0; // at firstKey; add (s2Idx - split.s2Start) * kS2Base for each tile
    uint32_t scoreStride = 0; // elements between rows; endKey excludes padded stores
};
struct Workspace {
    uint64_t scoreElements = 0, ldElements = 0; // FP8 scores: u16. Each LD score/index array has ldElements.
    uint32_t s1BaseSize = 0;
    uint32_t scoreStride = 0; // LD: elements per physical row; Cube starts at cube*s1BaseSize*scoreStride.
};
struct MatchPlan {
    uint32_t batch, matchAiv, retainedRows;
    bool directProducer = false; // Unsplit V2 tile, no later reduce step.
};
struct ReductionPlan {
    bool enabled = false;
    uint32_t batch = 0, firstRow = 0, rowCount = 0, matchAiv = 0, retainedRows = 0;
    uint64_t scoreBase = 0;   // Stripe reducer's own request, key 0 of the first physical score row
    uint32_t scoreStride = 0; // physical score-row stride in FP8 score (uint16_t) elements
};
struct CorePlan {
    Tier tier = Tier::LongDecode;
    bool hasAnyReduction = false;
    SplitCoreInfo split;
    LdSplitCoreInfo ld;
    StripePlan stripe;
    Workspace workspace;
    ReductionPlan reduction;

    template <class Split, class Ld>
    AVSG_SCHED_INLINE void CopyTo(Split& dst, Ld& fd) const
    {
        dst.s2Start = split.s2Start;
        dst.s2End = split.s2End;
        dst.bN2Start = split.bN2Start;
        dst.bN2End = split.bN2End;
        dst.gS1Start = split.gS1Start;
        dst.gS1End = split.gS1End;
        dst.isCoreEnable = split.isCoreEnable;
        dst.isLD = split.isLD;
        fd.isLdCoreEnable = ld.isLdCoreEnable;
        fd.saveWorkSpaceIdx = ld.saveWorkSpaceIdx;
        fd.bn2Idx = ld.bn2Idx;
        fd.bIdx = ld.bIdx;
        fd.n2Idx = ld.n2Idx;
        fd.mIdx = ld.mIdx;
        fd.workspaceIdx = ld.workspaceIdx;
        fd.workspaceNum = ld.workspaceNum;
        fd.mStart = ld.mStart;
        fd.mNum = ld.mNum;
        fd.indiceOutCoreOffset = ld.indiceOutCoreOffset;
    }
};

// ProcessVec1 writes the odd AIV at half the physical M tile even when the
// query tail is short (e.g. two active rows use physical slots 0 and 2).
AVSG_SCHED_INLINE uint32_t ScoreRowSlot(uint32_t rowInTile, uint32_t tileRows, uint32_t s1BaseSize)
{
    const uint32_t evenRows = (tileRows + 1) / 2;
    return rowInTile < evenRows ? rowInTile : s1BaseSize / 2 + rowInTile - evenRows;
}

AVSG_SCHED_INLINE uint32_t VisibleKeys(uint32_t usedQ, uint32_t usedK, uint32_t residual, uint32_t ratio, uint32_t row)
{
    if (row >= usedQ || ratio == 0) {
        return 0;
    }
    const int64_t count = int64_t(usedK) * ratio + residual - usedQ + row + 1;
    return count > 0 ? static_cast<uint32_t>(count / ratio) : 0;
}

// Both the Host workspace upper bound and each Device schedule include the
// tail padding of the 128-score Vector stores, even when KV pages are smaller.
AVSG_SCHED_INLINE uint32_t AlignedScoreStride(uint32_t keys)
{
    return ((keys + kS2Base - 1) / kS2Base) * kS2Base;
}

namespace detail {

template <class T> AVSG_SCHED_INLINE T Min(T a, T b) { return a < b ? a : b; }
template <class T> AVSG_SCHED_INLINE T Max(T a, T b) { return a > b ? a : b; }
template <class T> AVSG_SCHED_INLINE T CeilDiv(T n, T d) { return n / d + (n % d != 0); }

struct Tile {
    uint32_t rows, keys, blocks, fullCost;
    uint64_t cost;
};

// The tail block costs one or two 64-column repeats. Its other term is
// the number of 16-row M repeats. No S2 block enumeration is needed.
AVSG_SCHED_INLINE Tile Describe(const Config& c, uint32_t base, uint32_t q, uint32_t k,
                                uint32_t residual, uint32_t firstRow)
{
    const uint32_t rows = Min(base, q - firstRow);
    // The upstream mask kernel executes one initialization tile for a nonempty
    // KV whose earliest query rows see no keys. The LI mask removes those keys.
    const uint32_t keys = Max(1U, VisibleKeys(q, k, residual, c.cmpRatio, firstRow + rows - 1));
    const uint32_t blocks = CeilDiv(keys, kS2Base);
    constexpr uint32_t mRepeatCost = 6, nRepeatCost = 10; // arch35 split cost model, not measured latency
    const uint32_t mCost = mRepeatCost * CeilDiv(rows * c.gSize, 16U);
    const uint32_t fullCost = mCost + nRepeatCost * (kS2Base / 64);
    const uint32_t tail = keys - (blocks - 1) * kS2Base;
    const uint64_t cost = uint64_t(blocks - 1) * fullCost + mCost + nRepeatCost * CeilDiv(tail, 64U);
    return {rows, keys, blocks, fullCost, cost};
}

struct StripeRequest {
    uint32_t batch, keys, rows, maxShards, shards;
    uint64_t weight; // actual causal query/key pairs across the (at most four) rows
};
struct Work {
    uint64_t tiles = 0, cost = 0;
    uint32_t maxKeys = 0, stripeCount = 0;
    bool canStripe = true;
    StripeRequest stripes[kMaxCubes];
};

// Bound the physical cardinalities as well as the numerical ranges used by
// arch35. All coordinates that go into an upstream uint32_t remain representable.
template <class Lengths>
AVSG_SCHED_INLINE bool Inspect(const Config& c, const Lengths& lengths, uint32_t base, Work& w)
{
    if (c.batch == 0 || c.batch > kMaxBatch || c.rows > INT32_MAX || lengths.Prefix(0) != 0 ||
        lengths.Prefix(c.batch) != int64_t(c.rows)) {
        return false;
    }
    for (uint32_t b = 0; b < c.batch; ++b) {
        const int64_t first = lengths.Prefix(b), end = lengths.Prefix(b + 1);
        if (end < first || end > c.rows) {
            return false;
        }
        const int64_t q = lengths.UsedQ(b), k = lengths.UsedK(b), rem = lengths.Residual(b);
        if (q < 0 || q > end - first || q > kMaxDecodeRows ||
            k < 0 || rem < 0 || rem >= c.cmpRatio || k * c.cmpRatio + rem > INT32_MAX - int64_t(base - 1)) {
            return false;
        }
        if (q == 0 || k == 0) {
            continue;
        }
        w.maxKeys = Max(w.maxKeys, static_cast<uint32_t>(k));
        if (q > base || w.stripeCount == c.aicNum) {
            w.canStripe = false;
        } else if (w.canStripe) {
            uint64_t weight = 0;
            for (uint32_t row = 0; row < q; ++row) {
                weight += VisibleKeys(q, k, rem, c.cmpRatio, row);
            }
            w.stripes[w.stripeCount++] = {b, uint32_t(k), uint32_t(q), CeilDiv(uint32_t(k), kStripeKeys), 1, weight};
        }
        // At most seven M tiles per decode request (14 query rows, base 2 or 4).
        for (uint32_t row = 0; row < q; row += base) {
            const Tile t = Describe(c, base, q, k, rem, row);
            // The coordinate limits above bound cost below 2^63 over all T rows.
            w.tiles += t.blocks;
            w.cost += t.cost;
        }
    }
    return true;
}

AVSG_SCHED_INLINE bool TryAssignUniformShards(uint32_t cubes, Work& w)
{
    // Check for uniform work only when at least one full round of assignments remains.
    const uint32_t requests = w.stripeCount;
    if (requests > cubes / 2) {
        return false;
    }
    const auto& first = w.stripes[0];
    for (uint32_t i = 1; i < requests; ++i) {
        const auto& s = w.stripes[i];
        if (s.weight != first.weight || s.maxShards != first.maxShards) {
            return false;
        }
    }
    // Equal positive weights select the least-sharded request, breaking ties in input order.
    const uint32_t base = cubes / requests;
    const uint32_t extra = cubes % requests;
    for (uint32_t i = 0; i < requests; ++i) {
        w.stripes[i].shards = Min(first.maxShards, base + (i < extra));
    }
    return true;
}

// Assign each spare Cube to the longest remaining score-row work per shard.
AVSG_SCHED_INLINE void AssignWeightedShards(uint32_t cubes, Work& w)
{
    for (uint32_t count = w.stripeCount; count < cubes; ++count) {
        uint32_t best = w.stripeCount;
        for (uint32_t i = 0; i < w.stripeCount; ++i) {
            const auto& s = w.stripes[i];
            if (s.shards == s.maxShards) {
                continue;
            }
            if (best == w.stripeCount || s.weight * w.stripes[best].shards > w.stripes[best].weight * s.shards) {
                best = i;
            }
        }
        if (best == w.stripeCount) {
            break;
        }
        ++w.stripes[best].shards;
    }
}

// The tail stripe may be short. All starts are multiples of 16 physical pages.
AVSG_SCHED_INLINE bool MakeStripes(const Config& c, Work& w)
{
    // Use stripes only when at least one request can split across spare Cubes.
    constexpr uint32_t minStripeKeys = 4U * 1024;
    if (!w.canStripe || w.maxKeys < minStripeKeys || w.stripeCount >= c.aicNum || c.gSize == 64 || w.stripeCount == 0) {
        return false;
    }
    if (!TryAssignUniformShards(c.aicNum, w)) {
        AssignWeightedShards(c.aicNum, w);
    }
    // A tier applies to the whole batch. Match the measured shape on every
    // active request using its actual keys and the Cubes assigned above.
    constexpr uint32_t profiledTopk = 2048, profiledKeys = 64U * 1024;
    constexpr uint32_t q1LdShards = 8, q4StripeShards = 2;
    const bool profiledFp8 = c.stripePolicy.useProfiledFp8Tiers && c.topk == profiledTopk;
    bool allQ1Ld = profiledFp8 && c.stripePolicy.decision == StripeDecision::DefaultProfile;
    bool allQ4Stripe = profiledFp8 && c.q4Mode == Q4Mode::ParallelRows;
    bool fitsStripeCutoff = true;
    for (uint32_t i = 0; i < w.stripeCount; ++i) {
        const auto& s = w.stripes[i];
        allQ1Ld = allQ1Ld && s.rows == 1 && s.keys == profiledKeys && s.shards == q1LdShards;
        allQ4Stripe = allQ4Stripe && s.rows == 4 && s.keys == profiledKeys && s.shards == q4StripeShards;
        const uint64_t longest = Min(uint64_t(s.keys), uint64_t(CeilDiv(s.maxShards, s.shards)) * kStripeKeys);
        fitsStripeCutoff = fitsStripeCutoff && longest <= uint64_t(c.stripePolicy.topkMultiplier) * c.topk;
        if (!fitsStripeCutoff && !allQ4Stripe) {
            return false;
        }
    }
    if (profiledFp8 && c.stripePolicy.decision == StripeDecision::DynamicShape) {
        // Candidate only. Keep the default path unchanged and select LongDecode
        // when a short row count and low shard parallelism make the full stripe
        // less attractive than row-balanced work. This is Host-testable and is
        // not enabled by the production policy.
        bool preferLongDecode = true;
        for (uint32_t i = 0; i < w.stripeCount; ++i) {
            const auto& s = w.stripes[i];
            const uint64_t longest = Min(uint64_t(s.keys), uint64_t(CeilDiv(s.maxShards, s.shards)) * kStripeKeys);
            preferLongDecode = preferLongDecode && s.rows == 1 && s.shards <= 8 && longest >= uint64_t(c.topk) * 4;
        }
        return !preferLongDecode;
    }
    return !allQ1Ld;
}

// Split a contiguous set of rows over at most one record per AIV, distributing
// the remainder first. Only a whole request on a single AIV may retain UB.
AVSG_SCHED_INLINE void ReduceRows(CorePlan& p, uint32_t aiv, uint32_t firstAiv, uint32_t workers,
                                  uint32_t b, uint32_t firstRow, uint32_t rows, const MatchPlan& match)
{
    if (aiv < firstAiv || aiv - firstAiv >= workers) {
        return;
    }
    const uint32_t i = aiv - firstAiv;
    const uint32_t start = i * (rows / workers) + Min(i, rows % workers);
    const uint32_t num = rows / workers + (i < rows % workers);
    p.reduction = {true, b, firstRow + start, num, match.matchAiv, match.retainedRows};
}

template <class Visitor>
AVSG_SCHED_INLINE void StripeSchedule(const Config& c, const Work& w, uint32_t cube, uint32_t aiv,
                                      CorePlan& p, Visitor& visit)
{
    p.tier = Tier::ScoreStripe;
    p.hasAnyReduction = w.stripeCount != 0;
    uint32_t request = 0, firstCube = 0, nextAiv = 0;
    for (uint32_t b = 0; b < c.batch; ++b) {
        MatchPlan match{b, b % (2 * c.aicNum), 0};
        if (request < w.stripeCount && w.stripes[request].batch == b) {
            const auto& s = w.stripes[request++];
            const uint32_t stride = AlignedScoreStride(s.keys);
            if (cube >= firstCube && cube - firstCube < s.shards) {
                const uint32_t i = cube - firstCube;
                const uint32_t begin = uint64_t(i) * s.maxShards / s.shards * kStripeKeys;
                const uint32_t end = Min(uint64_t(s.keys), uint64_t(i + 1) * s.maxShards / s.shards * kStripeKeys);
                p.stripe = {b, begin, end, firstCube, s.shards, p.workspace.scoreElements + begin, stride};
                p.split = {begin / kS2Base, (end - 1) / kS2Base, b, b, 0, 0, false, true};
            }
            const bool retainFour = s.rows == 4 && c.q4Mode == Q4Mode::RetainFour;
            const uint32_t freeAivs = 2 * c.aicNum - nextAiv - (w.stripeCount - request);
            const uint32_t workers = retainFour ? 1 : Min(s.rows, freeAivs);
            match.matchAiv = nextAiv;
            match.retainedRows = (s.rows == 1 || retainFour) ? s.rows : 0;
            ReduceRows(p, aiv, nextAiv, workers, b, 0, s.rows, match);
            if (aiv >= nextAiv && aiv - nextAiv < workers) {
                p.reduction.scoreBase = p.workspace.scoreElements;
                p.reduction.scoreStride = stride;
            }
            p.workspace.scoreElements += uint64_t(p.workspace.s1BaseSize) * stride;
            firstCube += s.shards;
            nextAiv += workers;
        }
        visit(match);
    }
}

struct Cuts {
    uint64_t at[kMaxCubes + 1]; // global S2 tile ordinals, exclusive range ends
    uint32_t active = 0;
};

// Find the weighted quantile cuts in one walk over M tiles. Inside an M
// tile, all complete S2 blocks cost the same, so inversion is a division.
template <class Lengths>
AVSG_SCHED_INLINE void BalanceSchedule(const Config& c, const Lengths& lengths, const Work& w, uint32_t base, Cuts& cuts)
{
    cuts.active = static_cast<uint32_t>(Min(w.tiles, uint64_t(c.aicNum)));
    cuts.at[0] = 0;
    if (cuts.active == 0) {
        return;
    }
    cuts.at[cuts.active] = w.tiles;
    uint32_t i = 1;
    uint64_t tilesBefore = 0, costBefore = 0;
    for (uint32_t b = 0; i < cuts.active && b < c.batch; ++b) {
        const uint32_t q = lengths.UsedQ(b), k = lengths.UsedK(b);
        if (k == 0) {
            continue;
        }
        for (uint32_t row = 0; i < cuts.active && row < q; row += base) {
            const Tile t = Describe(c, base, q, k, lengths.Residual(b), row);
            while (i < cuts.active) {
                const uint64_t target = (w.cost / cuts.active) * i + (w.cost % cuts.active) * i / cuts.active;
                if (target > costBefore + t.cost) {
                    break;
                }
                const uint64_t offset = target > costBefore ? CeilDiv(target - costBefore, uint64_t(t.fullCost)) : 0;
                const uint64_t cut = Max(cuts.at[i - 1] + 1, tilesBefore + offset);
                cuts.at[i] = Min(cut, w.tiles - (cuts.active - i));
                ++i;
            }
            tilesBefore += t.blocks;
            costBefore += t.cost;
        }
    }
}

template <class Lengths, class Visitor>
AVSG_SCHED_INLINE uint32_t LongDecodeSchedule(const Config& c, const Lengths& lengths, const Work& w, uint32_t cube,
                                          uint32_t aiv, CorePlan& p, Visitor& visit)
{
    Cuts cuts;
    const uint32_t base = p.workspace.s1BaseSize;
    BalanceSchedule(c, lengths, w, base, cuts);
    p.workspace.scoreStride = AlignedScoreStride(w.maxKeys);
    p.workspace.scoreElements = uint64_t(c.aicNum) * base * p.workspace.scoreStride;
    uint64_t tilesBefore = 0;
    uint32_t firstCube = 0, slots = 0, nextAiv = 0;
    bool hasProducerSlot = false;
    uint8_t cubeDirectNonRetained[kMaxCubes] = {};
    for (uint32_t b = 0; b < c.batch; ++b) {
        const uint32_t q = lengths.UsedQ(b), k = lengths.UsedK(b);
        MatchPlan match{b, b % (2 * c.aicNum), 0};
        for (uint32_t row = 0; k != 0 && row < q; row += base) {
            const Tile t = Describe(c, base, q, k, lengths.Residual(b), row);
            const uint64_t end = tilesBefore + t.blocks;
            while (cuts.at[firstCube + 1] <= tilesBefore) {
                ++firstCube;
            }
            uint32_t lastCube = firstCube;
            while (cuts.at[lastCube + 1] < end) {
                ++lastCube;
            }
            const bool partial = firstCube != lastCube;
            if (cube >= firstCube && cube <= lastCube) {
                if (!p.split.isCoreEnable) {
                    p.split.isCoreEnable = true;
                    p.split.bN2Start = b;
                    p.split.gS1Start = row / base;
                    p.split.s2Start = static_cast<uint32_t>(Max(cuts.at[cube], tilesBefore) - tilesBefore);
                }
                p.split.bN2End = b;
                p.split.gS1End = row / base;
                p.split.s2End = static_cast<uint32_t>(Min(cuts.at[cube + 1], end) - tilesBefore - 1);
                if (partial && !hasProducerSlot) {
                    p.ld.saveWorkSpaceIdx = slots + cube - firstCube;
                    hasProducerSlot = true;
                }
            }
            if (partial) {
                const uint32_t parts = lastCube - firstCube + 1;
                // Each remaining split M tile consumes at least one later Cube boundary.
                const uint32_t reserve = cuts.active - lastCube - 1;
                const uint32_t available = 2 * cuts.active - nextAiv - reserve;
                const bool retainFour = q == 4 && t.rows == 4 && c.q4Mode == Q4Mode::RetainFour;
                const uint32_t workers = retainFour ? 1 : Min(t.rows, available);
                if (q == 1 || retainFour) {
                    match.matchAiv = nextAiv;
                    match.retainedRows = q;
                }
                ReduceRows(p, aiv, nextAiv, workers, b, row, t.rows, match);
                if (aiv >= nextAiv && aiv - nextAiv < workers) {
                    p.ld.isLdCoreEnable = true;
                    p.ld.bIdx = p.ld.bn2Idx = b;
                    p.ld.mIdx = row / base;
                    p.ld.workspaceIdx = slots;
                    p.ld.workspaceNum = parts;
                    p.ld.mStart = p.reduction.firstRow - row;
                    p.ld.mNum = p.reduction.rowCount;
                    p.ld.indiceOutCoreOffset = (uint64_t(lengths.Prefix(b)) + row) * c.topk;
                }
                slots += parts;
                nextAiv += workers;
            } else if (q == 1) {
                // The even Vector lane of this Cube produces the complete single row.
                if (cuts.at[firstCube] == tilesBefore && cuts.at[firstCube + 1] == end) {
                    match.matchAiv = 2 * firstCube;
                    match.directProducer = true;
                    match.retainedRows = 1;
                } else {
                    match.matchAiv = 2 * firstCube + (cubeDirectNonRetained[firstCube]++ & 1U);
                }
            }
            tilesBefore = end;
            firstCube = lastCube;
        }
        visit(match);
    }
    p.workspace.ldElements = uint64_t(slots) * base * c.topk;
    p.hasAnyReduction = nextAiv != 0;
    return nextAiv;
}

// A single LocalTopkRow allocation lives across the LI/LD -> Match barrier.
// Account for every request mapped to an AIV, including GM and empty requests
// that may reuse its Match scratch. LD destinations occupy [0, ldAivs).
struct MatchOwners {
    struct Pending {
        uint8_t aiv, rows;
        bool direct;
    };
    uint8_t requests[2 * kMaxCubes] = {};
    Pending pending[kMaxBatch];
    uint32_t ldAivs = 0;

    AVSG_SCHED_INLINE void operator()(const MatchPlan& m)
    {
        ++requests[m.matchAiv];
        pending[m.batch] = {uint8_t(m.matchAiv), uint8_t(m.retainedRows), m.directProducer};
    }

    template <class Lengths, class Visitor>
    AVSG_SCHED_INLINE void Publish(const Config& c, const Lengths& lengths, CorePlan& plan, Visitor& visit) const
    {
        for (uint32_t b = 0; b < c.batch; ++b) {
            const auto& item = pending[b];
            MatchPlan m{b, item.aiv, item.rows, item.direct};
            if (!avsg_match::MayRetainRows(c.gSize) || requests[item.aiv] > 1 || (item.direct && item.aiv < ldAivs) ||
                (item.rows != 0 && lengths.Prefix(b + 1) - lengths.Prefix(b) != item.rows)) {
                m.retainedRows = 0;
            }
            if (plan.reduction.enabled && plan.reduction.batch == b) {
                plan.reduction.retainedRows = m.retainedRows;
            }
            visit(m);
        }
    }
};

// Custom length readers provide valid backing tensors. The pointer adapter
// also validates optional tensor presence before dereferencing GM.
template <class Lengths>
AVSG_SCHED_INLINE bool HasInputs(const Lengths&, uint32_t) { return true; }
template <class Pointer>
AVSG_SCHED_INLINE bool HasInputs(const SequenceLengths<Pointer>& l, uint32_t ratio)
{
    return l.cuSeqLensQ != nullptr && l.seqUsedK != nullptr && ((l.cmpResidualK != nullptr) == (ratio != 1));
}

struct IgnoreMatch {
    AVSG_SCHED_INLINE void operator()(const MatchPlan&) const {}
};
} // namespace detail

// Lengths supplies Prefix(b), UsedQ(b), UsedK(b), Residual(b) from device GM
// or host arrays. UsedQ defaults to Prefix(b+1)-Prefix(b); Residual to zero.
// Every MIX participant validates all requests before publishing any match
// ownership. cube is the physical Cube index, lane is 0/1 for its two AIVs.
template <class Lengths, class Visitor = detail::IgnoreMatch>
AVSG_SCHED_INLINE bool BuildSchedule(const Config& c, const Lengths& lengths, uint32_t cube, uint32_t lane,
                                     CorePlan& result, Visitor visit = {})
{
    result = {};
    if (c.aicNum == 0 || c.aicNum > kMaxCubes || cube >= c.aicNum || lane > 1 ||
        c.gSize == 0 || c.gSize > 64 || c.topk < 64 || c.topk > 8192 || c.topk % 64 != 0 ||
        (c.cmpRatio != 1 && c.cmpRatio != 4) || !detail::HasInputs(lengths, c.cmpRatio)) {
        return false;
    }
    result.workspace.s1BaseSize = c.topk > 6144 ? 2 : 4;
    detail::Work work;
    if (!detail::Inspect(c, lengths, result.workspace.s1BaseSize, work)) {
        result = {};
        return false;
    }
    const uint32_t aiv = 2 * cube + lane;
    detail::MatchOwners owners;
    if (detail::MakeStripes(c, work)) {
        detail::StripeSchedule(c, work, cube, aiv, result, owners);
    } else {
        owners.ldAivs = detail::LongDecodeSchedule(c, lengths, work, cube, aiv, result, owners);
    }
    owners.Publish(c, lengths, result, visit);
    return true;
}

} // namespace avsg_v2
#undef AVSG_SCHED_INLINE
