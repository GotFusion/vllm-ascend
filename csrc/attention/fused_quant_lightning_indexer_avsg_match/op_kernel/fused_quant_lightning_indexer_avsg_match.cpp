/*
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 * See ../LICENSE.
 */
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using QLIV2TilingData = FusedQuantLightningIndexerAvsgMatchTilingData;

#include "avsg_match/avsg_match_epilogue.h"
#include "avsg_v2_scheduler.h"
#include "qli_v2/arch35/quant_lightning_indexer_v2_kernel_arch35.h"

namespace {
using namespace AscendC;
template <typename Input, typename QK, typename Descale, int Mode>
using Indexer = QLIV2Kernel::QLIV2Preload<
    QLIV2Common::QLIV2Type<Input, Input, QK, uint16_t, int32_t, true, QLIV2Common::LI_LAYOUT::TND,
                           QLIV2Common::LI_LAYOUT::PA_BBND, Descale, float, Mode>>;
using Fp8 = Indexer<fp8_e4m3fn_t, float, float, QLIV2Common::QUANT_MODE_FP8>;
using MxFp4 = Indexer<fp4x2_e2m1_t, bfloat16_t, fp8_e8m0_t, QLIV2Common::QUANT_MODE_MXFP4>;
using MxFp8 = Indexer<fp8_e4m3fn_t, float, fp8_e8m0_t, QLIV2Common::QUANT_MODE_MXFP8>;
using Lengths = avsg_v2::SequenceLengths<const __gm__ int32_t*>;

constexpr uint32_t EMPTY_AVSG_TOKEN = 0x00ffffffU;

// Standalone OPP test builds exercise alternative transports with the same Torch ABI.
#if defined(AVSG_TEST_HANDOFF_MODE)
static_assert(AVSG_TEST_HANDOFF_MODE == 1 || AVSG_TEST_HANDOFF_MODE == 2,
              "test handoff mode must be 1 (GM) or 2 (four rows in UB)");
constexpr bool FORCE_GM = AVSG_TEST_HANDOFF_MODE == 1;
constexpr bool RETAIN_FOUR = AVSG_TEST_HANDOFF_MODE == 2;
#else
constexpr bool FORCE_GM = false;
constexpr bool RETAIN_FOUR = false;
#endif

// Calibrate the longest eligible score stripe without changing the Torch ABI or handoff policy.
#if defined(AVSG_TEST_STRIPE_TOPK_MULTIPLIER)
static_assert(AVSG_TEST_STRIPE_TOPK_MULTIPLIER >= 0 && AVSG_TEST_STRIPE_TOPK_MULTIPLIER <= 32,
              "test stripe multiplier must be between 0 (LongDecode) and 32");
constexpr uint32_t STRIPE_TOPK_MULTIPLIER = AVSG_TEST_STRIPE_TOPK_MULTIPLIER;
#else
constexpr uint32_t STRIPE_TOPK_MULTIPLIER = avsg_v2::kDefaultStripeTopkMultiplier;
#endif

// All MIX participants inspect the same lengths before their first handshake.
// Match accepts only full causal top-k rows until it can mask invalid IDs.
__aicore__ inline bool ValidDecodeLengths(const Lengths& lengths, const QLIV2TilingData& shape)
{
    const uint32_t rows = shape.maxSeqlenQ;
    if (lengths.Prefix(0) != 0 || rows * shape.sparseCount > shape.capacity ||
        lengths.seqUsedQ != nullptr || lengths.cmpResidualK != nullptr) {
        return false;
    }
    const uint32_t minKeys = shape.sparseCount + rows - 1;
    for (uint32_t b = 0; b < shape.bSize; ++b) {
        const uint32_t keys = static_cast<uint32_t>(lengths.UsedK(b));
        if (lengths.Prefix(b + 1) != int32_t((b + 1) * rows) || keys < minKeys ||
            keys > shape.s2Size || keys > EMPTY_AVSG_TOKEN) {
            return false;
        }
    }
    return true;
}

__aicore__ inline void MarkInvalidCounts(GM_ADDR result, uint32_t count)
{
    GlobalTensor<int32_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(result), count);
    for (uint32_t i = 0; i < count; ++i) {
        output.SetValue(i, -1);
    }
    DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(output);
}

struct LocalRequests {
    uint8_t requests[avsg_v2::kMaxBatch];
    uint32_t count = 0, retainedRows = 0;
    bool hasGmRows = false;
};

struct CollectRequests {
    LocalRequests* local;
    uint32_t aiv;

    __aicore__ inline void operator()(const avsg_v2::MatchPlan& match)
    {
        const uint32_t rows = FORCE_GM ? 0 : match.retainedRows;
        // The global decision must agree even on cores that do not run Match.
        local->hasGmRows |= rows == 0;
        if (match.matchAiv == aiv) {
            local->requests[local->count++] = static_cast<uint8_t>(match.batch);
            local->retainedRows = rows;
        }
    }
};

template <typename LiKernel>
__aicore__ inline void RunQuantized(
    GM_ADDR query, GM_ADDR key, GM_ADDR weights, GM_ADDR queryScale, GM_ADDR keyScale,
    GM_ADDR queryBoundaries, GM_ADDR keyLengths, GM_ADDR fullBlockTable, GM_ADDR hotBlockTable, GM_ADDR status,
    GM_ADDR usedQueryRows, GM_ADDR keyResidual, GM_ADDR slots, GM_ADDR hits, GM_ADDR copyMapping, GM_ADDR copyCount,
    GM_ADDR statusOut, GM_ADDR workspace, const QLIV2TilingData& shape)
{
    using namespace AscendC;
    TPipe pipe;
    if (workspace == nullptr || GetUserWorkspace(workspace) == nullptr) {
        return;
    }

    uint32_t cube = GetBlockIdx(), lane = 0;
    if ASCEND_IS_AIV {
        lane = cube % 2;
        cube /= 2;
    }
    const Lengths lengths{reinterpret_cast<const __gm__ int32_t*>(queryBoundaries),
                          reinterpret_cast<const __gm__ int32_t*>(keyLengths),
                          reinterpret_cast<const __gm__ int32_t*>(usedQueryRows),
                          reinterpret_cast<const __gm__ int32_t*>(keyResidual)};
    const avsg_v2::Config config{shape.bSize, shape.tSize, shape.gSize, shape.sparseCount, shape.usedCoreNum,
                                 shape.cmpRatio, RETAIN_FOUR ? avsg_v2::Q4Mode::RetainFour
                                                            : avsg_v2::Q4Mode::ParallelRows,
                                 STRIPE_TOPK_MULTIPLIER};
    avsg_v2::CorePlan plan;
    LocalRequests local;
    if (!ValidDecodeLengths(lengths, shape) ||
        !avsg_v2::BuildSchedule(config, lengths, cube, lane, plan, CollectRequests{&local, 2 * cube + lane})) {
        if ASCEND_IS_AIV {
            if (GetBlockIdx() == 0) {
                MarkInvalidCounts(hits, shape.bSize);
                MarkInvalidCounts(copyCount, shape.tSize);
            }
        }
        return;
    }

    GM_ADDR sparseIndices = GetUserWorkspace(workspace);
    GM_ADDR liWorkspace = sparseIndices + uint64_t(shape.tSize) * shape.sparseCount * sizeof(int32_t);
    avsg_fusion::LocalTopkRow localRow;
    avsg_fusion::LocalTopkRow* retained = nullptr;
    if constexpr (FORCE_GM) {
        plan.reduction.retainedRows = 0;
    }
    if ASCEND_IS_AIV {
        if (local.retainedRows != 0) {
            localRow.Init(pipe, shape.sparseCount, shape.ubBytes, lengths.Prefix(local.requests[0]), local.retainedRows);
            retained = &localRow;
        }
    }
    {
        LiKernel indexer;
        indexer.Init(query, key, weights, queryScale, keyScale, queryBoundaries, usedQueryRows, keyLengths,
                     keyResidual, fullBlockTable, sparseIndices, liWorkspace, &shape, &pipe, plan, retained);
        indexer.Process();
    }

    if (local.hasGmRows) {
        if ASCEND_IS_AIV {
            const auto event = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_S));
            SetFlag<HardEvent::MTE3_S>(event);
            WaitFlag<HardEvent::MTE3_S>(event);
        }
        // A request may receive rows from several reducers. Publish all their
        // DMA writes before its single Match owner reads the ordered indices.
        SyncAll<false>();
    }
    if ASCEND_IS_AIV {
        if (local.count != 0) {
            PipeBarrier<PIPE_ALL>();
            if (retained != nullptr) {
                retained->scratch.Reset();
            } else {
                pipe.Reset();
            }
            AvsgMatchNs::RunAvsgMatch(&pipe, hotBlockTable, status, statusOut, sparseIndices, slots, fullBlockTable,
                                      keyLengths, queryBoundaries, hits, copyMapping, copyCount, shape.bSize,
                                      shape.maxBlockNumPerBatch, shape.capacity, shape.ubBytes,
                                      local.requests, local.count, retained);
        }
    }
}
} // namespace

extern "C" __global__ __aicore__ void fused_quant_lightning_indexer_avsg_match(
    GM_ADDR query, GM_ADDR key, GM_ADDR weights, GM_ADDR queryScale, GM_ADDR keyScale,
    GM_ADDR queryBoundaries, GM_ADDR keyLengths, GM_ADDR fullBlockTable, GM_ADDR hotBlockTable, GM_ADDR status,
    GM_ADDR usedQueryRows, GM_ADDR keyResidual, GM_ADDR slots, GM_ADDR hits, GM_ADDR copyMapping, GM_ADDR copyCount,
    GM_ADDR statusOut, GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace AscendC;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA_WITH_STRUCT(FusedQuantLightningIndexerAvsgMatchTilingData, shape, tiling);
    if (TILING_KEY_IS(1112)) {
        RunQuantized<Fp8>(query, key, weights, queryScale, keyScale, queryBoundaries, keyLengths, fullBlockTable,
                          hotBlockTable, status, usedQueryRows, keyResidual, slots, hits, copyMapping, copyCount,
                          statusOut, workspace, shape);
    } else if (TILING_KEY_IS(5112)) {
        RunQuantized<MxFp4>(query, key, weights, queryScale, keyScale, queryBoundaries, keyLengths, fullBlockTable,
                            hotBlockTable, status, usedQueryRows, keyResidual, slots, hits, copyMapping, copyCount,
                            statusOut, workspace, shape);
    } else if (TILING_KEY_IS(3112)) {
        RunQuantized<MxFp8>(query, key, weights, queryScale, keyScale, queryBoundaries, keyLengths, fullBlockTable,
                            hotBlockTable, status, usedQueryRows, keyResidual, slots, hits, copyMapping, copyCount,
                            statusOut, workspace, shape);
    }
}
