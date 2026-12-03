/*
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 * See ../LICENSE.
 */
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

// The OPC-generated fused tiling record contains the fields read by the CANN LI kernel.
using QLITilingData = FusedQuantLightningIndexerAvsgMatchTilingData;

#include "qli/quant_lightning_indexer/op_kernel/arch35/quant_lightning_indexer_kernel_arch35.h"
#include "avsg_match/avsg_match_epilogue.h"

namespace {
using namespace AscendC;
using Indexer = QLIKernel::QuantLightningIndexerKernel<
    QLICommon::QLIType<fp8_e4m3fn_t, fp8_e4m3fn_t, int32_t, true,
                       QLICommon::LI_LAYOUT::TND, QLICommon::LI_LAYOUT::PA_BSND,
                       bfloat16_t, float32_t, float32_t, uint16_t>>;

constexpr uint32_t EMPTY_AVSG_TOKEN = 0x00ffffffU;

// All MIX participants make the same decision before entering the LI handshakes.
// The narrow decode ABI requires a full top-k on every causal query row. Passing
// a padded LI index (-1) into the recipes hash lookup would address an invalid page.
__aicore__ inline bool ValidDecodeLengths(GM_ADDR queryBoundaries, GM_ADDR keyLengths, const QLITilingData& shape)
{
    GlobalTensor<int32_t> boundaries;
    GlobalTensor<int32_t> lengths;
    boundaries.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(queryBoundaries), shape.bSize + shape.hasQueryStart);
    lengths.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(keyLengths), shape.bSize);
    if (shape.hasQueryStart && boundaries.GetValue(0) != 0) {
        return false;
    }
    const uint32_t rowsPerRequest = shape.tSize / shape.bSize;
    const uint32_t minKeyLength = shape.sparseCount + rowsPerRequest - 1;
    for (uint32_t request = 0; request < shape.bSize; ++request) {
        const uint32_t keyLength = static_cast<uint32_t>(lengths.GetValue(request));
        const uint32_t queryEnd = static_cast<uint32_t>(boundaries.GetValue(request + shape.hasQueryStart));
        if (queryEnd != (request + 1) * rowsPerRequest || keyLength < minKeyLength ||
            keyLength > shape.s2Size || keyLength > EMPTY_AVSG_TOKEN) {
            return false;
        }
    }
    return true;
}

__aicore__ inline void MarkInvalidCounts(GM_ADDR result, uint32_t count)
{
    GlobalTensor<int32_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(result), count);
    for (uint32_t idx = 0; idx < count; ++idx) {
        output.SetValue(idx, -1);
    }
    DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(output);
}
} // namespace

extern "C" __global__ __aicore__ void fused_quant_lightning_indexer_avsg_match(
    GM_ADDR query, GM_ADDR key, GM_ADDR weights, GM_ADDR queryScale, GM_ADDR keyScale,
    GM_ADDR queryBoundaries, GM_ADDR keyLengths, GM_ADDR fullBlockTable, GM_ADDR hotBlockTable, GM_ADDR status,
    GM_ADDR slots, GM_ADDR hits, GM_ADDR copyMapping, GM_ADDR copyCount, GM_ADDR statusOut,
    GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace AscendC;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA_WITH_STRUCT(FusedQuantLightningIndexerAvsgMatchTilingData, shape, tiling);
    TPipe pipe;
    if (workspace == nullptr || GetUserWorkspace(workspace) == nullptr) {
        return;
    }
    if (!ValidDecodeLengths(queryBoundaries, keyLengths, shape)) {
        if ASCEND_IS_AIV {
            if (GetBlockIdx() == 0) {
                MarkInvalidCounts(hits, shape.bSize);
                MarkInvalidCounts(copyCount, shape.tSize);
            }
        }
        return;
    }

    // V1 assigns a complete one-query request to one MIX group when there
    // are enough groups. The even AIV writes the final top-k for that request.
    const bool oneRowPerGroup = shape.bSize == shape.tSize && shape.bSize <= shape.usedCoreNum;
    avsg_fusion::LocalTopkRow localRow;
    avsg_fusion::LocalTopkRow *retained = nullptr;
    {
        Indexer indexer;
        if ASCEND_IS_AIV {
            if (oneRowPerGroup && GetBlockIdx() % 2 == 0 && GetBlockIdx() / 2 < shape.bSize) {
                localRow.Init(pipe, shape.sparseCount, shape.ubBytes, GetBlockIdx() / 2, 1);
                retained = &localRow;
                indexer.vectorService.SetLocalTopkRow(retained);
            }
        }
        // V1 LI reads cumulative ends. For cu_seqlens_q, its view starts just after the leading zero.
        GM_ADDR queryEnds = queryBoundaries + shape.hasQueryStart * sizeof(int32_t);
        indexer.Init(query, key, weights, queryScale, keyScale, queryEnds, keyLengths, fullBlockTable,
                     slots, GetUserWorkspace(workspace), &shape, &pipe);
        indexer.Process();
    }

    if (oneRowPerGroup) {
        if (retained == nullptr) {
            return;
        }
        // Drain LI's local operations before reusing its scratch. The top-k
        // allocation remains live across this reset, on its producing AIV.
        PipeBarrier<PIPE_ALL>();
        localRow.scratch.Reset();
    } else {
        if ASCEND_IS_AIV {
            const auto event = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_S));
            SetFlag<HardEvent::MTE3_S>(event);
            WaitFlag<HardEvent::MTE3_S>(event);
        }
        SyncAll<false>(); // All query-row producers must publish GM before Match.
        if ASCEND_IS_AIV {
            pipe.Reset();
        }
    }
    if ASCEND_IS_AIV {
        AvsgMatchNs::RunAvsgMatch(&pipe, hotBlockTable, status, statusOut, slots, fullBlockTable, keyLengths,
                                  queryBoundaries, shape.hasQueryStart, hits, copyMapping, copyCount, shape.bSize, shape.tSize,
                                  shape.maxBlockNumPerBatch, shape.capacity, shape.ubBytes, shape.vectorCores, retained);
    }
}
