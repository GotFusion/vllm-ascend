/*
 * This file is part of the Ascend LI/AVSG operator.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 * See ../../LICENSE.
 */
#ifndef VLLM_ASCEND_AVSG_MATCH_EPILOGUE_H
#define VLLM_ASCEND_AVSG_MATCH_EPILOGUE_H

#include "kernel_operator.h"
#include "../avsg_row_handoff.h"
#include "../avsg_v2_scheduler.h"

namespace AvsgMatchNs {
// These fields are local scalar parameters for the recipes device implementation;
// no second CANN tiling buffer or kernel dispatch is needed.
struct AvsgMatchTilingData {
    static constexpr int64_t selTopKBlockSize = 1;
    static constexpr int64_t headnum = 1;
    static constexpr int64_t topk = 2048;

    int32_t pageSize;
    int32_t pageShift;
    int64_t fullMaxBlockNum;
    int64_t selMaxBlockNum;
    int64_t statesize;
    int64_t ubSize;
};
} // namespace AvsgMatchNs

// Adapted from cann-recipes-infer_sjy@d107a3e106866344c05c6ba58948ab1f196c6169:
// read and write the GE status input/output addresses separately.
#include "avsg_match_split_bs_reuse_vec.h"

namespace AvsgMatchNs {
// Match consumes every row of a request on the scheduler-selected AIV. A
// worker can own several disjoint GM-backed requests and reuses its buffers.
__aicore__ inline void RunAvsgMatch(
    AscendC::TPipe* pipe, GM_ADDR hotBlockTable, GM_ADDR status, GM_ADDR statusOut, GM_ADDR sparseIndices,
    GM_ADDR slots, GM_ADDR fullBlockTable, const avsg_v2::SequenceLengths<const __gm__ int32_t*>& lengths, uint32_t cmpRatio,
    GM_ADDR hits, GM_ADDR copyMapping, GM_ADDR copyCount,
    uint32_t fullPagesPerRequest, int32_t pageSize, int32_t pageShift, uint32_t capacity, uint32_t ubBytes,
    const uint8_t* requests, uint32_t count, avsg_fusion::LocalTopkRow* localRow)
{
    const AvsgMatchTilingData config{pageSize, pageShift, fullPagesPerRequest, capacity / pageSize,
                                     capacity, ubBytes};
    AvsgMatchSplitBsReuseVec match(pipe, &config, localRow);
    match.Init(hotBlockTable, status, statusOut, sparseIndices, slots, fullBlockTable, hits, copyMapping, copyCount);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t b = requests[i];
        const uint32_t first = lengths.Prefix(b), span = lengths.Prefix(b + 1) - first;
        const uint32_t used = lengths.UsedQ(b), keys = lengths.UsedK(b);
        const uint32_t committed = avsg_v2::VisibleKeys(used, keys, lengths.Residual(b), cmpRatio, 0);
        match.Process(b, first, span, keys ? used : 0, keys, committed);
    }
}
} // namespace AvsgMatchNs
#endif // VLLM_ASCEND_AVSG_MATCH_EPILOGUE_H
