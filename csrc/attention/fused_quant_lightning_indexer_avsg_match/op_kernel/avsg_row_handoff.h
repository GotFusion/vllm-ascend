// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"

namespace avsg_fusion {

// A final-reduction AIV can hand off an entire request in its own UB. Only
// scratch is reset between LI and Match, so subsequent rows survive the
// reservation pass and earlier rows' slot updates.
struct LocalTopkRow {
    static constexpr uint32_t BUFFER_COUNT = 12;
    static constexpr uint32_t UB_ALIGNMENT = 32;
    AscendC::TBufPool<AscendC::QuePosition::VECCALC, BUFFER_COUNT> scratch;

    __aicore__ inline void Init(AscendC::TPipe& pipe, uint32_t topk, uint32_t ubBytes, uint32_t firstGlobalRow,
                                uint32_t rowCount)
    {
        ASSERT_MSG(rowCount == 1 || rowCount == 4, "Expected one or four retained rows, got %u\n", rowCount);
        rowCount_ = rowCount;
        firstGlobalRow_ = firstGlobalRow;
        topk_ = topk;
        const uint32_t bytes = StorageBytes();
        ASSERT_MSG(bytes + UB_ALIGNMENT < ubBytes, "Insufficient UB for %u retained bytes\n", bytes);
        // Cube Fixpipe writes its matmul result to the first UB allocation.
        // The Vector scratch must start at the same address on the owner AIV.
        pipe.InitBufPool(scratch, ubBytes - bytes - UB_ALIGNMENT);
        pipe.InitBuffer(storage_, bytes);
    }

    __aicore__ inline uint32_t StorageBytes() const { return rowCount_ * topk_ * sizeof(int32_t); }

    __aicore__ inline bool OwnsSingleRow(uint32_t globalRow) const
    {
        return rowCount_ == 1 && firstGlobalRow_ == globalRow;
    }

    __aicore__ inline AscendC::LocalTensor<int32_t> GetRow(uint32_t globalRow)
    {
        const uint32_t row = globalRow - firstGlobalRow_;
        ASSERT_MSG(row < rowCount_, "Row %u is outside this request (first %u, count %u)\n",
                   globalRow, firstGlobalRow_, rowCount_);
        return storage_.Get<int32_t>()[row * topk_];
    }

private:
    AscendC::TBuf<AscendC::TPosition::VECCALC> storage_;
    uint32_t firstGlobalRow_;
    uint32_t rowCount_;
    uint32_t topk_;
};

} // namespace avsg_fusion
