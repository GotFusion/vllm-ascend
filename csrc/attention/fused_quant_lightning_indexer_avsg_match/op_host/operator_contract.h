// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "exe_graph/runtime/shape.h"
#include "avsg_fused_contract.h"

namespace avsg_match {
enum Input : size_t {
    Query, Key, Weights, QueryScale, KeyScale, QueryBoundaries, KeyLengths, FullTable, HotTable, Status,
    UsedQueries, CompressionResidual
};
enum Attr : size_t { QuantMode, TopK, MaskMode, CmpRatio, SelectionBlockSize, ClearMtpTail, KeyStride, KeyScaleStride };
constexpr size_t kNumOutputs = 5;

inline std::array<gert::Shape, kNumOutputs> OutputShapes(int64_t rows, int64_t batch, const gert::Shape& status, int64_t topk)
{
    return {gert::Shape({rows, 1, topk}), gert::Shape({batch}), gert::Shape({rows, 1, topk, 2}),
            gert::Shape({rows, 1}), status};
}
}  // namespace avsg_match
