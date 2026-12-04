// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cstdint>

#include "fused_quant_lightning_indexer_avsg_match_tiling.h"
#include "log/log.h"
#include "operator_contract.h"
#include "../op_kernel/avsg_v2_scheduler.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
using namespace avsg_match;

constexpr uint32_t kQueriesPerCubeTile = 4;
constexpr uint32_t kVectorsPerCube = 2;


// For view inputs, use the public logical shape when GE has it. Some ACLNN
// bridges expose a flat backing allocation as the origin shape and keep the
// view dimensions in the ND storage shape. Other inputs are canonical ND.
const gert::Shape& InputShape(const gert::StorageShape& input, size_t index, size_t rank)
{
    if ((index == Key || index == KeyScale || index == Status) &&
        input.GetOriginShape().GetDimNum() == rank) {
        return input.GetOriginShape();
    }
    return input.GetStorageShape();
}

// Some ACLNN launchers omit view strides from the tiling context. In that
// case the adapter provides the actual page stride as an attribute.
bool ReadPageStride(gert::TilingContext* context, Input index, const gert::Shape& shape, int64_t attr,
                    int64_t unitsPerElement, uint32_t& result)
{
    const auto* strides = context->GetRequiredInputStride(index);
    if (strides == nullptr || strides->GetDimNum() == 0) {
        strides = context->GetInputStride(index);
    }
    const bool hasStrides = strides != nullptr && strides->GetDimNum() != 0;
    if (hasStrides && strides->GetDimNum() != shape.GetDimNum()) {
        return false;
    }
    int64_t denseStride = 1;
    for (size_t axis = shape.GetDimNum() - 1; axis > 0; --axis) {
        if (hasStrides && shape.GetDim(axis) != 1 && strides->GetStride(axis) != denseStride) {
            return false;
        }
        denseStride *= shape.GetDim(axis);
    }
    const int64_t stride = hasStrides ? strides->GetStride(0) : (attr ? attr : denseStride);
    if (stride < denseStride || stride % unitsPerElement != 0 || stride / unitsPerElement > UINT32_MAX || (attr != 0 && attr != stride)) {
        return false;
    }
    // Packed MXFP4 ACL descriptors use logical 4-bit strides; Cube indexes bytes.
    result = static_cast<uint32_t>(stride / unitsPerElement);
    return true;
}

ge::graphStatus Tile(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* quantMode = attrs->GetInt(QuantMode);
    const auto* topk = attrs->GetInt(TopK);
    const auto* maskMode = attrs->GetInt(MaskMode);
    const auto* cmpRatio = attrs->GetInt(CmpRatio);
    const auto* selectionBlock = attrs->GetInt(SelectionBlockSize);
    const auto* clearMtpTail = attrs->GetAttrPointer<bool>(ClearMtpTail);
    const auto* keyStrideAttr = attrs->GetInt(KeyStride);
    const auto* scaleStrideAttr = attrs->GetInt(KeyScaleStride);
    OP_CHECK_IF(quantMode == nullptr || topk == nullptr || maskMode == nullptr || cmpRatio == nullptr ||
                    selectionBlock == nullptr || clearMtpTail == nullptr || keyStrideAttr == nullptr ||
                    scaleStrideAttr == nullptr ||
                    !SupportedDecodeAttrs(*quantMode, *topk, *maskMode, *cmpRatio, *selectionBlock, *clearMtpTail) ||
                    (context->GetOptionalInputShape(CompressionResidual) != nullptr) != (*cmpRatio == 4),
                OP_LOGE(context->GetNodeName(), "Invalid quantized causal decode attributes or compression residual."),
                return ge::GRAPH_FAILED);
    const bool mx = IsMx(*quantMode);
    const bool packed = *quantMode == kMxFp4;
    const auto keyType = packed ? ge::DT_FLOAT4_E2M1 : ge::DT_FLOAT8_E4M3FN;
    const auto scaleType = mx ? ge::DT_FLOAT8_E8M0 : ge::DT_FLOAT;
    const std::array<size_t, UsedQueries> ranks{3, 4, 2, mx ? 4U : 2U, mx ? 5U : 3U, 1, 1, 2, 2, 2};
    const std::array<ge::DataType, UsedQueries> types{
        keyType, keyType, ge::DT_FLOAT, scaleType, scaleType,
        ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32};
    for (size_t i = 0; i < ranks.size(); ++i) {
        const auto* input = context->GetInputShape(i);
        const auto* desc = context->GetInputDesc(i);
        OP_CHECK_IF(input == nullptr || desc == nullptr || InputShape(*input, i, ranks[i]).GetDimNum() != ranks[i] ||
                        desc->GetDataType() != types[i],
                    OP_LOGE(context->GetNodeName(), "Input %zu has an invalid rank or dtype.", i),
                    return ge::GRAPH_FAILED);
    }
    const auto shape = [context, &ranks](Input input) -> const gert::Shape& {
        return InputShape(*context->GetInputShape(input), input, ranks[input]);
    };
    const int64_t rows = shape(Query).GetDim(0);
    const int64_t batch = shape(KeyLengths).GetDim(0);
    const int64_t queryBoundaryCount = shape(QueryBoundaries).GetDim(0);
    const int64_t pages = shape(Key).GetDim(0);
    const int64_t pageSize = shape(Key).GetDim(1);
    const int64_t fullPages = shape(FullTable).GetDim(1);
    const int64_t hotPages = shape(HotTable).GetDim(1);
    const bool padded = context->GetOptionalInputShape(UsedQueries) != nullptr;
    for (auto index : {UsedQueries, CompressionResidual}) {
        const auto* optional = context->GetOptionalInputShape(index);
        if (optional == nullptr) continue;
        const auto* desc = context->GetOptionalInputDesc(index);
        OP_CHECK_IF(desc == nullptr || desc->GetDataType() != ge::DT_INT32 ||
                        optional->GetStorageShape() != gert::Shape({batch}),
                    OP_LOGE(context->GetNodeName(), "Optional lengths must be INT32 [B]."),
                    return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(!SupportedDecodeShape(rows, batch, hotPages, pageSize, padded, *topk),
                OP_LOGE(context->GetNodeName(), "Invalid TND rows, batch size, page size or hot cache capacity."),
                return ge::GRAPH_FAILED);
    const int64_t capacity = hotPages * pageSize;
    OP_CHECK_IF(pages <= 0 || pages > (static_cast<int64_t>(INT32_MAX) + 1) / pageSize ||
                    fullPages < 1 || fullPages > kInvalidToken / pageSize || rows * fullPages > UINT32_MAX,
                OP_LOGE(context->GetNodeName(), "Invalid page counts for the causal top-k and AVSG address range."),
                return ge::GRAPH_FAILED);

    const auto heads = shape(Query).GetDim(1);
    const gert::Shape rowHeads({rows, heads});
    const auto qScale = mx ? gert::Shape({rows, heads, kMxScalePairs, kPackedElements}) : rowHeads;
    const auto kScale = mx ? gert::Shape({pages, pageSize, 1, kMxScalePairs, kPackedElements}) : gert::Shape({pages, pageSize, 1});
    OP_CHECK_IF(!SupportedHeads(heads) || shape(Query) != gert::Shape({rows, heads, kDim}) ||
                    shape(Key) != gert::Shape({pages, pageSize, 1, kDim}) ||
                    shape(Weights) != rowHeads || shape(QueryScale) != qScale ||
                    shape(KeyScale) != kScale ||
                    queryBoundaryCount != batch + 1 ||
                    shape(FullTable).GetDim(0) != batch || shape(HotTable).GetDim(0) != batch ||
                    shape(Status) != gert::Shape({batch, 2 * capacity}),
                OP_LOGE(context->GetNodeName(), "Inconsistent quantized indexer, page table or AVSG status shapes."),
                return ge::GRAPH_FAILED);
    uint32_t keyStride = 0;
    uint32_t scaleStride = 0;
    OP_CHECK_IF(!ReadPageStride(context, Key, shape(Key), *keyStrideAttr, packed ? kPackedElements : 1, keyStride) ||
                    !ReadPageStride(context, KeyScale, kScale, *scaleStrideAttr, 1, scaleStride) ||
                    (mx && scaleStride % kPackedElements != 0),
                OP_LOGE(context->GetNodeName(), "Expected packed page contents and a valid K/scale page stride."),
                return ge::GRAPH_FAILED);
    if (mx) {
        for (auto input : {QueryScale, KeyScale}) {
            auto offset = context->GetRequiredInputOffset(input);
            if (offset < 0) {
                offset = context->GetInputOffset(input);
            }
            OP_CHECK_IF(offset >= 0 && offset % kPackedElements != 0,
                        OP_LOGE(context->GetNodeName(), "MX scale offset must preserve E8M0 pairs."), return ge::GRAPH_FAILED);
        }
    }
    const auto* stateStride = context->GetRequiredInputStride(Status);
    if (stateStride == nullptr || stateStride->GetDimNum() == 0) {
        stateStride = context->GetInputStride(Status);
    }
    if (stateStride != nullptr && stateStride->GetDimNum() > 0) {
        OP_CHECK_IF(stateStride->GetDimNum() != 2 || stateStride->GetStride(1) != 1 ||
                        (batch > 1 && stateStride->GetStride(0) != 2 * capacity),
                    OP_LOGE(context->GetNodeName(), "status must be contiguous for in-place writes."),
                    return ge::GRAPH_FAILED);
    }
    const auto expected = OutputShapes(rows, batch, shape(Status), *topk);
    for (size_t i = 0; i < expected.size(); ++i) {
        const auto* output = context->GetOutputShape(i);
        const auto* desc = context->GetOutputDesc(i);
        OP_CHECK_IF(output == nullptr || desc == nullptr || output->GetStorageShape() != expected[i] ||
                        desc->GetDataType() != ge::DT_INT32,
                    OP_LOGE(context->GetNodeName(), "Output %zu has an invalid shape or dtype.", i),
                    return ge::GRAPH_FAILED);
    }

    auto* info = context->GetPlatformInfo();
    OP_CHECK_IF(info == nullptr, OP_LOGE(context->GetNodeName(), "Missing platform information."),
                return ge::GRAPH_FAILED);
    auto platform = platform_ascendc::PlatformAscendC(info);
    const uint32_t aic = platform.GetCoreNumAic();
    const uint32_t aiv = platform.GetCoreNumAiv();
    OP_CHECK_IF(aic == 0 || aiv == 0, OP_LOGE(context->GetNodeName(), "Missing mixed AIC/AIV cores."),
                return ge::GRAPH_FAILED);
    const uint32_t blocks = platform.CalcTschBlockDim(aiv, aic, aiv);
    OP_CHECK_IF(blocks == 0 || blocks > kMaxCubes || blocks > aic || blocks > aiv / kVectorsPerCube,
                OP_LOGE(context->GetNodeName(), "Invalid AIC:2AIV launch geometry."), return ge::GRAPH_FAILED);
    const uint32_t vectorCores = blocks * kVectorsPerCube;
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    const auto queries = MaxUsedQueries(ub, rows, fullPages, capacity, *quantMode, heads, pageSize, *topk);
    OP_CHECK_IF(ub > UINT32_MAX || ub % kUbBlock != 0 || queries == 0 || (!padded && rows > batch * queries),
                OP_LOGE(context->GetNodeName(), "Per-core UB budget exceeded for the hot cache and query rows."),
                return ge::GRAPH_FAILED);

    const uint32_t maxLength = static_cast<uint32_t>(fullPages * pageSize);
    FusedQuantLightningIndexerAvsgMatchTilingData tile;
    tile.set_bSize(batch);
    tile.set_tSize(rows);
    tile.set_n2Size(1);
    tile.set_gSize(heads);
    tile.set_s1Size(queries);
    tile.set_s2Size(maxLength);
    tile.set_sparseCount(*topk);
    tile.set_keyStride0(keyStride);
    tile.set_keyDequantScaleStride0(scaleStride);
    tile.set_usedCoreNum(blocks);
    tile.set_blockSize(pageSize);
    tile.set_blockShift(PageShift(pageSize));
    tile.set_maxBlockNumPerBatch(fullPages);
    tile.set_sparseMode(kCausalMask);
    tile.set_capacity(capacity);
    tile.set_ubBytes(static_cast<uint32_t>(ub));
    tile.set_vectorCores(vectorCores);
    tile.set_hasQueryStart(1);
    tile.set_cmpRatio(*cmpRatio);
    tile.set_returnValue(0);
    tile.set_maxSeqlenQ(queries);
    tile.set_quantMode(*quantMode);

    auto* raw = context->GetRawTilingData();
    auto* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_IF(raw == nullptr || raw->GetCapacity() < tile.GetDataSize() || workspace == nullptr,
                OP_LOGE(context->GetNodeName(), "Missing tiling or workspace buffer."), return ge::GRAPH_FAILED);
    // Workspace order matches the MIX entry and QLIV2Preload. ScoreStripe
    // has at most one M tile per participating request (<= blocks), while
    // LongDecode assigns one score slab per Cube. A Cube can contribute to
    // at most two split M tiles: the first and last tiles of its interval.
    const uint64_t idsBytes = uint64_t(rows) * (*topk) * sizeof(int32_t);
    const uint64_t scoreBytes = uint64_t(blocks) * kQueriesPerCubeTile *
                                avsg_v2::AlignedScoreStride(maxLength) * sizeof(uint16_t);
    const uint64_t ldElements = uint64_t(2) * blocks * kQueriesPerCubeTile * (*topk);
    workspace[0] = platform.GetLibApiWorkSpaceSize() + idsBytes + scoreBytes +
                   ldElements * (sizeof(uint16_t) + sizeof(int32_t));
    tile.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(tile.GetDataSize());
    context->SetBlockDim(blocks);
    // Decimal fields: quantization mode, paged K, query layout TND, key layout PA_BBND.
    constexpr uint64_t kPagedTndPaBbnd = 112;
    context->SetTilingKey(*quantMode * 1000 + kPagedTndPaBbnd);
    context->SetScheduleMode(1);
    return ge::GRAPH_SUCCESS;
}
}  // namespace
IMPL_OP_OPTILING(FusedQuantLightningIndexerAvsgMatch).Tiling(Tile);
}  // namespace optiling
