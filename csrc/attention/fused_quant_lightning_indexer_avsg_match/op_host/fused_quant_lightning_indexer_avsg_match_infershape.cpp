// SPDX-License-Identifier: Apache-2.0
#include "register/op_impl_registry.h"
#include "operator_contract.h"

namespace ops {
namespace {
ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* query = context->GetInputShape(avsg_match::Query);
    const auto* queryBoundaries = context->GetInputShape(avsg_match::QueryBoundaries);
    const auto* keyLengths = context->GetInputShape(avsg_match::KeyLengths);
    const auto* status = context->GetInputShape(avsg_match::Status);
    if (query == nullptr || queryBoundaries == nullptr || keyLengths == nullptr || status == nullptr ||
        query->GetDimNum() != 3 || queryBoundaries->GetDimNum() != 1 || keyLengths->GetDimNum() != 1 ||
        status->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const auto* attrs = context->GetAttrs();
    const auto* topk = attrs ? attrs->GetInt(avsg_match::TopK) : nullptr;
    const auto batch = keyLengths->GetDim(0);
    const auto boundaries = queryBoundaries->GetDim(0);
    if (topk == nullptr || !avsg_match::SupportedTopK(*topk) ||
        (batch >= 0 && boundaries >= 0 && boundaries != batch + 1)) {
        return ge::GRAPH_FAILED;
    }
    const auto shapes = avsg_match::OutputShapes(query->GetDim(0), keyLengths->GetDim(0), *status, *topk);
    for (size_t i = 0; i < shapes.size(); ++i) {
        auto* output = context->GetOutputShape(i);
        if (output == nullptr) {
            return ge::GRAPH_FAILED;
        }
        *output = shapes[i];
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < avsg_match::kNumOutputs; ++i) {
        context->SetOutputDataType(i, ge::DT_INT32);
    }
    return ge::GRAPH_SUCCESS;
}
}  // namespace
IMPL_OP_INFERSHAPE(FusedQuantLightningIndexerAvsgMatch).InferShape(InferShape).InferDataType(InferDataType);
}  // namespace ops
