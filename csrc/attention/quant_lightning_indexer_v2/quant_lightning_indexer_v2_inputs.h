// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../fused_quant_lightning_indexer_avsg_match/avsg_acl_tensor_wrapper.h"

namespace vllm_ascend::qli_v2 {

// The ACLNN ABI uses logical elements for both tensor descriptors and key_stride0.
template <typename Launch>
inline void LaunchWithQk(const at::Tensor &query, const at::Tensor &key, int64_t quantMode, Launch launch)
{
    if (quantMode != avsg_match::kMxFp4) {
        launch(query, key, key.stride(0));
        return;
    }
    for (const auto *tensor : {&query, &key}) {
        TORCH_CHECK(tensor->scalar_type() == at::kByte || tensor->scalar_type() == at::kFloat4_e2m1fn_x2,
                    "MXFP4 expects uint8 or float4_e2m1fn_x2 packed carriers");
    }
    const avsg::PackedFp4Tensor q(query), k(key);
    TORCH_CHECK(k.strides.front() > 0 && k.strides.front() <= INT32_MAX, "MXFP4 key_stride0 must fit positive int32");
    launch(q, k, k.strides.front());
}

} // namespace vllm_ascend::qli_v2
