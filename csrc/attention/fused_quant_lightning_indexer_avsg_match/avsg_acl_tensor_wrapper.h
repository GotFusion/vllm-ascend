// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>
#include <cstdint>
#include "op_host/avsg_fused_contract.h"

namespace vllm_ascend::avsg {
// The input stores two E2M1 values per byte. ACL addresses them individually,
// including its view offset and the size of its backing allocation.
struct PackedFp4Tensor {
    explicit PackedFp4Tensor(const at::Tensor& tensor)
        : carrier(tensor), sizes(tensor.sizes().begin(), tensor.sizes().end()),
          strides(tensor.strides().begin(), tensor.strides().end()),
          offset(Nibbles(tensor.storage_offset())), storageElements(Nibbles(tensor.storage().nbytes()))
    {
        TORCH_CHECK(!sizes.empty() && strides.back() == 1, "packed FP4 requires a contiguous last axis");
        sizes.back() = Nibbles(sizes.back());
        for (size_t i = 0; i + 1 < strides.size(); ++i) {
            strides[i] = Nibbles(strides[i]);
        }
    }

    const at::Tensor& carrier;
    c10::SmallVector<int64_t, 4> sizes, strides;
    int64_t offset, storageElements;

private:
    static int64_t Nibbles(uint64_t value)
    {
        TORCH_CHECK(value <= uint64_t(INT64_MAX) / avsg_match::kPackedElements, "packed FP4 ACL descriptor overflows");
        return static_cast<int64_t>(value) * avsg_match::kPackedElements;
    }
};
} // namespace vllm_ascend::avsg
