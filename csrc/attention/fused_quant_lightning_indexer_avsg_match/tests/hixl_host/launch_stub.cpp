// SPDX-License-Identifier: Apache-2.0
#include "ops/hixl_kernel/aiv/hixl_aiv_launch.h"

#include <stdexcept>

// The CPU caller owns the record. Neither address is a host pointer.
extern "C" void HixlLaunchAivAddrTrans(void* stream, uint64_t io, uint64_t tiling, uint32_t blocks)
{
    auto* record = static_cast<uint64_t*>(stream);
    if (record[0] == UINT64_MAX) {
        throw std::runtime_error("Injected Host launch failure");
    }
    ++record[0];
    record[1] = io;
    record[2] = tiling;
    record[3] = blocks;
}
