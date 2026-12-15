// SPDX-License-Identifier: Apache-2.0
// SDK-side test only. The framework caller includes just avsg_hixl_bridge.h.
#include "avsg_hixl_bridge.h"
#include "../../avsg_hixl_kidx.h"

#include <array>
#include <iostream>

int main(int argc, char** argv)
{
    using namespace vllm_ascend::avsg::kidx;
    AvsgHixlBridge* bridge = nullptr;
    if (argc != 2 || AvsgHixlOpen(argv[1], &bridge) != AVSG_HIXL_OK) {
        return 1;
    }
    // M2-3 two-request bucket. Share kidx and use distinct auxiliary records.
    constexpr uint64_t gap = 1ULL << 36;
    constexpr uint64_t column = 4160 * sizeof(int64_t);
    std::array<uint64_t, 4> stream{};
    bool matched = true;
    for (uint64_t width : {1024U, 128U}) {
        const uint64_t bank = width == 1024 ? 1 : 2;
        const uint64_t aux = bank * gap;
        const Buffers buffers{
            {aux, 69632 + 4 * column}, {3 * gap, column}, {4 * gap, column}, {(4 + bank) * gap, column}};
        const Layout layout{{7 * gap, 9 * gap, 8 * gap, 12 * gap}, 2304 * width, 128 * width, width, 4096, 320, 13};
        const auto plan = PrepareLaunch(layout, buffers, stream.data());
        const auto code = AvsgHixlSubmit(bridge, plan.stream, plan.ioDevAddr, plan.io.tiling, plan.tiling.blockNum);
        const std::array<uint64_t, 4> expected{bank, aux + 66560, aux + 65536, 13};
        matched &= code == AVSG_HIXL_OK && stream == expected && plan.tiling.numAddrPad == 4160 &&
                   plan.io.lva == 3 * gap && plan.limit == 9216;
    }
    AvsgHixlClose(&bridge);
    if (!matched) {
        std::cerr << "Unexpected KV/RoPE launch record\n";
        return 1;
    }
    std::cout << "PASS: M1-3 prepared plans, shared kidx, separate KV/RoPE metadata\n";
}
