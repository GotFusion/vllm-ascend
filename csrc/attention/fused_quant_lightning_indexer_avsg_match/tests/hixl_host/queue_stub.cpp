// SPDX-License-Identifier: Apache-2.0
// CPU-only delayed consumer. The private test include paths provide the three
// empty framework headers. Compile this file alone, not as a production source.
#include "avsg_kidx_queue.h"
#include <functional>
#include <stdexcept>
#include <vector>

#define TORCH_CHECK(test, ...) do { if (!(test)) throw std::runtime_error("queue error"); } while (0)

namespace
{
constexpr uintptr_t streamId = 0x100004000;
std::vector<std::function<int()>> pending;
uint32_t calls;
uint32_t failAt;
}  // namespace

namespace c10_npu
{
struct Stream {
    void* stream(bool drain) const { return drain ? nullptr : reinterpret_cast<void*>(streamId); }
};
Stream getCurrentNPUStream() { return {}; }
}  // namespace c10_npu

namespace at_npu::native
{
struct OpCommand {
    static void RunOpApiV2(const char*, std::function<int()> fn) { pending.push_back(fn); }
};
}  // namespace at_npu::native

#include "avsg_kidx_queue.cpp"

extern "C" int32_t AvsgHixlOpen(const char*, AvsgHixlBridge** out)
{
    *out = reinterpret_cast<AvsgHixlBridge*>(&calls);
    return AVSG_HIXL_OK;
}

extern "C" void AvsgHixlClose(AvsgHixlBridge** handle)
{
    *handle = nullptr;
}

extern "C" void AvsgLaunchBridge(void* stream, const AvsgBridgeCall* step)
{
    TORCH_CHECK(reinterpret_cast<uintptr_t>(stream) == streamId && step->batch == 2 && step->capacity == 4096 &&
                step->padded == 4160 && !step->args[3] && step->args[6] && step->args[10]);
    *static_cast<int32_t*>(step->args[9]) = 0;
    calls = 1;
}

extern "C" int32_t AvsgHixlSubmit(const AvsgHixlBridge*, void*, uint64_t io, uint64_t tiling, uint32_t blocks)
{
    if (blocks != 13 || tiling + 1024 != io || !(io == 66560 || io == 66560 + 131072)) {
        return AVSG_HIXL_INVALID;
    }
    const uint32_t bank = io == 66560 ? 2 : 3;
    calls = calls * 10 + bank;
    return bank == failAt ? AVSG_HIXL_INTERNAL : AVSG_HIXL_OK;
}

extern "C" void AvsgLaunchPrecheck(void*, const AvsgCheckCall* step)
{
    TORCH_CHECK(step->batch == 2 && step->targets == 4 && step->rows_per_target == 512 &&
                step->padded == 4160 && *static_cast<int32_t*>(step->args[5]) == 0);
    *static_cast<int32_t*>(step->args[10]) = 2;
    calls = calls * 10 + 4;
}

extern "C" int Replay(uint32_t fail)
{
    calls = 0;
    failAt = fail;
    try {
        for (const auto& fn : pending) {
            fn();
        }
    } catch (const std::runtime_error&) {
        pending.clear();
        return calls ? -static_cast<int>(calls) : -1;
    }
    pending.clear();
    return calls;
}
