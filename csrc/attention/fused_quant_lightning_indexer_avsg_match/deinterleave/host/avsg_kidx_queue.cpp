// SPDX-License-Identifier: Apache-2.0
// Torch translation unit. HIXL headers stay in avsg_hixl_bridge.cpp.
#include "avsg_kidx_queue.h"

#include <c10/util/Exception.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

namespace
{
template <typename Submit>
int32_t Enqueue(const char* name, Submit submit)
{
    try {
        const auto owner = c10_npu::getCurrentNPUStream();
        at_npu::native::OpCommand::RunOpApiV2(name, [owner, submit]() -> int {
            // Only the ordered consumer may bypass the host queue drain.
            const auto stream = owner.stream(false);
            TORCH_CHECK(stream != nullptr, "AVSG requires an explicit NPU stream");
            submit(stream);
            return 0;
        });
        return AVSG_HIXL_OK;
    } catch (...) {
        // No C++ exception may cross the C boundary. Never retry a partial enqueue.
        return AVSG_HIXL_INTERNAL;
    }
}

bool Valid(const AvsgKidxLaunch& bank)
{
    constexpr uint32_t maxBlocks = 32;
    return bank.io && bank.tiling && bank.blocks > 0 && bank.blocks <= maxBlocks;
}
}  // namespace

extern "C" int32_t AvsgQueueBridgeV2(const AvsgBridgeCall* call)
{
    if (!call || !call->batch || (call->batch > 1 && !call->args[11])) {
        return AVSG_HIXL_INVALID;
    }
    return Enqueue("AvsgKidxBridge", [step = *call](void* stream) {
        AvsgLaunchBridge(stream, &step);
    });
}

extern "C" int32_t AvsgQueueBanksV2(const AvsgHixlBridge* bridge, void* stream, const AvsgKidxLaunch* kv,
                                   const AvsgKidxLaunch* rope, const AvsgCheckCall* check)
{
    if (!bridge || !stream || !kv || !rope || !check || !Valid(*kv) || !Valid(*rope) ||
        kv->io == rope->io || kv->tiling == rope->tiling) {
        return AVSG_HIXL_INVALID;
    }
    return Enqueue("AvsgKidxTranslateAndCheck", [bridge, stream, k = *kv, r = *rope, step = *check](void* actual) {
        TORCH_CHECK(actual == stream, "AVSG translation stream differs from the resident bucket");
        const auto a = AvsgHixlSubmit(bridge, actual, k.io, k.tiling, k.blocks);
        TORCH_CHECK(a == AVSG_HIXL_OK, "AVSG KV translation submission failed: ", a);
        const auto b = AvsgHixlSubmit(bridge, actual, r.io, r.tiling, r.blocks);
        TORCH_CHECK(b == AVSG_HIXL_OK, "AVSG RoPE translation submission failed: ", b);
        AvsgLaunchPrecheck(actual, &step);
    });
}
