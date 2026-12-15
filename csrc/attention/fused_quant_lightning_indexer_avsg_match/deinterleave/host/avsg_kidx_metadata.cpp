// SPDX-License-Identifier: Apache-2.0
#include "avsg_kidx_metadata.h"
#include "../../avsg_hixl_kidx.h"

#include <cstring>

namespace kidx = vllm_ascend::avsg::kidx;
namespace
{
constexpr uint32_t kStripeRows = 128;
constexpr uint32_t kKvBytes = 1024;
constexpr uint32_t kRopeBytes = 128;
}  // namespace

extern "C" uint64_t AvsgKidxAuxBytes(uint32_t padded)
{
    if (!padded || padded % (kidx::kTableAlignment / sizeof(int64_t))) {
        return 0;
    }
    return HixlAddrTransAuxBytes(padded, 1);
}

extern "C" int32_t AvsgKidxInit(const AvsgKidxBank* bank, void* host_aux, uint64_t aux_bytes, AvsgKidxLaunch* out)
{
    if (!bank || !host_aux || !out || !bank->bases || !bank->targets || bank->targets > HIXL_ADDRTRANS_KVU_MAX ||
        !bank->rows_per_target || bank->rows_per_target % kStripeRows ||
        (bank->row_bytes != kKvBytes && bank->row_bytes != kRopeBytes)) {
        return AVSG_HIXL_INVALID;
    }
    const uint32_t padded = HixlAddrTransPaddedSize(bank->num_addr, bank->tile);
    if (!padded || aux_bytes != AvsgKidxAuxBytes(padded)) {
        return AVSG_HIXL_INVALID;
    }
    const auto start = reinterpret_cast<uintptr_t>(host_aux);
    const auto result = reinterpret_cast<uintptr_t>(out);
    if (start > UINTPTR_MAX - aux_bytes || result > UINTPTR_MAX - sizeof(*out) ||
        (start < result + sizeof(*out) && result < start + aux_bytes)) {
        return AVSG_HIXL_INVALID;
    }
    const uint64_t column = sizeof(int64_t) * static_cast<uint64_t>(padded);
    const uint64_t width = bank->row_bytes;
    const uint32_t blocks = std::min<uint32_t>(padded / bank->tile, HIXL_AIV_XLAT_MAX_BLOCKS);
    try {
        const kidx::Layout layout{{bank->bases, bank->bases + bank->targets},
                                  bank->rows_per_target * width,
                                  kStripeRows * width,
                                  width,
                                  bank->num_addr,
                                  bank->tile,
                                  blocks};
        const kidx::Buffers buffers{
            {bank->aux, aux_bytes}, {bank->indices, column}, {bank->lengths, column}, {bank->local, column}};
        const auto plan = kidx::PrepareLaunch(layout, buffers, bank->stream);
        auto* image = static_cast<uint8_t*>(host_aux);
        std::memset(image, 0, aux_bytes);
        std::memcpy(image + HIXL_ADDRTRANS_TILING_OFF, &plan.tiling, sizeof(plan.tiling));
        std::memcpy(image + HIXL_ADDRTRANS_IO_OFF, &plan.io, sizeof(plan.io));
        *out = {plan.ioDevAddr, plan.io.tiling, plan.tiling.blockNum};
    } catch (const std::invalid_argument&) {
        return AVSG_HIXL_INVALID;
    } catch (...) {
        return AVSG_HIXL_INTERNAL;
    }
    return AVSG_HIXL_OK;
}
