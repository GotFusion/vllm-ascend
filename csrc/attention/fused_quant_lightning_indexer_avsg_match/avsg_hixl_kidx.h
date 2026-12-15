// SPDX-License-Identifier: Apache-2.0
#pragma once

// Host-only metadata for the direct, single-packet translation entry. Keep HIXL
// headers out of the Torch adapter and the existing fused operator's build.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "hixl/aiv/hixl_aiv_xlat.h"
#include "ops/hixl_kernel/aiv/hixl_aiv_launch.h"

namespace vllm_ascend::avsg::kidx
{

using Tiling = HixlAddrTransTiling;
using Io = HixlAddrTransIo;
using Launch = void (*)(void*, uint64_t, uint64_t, uint32_t);

static_assert(sizeof(void*) == sizeof(uint64_t));
static_assert(HIXL_AIV_XLAT_ABI_VERSION == 2U);
static_assert(std::is_same_v<decltype(&HixlLaunchAivAddrTrans), Launch>);
static_assert(HIXL_ADDRTRANS_KVU_MAX == 16 && HIXL_ADDRTRANS_TILE_MAX == 320 && HIXL_AIV_XLAT_MAX_BLOCKS == 32);
static_assert(HIXL_ADDRTRANS_TILING_OFF == 65536 && HIXL_ADDRTRANS_IO_OFF == 66560);
static_assert(HIXL_ADDRTRANS_AUX_HEADER_BYTES == 69632);
static_assert(HIXL_AIV_XLAT_TIMING_STRIDE == 128);

static_assert(std::is_standard_layout_v<Tiling> && std::is_trivially_copyable_v<Tiling>);
static_assert(sizeof(Tiling) == 216 && alignof(Tiling) == 8);
static_assert(std::is_standard_layout_v<Io> && std::is_trivially_copyable_v<Io>);
static_assert(sizeof(Io) == 72 && alignof(Io) == 8);

// A changed field type can fit in the original padding without changing sizeof.
#define AVSG_CHECK_FIELD(Record, Field, Type, Offset)                                                                  \
    static_assert(offsetof(Record, Field) == Offset && std::is_same_v<decltype(Record::Field), Type>,                  \
                  "HIXL v2 layout mismatch: " #Record "." #Field)
AVSG_CHECK_FIELD(Tiling, lvaBase, uint64_t, 0);
AVSG_CHECK_FIELD(Tiling, rvaBase, uint64_t[16], 8);
AVSG_CHECK_FIELD(Tiling, segSize, uint64_t, 136);
AVSG_CHECK_FIELD(Tiling, numAddr, uint32_t, 144);
AVSG_CHECK_FIELD(Tiling, numAddrPad, uint32_t, 148);
AVSG_CHECK_FIELD(Tiling, v, uint32_t, 152);
AVSG_CHECK_FIELD(Tiling, n, uint32_t, 156);
AVSG_CHECK_FIELD(Tiling, numTile, uint32_t, 160);
AVSG_CHECK_FIELD(Tiling, blockNum, uint32_t, 164);
AVSG_CHECK_FIELD(Tiling, maxPkt, uint32_t, 168);
AVSG_CHECK_FIELD(Tiling, forcePath, uint32_t, 172);
AVSG_CHECK_FIELD(Tiling, impl, uint32_t, 176);
AVSG_CHECK_FIELD(Tiling, prof, uint32_t, 180);
AVSG_CHECK_FIELD(Tiling, tile, uint32_t, 184);
AVSG_CHECK_FIELD(Tiling, rvaUniform, uint32_t, 188);
AVSG_CHECK_FIELD(Tiling, rvaStep, uint64_t, 192);
AVSG_CHECK_FIELD(Tiling, inputMode, uint32_t, 200);
AVSG_CHECK_FIELD(Tiling, kvcSize, uint32_t, 204);
AVSG_CHECK_FIELD(Tiling, c, uint32_t, 208);
AVSG_CHECK_FIELD(Io, lva, uint64_t, 0);
AVSG_CHECK_FIELD(Io, len, uint64_t, 8);
AVSG_CHECK_FIELD(Io, rva, uint64_t, 16);
AVSG_CHECK_FIELD(Io, dev, uint64_t, 24);
AVSG_CHECK_FIELD(Io, pktLen, uint64_t, 32);
AVSG_CHECK_FIELD(Io, cnt, uint64_t, 40);
AVSG_CHECK_FIELD(Io, tiling, uint64_t, 48);
AVSG_CHECK_FIELD(Io, prof, uint64_t, 56);
AVSG_CHECK_FIELD(Io, local, uint64_t, 64);
#undef AVSG_CHECK_FIELD

constexpr uint64_t kTableAlignment = 32;  // Four int64_t lanes per DMA unit.

struct DeviceSpan {
    uint64_t address;
    uint64_t bytes;
};

struct Buffers {
    DeviceSpan aux;
    DeviceSpan indices;
    DeviceSpan lengths;
    DeviceSpan local;
};

// Accept wide sizes before conversion to HIXL's uint32_t fields. Each base
// already includes the layer offset, in the caller's target order.
struct Layout {
    std::vector<uint64_t> bases;
    uint64_t segmentBytes;
    uint64_t stripeBytes;
    uint64_t rowBytes;
    uint64_t numAddr;
    uint64_t tile;
    uint64_t blocks;
    uint64_t inputMode = 1;
    bool allowUniform = false;
};

struct Plan {
    HixlAddrTransTiling tiling{};
    HixlAddrTransIo io{};
    void* stream;
    uint64_t ioDevAddr;
    uint64_t limit;
};

namespace detail {
constexpr uint64_t kMaxStripeBytes = 1ULL << 31;

inline void CheckBuffers(const Buffers& buffers, uint32_t padded)
{
    const uint64_t columnBytes = static_cast<uint64_t>(padded) * sizeof(int64_t);
    const uint64_t auxBytes = HixlAddrTransAuxBytes(padded, 1);
    const DeviceSpan spans[] = {buffers.aux, buffers.indices, buffers.lengths, buffers.local};
    for (size_t i = 0; i < std::size(spans); ++i) {
        const auto [address, bytes] = spans[i];
        if (address == 0 || address % kTableAlignment != 0 || bytes < (i == 0 ? auxBytes : columnBytes) ||
            address > UINT64_MAX - bytes) {
            throw std::invalid_argument("Invalid kidx buffer address, alignment or capacity");
        }
        for (size_t j = 0; j < i; ++j) {
            if (address < spans[j].address + spans[j].bytes && spans[j].address < address + bytes) {
                throw std::invalid_argument("Overlapping kidx buffers");
            }
        }
    }
}

// Called only after the signed extent check. LookupDevBase subtracts two
// nonnegative int64_t bases, so even a descending sequence is safe there.
inline void TryUniformBases(HixlAddrTransTiling& t)
{
    if (t.n < 2 || t.rvaBase[1] < t.rvaBase[0]) {
        return;
    }
    const uint64_t first = t.rvaBase[0];
    const uint64_t step = t.rvaBase[1] - first;
    if (step > (static_cast<uint64_t>(INT64_MAX) - first) / (t.n - 1)) {
        return;
    }
    for (uint32_t i = 2; i < t.n; ++i) {
        if (t.rvaBase[i] != first + i * step) {
            return;
        }
    }
    t.rvaUniform = 1;
    t.rvaStep = step;
}
}  // namespace detail

// Initialization only. The caller skips empty batches and owns the allocation,
// registration and stream lifetimes. The launch arguments come from one plan:
// (stream, ioDevAddr, io.tiling, tiling.blockNum). No device pointer is read.
inline Plan PrepareLaunch(const Layout& layout, const Buffers& buffers, void* stream)
{
    if (!stream || layout.inputMode != 1 || layout.bases.empty() ||
        layout.bases.size() > HIXL_ADDRTRANS_KVU_MAX ||
        std::find(layout.bases.begin(), layout.bases.end(), 0ULL) != layout.bases.end()) {
        throw std::invalid_argument("Expected an explicit stream, kidx mode and non-null target bases");
    }
    if (layout.numAddr > UINT32_MAX || layout.tile > HIXL_ADDRTRANS_TILE_MAX ||
        layout.blocks == 0 || layout.blocks > HIXL_AIV_XLAT_MAX_BLOCKS) {
        throw std::invalid_argument("Invalid kidx address count, tile or block count");
    }
    if (layout.stripeBytes > detail::kMaxStripeBytes || layout.rowBytes > layout.stripeBytes) {
        throw std::invalid_argument("Invalid kidx stripe or row width");
    }

    Plan plan{};
    auto& t = plan.tiling;
    t.numAddr = static_cast<uint32_t>(layout.numAddr);
    t.tile = static_cast<uint32_t>(layout.tile);
    t.numAddrPad = HixlAddrTransPaddedSize(t.numAddr, t.tile);
    if (t.numAddrPad == 0) {
        throw std::invalid_argument("Empty kidx batch, invalid tile alignment or padded count overflow");
    }
    // D fits uint32_t and tile >= 4, so the last tile offset and the loop
    // increment by at most 32 blocks both fit the kernel's uint32_t indices.
    t.numTile = t.numAddrPad / t.tile;
    t.blockNum = static_cast<uint32_t>(layout.blocks);
    t.inputMode = 1;
    t.maxPkt = 1;
    t.n = static_cast<uint32_t>(layout.bases.size());
    t.segSize = layout.segmentBytes;
    t.v = static_cast<uint32_t>(layout.stripeBytes);
    t.kvcSize = static_cast<uint32_t>(layout.rowBytes);
    std::copy(layout.bases.begin(), layout.bases.end(), t.rvaBase);
    plan.limit = HixlAddrTransKidxLimit(t);
    if (plan.limit == 0) {
        throw std::invalid_argument("Invalid rows per stripe or signed kidx segment extent");
    }
    if (layout.allowUniform) {
        detail::TryUniformBases(t);
    }

    detail::CheckBuffers(buffers, t.numAddrPad);
    const uint64_t aux = buffers.aux.address;
    plan.stream = stream;
    plan.ioDevAddr = aux + HIXL_ADDRTRANS_IO_OFF;
    auto& io = plan.io;
    io.tiling = aux + HIXL_ADDRTRANS_TILING_OFF;
    io.lva = buffers.indices.address;
    io.len = buffers.lengths.address;
    io.local = buffers.local.address;
    io.rva = HixlAddrTransTableAddr(aux, 0, t.numAddrPad, t.maxPkt);
    io.dev = HixlAddrTransTableAddr(aux, 1, t.numAddrPad, t.maxPkt);
    io.pktLen = HixlAddrTransTableAddr(aux, 2, t.numAddrPad, t.maxPkt);
    io.cnt = HixlAddrTransTableAddr(aux, 3, t.numAddrPad, t.maxPkt);
    return plan;
}

}  // namespace vllm_ascend::avsg::kidx
