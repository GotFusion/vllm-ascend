// SPDX-License-Identifier: Apache-2.0
// c++ -std=c++17 -I/path/to/hixl/include -I/path/to/hixl/src test_hixl_addrtrans_abi.cpp -o /tmp/test_hixl_abi
#include "hixl/aiv/hixl_aiv_xlat.h"
#include "ops/hixl_kernel/aiv/hixl_aiv_launch.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <type_traits>

namespace {

using Tiling = HixlAddrTransTiling;
using Io = HixlAddrTransIo;
using Launch = void (*)(void*, uint64_t, uint64_t, uint32_t);

static_assert(HIXL_AIV_XLAT_ABI_VERSION == 2U);
static_assert(std::is_same_v<decltype(&HixlLaunchAivAddrTrans), Launch>);
static_assert(HIXL_ADDRTRANS_KVU_MAX == 16 && HIXL_ADDRTRANS_TILE_MAX == 320 && HIXL_AIV_XLAT_MAX_BLOCKS == 32);
static_assert(HIXL_ADDRTRANS_TILING_OFF == 65536 && HIXL_ADDRTRANS_IO_OFF == 66560);
static_assert(HIXL_ADDRTRANS_AUX_HEADER_BYTES == 69632);
static_assert(HIXL_AIV_XLAT_TIMING_STRIDE == 128);

static_assert(std::is_standard_layout_v<Tiling> && std::is_trivially_copyable_v<Tiling>);
static_assert(sizeof(Tiling) == 216 && alignof(Tiling) == 8);
static_assert(offsetof(Tiling, rvaBase) == 8 && offsetof(Tiling, segSize) == 136);
static_assert(offsetof(Tiling, numAddr) == 144 && offsetof(Tiling, numAddrPad) == 148);
static_assert(offsetof(Tiling, tile) == 184 && offsetof(Tiling, rvaStep) == 192);
static_assert(offsetof(Tiling, inputMode) == 200 && offsetof(Tiling, kvcSize) == 204 && offsetof(Tiling, c) == 208);

static_assert(std::is_standard_layout_v<Io> && std::is_trivially_copyable_v<Io>);
static_assert(sizeof(Io) == 72 && alignof(Io) == 8);
static_assert(offsetof(Io, lva) == 0 && offsetof(Io, len) == 8 && offsetof(Io, rva) == 16);
static_assert(offsetof(Io, dev) == 24 && offsetof(Io, pktLen) == 32 && offsetof(Io, cnt) == 40);
static_assert(offsetof(Io, tiling) == 48 && offsetof(Io, prof) == 56 && offsetof(Io, local) == 64);

bool CheckKidxTables(uint32_t paddedRows)
{
    // A synthetic address above 4 GiB catches narrowing in the host helpers.
    constexpr uint64_t aux = 0x100001000ULL;
    constexpr uint32_t maxPackets = 1;
    uint64_t next = aux + HIXL_ADDRTRANS_AUX_HEADER_BYTES;
    // rva, dev, pktLen and cnt each contain one int64_t per padded position.
    for (uint32_t table = 0; table < 4; ++table) {
        if (HixlAddrTransTableAddr(aux, table, paddedRows, maxPackets) != next) {
            return false;
        }
        next += sizeof(int64_t) * paddedRows;
    }
    // The optional SIMT layout reserves one further local-address column before descriptors.
    return next - aux == HixlAddrTransAuxBytes(paddedRows, maxPackets) &&
           next - aux + sizeof(int64_t) * paddedRows == HixlAddrTransSlabDescOff(paddedRows, maxPackets);
}

}  // namespace

int main()
{
    for (uint32_t rows : {4U, 2048U, 8192U, 16384U, 65536U}) {
        if (!CheckKidxTables(rows)) {
            std::cerr << "FAIL: HIXL kidx table layout for numAddrPad=" << rows << '\n';
            return 1;
        }
    }
    std::cout << "PASS: HIXL address translation ABI v2 and host kidx table layout\n";
    return 0;
}
