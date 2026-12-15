// SPDX-License-Identifier: Apache-2.0
// Only the test decodes the staged records. The framework never imports the SDK.
#include "avsg_hixl_bridge.h"
#include "avsg_kidx_metadata.h"
#include "hixl/aiv/hixl_aiv_xlat.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{
constexpr uint64_t kGap = 1ULL << 36;
constexpr uint64_t kBases[] = {7 * kGap, 9 * kGap, 8 * kGap, 12 * kGap};
constexpr uint8_t kPoison = 0xa5;

void Check(bool ok, const char* reason)
{
    if (!ok) {
        throw std::runtime_error(reason);
    }
}

void CheckBank(const AvsgKidxBank& bank, uint32_t padded, uint32_t blocks)
{
    const uint64_t column = sizeof(int64_t) * padded;
    const uint64_t bytes = AvsgKidxAuxBytes(padded);
    Check(bytes == HIXL_ADDRTRANS_AUX_HEADER_BYTES + 4 * column, "aux size");
    std::vector<uint8_t> image(bytes, kPoison);
    AvsgKidxLaunch launch{};
    Check(AvsgKidxInit(&bank, image.data(), bytes, &launch) == AVSG_HIXL_OK, "init");
    Check(launch.io == bank.aux + HIXL_ADDRTRANS_IO_OFF && launch.tiling == bank.aux + HIXL_ADDRTRANS_TILING_OFF &&
              launch.blocks == blocks,
          "launch addresses or grid");

    HixlAddrTransTiling t{};
    HixlAddrTransIo io{};
    std::memcpy(&t, image.data() + HIXL_ADDRTRANS_TILING_OFF, sizeof(t));
    std::memcpy(&io, image.data() + HIXL_ADDRTRANS_IO_OFF, sizeof(io));
    Check(t.numAddr == bank.num_addr && t.numAddrPad == padded && t.tile == bank.tile &&
              t.numTile == padded / bank.tile && t.blockNum == blocks,
          "bucket geometry");
    Check(t.inputMode == 1 && t.maxPkt == 1 && t.kvcSize == bank.row_bytes && t.v == 128 * bank.row_bytes &&
              t.segSize == uint64_t{bank.rows_per_target} * bank.row_bytes && t.n == bank.targets &&
              std::equal(bank.bases, bank.bases + bank.targets, t.rvaBase) && !t.rvaUniform && !t.prof && !io.prof,
          "kidx layout");
    Check(io.tiling == launch.tiling && io.lva == bank.indices && io.len == bank.lengths && io.local == bank.local,
          "device inputs");
    Check(io.rva == bank.aux + HIXL_ADDRTRANS_AUX_HEADER_BYTES && io.dev == io.rva + column &&
              io.pktLen == io.dev + column && io.cnt == io.pktLen + column && io.cnt + column == bank.aux + bytes,
          "four SoA tables");
    std::fill_n(image.data() + HIXL_ADDRTRANS_TILING_OFF, sizeof(t), 0);
    std::fill_n(image.data() + HIXL_ADDRTRANS_IO_OFF, sizeof(io), 0);
    Check(std::all_of(image.begin(), image.end(), [](uint8_t x) { return x == 0; }), "uncleared header or tables");
}

void CheckRejection(const AvsgKidxBank& bank)
{
    const uint64_t bytes = AvsgKidxAuxBytes(4160);
    std::vector<uint8_t> image(bytes + 1, kPoison);
    AvsgKidxLaunch launch{1, 2, 3};
    auto reject = [&](const AvsgKidxBank* input, void* data, uint64_t size, AvsgKidxLaunch* out) {
        Check(AvsgKidxInit(input, data, size, out) == AVSG_HIXL_INVALID, "accepted invalid input");
        Check(launch.io == 1 && launch.tiling == 2 && launch.blocks == 3 &&
                  std::all_of(image.begin(), image.end(), [](uint8_t x) { return x == kPoison; }),
              "partially initialized invalid bank");
    };
    reject(nullptr, image.data(), bytes, &launch);
    reject(&bank, nullptr, bytes, &launch);
    reject(&bank, image.data(), bytes, nullptr);
    reject(&bank, image.data(), bytes, reinterpret_cast<AvsgKidxLaunch*>(image.data() + HIXL_ADDRTRANS_IO_OFF));
    reject(&bank, image.data(), bytes - 1, &launch);
    reject(&bank, image.data(), bytes + 1, &launch);
    auto invalid = [&](auto field, auto value) {
        auto copy = bank;
        copy.*field = value;
        reject(&copy, image.data(), bytes, &launch);
    };
    invalid(&AvsgKidxBank::stream, nullptr);
    invalid(&AvsgKidxBank::bases, nullptr);
    invalid(&AvsgKidxBank::targets, HIXL_ADDRTRANS_KVU_MAX + 1);
    invalid(&AvsgKidxBank::rows_per_target, bank.rows_per_target - 1);
    invalid(&AvsgKidxBank::row_bytes, 256);
    invalid(&AvsgKidxBank::num_addr, UINT32_MAX);
    invalid(&AvsgKidxBank::tile, 0);
    invalid(&AvsgKidxBank::indices, bank.aux + bytes - 32);
    invalid(&AvsgKidxBank::lengths, bank.indices);
    invalid(&AvsgKidxBank::local, bank.local + 8);
    invalid(&AvsgKidxBank::aux, UINT64_MAX - 31);
}
}  // namespace

int main()
{
    Check(!AvsgKidxAuxBytes(0) && !AvsgKidxAuxBytes(4097), "empty or unaligned table");
    Check(AvsgKidxAuxBytes(UINT32_MAX - 3) == HixlAddrTransAuxBytes(UINT32_MAX - 3, 1), "wide table size");
    int stream = 0;
    AvsgKidxBank kv{&stream, kBases, kGap, 3 * kGap, 4 * kGap, 5 * kGap, 4, 2304, 1024, 4096, 320};
    CheckBank(kv, 4160, 13);
    CheckRejection(kv);
    AvsgKidxBank rope{&stream, kBases, 2 * kGap, 3 * kGap, 4 * kGap, 6 * kGap, 4, 2304, 128, 65536, 256};
    CheckBank(rope, 65536, 32);
    std::cout << "PASS: resident KV/RoPE images, padded and capped grids, atomic rejection\n";
}
