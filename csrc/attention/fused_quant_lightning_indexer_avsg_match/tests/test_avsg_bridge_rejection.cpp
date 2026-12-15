// SPDX-License-Identifier: Apache-2.0
// Compile as C++17 with -Itests/bridge_stub -Wno-attributes from the operator directory.
#include "../op_kernel/avsg_decode_inputs.h"
#include "../op_kernel/avsg_v2_scheduler.h"
#include "../deinterleave/avsg_kidx_bridge.asc"

#include <sys/mman.h>

#include <array>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace
{
constexpr uint32_t kBatch = 2;
constexpr uint32_t kK = 2048;
constexpr uint32_t kPageRows = 128;
constexpr uint32_t kTile = 320;
constexpr uint32_t kPadded = (kBatch * kK + kTile - 1) / kTile * kTile;
constexpr uint32_t kWidth = 2;
constexpr uint32_t kPoolRows = 9216;
constexpr uint32_t kMappingBytes = kBatch * kK * 2 * sizeof(int32_t);

struct Shape {
    uint32_t bSize = kBatch, tSize = kBatch, maxSeqlenQ = 1, cmpRatio = 1, gSize = 32;
    uint32_t sparseCount = kK, s2Size = kWidth * kPageRows, blockSize = kPageRows;
    uint32_t keyStride0 = kPageRows * 128, keyDequantScaleStride0 = kPageRows;
    uint32_t capacity;
};

void Require(bool condition, const char* reason)
{
    if (!condition) {
        throw std::runtime_error(reason);
    }
}

void Replay(uint32_t capacity, bool fromMain)
{
    Shape shape{};
    shape.capacity = capacity;
    int32_t prefix[] = {0, 1, 2};
    int32_t keys[] = {130, 1};
    const avsg_v2::SequenceLengths<const int32_t*> lengths{prefix, keys};
    auto inspect = [&](bool valid) {
        Require(avsg_v2::InspectDecodeInputs<true>(lengths, shape).valid == valid, "FP8 input check");
        Require(avsg_v2::InspectDecodeInputs<false>(lengths, shape).valid == valid, "MX input check");
    };

    // The first owner has the second hot region. Token 129 uses Indexer page 2
    // and main page 5. The other owner must preserve the valid source row zero.
    std::vector<int32_t> hot(kBatch * capacity / kPageRows);
    std::iota(hot.begin(), hot.begin() + capacity / kPageRows, capacity / kPageRows);
    std::iota(hot.begin() + capacity / kPageRows, hot.end(), 0);
    int32_t pages[] = {0, 5, 0, -1};
    int32_t regions[] = {1, 0};
    std::vector<int32_t> status(kBatch * capacity * 2, -1);
    status[0] = 129;
    status[capacity * 2] = 0;
    auto* mapping =
        static_cast<int32_t*>(mmap(nullptr, kMappingBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0));
    Require(mapping != MAP_FAILED, "allocate mapping");
    mapping[0] = fromMain ? 641 : 257;
    mapping[1] = static_cast<int32_t>(capacity);
    mapping[2 * kK] = mapping[2 * kK + 1] = 0;

    std::vector<int64_t> src(kPadded, 99);
    std::vector<int32_t> dst(kPadded, 99);
    int32_t error = 99;
    int64_t first = 99;
    auto gm = [](auto* p) { return reinterpret_cast<GM_ADDR>(p); };
    auto run = [&](std::array<int32_t, kBatch> counts, int64_t expectedFirst, bool misses) {
        // Protect the whole mapping, including row 0 when row 1 rejects the batch.
        // A masked-after-load implementation faults even if its final output is correct.
        Require(mprotect(mapping, kMappingBytes, misses ? PROT_READ : PROT_NONE) == 0, "protect mapping");
        const uint32_t width = fromMain ? 0 : kWidth;
        AvsgKidxBridge(gm(mapping), gm(counts.data()), gm(hot.data()), fromMain ? nullptr : gm(status.data()),
                       fromMain ? nullptr : gm(pages), fromMain ? nullptr : gm(keys), gm(regions), gm(src.data()),
                       gm(dst.data()), gm(&error), gm(&first), kBatch, capacity, width, width, kPoolRows, kPadded);
        Require(error == (expectedFirst < 0 ? 0 : 3) && first == expectedFirst, "stale error or wrong index");
        for (uint32_t i = 0; i < kPadded; ++i) {
            if (misses && i == 0) {
                Require(src[i] == 641 && dst[i] == static_cast<int32_t>(capacity), "owner 0 recovery");
            } else if (misses && i == kK) {
                Require(src[i] == 0 && dst[i] == 0, "owner 1 recovery");
            } else {
                Require(src[i] == -1 && dst[i] == -1, "dirty inactive or padded lane");
            }
        }
    };
    auto recover = [&] {
        inspect(true);
        run({1, 1}, -1, true);
    };
    recover();
    prefix[2] = shape.tSize + 1;
    inspect(false);
    // Mirror G's MarkInvalidCounts on rejection. No slots tensor is needed by the bridge.
    run({-1, -1}, 0, false);
    prefix[2] = shape.tSize;
    recover();
    run({1, -1}, kK, false);
    recover();
    run({1, kK + 1}, kK, false);
    recover();
    run({0, 0}, -1, false);
    recover();
    Require(munmap(mapping, kMappingBytes) == 0, "release mapping");
}
}  // namespace

int main()
{
    for (uint32_t capacity : {4096U, 8192U}) {
        Replay(capacity, false);
        Replay(capacity, true);
    }
    std::cout << "PASS: 4K/8K, both Q1 paths, protected mapping and first-step recovery\n";
}
