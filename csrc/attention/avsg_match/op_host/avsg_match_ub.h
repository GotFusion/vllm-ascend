// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace avsg_match {
constexpr uint64_t kUbAlignment = 32;
constexpr uint64_t kRecordLanes = 64;

constexpr uint64_t RoundUp(uint64_t size, uint64_t alignment)
{
    return (size + alignment - 1) / alignment * alignment;
}

// Mirror AvsgMatchSplitBsReuseVec::Init and StageOne. A core holds one
// queued TopK row, one status table and both page tables. Ragged requests
// can assign all query rows to a core, so budget the whole count vector.
constexpr uint64_t StandaloneUbBytes(uint64_t topk, uint64_t slots, uint64_t fullPages, uint64_t hotPages,
                                     uint64_t requestsPerCore, uint64_t rows)
{
    const uint64_t padded = RoundUp(topk, kRecordLanes);
    const uint64_t queue = padded * sizeof(int32_t);
    const uint64_t counters = RoundUp(requestsPerCore * sizeof(int32_t), kUbAlignment) +
                              RoundUp(rows * sizeof(int32_t), kUbAlignment);
    // LoadBlockTables rounds up the number of int32 entries, not the byte count.
    const uint64_t tables = (RoundUp(fullPages, kUbAlignment) + RoundUp(hotPages, kUbAlignment)) * sizeof(int32_t);
    const uint64_t resident = kUbAlignment + queue + counters + slots * sizeof(uint64_t) + tables;

    // Forked cursors reuse the same storage. Victim selection can emit every
    // slot. Insertion peaks at fingerprint encoding with eight arrays and two masks.
    const uint64_t victimScan = padded + slots * sizeof(int32_t);
    const uint64_t insertion = padded * (8 * sizeof(int32_t) + 2 * sizeof(uint8_t));
    return resident + (victimScan > insertion ? victimScan : insertion);
}
} // namespace avsg_match
