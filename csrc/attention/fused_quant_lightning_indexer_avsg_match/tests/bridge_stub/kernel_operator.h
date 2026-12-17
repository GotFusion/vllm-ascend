// SPDX-License-Identifier: Apache-2.0
#pragma once

// CPU-only scalar GM access. No scheduling, ordering or cache visibility model.
#include <cstdint>

#define __aicore__
#define __global__
#define __gm__
using GM_ADDR = uint8_t*;

namespace AscendC
{
// Each CPU test thread drives its own serial schedule. Single-block tests default to block zero.
inline unsigned& ReplayBlock()
{
    static thread_local unsigned block = 0;
    return block;
}
inline unsigned GetBlockIdx() { return ReplayBlock(); }

template <class T> struct GlobalTensor {
    T* data;
    void SetGlobalBuffer(T* base, unsigned) { data = base; }
    void SetValue(unsigned i, T value) { data[i] = value; }
};

enum class CacheLine { ENTIRE_DATA_CACHE };
enum class DcciDst { CACHELINE_OUT };
template <class T, CacheLine, DcciDst> void DataCacheCleanAndInvalid(GlobalTensor<T>) {}
}  // namespace AscendC
