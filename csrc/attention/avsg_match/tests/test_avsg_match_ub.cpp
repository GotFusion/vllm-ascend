// SPDX-License-Identifier: Apache-2.0
// Run with c++ -std=c++17 -fsyntax-only test_avsg_match_ub.cpp
#include "../op_host/avsg_match_ub.h"

using avsg_match::StandaloneUbBytes;
constexpr uint64_t kUb950 = 248 * 1024;

// 64K prefix, P128, B128. Only one TopK row is queued at a time.
static_assert(StandaloneUbBytes(2048, 4096, 512, 32, 2, 128) <= kUb950);
static_assert(StandaloneUbBytes(2048, 8192, 512, 64, 2, 512) <= kUb950);

// 128K prefix, P128, C16K. For B4/Q4 the worst ragged count vector has
// 16 rows instead of 4, consuming one more 32-byte allocation block.
static_assert(StandaloneUbBytes(2048, 16384, 1024, 128, 1, 4) == 213600);
static_assert(StandaloneUbBytes(2048, 16384, 1024, 128, 1, 16) == 213632);
static_assert(StandaloneUbBytes(4096, 16384, 1024, 128, 1, 16) > kUb950);

// Force the victim scan to dominate. Verify lane and page table alignment.
static_assert(StandaloneUbBytes(65, 16384, 1024, 128, 1, 1) == 32 + 512 + 64 + 131072 + 4608 + 128 + 65536);
static_assert(StandaloneUbBytes(128, 16384, 1025, 128, 1, 1) == StandaloneUbBytes(65, 16384, 1024, 128, 1, 1) + 128);
