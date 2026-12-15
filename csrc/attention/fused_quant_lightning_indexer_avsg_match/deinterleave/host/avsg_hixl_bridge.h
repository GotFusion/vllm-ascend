// SPDX-License-Identifier: Apache-2.0
#pragma once

// Framework boundary. This header must compile as C11 without any SDK headers.
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AvsgHixlBridge AvsgHixlBridge;

enum {
    AVSG_HIXL_OK = 0,
    AVSG_HIXL_INVALID = 1,
    AVSG_HIXL_OPEN_FAILED = 2,
    AVSG_HIXL_MISSING_SYMBOL = 3,
    AVSG_HIXL_INTERNAL = 4
};

// Call once at initialization, only for an enabled session. Supply an absolute
// library path and a slot initialized to NULL. Failure leaves the slot unchanged.
int32_t AvsgHixlOpen(const char* library_path, AvsgHixlBridge** out);

// Pass both device addresses and the block count from the same prepared plan.
// OK means the void host entry returned. Completion is a separate stream check.
int32_t AvsgHixlSubmit(const AvsgHixlBridge* bridge, void* stream, uint64_t io, uint64_t tiling, uint32_t blocks);

// Drain outstanding work first. Never close concurrently with a submission.
void AvsgHixlClose(AvsgHixlBridge** bridge);

#ifdef __cplusplus
}
#endif
