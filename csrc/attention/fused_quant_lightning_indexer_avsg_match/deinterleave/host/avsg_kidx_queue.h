// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "avsg_kidx_metadata.h"

// Private ABI. The queue copies these launch records, never the tensor payloads.
// Pointer order is identical to the two standalone device entry points.
typedef struct {
    void* args[11];
    uint32_t batch, capacity, width, stride, rows, padded;
} AvsgBridgeCall;

typedef struct {
    void* args[14];
    uint32_t batch, capacity, padded, targets, rows_per_target;
} AvsgCheckCall;

#ifdef __cplusplus
extern "C" {
#endif

void AvsgLaunchBridge(void* stream, const AvsgBridgeCall* call);
void AvsgLaunchPrecheck(void* stream, const AvsgCheckCall* call);

// Success means queued only. All referenced allocations and the HIXL handle
// must survive until final consumption or a verified drain, including on error.
int32_t AvsgQueueBridge(const AvsgBridgeCall* call);
int32_t AvsgQueueBanks(const AvsgHixlBridge* bridge, void* stream, const AvsgKidxLaunch* kv,
                       const AvsgKidxLaunch* rope, const AvsgCheckCall* check);

#ifdef __cplusplus
}
#endif
