// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "avsg_hixl_bridge.h"

#ifdef __cplusplus
extern "C" {
#endif

// Initialization only. bases is a host array in target order, including the
// layer offset. The four device addresses are never dereferenced on the host.
typedef struct {
    void* stream;
    const uint64_t* bases;
    uint64_t aux;
    uint64_t indices;
    uint64_t lengths;
    uint64_t local;
    uint32_t targets;
    uint32_t rows_per_target;
    uint32_t row_bytes;
    uint32_t num_addr;
    uint32_t tile;
} AvsgKidxBank;

typedef struct {
    uint64_t io;
    uint64_t tiling;
    uint32_t blocks;
} AvsgKidxLaunch;

uint64_t AvsgKidxAuxBytes(uint32_t padded);

// Write an exact-size host image for one bank. The caller installs it once at
// bank->aux before enabling replay. Outputs must be disjoint. Invalid inputs
// leave both outputs intact.
int32_t AvsgKidxInit(const AvsgKidxBank* bank, void* host_aux, uint64_t aux_bytes, AvsgKidxLaunch* out);

#ifdef __cplusplus
}
#endif
