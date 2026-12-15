// SPDX-License-Identifier: Apache-2.0
// A C11 caller with no HIXL, CANN or framework includes.
#include "avsg_hixl_bridge.h"

#include <stdint.h>
#include <stdio.h>

#define CHECK(expr)                                                                                                    \
    do {                                                                                                               \
        if (!(expr)) {                                                                                                 \
            fprintf(stderr, "line %d: %s\n", __LINE__, #expr);                                                         \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)

// Independent v2 offsets. IO comes first in the call but later in memory.
enum { TILING_OFFSET = 65536, IO_OFFSET = 66560, HEADER_BYTES = 69632, MAX_BLOCKS = 32 };

static int check_submit(const AvsgHixlBridge* bridge)
{
    const uint64_t kv = UINT64_C(0x100002000);
    const uint64_t rope = UINT64_C(0x500004000);
    const uint64_t io = kv + IO_OFFSET;
    const uint64_t tiling = kv + TILING_OFFSET;
    const uint64_t wrap = UINT64_MAX - (HEADER_BYTES - 1);
    uint64_t stream[4] = {0};

    CHECK(AvsgHixlSubmit(NULL, stream, io, tiling, 1) == AVSG_HIXL_INVALID);
    CHECK(AvsgHixlSubmit(bridge, NULL, io, tiling, 1) == AVSG_HIXL_INVALID);
    CHECK(AvsgHixlSubmit(bridge, stream, 0, tiling, 1) == AVSG_HIXL_INVALID);
    CHECK(AvsgHixlSubmit(bridge, stream, io, 0, 1) == AVSG_HIXL_INVALID);
    CHECK(AvsgHixlSubmit(bridge, stream, io, tiling, 0) == AVSG_HIXL_INVALID);
    CHECK(AvsgHixlSubmit(bridge, stream, io, tiling, MAX_BLOCKS + 1) == AVSG_HIXL_INVALID);
    CHECK(AvsgHixlSubmit(bridge, stream, tiling, io, 1) == AVSG_HIXL_INVALID);
    CHECK(AvsgHixlSubmit(bridge, stream, io, rope + TILING_OFFSET, 1) == AVSG_HIXL_INVALID);
    CHECK(AvsgHixlSubmit(bridge, stream, IO_OFFSET, TILING_OFFSET, 1) == AVSG_HIXL_INVALID);
    CHECK(AvsgHixlSubmit(bridge, stream, io + 8, tiling + 8, 1) == AVSG_HIXL_INVALID);
    CHECK(AvsgHixlSubmit(bridge, stream, wrap + IO_OFFSET, wrap + TILING_OFFSET, 1) == AVSG_HIXL_INVALID);
    CHECK(stream[0] == 0);

    // The recording stub throws on this sentinel. No exception may cross into C.
    stream[0] = UINT64_MAX;
    CHECK(AvsgHixlSubmit(bridge, stream, io, tiling, 1) == AVSG_HIXL_INTERNAL);
    CHECK(stream[0] == UINT64_MAX);
    stream[0] = 0;
    CHECK(AvsgHixlSubmit(bridge, stream, io, tiling, 1) == AVSG_HIXL_OK);
    CHECK(stream[0] == 1 && stream[1] == io && stream[2] == tiling && stream[3] == 1);
    CHECK(AvsgHixlSubmit(bridge, stream, rope + IO_OFFSET, rope + TILING_OFFSET, MAX_BLOCKS) == AVSG_HIXL_OK);
    CHECK(stream[0] == 2 && stream[1] == rope + IO_OFFSET && stream[2] == rope + TILING_OFFSET);
    CHECK(stream[3] == MAX_BLOCKS);
    return 0;
}

int main(int argc, char** argv)
{
    CHECK(argc == 4);
    AvsgHixlBridge* bridge = NULL;
    CHECK(AvsgHixlOpen(argv[1], NULL) == AVSG_HIXL_INVALID);
    CHECK(AvsgHixlOpen(NULL, &bridge) == AVSG_HIXL_INVALID && bridge == NULL);
    CHECK(AvsgHixlOpen("", &bridge) == AVSG_HIXL_INVALID && bridge == NULL);
    CHECK(AvsgHixlOpen("./relative.so", &bridge) == AVSG_HIXL_INVALID && bridge == NULL);
    CHECK(AvsgHixlOpen(argv[3], &bridge) == AVSG_HIXL_OPEN_FAILED && bridge == NULL);
    AvsgHixlClose(NULL);
    for (unsigned i = 0; i < 2; ++i) {
        CHECK(AvsgHixlOpen(argv[2], &bridge) == AVSG_HIXL_MISSING_SYMBOL && bridge == NULL);
        CHECK(AvsgHixlOpen(argv[1], &bridge) == AVSG_HIXL_OK && bridge != NULL);
        AvsgHixlBridge* live = bridge;
        CHECK(AvsgHixlOpen(argv[1], &bridge) == AVSG_HIXL_INVALID && bridge == live);
        CHECK(check_submit(bridge) == 0);
        AvsgHixlClose(&bridge);
        CHECK(bridge == NULL);
        AvsgHixlClose(&bridge);
    }
    puts("PASS: C11 HIXL bridge, library errors, exception recovery, full-width KV/RoPE calls and teardown");
    return 0;
}
