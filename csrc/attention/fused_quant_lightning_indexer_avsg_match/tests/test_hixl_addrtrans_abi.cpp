// SPDX-License-Identifier: Apache-2.0
// c++ -std=c++17 -I/path/to/hixl/include -I/path/to/hixl/src test_hixl_addrtrans_abi.cpp -o /tmp/test_hixl_abi
#include "../avsg_hixl_kidx.h"

#include <initializer_list>
#include <iostream>

namespace
{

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
