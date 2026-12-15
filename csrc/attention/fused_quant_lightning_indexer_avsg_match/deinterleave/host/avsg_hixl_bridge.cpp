// SPDX-License-Identifier: Apache-2.0
// SDK-only translation unit. No Torch, torch_npu or framework GE include paths.
#include "avsg_hixl_bridge.h"
#include "../../avsg_hixl_kidx.h"

#include <dlfcn.h>
#include <sys/stat.h>

#include <new>

namespace kidx = vllm_ascend::avsg::kidx;

// After checking the SDK declaration above, also require C linkage. This
// redeclaration must not hide a missing prototype in the selected SDK.
extern "C" void HixlLaunchAivAddrTrans(void*, uint64_t, uint64_t, uint32_t);

struct AvsgHixlBridge {
    void* library;
    kidx::Launch launch;
};

namespace
{
// dlsym(handle, ...) may also find a dependency's export. Compare file identity
// at open time so symlinks work without accepting an unrelated provider.
bool OwnsSymbol(const char* path, void* symbol)
{
    Dl_info owner{};
    struct stat requested, actual;
    return symbol && dladdr(symbol, &owner) && owner.dli_fname && stat(path, &requested) == 0 &&
           stat(owner.dli_fname, &actual) == 0 && requested.st_dev == actual.st_dev &&
           requested.st_ino == actual.st_ino;
}
}  // namespace

extern "C" int32_t AvsgHixlOpen(const char* library_path, AvsgHixlBridge** out)
{
    if (!out || *out || !library_path || library_path[0] != '/') {
        return AVSG_HIXL_INVALID;
    }
    void* library = dlopen(library_path, RTLD_NOW | RTLD_LOCAL);
    if (!library) {
        return AVSG_HIXL_OPEN_FAILED;
    }
    void* symbol = dlsym(library, "HixlLaunchAivAddrTrans");
    if (!OwnsSymbol(library_path, symbol)) {
        dlclose(library);
        return AVSG_HIXL_MISSING_SYMBOL;
    }
    *out = new (std::nothrow) AvsgHixlBridge{library, reinterpret_cast<kidx::Launch>(symbol)};
    if (!*out) {
        dlclose(library);
        return AVSG_HIXL_INTERNAL;
    }
    return AVSG_HIXL_OK;
}

extern "C" int32_t AvsgHixlSubmit(const AvsgHixlBridge* bridge, void* stream, uint64_t io, uint64_t tiling,
                                  uint32_t blocks)
{
    if (!bridge || !stream || blocks == 0 || blocks > HIXL_AIV_XLAT_MAX_BLOCKS || tiling <= HIXL_ADDRTRANS_TILING_OFF) {
        return AVSG_HIXL_INVALID;
    }
    // Both arguments have the same type. Reject swapped or mixed-bank addresses
    // before the launch. PrepareLaunch separately checks the full allocation.
    const uint64_t aux = tiling - HIXL_ADDRTRANS_TILING_OFF;
    if (aux % kidx::kTableAlignment != 0 || aux > UINT64_MAX - HIXL_ADDRTRANS_AUX_HEADER_BYTES ||
        io != aux + HIXL_ADDRTRANS_IO_OFF) {
        return AVSG_HIXL_INVALID;
    }
    try {
        bridge->launch(stream, io, tiling, blocks);
    } catch (...) {
        return AVSG_HIXL_INTERNAL;
    }
    return AVSG_HIXL_OK;
}

extern "C" void AvsgHixlClose(AvsgHixlBridge** bridge)
{
    if (bridge && *bridge) {
        dlclose((*bridge)->library);
        delete *bridge;
        *bridge = nullptr;
    }
}
