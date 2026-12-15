// SPDX-License-Identifier: Apache-2.0
#include "../avsg_hixl_kidx.h"

#include <iostream>
#include <string>

namespace {
using namespace vllm_ascend::avsg::kidx;

// Synthetic, disjoint device spans. No device API or allocation is involved.
constexpr uint64_t kGap = 1ULL << 40;
constexpr uint64_t kMax = INT64_MAX;
constexpr uint64_t kWide = 1ULL << 32;

struct Case {
    Layout layout{{kGap, 2 * kGap, 3 * kGap}, 3 * 8192 - 1, 8192, 128, 199, 64, 3};
    Buffers buffers{{4 * kGap, kGap}, {5 * kGap, kGap}, {6 * kGap, kGap}, {7 * kGap, kGap}};

    Plan Prepare() { return PrepareLaunch(layout, buffers, this); }
};

void Check(bool ok, const char* reason)
{
    if (!ok) {
        throw std::runtime_error(reason);
    }
}

template <class F>
void Reject(const char* description, F prepare)
{
    try {
        prepare();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(std::string("accepted invalid ") + description);
}

void CheckPlan()
{
    Case c;
    const auto plan = c.Prepare();
    const auto& t = plan.tiling;
    const auto& io = plan.io;
    const uint64_t aux = c.buffers.aux.address;
    Check(plan.stream == &c && plan.ioDevAddr == aux + 66560 && io.tiling == aux + 65536, "launch arguments");
    Check(t.inputMode == 1 && t.maxPkt == 1 && t.n == 3 && plan.limit == 384, "partial stripe");
    Check(t.numAddr == 199 && t.numAddrPad == 256 && t.numTile == 4 && t.blockNum == 3, "grid");
    Check(t.c == 0 && t.impl == 0 && t.lvaBase == 0 && t.forcePath == 0 && t.prof == 0 && io.prof == 0, "defaults");
    Check(io.lva == 5 * kGap && io.len == 6 * kGap && io.local == 7 * kGap, "input pointers");
    Check(io.rva == aux + 69632 && io.dev == io.rva + 2048 && io.pktLen == io.dev + 2048 &&
              io.cnt == io.pktLen + 2048,
          "output table offsets");

    c.layout.numAddr = UINT32_MAX - 3;
    c.layout.tile = 4;
    c.layout.blocks = 32;
    const auto large = c.Prepare();
    const uint64_t d = UINT32_MAX - 3;
    Check(large.tiling.numTile == d / 4 && large.tiling.numAddrPad == d, "largest padded size");
    Check(large.io.cnt + 8 * d == aux + 69632 + 32 * d, "wide table arithmetic");

    c.layout.bases.resize(16, kGap);
    c.layout.stripeBytes = 1ULL << 31;
    c.layout.segmentBytes = c.layout.stripeBytes;
    c.layout.rowBytes = 1024;
    Check(c.Prepare().limit == (1ULL << 25), "largest supported stripe");
}

void CheckInvalidLayouts()
{
    Case c;
    Reject("stream", [&] { PrepareLaunch(c.layout, c.buffers, nullptr); });
    auto invalid = [](const char* name, auto change) {
        Case bad;
        change(bad.layout);
        Reject(name, [&] { bad.Prepare(); });
    };
    invalid("LVA", [](Layout& l) { l.inputMode = 0; });
    invalid("unknown mode", [](Layout& l) { l.inputMode = kWide + 1; });
    invalid("no targets", [](Layout& l) { l.bases.clear(); });
    invalid("too many targets", [](Layout& l) { l.bases.resize(17, kGap); });
    invalid("null base", [](Layout& l) { l.bases[1] = 0; });
    invalid("signed base", [](Layout& l) { l.bases[2] = kMax + 1; });
    invalid("layer end", [](Layout& l) { l.bases[2] = kMax - l.segmentBytes + 1; });
    invalid("signed extent", [](Layout& l) { l.segmentBytes = kMax / 3 + 1; });
    invalid("incomplete stripe", [](Layout& l) { l.segmentBytes = l.stripeBytes - 1; });
    invalid("non-power-of-two R", [](Layout& l) { l.stripeBytes = 3 * l.rowBytes; });
    invalid("fractional R", [](Layout& l) { l.stripeBytes++; });
    invalid("zero stripe", [](Layout& l) { l.stripeBytes = 0; });
    invalid("oversize stripe", [](Layout& l) {
        l.stripeBytes = (1ULL << 31) + (1ULL << 24);
        l.rowBytes = 129;
        l.segmentBytes = l.stripeBytes;
    });
    invalid("wide stripe", [](Layout& l) { l.stripeBytes += kWide; });
    invalid("zero width", [](Layout& l) { l.rowBytes = 0; });
    invalid("wide width", [](Layout& l) { l.rowBytes += kWide; });
    invalid("empty batch", [](Layout& l) { l.numAddr = 0; });
    invalid("padding overflow", [](Layout& l) { l.numAddr = UINT32_MAX - 2; });
    invalid("wide count", [](Layout& l) { l.numAddr += kWide; });
    invalid("zero tile", [](Layout& l) { l.tile = 0; });
    invalid("tile alignment", [](Layout& l) { l.tile = 6; });
    invalid("tile capacity", [](Layout& l) { l.tile = 324; });
    invalid("wide tile", [](Layout& l) { l.tile += kWide; });
    invalid("empty grid", [](Layout& l) { l.blocks = 0; });
    invalid("large grid", [](Layout& l) { l.blocks = 33; });
    invalid("wide grid", [](Layout& l) { l.blocks += kWide; });
}

void CheckBuffers()
{
    for (auto member : {&Buffers::aux, &Buffers::indices, &Buffers::lengths, &Buffers::local}) {
        Case c;
        DeviceSpan& span = c.buffers.*member;
        span.bytes = member == &Buffers::aux ? 69632 + 32 * 256 : 8 * 256;
        c.Prepare();
        --span.bytes;
        Reject("short buffer", [&] { c.Prepare(); });
        ++span.bytes;
        span.address += 8;
        Reject("misaligned buffer", [&] { c.Prepare(); });
        span.address = UINT64_MAX - 31;
        Reject("buffer end wrap", [&] { c.Prepare(); });
        span.address = 0;
        Reject("null buffer", [&] { c.Prepare(); });
    }
    Case c;
    c.buffers.local.address = c.buffers.aux.address + 69632;
    Reject("output alias", [&] { c.Prepare(); });
}

void CheckBases()
{
    Case c;
    Check(c.Prepare().tiling.rvaUniform == 0, "lookup by default");
    c.layout.allowUniform = true;
    const auto uniform = c.Prepare();
    Check(uniform.tiling.rvaUniform == 1 && uniform.tiling.rvaStep == kGap, "uniform step");
    c.layout.bases = {kGap, kGap, kGap};
    Check(c.Prepare().tiling.rvaUniform == 1 && c.Prepare().tiling.rvaStep == 0, "same address on distinct peers");
    auto lookup = [&](std::vector<uint64_t> bases) {
        c.layout.bases = bases;
        const auto t = c.Prepare().tiling;
        Check(!t.rvaUniform && !t.rvaStep && std::equal(bases.begin(), bases.end(), t.rvaBase), "ordered lookup");
    };
    lookup({kGap});
    lookup({3 * kGap, 2 * kGap, kGap});
    lookup({kGap, 2 * kGap, 4 * kGap});
    lookup({kGap, 2 * kGap, kGap});
    lookup({kGap, kMax - c.layout.segmentBytes, kGap});
}
}  // namespace

int main()
{
    CheckPlan();
    CheckInvalidLayouts();
    CheckBuffers();
    CheckBases();
    std::cout << "PASS: kidx launch metadata, invalid inputs, buffer spans and base selection\n";
}
