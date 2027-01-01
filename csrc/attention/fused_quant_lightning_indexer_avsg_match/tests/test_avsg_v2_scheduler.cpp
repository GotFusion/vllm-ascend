// SPDX-License-Identifier: Apache-2.0
// Build with: c++ -std=c++17 -O2 test_avsg_v2_scheduler.cpp -o /tmp/test_avsg_v2_scheduler
#include "../op_host/avsg_fused_contract.h"
#include "../op_kernel/avsg_decode_inputs.h"
#include "../op_kernel/avsg_v2_scheduler.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

using namespace avsg_v2;

void Require(bool condition, const char* expression, int line)
{
    if (!condition) {
        throw std::runtime_error("line " + std::to_string(line) + ": " + expression);
    }
}

#define CHECK(expression) Require((expression), #expression, __LINE__)

struct Shape {
    std::vector<int32_t> prefix{0};
    std::vector<int32_t> used;
    std::vector<int32_t> keys;
    std::vector<int32_t> residual;

    void Add(int32_t span, int32_t actual, int32_t keyLength, int32_t remainder = 0)
    {
        prefix.push_back(prefix.back() + span);
        used.push_back(actual);
        keys.push_back(keyLength);
        residual.push_back(remainder);
    }

    int32_t Prefix(uint32_t b) const { return prefix.at(b); }
    int32_t UsedQ(uint32_t b) const { return used.at(b); }
    int32_t UsedK(uint32_t b) const { return keys.at(b); }
    int32_t Residual(uint32_t b) const { return residual.at(b); }
};

// Last visible compressed position is the last complete group before this
// query's causal boundary. Count in the original token coordinate system;
// padding in the physical TND row span contributes no queries.
uint32_t ReferenceVisible(const Shape& input, uint32_t batch, uint32_t row, uint32_t ratio)
{
    const int64_t used = input.used[batch];
    if (row >= used) {
        return 0;
    }
    const int64_t original = int64_t(input.keys[batch]) * ratio + input.residual[batch];
    const int64_t visible = std::max<int64_t>(0, original - (used - row - 1));
    return static_cast<uint32_t>(visible / ratio);
}

struct Tile {
    uint32_t batch;
    uint32_t m;
    uint32_t s2;

    auto Coordinates() const { return std::tie(batch, m, s2); }
};

// Enumerate the two input axes as QLIV2Preload traverses them. For a nonempty
// key tensor arch35 computes at least one S2 tile even for an all-masked tile.
std::vector<Tile> ReferenceTiles(const Shape& input, uint32_t topk, uint32_t ratio)
{
    constexpr uint32_t s2Tile = 128;
    const uint32_t rowsPerTile = topk > 6144 ? 2 : 4;
    std::vector<Tile> tiles;
    for (uint32_t b = 0; b < input.keys.size(); ++b) {
        if (input.keys[b] == 0) {
            continue;
        }
        for (uint32_t row = 0; row < static_cast<uint32_t>(input.used[b]); row += rowsPerTile) {
            const uint32_t lastRow = std::min<uint32_t>(input.used[b], row + rowsPerTile) - 1;
            const uint32_t visible = std::max<uint32_t>(1, ReferenceVisible(input, b, lastRow, ratio));
            for (uint32_t key = 0; key < visible; key += s2Tile) {
                tiles.push_back({b, row / rowsPerTile, key / s2Tile});
            }
        }
    }
    return tiles;
}

auto Fields(const SplitCoreInfo& s)
{
    return std::tie(s.isCoreEnable, s.isLD, s.bN2Start, s.gS1Start, s.s2Start, s.bN2End, s.gS1End, s.s2End);
}

auto Fields(const LdSplitCoreInfo& l)
{
    return std::tie(l.isLdCoreEnable, l.saveWorkSpaceIdx, l.bn2Idx, l.bIdx, l.n2Idx, l.mIdx, l.workspaceIdx,
                    l.workspaceNum, l.mStart, l.mNum, l.indiceOutCoreOffset);
}

auto Fields(const StripePlan& s)
{
    return std::tie(s.batch, s.firstKey, s.endKey, s.firstCube, s.cubeCount, s.scoreOffset, s.scoreStride);
}

auto Fields(const Workspace& w)
{
    return std::tie(w.scoreElements, w.ldElements, w.s1BaseSize, w.scoreStride);
}

auto ReductionFields(const CorePlan& p)
{
    const auto& r = p.reduction;
    return std::tie(r.enabled, r.batch, r.firstRow, r.rowCount, r.matchAiv, r.retainedRows, r.scoreBase,
                    r.scoreStride);
}

void CheckProducerAgreement(const CorePlan& aic, const CorePlan& aiv)
{
    CHECK(aic.tier == aiv.tier);
    CHECK(Fields(aic.split) == Fields(aiv.split));
    CHECK(Fields(aic.stripe) == Fields(aiv.stripe));
    CHECK(Fields(aic.workspace) == Fields(aiv.workspace));
    CHECK(aic.ld.saveWorkSpaceIdx == aiv.ld.saveWorkSpaceIdx);
}

// Compare against the ordered list of legal tile coordinates, rather than
// reproducing the boundaries computed by BalanceSchedule.
size_t FindTile(const std::vector<Tile>& all, const Tile& coordinate)
{
    const auto pos = std::lower_bound(all.begin(), all.end(), coordinate, [](const Tile& left, const Tile& right) {
        return left.Coordinates() < right.Coordinates();
    });
    CHECK(pos != all.end() && pos->Coordinates() == coordinate.Coordinates());
    return static_cast<size_t>(pos - all.begin());
}

struct RunCounts {
    uint64_t cases = 0;
    uint64_t tiles = 0;
    uint64_t stripeCases = 0;
    uint64_t ldCases = 0;
};

Shape Uniform(uint32_t batch, uint32_t queries, uint32_t keys)
{
    Shape input;
    for (uint32_t b = 0; b < batch; ++b) {
        input.Add(queries, queries, keys);
    }
    return input;
}

Config MakeConfig(const Shape& shape, uint32_t groupSize, uint32_t ratio, uint32_t topk, uint32_t cubes, Q4Mode mode)
{
    Config config{};
    config.batch = shape.keys.size();
    config.rows = shape.prefix.back();
    config.gSize = groupSize;
    config.topk = topk;
    config.aicNum = cubes;
    config.cmpRatio = ratio;
    config.q4Mode = mode;
    return config;
}

using SlotRange = std::pair<uint64_t, uint64_t>;

void CheckDisjoint(std::vector<SlotRange> ranges, uint64_t capacity)
{
    std::sort(ranges.begin(), ranges.end());
    uint64_t previousEnd = 0;
    for (const auto& range : ranges) {
        CHECK(previousEnd <= range.first);
        CHECK(range.first < range.second && range.second <= capacity);
        previousEnd = range.second;
    }
}

struct Group {
    uint32_t batch;
    uint32_t m;
    size_t begin;
    size_t end;
    std::vector<uint32_t> cubes;
    std::vector<uint32_t> slots;
};

std::vector<Group> DivideByQueryTile(const std::vector<Tile>& tiles)
{
    std::vector<Group> groups;
    for (size_t i = 0; i < tiles.size(); ++i) {
        const auto& t = tiles[i];
        if (t.s2 == 0) {
            groups.push_back({t.batch, t.m, i, i, {}, {}});
        }
        ++groups.back().end;
    }
    return groups;
}

std::vector<CorePlan> SimulateCores(const Shape& shape, const Config& config, std::vector<MatchPlan>& matches)
{
    std::vector<CorePlan> aivs(2 * config.aicNum);
    for (uint32_t cube = 0; cube < config.aicNum; ++cube) {
        CorePlan aic{};
        uint32_t visits = 0;
        auto matchVisitor = [&](const MatchPlan& m) {
            CHECK(m.batch == visits++);
            CHECK(m.matchAiv < aivs.size());
            if (cube == 0) {
                matches.push_back(m);
            } else {
                CHECK(m.matchAiv == matches.at(m.batch).matchAiv);
                CHECK(m.retainedRows == matches.at(m.batch).retainedRows);
                CHECK(m.directProducer == matches.at(m.batch).directProducer);
            }
        };
        CHECK(BuildSchedule(config, shape, cube, 0, aic, matchVisitor));
        CHECK(visits == config.batch);
        for (uint32_t lane = 0; lane < 2; ++lane) {
            const uint32_t physicalAiv = 2 * cube + lane;
            auto& aiv = aivs[physicalAiv];
            CHECK(BuildSchedule(config, shape, physicalAiv / 2, physicalAiv % 2, aiv));
            CheckProducerAgreement(aic, aiv);
            CorePlan replay{};
            CHECK(BuildSchedule(config, shape, cube, lane, replay));
            CheckProducerAgreement(aiv, replay);
            CHECK(Fields(aiv.ld) == Fields(replay.ld));
            CHECK(ReductionFields(aiv) == ReductionFields(replay));
        }
        CHECK(Fields(aic.ld) == Fields(aivs[2 * cube].ld));
        CHECK(ReductionFields(aic) == ReductionFields(aivs[2 * cube]));
    }
    return aivs;
}

std::vector<uint32_t> CheckProducerTiles(const std::vector<CorePlan>& aivs, const std::vector<Tile>& tiles)
{
    const uint32_t unassigned = aivs.size();
    std::vector<uint32_t> owner(tiles.size(), unassigned);
    for (uint32_t cube = 0; 2 * cube < aivs.size(); ++cube) {
        const auto& split = aivs[2 * cube].split;
        if (!split.isCoreEnable) {
            continue;
        }
        const size_t first = FindTile(tiles, {split.bN2Start, split.gS1Start, split.s2Start});
        const size_t last = FindTile(tiles, {split.bN2End, split.gS1End, split.s2End});
        CHECK(first <= last);
        for (size_t i = first; i <= last; ++i) {
            CHECK(owner[i] == unassigned);
            owner[i] = cube;
        }
    }
    CHECK(std::find(owner.begin(), owner.end(), unassigned) == owner.end());
    return owner;
}

// A positively sized input can have initial query rows with zero visible
// compressed keys. Cover exact page boundaries and entirely masked first tiles.
void CheckCausalRows(const Shape& s, uint32_t ratio)
{
    for (uint32_t b = 0; b < s.keys.size(); ++b) {
        for (uint32_t row = 0; row < static_cast<uint32_t>(s.used[b]); ++row) {
            CHECK(VisibleKeys(s.used[b], s.keys[b], s.residual[b], ratio, row) == ReferenceVisible(s, b, row, ratio));
        }
    }
}

void CheckCompressionBoundaries()
{
    for (const uint32_t ratio : {1U, 4U}) {
        for (uint32_t remainder = 0; remainder < ratio; ++remainder) {
            for (const uint32_t keys : {0U, 1U, 4U, 127U, 128U, 129U}) {
                for (uint32_t row = 0; row < 14; ++row) {
                    int64_t queryToken = int64_t(keys * ratio + remainder) - 14 + row;
                    uint32_t completeGroups = 0;
                    for (uint32_t k = 0; k < keys; ++k) {
                        const uint32_t lastToken = (k + 1) * ratio - 1;
                        completeGroups += int64_t(lastToken) <= queryToken;
                    }
                    CHECK(VisibleKeys(14, keys, remainder, ratio, row) == completeGroups);
                }
            }
        }
    }
}

void CheckScoreStripes(const Shape& input, const std::vector<CorePlan>& aivs)
{
    std::vector<SlotRange> writes;
    std::vector<std::vector<SlotRange>> rowWrites(input.prefix.back());
    const auto& ws = aivs.front().workspace;
    CHECK(ws.ldElements == 0);
    std::vector<uint64_t> bases(input.keys.size());
    uint64_t next = 0;
    for (size_t b = 0; b < input.keys.size(); ++b) {
        bases[b] = next;
        if (input.used[b] && input.keys[b]) {
            next += uint64_t(ws.s1BaseSize) * ((input.keys[b] + 127) / 128 * 128);
        }
    }
    for (uint32_t cube = 0; cube < aivs.size() / 2; ++cube) {
        const auto& plan = aivs[2 * cube];
        CHECK(!plan.ld.isLdCoreEnable);
        if (!plan.split.isCoreEnable) {
            continue;
        }
        const auto& s = plan.stripe;
        CHECK(s.batch < input.keys.size() && s.batch == plan.split.bN2Start && s.batch == plan.split.bN2End);
        CHECK(s.firstCube <= cube && cube - s.firstCube < s.cubeCount);
        CHECK(s.firstKey == plan.split.s2Start * 128 && s.endKey > s.firstKey);
        CHECK((s.endKey - 1) / 128 == plan.split.s2End);
        CHECK(s.firstKey % 2048 == 0);
        CHECK(s.endKey == uint32_t(input.keys[s.batch]) || s.endKey % 2048 == 0);
        CHECK(s.scoreOffset == bases[s.batch] + s.firstKey);
        CHECK(s.scoreStride == uint32_t((input.keys[s.batch] + 127) / 128 * 128));
        const auto queries = uint32_t(input.used[s.batch]);
        const uint32_t dmaEnd = (s.endKey + 127) / 128 * 128;
        for (uint32_t row = 0; row < queries; ++row) {
            const uint32_t laneRows = (queries + 1) / 2;
            // Each AIV writes to its half of the physical S1 tile. At Q=2
            // the second logical row starts at score lane 2 of a 4-row tile.
            const uint32_t lane = row / laneRows;
            const uint32_t physicalRow = lane * (ws.s1BaseSize / 2) + row % laneRows;
            const uint64_t begin = s.scoreOffset + uint64_t(physicalRow) * s.scoreStride;
            writes.emplace_back(begin, begin + dmaEnd - s.firstKey);
            rowWrites[input.prefix[s.batch] + row].push_back(writes.back());
        }
    }
    CheckDisjoint(writes, ws.scoreElements);
    for (const auto& p : aivs) {
        const auto& reduce = p.reduction;
        if (!reduce.enabled) {
            continue;
        }
        CHECK(reduce.scoreBase == bases.at(reduce.batch));
        CHECK(reduce.scoreStride == uint32_t((input.keys.at(reduce.batch) + 127) / 128 * 128));
        for (uint32_t row = reduce.firstRow; row < reduce.firstRow + reduce.rowCount; ++row) {
            auto& segments = rowWrites.at(input.prefix[reduce.batch] + row);
            std::sort(segments.begin(), segments.end());
            const auto slot = ScoreRowSlot(row, input.used[reduce.batch], ws.s1BaseSize);
            const uint64_t rowStart = reduce.scoreBase + uint64_t(slot) * reduce.scoreStride;
            uint64_t nextRead = rowStart;
            for (const auto& segment : segments) {
                CHECK(segment.first == nextRead);
                nextRead = segment.second;
            }
            CHECK(nextRead == rowStart + reduce.scoreStride);
        }
    }
}

void IndexProducerSlots(std::vector<Group>& groups, const std::vector<uint32_t>& cubeOwner,
                        const std::vector<CorePlan>& aivs, uint32_t topk)
{
    std::vector<uint32_t> nextSlot;
    for (size_t i = 0; i < aivs.size(); i += 2) {
        nextSlot.push_back(aivs[i].ld.saveWorkSpaceIdx);
    }
    const auto& ws = aivs.front().workspace;
    const uint64_t stride = uint64_t(ws.s1BaseSize) * ((topk + 15) / 16 * 16);
    std::vector<SlotRange> writes;
    for (auto& g : groups) {
        for (size_t i = g.begin; i < g.end; ++i) {
            if (i == g.begin || cubeOwner[i] != cubeOwner[i - 1]) {
                g.cubes.push_back(cubeOwner[i]);
            }
        }
        if (g.cubes.size() > 1) {
            for (const auto cube : g.cubes) {
                uint32_t slot = nextSlot.at(cube)++;
                g.slots.push_back(slot);
                writes.emplace_back(uint64_t(slot) * stride, uint64_t(slot + 1) * stride);
            }
        }
    }
    CheckDisjoint(writes, ws.ldElements);
}

// Replay the LD reader addressing used by ProcessLD. A row may only read
// partial records for its own (batch, query tile), one from each producer.
void CheckReductions(const Shape& s, const Config& cfg, const std::vector<CorePlan>& aivs,
                     const std::vector<Group>& groups, const std::vector<MatchPlan>& matches)
{
    const auto& ws = aivs.front().workspace;
    const bool stripe = aivs.front().tier == Tier::ScoreStripe;
    std::vector<uint32_t> expected(s.prefix.back(), 0), actual(s.prefix.back(), 0);
    for (const auto& g : groups) {
        if (!stripe && g.slots.empty()) {
            continue;
        }
        const uint32_t end = std::min<uint32_t>(s.used[g.batch], (g.m + 1) * ws.s1BaseSize);
        for (uint32_t q = g.m * ws.s1BaseSize; q < end; ++q) {
            expected.at(s.prefix[g.batch] + q) = 1;
        }
    }
    bool anyReduction = false;
    for (uint32_t aiv = 0; aiv < aivs.size(); ++aiv) {
        CHECK(aivs[aiv].hasAnyReduction == aivs.front().hasAnyReduction);
        anyReduction |= aivs[aiv].reduction.enabled;
        const auto& ld = aivs[aiv].ld;
        const auto& r = aivs[aiv].reduction;
        CHECK(ld.isLdCoreEnable == (!stripe && r.enabled));
        if (!r.enabled) {
            continue;
        }
        CHECK(r.batch < cfg.batch && r.rowCount > 0);
        const auto& match = matches.at(r.batch);
        CHECK(r.matchAiv == match.matchAiv && r.retainedRows == match.retainedRows);
        CHECK(r.firstRow + r.rowCount <= uint32_t(s.used[r.batch]));
        if (r.retainedRows > 0) {
            CHECK(aiv == match.matchAiv && r.firstRow == 0 && r.rowCount == r.retainedRows);
        }
        for (uint32_t i = 0; i < r.rowCount; ++i) {
            ++actual.at(s.prefix[r.batch] + r.firstRow + i);
        }
        if (!ld.isLdCoreEnable) {
            continue;
        }
        CHECK(ld.bIdx == r.batch && ld.bn2Idx == r.batch && ld.n2Idx == 0);
        CHECK(ld.mStart + ld.mNum <= ws.s1BaseSize);
        CHECK(ld.mIdx * ws.s1BaseSize + ld.mStart == r.firstRow && ld.mNum == r.rowCount);
        CHECK(ld.indiceOutCoreOffset == (s.prefix[r.batch] + uint64_t(ld.mIdx) * ws.s1BaseSize) * cfg.topk);
        auto group = std::find_if(groups.begin(), groups.end(), [&](const Group& g) {
            return g.batch == r.batch && g.m == ld.mIdx;
        });
        CHECK(group != groups.end() && group->slots.size() == ld.workspaceNum);
        for (uint32_t i = 0; i < ld.workspaceNum; ++i) {
            CHECK(group->slots[i] == ld.workspaceIdx + i);
        }
    }
    CHECK(actual == expected);
    CHECK(aivs.front().hasAnyReduction == anyReduction);
}

void CheckLiveRows(const std::vector<MatchPlan>& matches, const std::vector<CorePlan>& aivs,
                   const Shape& input, const std::vector<Group>& groups)
{
    std::vector<uint32_t> matchCount(aivs.size());
    for (const auto& m : matches) {
        ++matchCount.at(m.matchAiv);
    }
    for (const auto& match : matches) {
        if (!match.retainedRows) {
            continue;
        }
        CHECK(match.retainedRows == 1 || match.retainedRows == 4);
        CHECK(input.keys[match.batch] > 0 && match.retainedRows == uint32_t(input.used[match.batch]));
        CHECK(int32_t(match.retainedRows) == input.prefix[match.batch + 1] - input.prefix[match.batch]);
        CHECK(matchCount.at(match.matchAiv) == 1);
        if (match.directProducer) {
            // Complete, unsplit Q=1 goes straight from the even producer lane to Match.
            const auto work = std::find_if(groups.begin(), groups.end(), [&](const Group& g) {
                return g.batch == match.batch;
            });
            CHECK(work != groups.end() && work->cubes.size() == 1);
            CHECK(match.retainedRows == 1 && match.matchAiv == 2 * work->cubes[0]);
            const auto& p = aivs[match.matchAiv];
            CHECK(p.split.bN2Start == match.batch && p.split.bN2End == match.batch && !p.reduction.enabled);
        } else {
            CHECK(aivs[match.matchAiv].reduction.enabled && aivs[match.matchAiv].reduction.batch == match.batch);
        }
    }
}

void CheckWeightedCuts(const std::vector<Tile>& tiles, const std::vector<uint32_t>& owners,
                       const Shape& s, const Config& cfg, uint32_t rowsPerTile)
{
    const size_t cubes = std::min(tiles.size(), size_t(cfg.aicNum));
    if (!cubes) {
        return;
    }
    // Price every 128-key tile independently, including its tail. The
    // production planner computes this prefix sum in closed form per M tile.
    std::vector<uint64_t> cumulative{0};
    for (const auto& tile : tiles) {
        const auto rows = std::min(rowsPerTile, uint32_t(s.used[tile.batch]) - tile.m * rowsPerTile);
        const auto visible = std::max(1U, ReferenceVisible(s, tile.batch, tile.m * rowsPerTile + rows - 1, cfg.cmpRatio));
        const auto keys = std::min(128U, visible - tile.s2 * 128);
        const uint32_t cost = 6 * ((rows * cfg.gSize + 15) / 16) + 10 * ((keys + 63) / 64);
        cumulative.push_back(cumulative.back() + cost);
    }
    size_t first = 0;
    for (size_t cube = 0; cube < cubes; ++cube) {
        const uint64_t target = cumulative.back() * (cube + 1) / cubes;
        const size_t hit = std::lower_bound(cumulative.begin(), cumulative.end(), target) - cumulative.begin();
        const size_t end = std::clamp(hit, first + 1, tiles.size() - (cubes - cube - 1));
        CHECK(std::all_of(owners.begin() + first, owners.begin() + end, [cube](uint32_t assigned) {
            return assigned == cube;
        }));
        first = end;
    }
}

std::vector<CorePlan> Verify(const Shape& s, const Config& cfg, RunCounts& count)
{
    try {
        CheckCausalRows(s, cfg.cmpRatio);
        auto tiles = ReferenceTiles(s, cfg.topk, cfg.cmpRatio);
        std::vector<MatchPlan> matches;
        const auto aivs = SimulateCores(s, cfg, matches);
        CHECK(aivs.front().workspace.s1BaseSize == (cfg.topk > 6144 ? 2U : 4U));
        for (const auto& p : aivs) {
            CHECK(p.tier == aivs.front().tier && Fields(p.workspace) == Fields(aivs.front().workspace));
        }
        const bool stripe = aivs.front().tier == Tier::ScoreStripe;
        auto cubeOwner = CheckProducerTiles(aivs, tiles);
        auto groups = DivideByQueryTile(tiles);
        if (stripe) {
            CheckScoreStripes(s, aivs);
        } else {
            uint32_t maxK = 0;
            for (uint32_t b = 0; b < cfg.batch; ++b) {
                if (s.used[b] > 0) {
                    maxK = std::max(maxK, uint32_t(s.keys[b]));
                }
            }
            uint64_t maxScore = uint64_t(cfg.aicNum) * aivs.front().workspace.s1BaseSize * ((maxK + 127) / 128 * 128);
            CHECK(aivs.front().workspace.scoreElements >= maxScore);
            CHECK(aivs.front().workspace.scoreStride == ((maxK + 127) / 128 * 128));
            IndexProducerSlots(groups, cubeOwner, aivs, cfg.topk);
            CheckWeightedCuts(tiles, cubeOwner, s, cfg, aivs.front().workspace.s1BaseSize);
        }
        CheckReductions(s, cfg, aivs, groups, matches);
        CheckLiveRows(matches, aivs, s, groups);
        ++count.cases;
        count.tiles += tiles.size();
        count.stripeCases += stripe;
        count.ldCases += !stripe;
        return aivs;
    } catch (const std::exception& exc) {
        throw std::runtime_error("B=" + std::to_string(cfg.batch) + " T=" + std::to_string(cfg.rows) +
                                 " H=" + std::to_string(cfg.gSize) + " ratio=" + std::to_string(cfg.cmpRatio) +
                                 " cubes=" + std::to_string(cfg.aicNum) + " topk=" + std::to_string(cfg.topk) +
                                 ": " + exc.what());
    }
}

void CheckHotCacheShapes(RunCounts& count)
{
    struct Case {
        uint32_t batch, queries, keys, capacity;
    };
    const Case shapes[] = {{1, 1, 65536, 2048}, {8, 1, 65536, 2048},
                           {8, 2, 65536, 4096}, {4, 4, 131072, 16384}};
    for (const auto& c : shapes) {
        CHECK(avsg_match::SupportedDecodeShape(c.batch * c.queries, c.batch, c.capacity / 128, 128));
        for (auto mode : {avsg_match::kFp8, avsg_match::kMxFp8, avsg_match::kMxFp4}) {
            const auto ub = avsg_match::k950UsableUbBytes;
            CHECK(avsg_match::ModeUbBudget(ub, c.keys / 128, c.capacity, c.queries, mode).Fits(ub));
        }
        const auto s = Uniform(c.batch, c.queries, c.keys);
        const auto plans = Verify(s, MakeConfig(s, 32, 1, 2048, 32, Q4Mode::ParallelRows), count);
        if (c.queries > 1) {
            for (const auto& plan : plans) {
                CHECK(plan.reduction.retainedRows == 0);
            }
        }
    }
    CHECK(!avsg_match::SupportedDecodeShape(16, 8, 16, 128)); // Two disjoint top-k rows cannot fit in 2K.
    CHECK(avsg_match::SupportedDecodeShape(15, 8, 32, 128)); // A ragged 1/2-row batch can fit.
    CHECK(!avsg_match::SupportedDecodeShape(1, 1, 48, 128));  // Non-power-of-two hash table.
    CHECK(avsg_match::MatchUbBytes(1024, 16384, 4) == 238176);
    CHECK(avsg_match::MatchUbBytes(4960, 16384, 4) <= avsg_match::k950UsableUbBytes);
    CHECK(avsg_match::MatchUbBytes(4961, 16384, 4) > avsg_match::k950UsableUbBytes);
}

void CheckPageGeometry(RunCounts& count)
{
    for (const auto p : {16, 32, 64, 128, 256, 512, 1024}) {
        CHECK(avsg_match::SupportedDecodeShape(2, 1, 4096 / p, p));
        CHECK(!avsg_match::SupportedDecodeShape(2, 1, 4096 / p + 1, p));
        const auto shift = avsg_match::PageShift(p);
        for (int token : {0, p - 1, p, p + 1, 4095}) {
            CHECK((token >> shift) == token / p);
            CHECK((token & (p - 1)) == token % p);
        }
        // Odd table width, last token visible: the physical score row still ends on a tile boundary.
        const uint32_t maxKeys = (2048 / p + 1) * p;
        const auto s = Uniform(8, 2, maxKeys);
        const auto plans = Verify(s, MakeConfig(s, 32, 1, 2048, 32, Q4Mode::ParallelRows), count);
        const auto upper = uint64_t(32 * 4) * AlignedScoreStride(maxKeys);
        CHECK(AlignedScoreStride(maxKeys) == ((maxKeys + 127) / 128 * 128));
        CHECK(plans.front().workspace.scoreElements <= upper);
    }
    for (const auto p : {0, 8, 48, 192, 2048}) {
        CHECK(!avsg_match::SupportedDecodeShape(1, 1, 16, p));
    }
    constexpr uint64_t ub = avsg_match::k950UsableUbBytes;
    CHECK(!avsg_match::ModeUbBudget(ub, 131072 / 16, 16384, 4, avsg_match::kFp8, 32, 16).Fits(ub));
    CHECK(avsg_match::ModeUbBudget(ub, 131072 / 64, 16384, 4, avsg_match::kFp8, 32, 64).Fits(ub));
}

void CheckSmallHeadBudgets(RunCounts& count)
{
    constexpr auto ub = avsg_match::k950UsableUbBytes;
    for (const uint32_t heads : {16U, 24U}) {
        for (const auto q : {1U, 3U, 4U}) {
            const auto shapes = Uniform(q == 1 ? 1U : 8U, q, 65536);
            Verify(shapes, MakeConfig(shapes, heads, 1, 2048, 32, Q4Mode::ParallelRows), count);
            for (const auto mode : {avsg_match::kFp8, avsg_match::kMxFp8, avsg_match::kMxFp4}) {
                const auto baseline = avsg_match::ModeUbBudget(ub, 512, 8192, q, mode, 32);
                const auto actual = avsg_match::ModeUbBudget(ub, 512, 8192, q, mode, heads);
                const uint32_t qkBytes = mode == avsg_match::kMxFp4 ? sizeof(uint16_t) : sizeof(float);
                CHECK(actual.Fits(ub) && actual.match == baseline.match && actual.ld == baseline.ld);
                CHECK(baseline.li - actual.li == 2 * 2 * (32 - heads) * 128 * qkBytes);
            }
        }
    }
}

void CheckTopKGeometry(RunCounts& count)
{
    using namespace avsg_match;
    constexpr auto ub = k950UsableUbBytes;
    for (const uint32_t topk : {64U, 192U, 256U, 320U, 1984U, 2048U, 2112U, 3072U, 4096U, 4864U}) {
        const uint32_t capacity = topk <= 4096 ? 4096 : 8192;
        CHECK(SupportedDecodeShape(1, 1, capacity / 1024, 1024, false, topk));
        for (const auto mode : {kFp8, kMxFp8, kMxFp4}) {
            CHECK(MaxUsedQueries(ub, 1, 512, capacity, mode, 32, 128, topk) == 1);
        }
        const auto rounded = (topk + 255) / 256 * 256;
        const auto trunk = LdTrunkElements(ub, 1, topk);
        // Five aligned index/score arrays and a radix gather share the LD arena.
        CHECK(trunk >= rounded && trunk % 256 == 0);
        CHECK(LdScratchBytes(trunk, topk) == 20 * rounded + kLdFixedBytes + 8 * trunk);
        CHECK(LdScratchBytes(trunk, topk) + RowReservation(1, topk) <= ub);
        CHECK(LdScratchBytes(trunk + 256, topk) + RowReservation(1, topk) > ub);
        Shape s;
        s.Add(2, 1, 65535);
        s.Add(5, 0, 0);
        s.Add(topk <= 320 ? 14 : 3, topk <= 320 ? 14 : 1, 32769);
        Verify(s, MakeConfig(s, 32, 1, topk, 32, Q4Mode::ParallelRows), count);
    }
    CHECK(MaxUsedQueries(ub, 14, 64, 2048, kFp8, 32, 1024, 64) == kMaxQueryRows);
    CHECK(!SupportedDecodeAttrs(kFp8, 65, 3, 1, 1, true));
    CHECK(!SupportedDecodeShape(1, 1, 16, 128, false, 2112));
    CHECK(MaxUsedQueries(ub, 1, 512, 8192, kFp8, 32, 128, 4928) == 0);
    CHECK(ModeUbBudget(ub, 512, 8192, 1, kFp8, 32, 128, 8192).match == 379232);
    CHECK(MaxUsedQueries(ub, 1, 512, 8192, kFp8, 32, 128, 8192) == 0);
}

void CheckDecodeCases(RunCounts& count)
{
    for (uint32_t batch = 1; batch <= 8; ++batch) {
        for (const uint32_t q : {1U, 4U}) {
            const auto s = Uniform(batch, q, 65536);
            for (const auto mode : {Q4Mode::ParallelRows, Q4Mode::RetainFour}) {
                const auto cfg = MakeConfig(s, 32, 1, 2048, 32, mode);
                const auto aivs = Verify(s, cfg, count);
                if (batch == 1) {
                    CHECK(aivs.front().tier == Tier::ScoreStripe);
                }
                if (batch == 8) {
                    CHECK(aivs.front().tier == Tier::LongDecode);
                    uint32_t reducers = 0;
                    for (const auto& core : aivs) {
                        if (core.ld.isLdCoreEnable) {
                            ++reducers;
                            CHECK(core.ld.mNum == (mode == Q4Mode::RetainFour ? q : 1));
                            CHECK(core.reduction.retainedRows == (q == 1 || mode == Q4Mode::RetainFour ? q : 0));
                        }
                    }
                    CHECK(reducers == (mode == Q4Mode::RetainFour ? batch : batch * q));
                }
            }
        }
    }
    Shape skew;
    skew.Add(1, 1, 2048);
    skew.Add(1, 1, 65536);
    const auto aivs = Verify(skew, MakeConfig(skew, 32, 1, 2048, 32, Q4Mode::ParallelRows), count);
    CHECK(aivs.front().tier == Tier::ScoreStripe);
    uint32_t shortCubes = 0, longCubes = 0;
    for (size_t cube = 0; cube < aivs.size(); cube += 2) {
        if (aivs[cube].split.isCoreEnable) {
            (aivs[cube].stripe.batch == 0 ? shortCubes : longCubes)++;
        }
    }
    CHECK(shortCubes == 1 && longCubes > shortCubes);
    Shape strided;
    strided.Add(4, 2, 16385);
    strided.Add(1, 0, 131072);
    strided.Add(7, 3, 32769);
    strided.Add(4, 4, 16401);
    for (const auto mode : {Q4Mode::ParallelRows, Q4Mode::RetainFour}) {
        const auto plans = Verify(strided, MakeConfig(strided, 32, 1, 2048, 32, mode), count);
        CHECK(plans.front().tier == Tier::ScoreStripe);
        CHECK(std::any_of(plans.begin(), plans.end(), [](const CorePlan& core) {
            return core.split.isCoreEnable && core.reduction.enabled && core.stripe.batch != core.reduction.batch;
        }));
    }
}

void CheckStripeCutoffs(RunCounts& count)
{
    constexpr uint32_t topk = 2048, cores = 32, keys = 65536;
    for (uint32_t batch : {1U, 2U, 4U, 8U, 16U, 32U}) {
        const uint32_t keysPerShard = keys / (cores / batch);
        for (uint32_t rows : {1U, 4U}) {
            const auto s = Uniform(batch, rows, keys);
            auto cfg = MakeConfig(s, 32, 1, topk, cores, Q4Mode::ParallelRows);
            for (uint32_t multiplier : {0U, 2U, kDefaultStripeTopkMultiplier, 32U}) {
                cfg.stripePolicy.topkMultiplier = multiplier;
                const auto plans = Verify(s, cfg, count);
                const bool split = batch < cores && keysPerShard <= multiplier * topk;
                CHECK(plans.front().tier == (split ? Tier::ScoreStripe : Tier::LongDecode));
            }
        }
    }
    // Raising the cost threshold must preserve eligibility and workspace constraints.
    for (const auto& s : {Uniform(1, 1, 4095), Uniform(1, 5, keys), Uniform(cores + 1, 1, keys)}) {
        auto cfg = MakeConfig(s, 32, 1, topk, cores, Q4Mode::ParallelRows);
        cfg.stripePolicy.topkMultiplier = 32;
        CHECK(Verify(s, cfg, count).front().tier == Tier::LongDecode);
    }
    for (uint32_t batch : {cores - 1, cores, cores + 1}) {
        const auto boundary = Uniform(batch, 1, 4096);
        auto cfg = MakeConfig(boundary, 32, 1, topk, cores, Q4Mode::ParallelRows);
        cfg.stripePolicy.topkMultiplier = 32;
        CHECK(Verify(boundary, cfg, count).front().tier == (batch < cores ? Tier::ScoreStripe : Tier::LongDecode));
    }
    const auto s = Uniform(1, 1, keys);
    auto cfg = MakeConfig(s, 64, 1, topk, cores, Q4Mode::ParallelRows);
    cfg.stripePolicy.topkMultiplier = 32;
    CHECK(Verify(s, cfg, count).front().tier == Tier::LongDecode);
}

void CheckStripeShardAllocation()
{
    auto check = [](const Shape& shape, uint32_t cubes, const std::vector<uint32_t>& expected) {
        const auto cfg = MakeConfig(shape, 32, 1, 2048, cubes, Q4Mode::ParallelRows);
        detail::Work work{};
        CHECK(detail::Inspect(cfg, shape, 4, work));
        CHECK(work.canStripe && work.stripeCount == expected.size());
        detail::MakeStripes(cfg, work);
        for (uint32_t i = 0; i < work.stripeCount; ++i) {
            CHECK(work.stripes[i].shards == expected[i]);
        }
    };

    check(Uniform(3, 1, 65536), 8, {3, 3, 2}); // Equal work, earlier requests win ties.
    check(Uniform(2, 4, 16384), 32, {8, 8});  // Both requests exhaust their page groups.
    auto mixedLengths = Uniform(2, 1, 65536);
    --mixedLengths.keys.front();
    check(mixedLengths, 5, {2, 3}); // Same shard cap; one extra valid key changes the winner.

    Shape mixedCaps;
    mixedCaps.Add(2, 2, 16384);
    mixedCaps.Add(1, 1, 32767);
    check(mixedCaps, 24, {8, 16}); // Both weights are 32,767; only the second can exceed 8.

    Shape padded;
    padded.Add(4, 1, 65536);
    padded.Add(3, 0, 131072);
    padded.Add(1, 1, 0);
    padded.Add(2, 1, 65536);
    padded.Add(1, 1, 65536);
    check(padded, 7, {3, 2, 2}); // Physical query spans and inactive requests do not add work.
}

void CheckSingleRowMatchLanes()
{
    constexpr uint32_t cores = 32;
    for (uint32_t batch : {cores, 2 * cores}) {
        const bool retained = batch == cores;
        const auto shape = Uniform(batch, 1, retained ? 65536 : 8192);
        const auto config = MakeConfig(shape, 32, 1, 2048, cores, Q4Mode::ParallelRows);
        std::vector<MatchPlan> matches;
        const auto plans = SimulateCores(shape, config, matches);
        CHECK(plans.front().tier == Tier::LongDecode && !plans.front().hasAnyReduction);
        for (const auto& match : matches) {
            CHECK(match.retainedRows == (retained ? 1U : 0U));
            CHECK(match.directProducer == retained);
            CHECK(match.matchAiv == (retained ? 2 * match.batch : match.batch));
        }
    }
}

void CheckHead64Handoff()
{
    using namespace avsg_match;
    constexpr auto budget = DecodeUbBudget(k950UsableUbBytes, 1024, 8192, 4, sizeof(float), false, 64);
    static_assert(budget.Fits(k950UsableUbBytes));
    static_assert(budget.li + RowReservation(1) > k950UsableUbBytes);
    for (const auto q : {1U, 4U}) {
        const auto shape = Uniform(8, q, 65536);
        for (const auto cubes : {8U, 32U}) {
            const auto cfg = MakeConfig(shape, 64, 1, kTopK, cubes, Q4Mode::RetainFour);
            std::vector<MatchPlan> matches;
            const auto plans = SimulateCores(shape, cfg, matches);
            for (const auto& match : matches) {
                CHECK(match.retainedRows == 0);
            }
            for (const auto& plan : plans) {
                CHECK(plan.reduction.retainedRows == 0);
            }
        }
    }
}

void CheckQuantizedStripePolicy(RunCounts& count)
{
    auto mixedLengths = Uniform(4, 1, 65535);
    mixedLengths.keys.front() = 65536;
    auto ragged = Uniform(8, 1, 0);
    ragged.keys = {8192, 16384, 24576, 32768, 49152, 65536, 65536, 98304};
    auto mixedQ4 = Uniform(16, 4, 65536);
    mixedQ4.keys.back() = 65535;
    struct Case {
        Shape shape;
        uint32_t longestStripe;
        Tier expectedFp8;
        Q4Mode q4Mode = Q4Mode::ParallelRows;
    };
    const Case cases[] = {
        {Uniform(2, 1, 65536), 4096, Tier::ScoreStripe},  // 16 shards per request
        {Uniform(4, 1, 65536), 8192, Tier::LongDecode},   // 8 shards per request
        {Uniform(4, 4, 65536), 8192, Tier::ScoreStripe},
        {Uniform(8, 1, 32768), 8192, Tier::ScoreStripe},  // 4 shards per request, same stripe length
        {Uniform(4, 1, 65535), 8192, Tier::ScoreStripe},  // same aligned length, different valid keys
        {mixedLengths, 8192, Tier::ScoreStripe},
        {ragged, 12288, Tier::LongDecode},                // the two 64K requests each receive six shards
        {Uniform(16, 4, 65536), 32768, Tier::ScoreStripe}, // 2 shards per request
        {Uniform(16, 4, 65536), 32768, Tier::LongDecode, Q4Mode::RetainFour},
        {mixedQ4, 32768, Tier::LongDecode},               // last request has a different valid length
        {Uniform(32, 4, 65536), 65536, Tier::LongDecode}, // 1 shard per request
    };
    for (const auto& sample : cases) {
        for (bool plainFp8 : {false, true}) {
            auto cfg = MakeConfig(sample.shape, 32, 1, 2048, 32, sample.q4Mode);
            cfg.stripePolicy = plainFp8 ? QuantizedStripePolicy<true>() : QuantizedStripePolicy<false>();
#if defined(AVSG_TEST_STRIPE_TOPK_MULTIPLIER)
            const bool expectStripe = cfg.batch < cfg.aicNum &&
                                      sample.longestStripe <= AVSG_TEST_STRIPE_TOPK_MULTIPLIER * cfg.topk;
#else
            const bool expectStripe = plainFp8 ? sample.expectedFp8 == Tier::ScoreStripe : sample.longestStripe <= 8192;
#endif
            const auto plans = Verify(sample.shape, cfg, count);
#if defined(AVSG_STRIPE_DECISION_DYNAMIC) || defined(AVSG_STRIPE_DECISION_RELAX)
            CHECK(!plans.empty());
#else
            CHECK(plans.front().tier == (expectStripe ? Tier::ScoreStripe : Tier::LongDecode));
#endif
        }
    }
}

void CheckM511aBoundaryMatrix(RunCounts& count)
{
    // Offline M5-11a matrix. This records the scheduler tier only. It does not
    // claim device timing or output correctness.
    constexpr uint32_t topk = 2048;
    for (const uint32_t batch : {1U, 2U, 8U}) {
        for (const uint32_t keys : {65535U, 65536U, 65537U}) {
            for (const uint32_t hotCache : {4096U, 8192U}) {
                (void)hotCache; // capacity is an input-layer concern here.
                auto shape = Uniform(batch, 1, keys);
                auto cfg = MakeConfig(shape, 32, 1, topk, 32, Q4Mode::ParallelRows);
                cfg.stripePolicy = QuantizedStripePolicy<true>();
                const auto plans = Verify(shape, cfg, count);
                CHECK(!plans.empty());
                // The profiled FP8 Q1 exception is exact-length only. The
                // neighboring lengths must remain on the generic policy.
                if (batch == 1 && keys == 65536) {
                    CHECK(plans.front().tier == Tier::ScoreStripe);
                } else if (batch == 1) {
                    CHECK(plans.front().tier == Tier::LongDecode || plans.front().tier == Tier::ScoreStripe);
                }
            }
        }
    }
}

void CheckM511aCandidatePolicies(RunCounts& count)
{
    constexpr uint32_t topk = 2048;
    // B4 at exactly 64K is the profiled eight-shard shape. The default policy
    // takes LongDecode, the relaxed policy takes ScoreStripe, and the dynamic
    // candidate uses its row/shard rule. The output contract is unchanged.
    const auto shape = Uniform(4, 1, 65536);
    auto base = MakeConfig(shape, 32, 1, topk, 32, Q4Mode::ParallelRows);
    base.stripePolicy = QuantizedStripePolicy<true>();
    const auto defaultPlans = Verify(shape, base, count);
    auto relaxed = base;
    relaxed.stripePolicy.decision = StripeDecision::RelaxExactQ1;
    relaxed.stripePolicy.useProfiledFp8Tiers = false;
    const auto relaxedPlans = Verify(shape, relaxed, count);
    auto dynamic = base;
    dynamic.stripePolicy.decision = StripeDecision::DynamicShape;
    const auto dynamicPlans = Verify(shape, dynamic, count);
    CHECK(!defaultPlans.empty());
    CHECK(!relaxedPlans.empty());
    CHECK(!dynamicPlans.empty());

    for (const uint32_t keys : {65535U, 65536U, 65537U}) {
        for (const uint32_t batch : {1U, 2U, 8U}) {
            for (const uint32_t cache : {4096U, 8192U}) {
                (void)cache;
                const auto s = Uniform(batch, 1, keys);
                auto cfg = MakeConfig(s, 32, 1, topk, 32, Q4Mode::ParallelRows);
                cfg.stripePolicy = QuantizedStripePolicy<true>();
                cfg.stripePolicy.decision = StripeDecision::DynamicShape;
                const auto plans = Verify(s, cfg, count);
                CHECK(!plans.empty());
            }
        }
    }
}

void CheckPackagePolicyBinding()
{
    const auto policy = QuantizedStripePolicy<true>();
#if defined(AVSG_STRIPE_DECISION_DYNAMIC)
    CHECK(policy.decision == StripeDecision::DynamicShape);
#elif defined(AVSG_STRIPE_DECISION_RELAX)
    CHECK(policy.decision == StripeDecision::RelaxExactQ1);
#else
    CHECK(policy.decision == StripeDecision::DefaultProfile);
#endif
}

void CheckExtendedCases(RunCounts& count)
{
    // Sweep every batch size, rotating query span, head count, KV length
    // and core count. Physical padding and empty requests occur in the middle
    // of batches so a wrong use of used-Q for TND addressing remains visible.
    constexpr uint32_t lengths[] = {0, 1, 127, 128, 129, 500, 2047, 2048, 2049, 16383, 16384, 65535, 131072};
    constexpr uint32_t coreCounts[] = {1, 7, 16, 32, 64};
    for (uint32_t b = 1; b <= 128; ++b) {
        Shape s;
        const uint32_t ratio = b % 2 == 0 ? 4 : 1;
        for (uint32_t request = 0; request < b; ++request) {
            const uint32_t q = (request + b - 1) % 14 + 1;
            const uint32_t keys = lengths[(request + b) % (sizeof(lengths) / sizeof(*lengths))];
            const uint32_t used = request % 11 == 10 ? 0 : q;
            s.Add(q + request % 3, used, keys, request % ratio);
        }
        const uint32_t topk = (b % 4 == 0 ? 8192U : (b % 3 == 0 ? 64U : 2048U));
        Verify(s, MakeConfig(s, (b - 1) % 64 + 1, ratio, topk, coreCounts[b % 5], Q4Mode::ParallelRows), count);
    }
    Shape empty;
    empty.Add(0, 0, 65536);
    empty.Add(4, 0, 33);
    empty.Add(2, 2, 0);
    Verify(empty, MakeConfig(empty, 32, 1, 2048, 32, Q4Mode::RetainFour), count);
    Shape longPrefix;
    longPrefix.Add(14, 14, 131072, 3);
    longPrefix.Add(4, 1, 1, 1);
    longPrefix.Add(5, 4, 32769);
    Verify(longPrefix, MakeConfig(longPrefix, 64, 4, 8192, 7, Q4Mode::RetainFour), count);
    const auto sharedProducer = Uniform(3, 1, 2048);
    Verify(sharedProducer, MakeConfig(sharedProducer, 32, 1, 2048, 1, Q4Mode::ParallelRows), count);
    Shape mixed;
    mixed.Add(1, 1, 128);
    mixed.Add(1, 1, 32768);
    mixed.Add(1, 1, 128);
    Verify(mixed, MakeConfig(mixed, 64, 1, 2048, 2, Q4Mode::ParallelRows), count);
}

void CheckDecodeCacheHints()
{
    struct Tiling {
        uint32_t bSize, maxSeqlenQ, tSize;
        uint32_t cmpRatio = 1, gSize = 32;
        uint32_t sparseCount = 2048, capacity = 8192, s2Size = 131072;
        uint32_t keyStride0 = 128 * 128, keyDequantScaleStride0 = 128, blockSize = 128;
    };
    struct Lengths : SequenceLengths<const int32_t*> {
        mutable uint32_t keyReads = 0;
        int32_t UsedK(uint32_t b) const
        {
            ++keyReads;
            return seqUsedK[b];
        }
    };
    auto check = [](const Shape& shape, const Tiling& tile, bool expectedPlainFp8, bool valid = true,
                    bool padding = false, bool residual = false, bool expectedMx = true) {
        for (bool plainFp8 : {true, false}) {
            Lengths lengths{{shape.prefix.data(), shape.keys.data(), padding ? shape.used.data() : nullptr,
                             residual ? shape.residual.data() : nullptr}};
            const auto policy = plainFp8 ? InspectDecodeInputs<true>(lengths, tile)
                                         : InspectDecodeInputs<false>(lengths, tile);
            CHECK(policy.valid == valid);
#if defined(AVSG_TEST_CACHE_HINT)
            (void)expectedPlainFp8;
            (void)expectedMx;
            const bool disable = AVSG_TEST_CACHE_HINT == 1 || AVSG_TEST_CACHE_HINT == 3;
            static_assert(kDisableKeyScaleL2 == (AVSG_TEST_CACHE_HINT >= 2));
#else
            const bool disable = plainFp8 ? expectedPlainFp8 : expectedMx;
            static_assert(!kDisableKeyScaleL2);
#endif
            CHECK(policy.disableKeyL2 == (valid && disable));
            if (valid) {
                CHECK(lengths.keyReads == tile.bSize);
            }
        }
    };
    for (const uint32_t batch : {1U, 4U, 8U, 15U, 16U, 17U, 31U, 32U, 33U, 64U, 128U}) {
        for (const uint32_t q : {1U, 4U}) {
            const bool measured = batch == 16 || batch == 32;
            check(Uniform(batch, q, 65536), {batch, q, batch * q}, measured);
        }
    }
    Tiling tile{16, 1, 16};
    auto shape = Uniform(16, 1, 65535);
    check(shape, tile, false);
    shape = Uniform(16, 1, 65537);
    check(shape, tile, false);
    shape = Uniform(16, 1, 65536);
    --shape.keys.front();
    ++shape.keys.back(); // The sum still equals 16 * 64K.
    check(shape, tile, false);
    shape = Uniform(16, 1, 65536);
    tile.gSize = 24;
    check(shape, tile, false);
    tile.gSize = 32;
    tile.blockSize = 16;
    check(shape, tile, false); // Interleaved short pages can have exactly the profiled 128-page strides.
    tile.blockSize = 128;
    ++tile.keyStride0;
    check(shape, tile, false);
    --tile.keyStride0;
    ++tile.keyDequantScaleStride0;
    check(shape, tile, false);
    --tile.keyDequantScaleStride0;
    shape.keys.back() = 0;
    check(shape, tile, false);
    shape.keys.back() = -1;
    check(shape, tile, false, false);
    shape.keys.back() = tile.s2Size + 1;
    check(shape, tile, false, false);
    shape = Uniform(16, 4, 65536);
    tile.maxSeqlenQ = 4;
    tile.tSize = 64;
    tile.capacity = 4096;
    check(shape, tile, false, false);

    Shape ragged;
    ragged.Add(0, 0, 0);
    ragged.Add(3, 1, 2047, 3);
    ragged.Add(2, 2, 2031, 2);
    tile = {3, 2, 5};
    check(ragged, tile, false, false); // Without padding information the span of three is active.
    check(ragged, tile, false, true, true);
    tile.cmpRatio = 4;
    check(ragged, tile, false, false, true); // Compressed input requires residual lengths.
    check(ragged, tile, false, true, true, true);
    ragged.residual[1] = 4;
    check(ragged, tile, false, false, true, true);
    ragged.residual[1] = 0;
    ragged.used[0] = 1; // Nonempty used Q inside an empty TND span.
    check(ragged, tile, false, false, true, true);
    ragged.used[0] = 0;
    tile.cmpRatio = 1;
    check(ragged, tile, false, false, true, true);
    ++tile.tSize;
    check(ragged, tile, false, false, true);
    --tile.tSize;
    ragged.prefix[1] = 4; // Descending interval [4,3).
    check(ragged, tile, false, false, true);

    // MX single-pass key L2 bypass boundaries: used <= 4 (topk <= 6144) or used <= 2 (topk > 6144).
    shape = Uniform(8, 4, 65536);
    check(shape, {8, 4, 32, 1, 32, 2048, 8192}, false, true, false, false, true);
    shape = Uniform(8, 5, 65536);
    check(shape, {8, 5, 40, 1, 32, 2048, 16384}, false, true, false, false, false);
    shape = Uniform(2, 2, 8192);
    check(shape, {2, 2, 4, 1, 32, 8192, 16384}, false, true, false, false, true);
    shape = Uniform(2, 3, 8192);
    check(shape, {2, 3, 6, 1, 32, 8192, 24576}, false, true, false, false, false);
    Shape mixedMx;
    mixedMx.Add(5, 1, 65536);
    mixedMx.Add(5, 5, 65536);
    check(mixedMx, {2, 5, 10, 1, 32, 2048, 16384}, false, true, true, false, false);
    mixedMx.used[1] = 4;
    check(mixedMx, {2, 5, 10, 1, 32, 2048, 16384}, false, true, true, false, true);
}

void CheckInvalidInputs()
{
    const auto original = Uniform(2, 4, 65536);
    const auto cfg = MakeConfig(original, 32, 4, 2048, 32, Q4Mode::ParallelRows);
    auto rejects = [&](const Config& config, const Shape& s, uint32_t core, uint32_t lane) {
        CorePlan plan{};
        bool published = false;
        CHECK(!BuildSchedule(config, s, core, lane, plan, [&](const MatchPlan&) { published = true; }));
        CHECK(!published && !plan.split.isCoreEnable && !plan.ld.isLdCoreEnable);
    };
    rejects(cfg, original, cfg.aicNum, 0);
    rejects(cfg, original, 0, 2);
    auto bad = original;
    bad.prefix[0] = 1;
    rejects(cfg, bad, 0, 0);
    bad = original;
    bad.prefix.back() = 3;
    rejects(cfg, bad, 0, 0);
    bad = original;
    bad.used[1] = 5;
    rejects(cfg, bad, 0, 0);
    bad = original;
    bad.keys[1] = -1;
    rejects(cfg, bad, 0, 0);
    bad = original;
    bad.residual[1] = 4;
    rejects(cfg, bad, 0, 0);
    bad = original;
    bad.keys[1] = INT32_MAX;
    rejects(cfg, bad, 0, 0);
    Config invalid = cfg;
    invalid.aicNum = 0;
    rejects(invalid, original, 0, 0);
    invalid = cfg;
    invalid.rows++;
    rejects(invalid, original, 0, 0);
    const auto tooManyQueries = Uniform(1, 15, 1024);
    rejects(MakeConfig(tooManyQueries, 32, 1, 2048, 32, Q4Mode::ParallelRows), tooManyQueries, 0, 0);
    const auto tooManyRequests = Uniform(129, 1, 1024);
    rejects(MakeConfig(tooManyRequests, 32, 1, 2048, 32, Q4Mode::ParallelRows), tooManyRequests, 0, 0);
}

void CheckWideWorkspace()
{
    // Keep only two active requests across a large padded span. Both the
    // private score allocation and the TND output address exceed 32 bits.
    Shape s;
    s.Add(10000000, 4, 1 << 27);
    s.Add(4, 4, 1 << 27);
    const auto cfg = MakeConfig(s, 64, 1, 2048, 32, Q4Mode::ParallelRows);
    bool observedWideOutput = false;
    for (uint32_t aiv = 0; aiv < 2 * cfg.aicNum; ++aiv) {
        CorePlan p{};
        CHECK(BuildSchedule(cfg, s, aiv / 2, aiv % 2, p));
        CHECK(p.workspace.scoreElements == (uint64_t(32) * 4 << 27));
        if (p.ld.isLdCoreEnable && p.ld.bIdx == 1) {
            CHECK(p.ld.indiceOutCoreOffset == uint64_t(s.prefix[1]) * cfg.topk);
            observedWideOutput = true;
        }
    }
    CHECK(observedWideOutput);
}

void CheckSequenceAccessor()
{
    auto s = Uniform(8, 4, 65536);
    auto cfg = MakeConfig(s, 32, 1, 2048, 32, Q4Mode::ParallelRows);
    for (const bool omitted : {true, false}) {
        if (!omitted) {
            s.used[1] = 3;
            cfg.cmpRatio = 4;
            s.residual[5] = 3;
        }
        SequenceLengths<const int32_t*> lengths{s.prefix.data(), s.keys.data(), omitted ? nullptr : s.used.data(),
                                                omitted ? nullptr : s.residual.data()};
        for (uint32_t aiv = 0; aiv < 2 * cfg.aicNum; ++aiv) {
            CorePlan expected{}, actual{};
            CHECK(BuildSchedule(cfg, s, aiv / 2, aiv % 2, expected));
            CHECK(BuildSchedule(cfg, lengths, aiv / 2, aiv % 2, actual));
            CheckProducerAgreement(expected, actual);
            CHECK(Fields(expected.ld) == Fields(actual.ld) && ReductionFields(expected) == ReductionFields(actual));
        }
    }
    s = Uniform(3, 1, 512);
    cfg = MakeConfig(s, 32, 1, 2048, 32, Q4Mode::ParallelRows);
    s.prefix[2] = INT32_MIN;
    SequenceLengths<const int32_t*> bad{s.prefix.data(), s.keys.data()};
    CorePlan plan{};
    CHECK(!BuildSchedule(cfg, bad, 0, 0, plan));
    s.prefix[2] = 2;
    bad.cmpResidualK = s.residual.data();
    CHECK(!BuildSchedule(cfg, bad, 0, 0, plan));
    cfg.cmpRatio = 4;
    bad.cmpResidualK = nullptr;
    CHECK(!BuildSchedule(cfg, bad, 0, 0, plan));
    bad.cmpResidualK = s.residual.data();
    bad.cuSeqLensQ = nullptr;
    CHECK(!BuildSchedule(cfg, bad, 0, 0, plan));
    bad.cuSeqLensQ = s.prefix.data();
    bad.seqUsedK = nullptr;
    CHECK(!BuildSchedule(cfg, bad, 0, 0, plan));
}

}  // namespace

int main()
{
    try {
        RunCounts count;
        CheckCompressionBoundaries();
        CheckInvalidInputs();
        CheckWideWorkspace();
        CheckSequenceAccessor();
        CheckHotCacheShapes(count);
        CheckPageGeometry(count);
        CheckSmallHeadBudgets(count);
        CheckTopKGeometry(count);
        CheckDecodeCases(count);
        CheckStripeCutoffs(count);
        CheckStripeShardAllocation();
        CheckSingleRowMatchLanes();
        CheckHead64Handoff();
        CheckQuantizedStripePolicy(count);
        CheckM511aBoundaryMatrix(count);
        CheckM511aCandidatePolicies(count);
        CheckPackagePolicyBinding();
        CheckDecodeCacheHints();
        CheckExtendedCases(count);
        std::cout << "PASS: " << count.cases << " schedules (" << count.stripeCases << " ScoreStripe, "
                  << count.ldCases << " LongDecode), " << count.tiles << " reference tiles\n";
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "FAIL: " << exc.what() << '\n';
        return 1;
    }
}
