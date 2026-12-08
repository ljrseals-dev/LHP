#include "bg/plan.hpp"
#include <cstdio>
#include <filesystem>
#include <set>
#include <string>

static int fails = 0, checks = 0;
#define CHECK(c) do { ++checks; if (!(c)) { ++fails; std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); } } while (0)

static bg::PlanRequest base() {
    bg::PlanRequest r;
    r.space = {{"a", {"1", "2", "3"}}, {"b", {"x", "y"}}};
    r.objective = "lhp_val_loss_tiny";
    r.max_cost_usd = 1000.0;
    return r;
}

int main() {
    using bg::Refusal;
    // Counting and overflow saturation
    CHECK(bg::count_combinations({}) == 0);
    CHECK(bg::count_combinations({{"a", {}}}) == 0);
    CHECK(bg::count_combinations(base().space) == 6);
    bg::Space huge;
    for (int i = 0; i < 40; ++i) huge.push_back({"ax" + std::to_string(i), {"0", "1", "2"}});
    CHECK(bg::count_combinations(huge) == bg::MAX_COMBINATIONS + 1);

    // Enumeration is complete and unique
    std::set<std::string> seen;
    for (std::uint64_t i = 0; i < 6; ++i) {
        auto c = bg::combination_at(base().space, i);
        seen.insert(c[0] + c[1]);
    }
    CHECK(seen.size() == 6);
    CHECK(bg::combination_at(base().space, 0)[1] == "x");
    CHECK(bg::combination_at(base().space, 1)[1] == "y");

    // Shards cover everything exactly once
    for (int nodes : {1, 3, 7, 64}) {
        std::uint64_t next = 0;
        for (int k = 0; k < nodes; ++k) {
            auto [b, e] = bg::shard_range(1000, k, nodes);
            CHECK(b == next); next = e;
        }
        CHECK(next == 1000);
    }

    // Happy path
    auto ok = bg::plan(base());
    CHECK(ok.ok());
    CHECK(ok.plan_id->rfind("bg-", 0) == 0);
    CHECK(ok.combination_count == 6);

    // Uniform refusals: every one has no plan_id
    auto expect = [&](bg::PlanRequest r, Refusal why) {
        auto res = bg::plan(r);
        CHECK(res.refusal == why);
        CHECK(!res.plan_id.has_value());
    };
    { auto r = base(); r.nodes = 0;  expect(r, Refusal::NodesOutOfRange); }
    { auto r = base(); r.nodes = 65; expect(r, Refusal::NodesOutOfRange); }
    { auto r = base(); r.objective = "__import__('os')"; expect(r, Refusal::UnknownObjective); }
    { auto r = base(); r.chip = "tpu9"; expect(r, Refusal::UnknownChip); }
    { auto r = base(); r.max_cost_usd = -1; expect(r, Refusal::BadCeiling); }
    { auto r = base(); r.space = {}; expect(r, Refusal::EmptySpace); }
    { auto r = base(); r.space = huge; expect(r, Refusal::TooManyCombinations); }

    // Ceiling boundary: exactly at ceiling passes, a cent over refuses
    {
        auto r = base(); r.chip = "h100";
        double cost = 6 * 0.05 * 3.00;
        r.max_cost_usd = cost;        CHECK(bg::plan(r).ok());
        r.max_cost_usd = cost - 0.01; expect(r, Refusal::CostCeilingExceeded);
    }
    // Nodes change wall time, not total cost
    {
        auto r1 = base(); auto r8 = base(); r8.nodes = 8;
        auto a = bg::plan(r1), b = bg::plan(r8);
        CHECK(a.estimated_cost_usd == b.estimated_cost_usd);
        CHECK(b.estimated_wall_hours * 8 == a.estimated_wall_hours);
    }

    // Plan store with TTL
    const std::string dir = "build/test_plans";
    std::filesystem::remove_all(dir);
    auto req = base(); auto res = bg::plan(req);
    CHECK(bg::save_plan(dir, req, res));
    CHECK(bg::plan_exists(dir, *res.plan_id));
    CHECK(!bg::plan_exists(dir, "../etc/passwd"));
    CHECK(bg::purge_expired_plans(dir) == 0);
    auto res2 = bg::plan(req);
    CHECK(bg::save_plan(dir, req, res2, -1));  // already expired
    CHECK(bg::purge_expired_plans(dir) == 1);
    CHECK(!bg::plan_exists(dir, *res2.plan_id));
    std::filesystem::remove_all(dir);

    std::printf("%d/%d checks passed\n", checks - fails, checks);
    return fails == 0 ? 0 : 1;
}
