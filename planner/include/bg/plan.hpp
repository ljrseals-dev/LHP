// brute_genius_plan core: pure planning, never launches or spends.
#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace bg {

inline constexpr int MAX_NODES = 64;
inline constexpr std::uint64_t MAX_COMBINATIONS = 1'000'000'000ULL;

// Ordered axes: name -> discrete values (kept as strings; never evaluated).
using Space = std::vector<std::pair<std::string, std::vector<std::string>>>;

enum class Refusal {
    None,
    EmptySpace,
    TooManyCombinations,
    NodesOutOfRange,
    UnknownObjective,
    UnknownChip,
    BadCeiling,
    CostCeilingExceeded,
};

const char* to_string(Refusal r) noexcept;

struct PlanRequest {
    Space space;
    std::string objective;
    double max_cost_usd = 0.0;
    std::string chip = "h100";
    int nodes = 1;
};

struct PlanResult {
    Refusal refusal = Refusal::None;
    std::optional<std::string> plan_id;  // set only when refusal == None
    std::uint64_t combination_count = 0; // 0 if not countable
    double estimated_cost_usd = 0.0;
    double estimated_wall_hours = 0.0;
    bool ok() const noexcept { return refusal == Refusal::None && plan_id.has_value(); }
};

struct Objective {
    std::string name;
    double gpu_hours_per_combination; // full training run for LHP objectives
};

// Fixed registry. Callers pick by name; no caller code is ever executed.
const std::vector<Objective>& objective_registry();
std::optional<double> chip_rate_usd_per_hour(const std::string& chip);

// Saturating count; returns MAX_COMBINATIONS + 1 on overflow past the cap.
std::uint64_t count_combinations(const Space& space) noexcept;

// i-th combination in row-major order (last axis varies fastest).
std::vector<std::string> combination_at(const Space& space, std::uint64_t index);

// Contiguous, non-overlapping shard [begin, end) for node k of n.
std::pair<std::uint64_t, std::uint64_t> shard_range(std::uint64_t total, int node, int nodes);

PlanResult plan(const PlanRequest& req);

// Local plan store, removed after ttl_seconds. No content or identifiers logged.
bool save_plan(const std::string& dir, const PlanRequest& req, const PlanResult& res,
               std::int64_t ttl_seconds = 24 * 3600);
bool plan_exists(const std::string& dir, const std::string& plan_id);
int purge_expired_plans(const std::string& dir);

} // namespace bg
