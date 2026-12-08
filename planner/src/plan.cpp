#include "bg/plan.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>

namespace bg {
namespace fs = std::filesystem;

const char* to_string(Refusal r) noexcept {
    switch (r) {
        case Refusal::None: return "none";
        case Refusal::EmptySpace: return "empty_space";
        case Refusal::TooManyCombinations: return "too_many_combinations";
        case Refusal::NodesOutOfRange: return "nodes_out_of_range";
        case Refusal::UnknownObjective: return "unknown_objective";
        case Refusal::UnknownChip: return "unknown_chip";
        case Refusal::BadCeiling: return "bad_ceiling";
        case Refusal::CostCeilingExceeded: return "cost_ceiling_exceeded";
    }
    return "unknown";
}

const std::vector<Objective>& objective_registry() {
    // GPU-hours per combination: placeholders, calibrate from a real run.
    static const std::vector<Objective> reg = {
        {"lhp_val_loss", 0.5},       // one short LHP training run
        {"lhp_val_loss_tiny", 0.05}, // plumbing-scale run
    };
    return reg;
}

std::optional<double> chip_rate_usd_per_hour(const std::string& chip) {
    // Placeholder on-demand rates. Replace with your provider's current prices.
    if (chip == "h100") return 3.00;
    if (chip == "a100") return 1.80;
    if (chip == "l40s") return 1.00;
    if (chip == "cpu")  return 0.10;
    return std::nullopt;
}

std::uint64_t count_combinations(const Space& space) noexcept {
    if (space.empty()) return 0;
    std::uint64_t total = 1;
    for (const auto& [name, values] : space) {
        (void)name;
        if (values.empty()) return 0;
        const std::uint64_t n = values.size();
        if (total > MAX_COMBINATIONS / n) return MAX_COMBINATIONS + 1; // saturate
        total *= n;
    }
    return total;
}

std::vector<std::string> combination_at(const Space& space, std::uint64_t index) {
    const std::uint64_t total = count_combinations(space);
    if (total == 0 || total > MAX_COMBINATIONS || index >= total)
        throw std::out_of_range("combination index out of range");
    std::vector<std::string> out(space.size());
    for (std::size_t i = space.size(); i-- > 0;) {
        const auto& vals = space[i].second;
        out[i] = vals[index % vals.size()];
        index /= vals.size();
    }
    return out;
}

std::pair<std::uint64_t, std::uint64_t> shard_range(std::uint64_t total, int node, int nodes) {
    if (nodes < 1 || node < 0 || node >= nodes) throw std::out_of_range("bad shard");
    const std::uint64_t n = static_cast<std::uint64_t>(nodes);
    const std::uint64_t k = static_cast<std::uint64_t>(node);
    const std::uint64_t base = total / n, extra = total % n;
    const std::uint64_t begin = k * base + (k < extra ? k : extra);
    return {begin, begin + base + (k < extra ? 1 : 0)};
}

static std::string new_plan_id() {
    std::random_device rd;
    std::uniform_int_distribution<unsigned> d(0, 15);
    static const char* hex = "0123456789abcdef";
    std::string id = "bg-";
    for (int i = 0; i < 16; ++i) id += hex[d(rd)];
    return id;
}

PlanResult plan(const PlanRequest& req) {
    PlanResult r;
    auto refuse = [&](Refusal why) { r.refusal = why; r.plan_id.reset(); return r; };

    if (req.nodes < 1 || req.nodes > MAX_NODES) return refuse(Refusal::NodesOutOfRange);
    if (!std::isfinite(req.max_cost_usd) || req.max_cost_usd < 0) return refuse(Refusal::BadCeiling);

    const Objective* obj = nullptr;
    for (const auto& o : objective_registry())
        if (o.name == req.objective) obj = &o;
    if (!obj) return refuse(Refusal::UnknownObjective);

    const auto rate = chip_rate_usd_per_hour(req.chip);
    if (!rate) return refuse(Refusal::UnknownChip);

    const std::uint64_t n = count_combinations(req.space);
    if (n == 0) return refuse(Refusal::EmptySpace);
    if (n > MAX_COMBINATIONS) return refuse(Refusal::TooManyCombinations);
    r.combination_count = n;

    const double gpu_hours = static_cast<double>(n) * obj->gpu_hours_per_combination;
    r.estimated_cost_usd = gpu_hours * *rate;           // nodes don't change total cost
    r.estimated_wall_hours = gpu_hours / req.nodes;      // only wall-clock time

    // Refusal rule: even a cent over the ceiling means no plan_id.
    if (r.estimated_cost_usd > req.max_cost_usd) return refuse(Refusal::CostCeilingExceeded);

    r.plan_id = new_plan_id();
    return r;
}

static std::int64_t now_s() {
    using namespace std::chrono;
    return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

bool save_plan(const std::string& dir, const PlanRequest& req, const PlanResult& res,
               std::int64_t ttl_seconds) {
    if (!res.ok()) return false;
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) return false;
    std::ofstream f(fs::path(dir) / (*res.plan_id + ".plan"), std::ios::trunc);
    if (!f) return false;
    f << "expires " << now_s() + ttl_seconds << "\n"
      << "objective " << req.objective << "\n"
      << "chip " << req.chip << "\n"
      << "nodes " << req.nodes << "\n"
      << "combinations " << res.combination_count << "\n"
      << "cost_usd " << res.estimated_cost_usd << "\n"
      << "ceiling_usd " << req.max_cost_usd << "\n";
    for (const auto& [name, vals] : req.space) {
        f << "axis " << name;
        for (const auto& v : vals) f << ' ' << v;
        f << "\n";
    }
    return static_cast<bool>(f);
}

bool plan_exists(const std::string& dir, const std::string& plan_id) {
    if (plan_id.rfind("bg-", 0) != 0 || plan_id.find('/') != std::string::npos
        || plan_id.find('.') != std::string::npos) return false;  // no path tricks
    return fs::exists(fs::path(dir) / (plan_id + ".plan"));
}

int purge_expired_plans(const std::string& dir) {
    int removed = 0;
    std::error_code ec;
    if (!fs::exists(dir, ec)) return 0;
    const auto t = now_s();
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (e.path().extension() != ".plan") continue;
        std::ifstream f(e.path());
        std::string key; std::int64_t exp = 0;
        if (!(f >> key >> exp) || key != "expires" || exp <= t) {
            f.close();
            if (fs::remove(e.path(), ec)) ++removed;
        }
    }
    return removed;
}

} // namespace bg
