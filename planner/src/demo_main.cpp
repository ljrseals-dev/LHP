#include "bg/plan.hpp"
#include <cstdio>

int main() {
    bg::PlanRequest req;
    req.space = {
        {"stack_c_hier", {"1,4,8", "1,8,16"}},
        {"prior_weight", {"0.2", "0.33"}},
        {"fusion_scale", {"0.05", "0.1", "0.2"}},
        {"lr", {"1e-4", "3e-4"}},
    };
    req.objective = "lhp_val_loss";
    req.chip = "h100";
    req.nodes = 4;

    for (double ceiling : {20.0, 100.0}) {
        req.max_cost_usd = ceiling;
        auto r = bg::plan(req);
        std::printf("ceiling $%.2f -> %s | combos %llu | est $%.2f | wall %.1f h | plan %s\n",
                    ceiling, r.ok() ? "PLAN" : bg::to_string(r.refusal),
                    static_cast<unsigned long long>(r.combination_count),
                    r.estimated_cost_usd, r.estimated_wall_hours,
                    r.plan_id ? r.plan_id->c_str() : "(none)");
    }
    return 0;
}
