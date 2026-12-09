#pragma once

#include "splendor/json.hpp"
#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

namespace cppsml {

// Model-free rule policies (docs/specs/rule-policy.md), from the acting seat's view only. Each
// alternative is one contract; `validate_rule_policy` owns value ranges. Changing any law
// constant requires a new identifier.

// `sml-uniform-random-policy-v2`
struct UniformRandomPolicy {
    bool operator==(const UniformRandomPolicy&) const = default;
};

// `teacher-engine-builder-topk-minimax-v2`: engine-builder prior + top-k minimax over 2-3
// turns; the only policy supplying supervised targets.
struct TeacherConfig {
    std::uint32_t max_depth_plies{3};
    std::uint32_t root_top_k{4};
    std::uint32_t opponent_top_k{4};
    std::uint32_t self_continuation_top_k{4};
    double depth2_opponent_scale{1.0};
    double depth3_self_weight{0.5};
    double prior_probability_floor{1e-12};
    double output_temperature{1.0};
    bool operator==(const TeacherConfig&) const = default;
};

// `sml-point-rush-policy-v2`
struct PointRushConfig {
    double output_temperature{1.0};
    bool operator==(const PointRushConfig&) const = default;
};

// `sml-reserve-anchor-policy-v2`
struct ReserveAnchorConfig {
    double output_temperature{1.0};
    bool operator==(const ReserveAnchorConfig&) const = default;
};

// Selects which opportunities the denial policy denies; progression rules are shared.
enum class DenialOpponentProfile : std::uint8_t {
    EngineBuilder,
    ReserveAnchor,  // reserved cards' colors and gold
    PointRush,
};

// `sml-opponent-denial-policy-v2`
struct OpponentDenialConfig {
    DenialOpponentProfile opponent_profile{DenialOpponentProfile::EngineBuilder};
    double output_temperature{1.0};
    bool operator==(const OpponentDenialConfig&) const = default;
};

using RulePolicy = std::variant<
    UniformRandomPolicy, TeacherConfig, PointRushConfig, ReserveAnchorConfig,
    OpponentDenialConfig>;

ValidationResult validate_rule_policy(const RulePolicy& policy);

// Closed resolved JSON object of the contract; `rule_policy_json` is canonical.
RulePolicy parse_rule_policy(const splendor::Json& raw);
splendor::Json rule_policy_json(const RulePolicy& policy);

// Law over the MAIN/CLEANUP `choices` of `view`'s own actor: finite non-negative float32 per
// choice, sum 1 within 1e-6 (float64). Only uniform puts mass on blind reservations. Two-seat
// games and own-seat views only.
std::vector<float> rule_policy_law(
    const RulePolicy& policy,
    const PlayerView& view,
    std::uint32_t max_game_plies,
    const Catalog& catalog,
    std::span<const TurnChoice> choices);

// Pre-validated `policy` over an engine-produced own-seat `view` and its legal `choices`.
std::vector<float> produced_rule_policy_law(
    const RulePolicy& policy,
    const PlayerView& view,
    std::uint32_t max_game_plies,
    const Catalog& catalog,
    std::span<const TurnChoice> choices);

// Draws via the decision's `teacher-selection` event; all rule-policy choices use this.
std::size_t sample_rule_choice(std::span<const float> law, std::uint64_t decision_seed);

// Same event, equal weights (not a float32 law).
std::size_t sample_uniform_choice(std::size_t choice_count, std::uint64_t decision_seed);

std::size_t select_rule_choice(
    const RulePolicy& policy,
    const PlayerView& view,
    std::uint32_t max_game_plies,
    const Catalog& catalog,
    std::span<const TurnChoice> choices,
    std::uint64_t decision_seed);

}  // namespace cppsml
