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

// The model-free rule policies (docs/specs/rule-policy.md): native laws over a decision's
// legal choices, read from the acting seat's view and native game semantics alone. Each
// alternative of `RulePolicy` is one contract and holds exactly that contract's resolved
// configuration; `validate_rule_policy` owns the value ranges. Every constant inside a law
// belongs to its contract: a distribution change requires a new identifier.

// `sml-uniform-random-policy-v2`: uniform over every legal choice.
struct UniformRandomPolicy {
    bool operator==(const UniformRandomPolicy&) const = default;
};

// `teacher-engine-builder-topk-minimax-v2`: an engine-builder prior over a MAIN decision,
// refined by a top-k minimax over the next `max_depth_plies` turns (two or three) whose
// leaves a handwritten value scores; a CLEANUP decision by the leaf value of the turn it
// completes. The only rule policy that supplies supervised targets.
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

// `sml-point-rush-policy-v2`: efficient scoring purchases.
struct PointRushConfig {
    double output_temperature{1.0};
    bool operator==(const PointRushConfig&) const = default;
};

// `sml-reserve-anchor-policy-v2`: reserved cards as committed purchases.
struct ReserveAnchorConfig {
    double output_temperature{1.0};
    bool operator==(const ReserveAnchorConfig&) const = default;
};

// The opponent style the denial policy plays against. The profile selects which public
// opportunities it values denying; its own progression rules are shared across profiles.
enum class DenialOpponentProfile : std::uint8_t {
    EngineBuilder,  // denies cheap bonus cards and noble enablers
    ReserveAnchor,  // denies the colors and gold the opponent's reserved cards need
    PointRush,      // denies efficient scoring purchases
};

// `sml-opponent-denial-policy-v2`: its own progression plus denying the profile's
// opportunities.
struct OpponentDenialConfig {
    DenialOpponentProfile opponent_profile{DenialOpponentProfile::EngineBuilder};
    double output_temperature{1.0};
    bool operator==(const OpponentDenialConfig&) const = default;
};

using RulePolicy = std::variant<
    UniformRandomPolicy, TeacherConfig, PointRushConfig, ReserveAnchorConfig,
    OpponentDenialConfig>;

// The contract identifier of the policy's alternative.
std::string_view rule_policy_contract(const RulePolicy& policy) noexcept;

ValidationResult validate_rule_policy(const RulePolicy& policy);

// The resolved JSON form of a rule policy (`parse_search_config`'s convention): the closed
// object of its contract. `rule_policy_json` writes the canonical form.
RulePolicy parse_rule_policy(const splendor::Json& raw);
splendor::Json rule_policy_json(const RulePolicy& policy);

// The policy's law over `choices`, the legal choices of the MAIN or CLEANUP decision `view`
// presents to its own actor, in choice order: one finite non-negative float32 per choice,
// summing to one within 1e-6 accumulated in float64. Only the uniform policy gives a blind
// reservation mass. Every policy here plays two-seat games; the policy, a view of another
// seat's decision or a game of another seat count is rejected.
std::vector<float> rule_policy_law(
    const RulePolicy& policy,
    const PlayerView& view,
    std::uint32_t max_game_plies,
    const Catalog& catalog,
    std::span<const TurnChoice> choices);

// The choice index drawn from `law` (aligned with a decision's choices) by the decision's
// `teacher-selection` event: every rule-policy choice, supervised teacher choices included,
// samples through this one law.
std::size_t sample_rule_choice(std::span<const float> law, std::uint64_t decision_seed);

// The uniform policy's choice among `choice_count` choices, by the same event: equal
// weights, not a float32 law.
std::size_t sample_uniform_choice(std::size_t choice_count, std::uint64_t decision_seed);

// The policy's choice at a decision (arguments as `rule_policy_law`).
std::size_t select_rule_choice(
    const RulePolicy& policy,
    const PlayerView& view,
    std::uint32_t max_game_plies,
    const Catalog& catalog,
    std::span<const TurnChoice> choices,
    std::uint64_t decision_seed);

}  // namespace cppsml
