#include "cppsml/rule/rule_policy.hpp"

#include "rule_internal.hpp"

#include "splendor/seed.hpp"
#include "cppsml/common/categorical.hpp"
#include "cppsml/common/contracts.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace cppsml {
namespace {

using internal::invalid;

ValidationResult validate_temperature(const double temperature) {
    if (!std::isfinite(temperature) || temperature <= 0.0) {
        return invalid("output_temperature must be finite and positive");
    }
    return ValidationResult{true, {}};
}

ValidationResult validate(const UniformRandomPolicy&) { return ValidationResult{true, {}}; }

ValidationResult validate(const TeacherConfig& config) {
    if (config.max_depth_plies != 2 && config.max_depth_plies != 3) {
        return invalid("max_depth_plies must be two or three");
    }
    if (config.root_top_k == 0 || config.opponent_top_k == 0
        || config.self_continuation_top_k == 0) {
        return invalid("teacher top-k widths must be positive");
    }
    if (!std::isfinite(config.depth2_opponent_scale) || config.depth2_opponent_scale <= 0.0) {
        return invalid("depth2_opponent_scale must be finite and positive");
    }
    if (!std::isfinite(config.depth3_self_weight) || config.depth3_self_weight < 0.0
        || config.depth3_self_weight > 1.0) {
        return invalid("depth3_self_weight must be finite and in [0,1]");
    }
    if (!std::isfinite(config.prior_probability_floor)
        || config.prior_probability_floor <= 0.0
        || !std::isfinite(config.output_temperature) || config.output_temperature <= 0.0) {
        return invalid("teacher normalization values must be finite and positive");
    }
    return ValidationResult{true, {}};
}

ValidationResult validate(const PointRushConfig& config) {
    return validate_temperature(config.output_temperature);
}

ValidationResult validate(const ReserveAnchorConfig& config) {
    return validate_temperature(config.output_temperature);
}

ValidationResult validate(const OpponentDenialConfig& config) {
    switch (config.opponent_profile) {
        case DenialOpponentProfile::EngineBuilder:
        case DenialOpponentProfile::ReserveAnchor:
        case DenialOpponentProfile::PointRush:
            break;
        default:
            return invalid("opponent_profile is not a known denial opponent profile");
    }
    return validate_temperature(config.output_temperature);
}

const char* subject(const RulePolicy& policy) noexcept {
    return std::visit(
        [](const auto& config) -> const char* {
            using Config = std::decay_t<decltype(config)>;
            if constexpr (std::is_same_v<Config, UniformRandomPolicy>) return "uniform random";
            else if constexpr (std::is_same_v<Config, TeacherConfig>) return "teacher";
            else if constexpr (std::is_same_v<Config, PointRushConfig>) return "point rush";
            else if constexpr (std::is_same_v<Config, ReserveAnchorConfig>) return "reserve anchor";
            else return "opponent denial";
        },
        policy);
}

// A rule policy knows only what its seat knows.
const Decision& acting_decision(
    const RulePolicy& policy,
    const PlayerView& view,
    const std::uint32_t max_game_plies,
    const Catalog& catalog,
    const std::span<const TurnChoice> choices) {
    const std::string name = subject(policy);
    if (!view.acting()) throw std::invalid_argument(name + " scores its own seat's decision");
    require_player_count(view.state());
    if (const ValidationResult validation =
            validate_decision(view.decision(), max_game_plies, catalog);
        !validation) {
        throw std::invalid_argument(name + " requires a valid decision: " + validation.message);
    }
    if (choices.empty()) throw std::invalid_argument(name + " requires the decision's legal choices");
    return view.decision();
}

void require_valid(const RulePolicy& policy) {
    if (const ValidationResult validation = validate_rule_policy(policy); !validation) {
        throw std::invalid_argument(validation.message);
    }
}

}  // namespace

namespace internal {

std::string_view rule_policy_contract(const RulePolicy& policy) noexcept {
    return std::visit(
        [](const auto& config) -> std::string_view {
            using Config = std::decay_t<decltype(config)>;
            if constexpr (std::is_same_v<Config, UniformRandomPolicy>) return kRandomPolicyContract;
            else if constexpr (std::is_same_v<Config, TeacherConfig>) return kTeacherPolicyContract;
            else if constexpr (std::is_same_v<Config, PointRushConfig>) return kPointRushPolicyContract;
            else if constexpr (std::is_same_v<Config, ReserveAnchorConfig>) {
                return kReserveAnchorPolicyContract;
            } else {
                return kOpponentDenialPolicyContract;
            }
        },
        policy);
}

}  // namespace internal

ValidationResult validate_rule_policy(const RulePolicy& policy) {
    ValidationResult result = std::visit([](const auto& config) { return validate(config); }, policy);
    if (!result) result.message = std::string(subject(policy)) + " " + result.message;
    return result;
}

std::vector<float> produced_rule_policy_law(
    const RulePolicy& policy,
    const PlayerView& view,
    const std::uint32_t max_game_plies,
    const Catalog& catalog,
    const std::span<const TurnChoice> choices) {
    const Decision& decision = view.decision();
    std::vector<float> law = std::visit(
        [&](const auto& config) -> std::vector<float> {
            using Config = std::decay_t<decltype(config)>;
            if constexpr (std::is_same_v<Config, UniformRandomPolicy>) {
                return std::vector<float>(choices.size(), 1.0F / static_cast<float>(choices.size()));
            } else if constexpr (std::is_same_v<Config, TeacherConfig>) {
                return internal::teacher_law(decision, max_game_plies, catalog, choices, config);
            } else if constexpr (std::is_same_v<Config, PointRushConfig>) {
                return internal::point_rush_law(decision, max_game_plies, catalog, choices, config);
            } else if constexpr (std::is_same_v<Config, ReserveAnchorConfig>) {
                return internal::reserve_anchor_law(
                    decision, max_game_plies, catalog, choices, config);
            } else {
                return internal::opponent_denial_law(
                    decision, max_game_plies, catalog, choices, config);
            }
        },
        policy);
    if (law.size() != choices.size()) throw std::logic_error("rule policy is not aligned to choices");
    return law;
}

std::vector<float> rule_policy_law(
    const RulePolicy& policy,
    const PlayerView& view,
    const std::uint32_t max_game_plies,
    const Catalog& catalog,
    const std::span<const TurnChoice> choices) {
    require_valid(policy);
    static_cast<void>(acting_decision(policy, view, max_game_plies, catalog, choices));
    return produced_rule_policy_law(policy, view, max_game_plies, catalog, choices);
}

std::size_t sample_rule_choice(const std::span<const float> law, const std::uint64_t decision_seed) {
    const std::vector<double> weights(law.begin(), law.end());
    return sample_categorical(weights, derive64(decision_seed, "teacher-selection"));
}

std::size_t sample_uniform_choice(const std::size_t choice_count, const std::uint64_t decision_seed) {
    const std::vector<double> weights(choice_count, 1.0);
    return sample_categorical(weights, derive64(decision_seed, "teacher-selection"));
}

std::size_t select_rule_choice(
    const RulePolicy& policy,
    const PlayerView& view,
    const std::uint32_t max_game_plies,
    const Catalog& catalog,
    const std::span<const TurnChoice> choices,
    const std::uint64_t decision_seed) {
    if (std::holds_alternative<UniformRandomPolicy>(policy)) {
        return sample_uniform_choice(choices.size(), decision_seed);
    }
    return sample_rule_choice(
        produced_rule_policy_law(policy, view, max_game_plies, catalog, choices), decision_seed);
}

}  // namespace cppsml
