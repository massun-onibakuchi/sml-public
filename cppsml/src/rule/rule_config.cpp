#include "cppsml/rule/rule_policy.hpp"

#include "rule_internal.hpp"
#include "cppsml/common/contracts.hpp"

#include <array>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace cppsml {
namespace {

using splendor::Json;

constexpr std::array<std::pair<DenialOpponentProfile, std::string_view>, 3> kProfiles{{
    {DenialOpponentProfile::EngineBuilder, "engine-builder"},
    {DenialOpponentProfile::ReserveAnchor, "reserve-anchor"},
    {DenialOpponentProfile::PointRush, "point-rush"},
}};

std::uint32_t uint32(const Json& raw, const char* name) {
    return static_cast<std::uint32_t>(raw.at(name).as_uint(name, 32));
}

double number(const Json& raw, const char* name) { return raw.at(name).as_double(name); }

TeacherConfig parse_teacher(const Json& raw) {
    raw.closed({"contract", "max_depth_plies", "root_top_k", "opponent_top_k",
                "self_continuation_top_k", "depth2_opponent_scale", "depth3_self_weight",
                "prior_probability_floor", "output_temperature"},
               "teacher configuration");
    return TeacherConfig{
        uint32(raw, "max_depth_plies"), uint32(raw, "root_top_k"), uint32(raw, "opponent_top_k"),
        uint32(raw, "self_continuation_top_k"), number(raw, "depth2_opponent_scale"),
        number(raw, "depth3_self_weight"), number(raw, "prior_probability_floor"),
        number(raw, "output_temperature")};
}

DenialOpponentProfile parse_profile(const Json& raw) {
    const std::string& name = raw.as_string("opponent_profile");
    for (const auto& [profile, profile_name] : kProfiles) {
        if (name == profile_name) return profile;
    }
    throw std::invalid_argument(
        "opponent denial opponent_profile must be engine-builder, reserve-anchor, or point-rush");
}

std::string_view profile_name(const DenialOpponentProfile profile) {
    for (const auto& [candidate, name] : kProfiles) {
        if (candidate == profile) return name;
    }
    throw std::logic_error("unknown opponent denial profile");
}

}  // namespace

RulePolicy parse_rule_policy(const Json& raw) {
    raw.as_object("rule policy");
    const std::string& contract = raw.at("contract").as_string("rule policy contract");
    if (contract == kRandomPolicyContract) {
        raw.closed({"contract"}, "uniform random policy");
        return UniformRandomPolicy{};
    }
    if (contract == kTeacherPolicyContract) return parse_teacher(raw);
    if (contract == kPointRushPolicyContract) {
        raw.closed({"contract", "output_temperature"}, "point rush policy");
        return PointRushConfig{number(raw, "output_temperature")};
    }
    if (contract == kReserveAnchorPolicyContract) {
        raw.closed({"contract", "output_temperature"}, "reserve anchor policy");
        return ReserveAnchorConfig{number(raw, "output_temperature")};
    }
    if (contract == kOpponentDenialPolicyContract) {
        raw.closed({"contract", "opponent_profile", "output_temperature"}, "opponent denial policy");
        return OpponentDenialConfig{parse_profile(raw.at("opponent_profile")), number(raw, "output_temperature")};
    }
    throw std::invalid_argument("unsupported rule policy contract");
}

Json rule_policy_json(const RulePolicy& policy) {
    Json out(Json::Object{{"contract", internal::rule_policy_contract(policy)}});
    std::visit(
        [&out](const auto& config) {
            using Config = std::decay_t<decltype(config)>;
            if constexpr (std::is_same_v<Config, TeacherConfig>) {
                out.set("max_depth_plies", config.max_depth_plies);
                out.set("root_top_k", config.root_top_k);
                out.set("opponent_top_k", config.opponent_top_k);
                out.set("self_continuation_top_k", config.self_continuation_top_k);
                out.set("depth2_opponent_scale", config.depth2_opponent_scale);
                out.set("depth3_self_weight", config.depth3_self_weight);
                out.set("prior_probability_floor", config.prior_probability_floor);
                out.set("output_temperature", config.output_temperature);
            } else if constexpr (std::is_same_v<Config, OpponentDenialConfig>) {
                out.set("opponent_profile", profile_name(config.opponent_profile));
                out.set("output_temperature", config.output_temperature);
            } else if constexpr (!std::is_same_v<Config, UniformRandomPolicy>) {
                out.set("output_temperature", config.output_temperature);
            }
        },
        policy);
    return out;
}

}  // namespace cppsml
