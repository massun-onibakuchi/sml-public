#include "cppsml/search/search.hpp"

#include "cppsml/common/contracts.hpp"

#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>

namespace cppsml {
namespace {

using splendor::Json;

std::uint32_t uint32(const Json& raw, const char* name) {
    return static_cast<std::uint32_t>(raw.at(name).as_uint(name, 32));
}

double number(const Json& raw, const char* name) { return raw.at(name).as_double(name); }

// A closed object whose optional members, when absent, read as null.
void closed(const Json& raw, std::initializer_list<std::string_view> required,
            std::initializer_list<std::string_view> optional, const std::string_view what) {
    const Json::Object& members = raw.as_object(what);
    std::size_t present = 0;
    for (const std::string_view key : required) {
        if (!raw.find(key)) throw std::invalid_argument(std::string(what) + " fields do not match its contract");
        ++present;
    }
    for (const std::string_view key : optional) present += raw.find(key) != nullptr;
    if (present != members.size()) {
        throw std::invalid_argument(std::string(what) + " fields do not match its contract");
    }
}

const Json& member_or_null(const Json& raw, const std::string_view key) {
    static const Json kNull;
    const Json* value = raw.find(key);
    return value ? *value : kNull;
}

PuctSearchConfig parse_puct(const Json& raw) {
    closed(raw,
           {"contract", "simulation_budget", "c_puct", "prior_temperature", "fpu_reduction",
            "root_noise", "move_selection", "reuse_tree", "cleanup", "model_simulations", "proof"},
           {"prior_opening"}, "PUCT search");
    PuctSearchConfig config;
    config.simulation_budget = uint32(raw, "simulation_budget");
    config.c_puct = number(raw, "c_puct");
    config.prior_temperature = number(raw, "prior_temperature");
    if (const Json& opening = member_or_null(raw, "prior_opening"); !opening.is_null()) {
        opening.closed({"before_game_ply", "temperature"}, "PUCT prior opening");
        config.prior_opening = PuctPriorOpening{
            uint32(opening, "before_game_ply"), number(opening, "temperature")};
    }
    config.fpu_reduction = number(raw, "fpu_reduction");
    if (const Json& noise = raw.at("root_noise"); !noise.is_null()) {
        noise.closed({"alpha", "epsilon"}, "PUCT root noise");
        config.root_noise = PuctRootNoise{number(noise, "alpha"), number(noise, "epsilon")};
    }
    const Json& selection = raw.at("move_selection");
    selection.closed({"temperature", "opening"}, "PUCT move selection");
    config.move_selection.temperature = number(selection, "temperature");
    if (const Json& opening = selection.at("opening"); !opening.is_null()) {
        opening.closed({"turns", "temperature"}, "PUCT opening");
        config.move_selection.opening =
            PuctOpeningMoveSelection{uint32(opening, "turns"), number(opening, "temperature")};
    }
    config.reuse_tree = raw.at("reuse_tree").as_bool("reuse_tree");
    config.cleanup = parse_cleanup_allocation(raw.at("cleanup"));
    config.model_simulations = uint32(raw, "model_simulations");
    config.proof = parse_proof_config(raw.at("proof"));
    return config;
}

GumbelSearchConfig parse_gumbel(const Json& raw) {
    raw.closed({"contract", "simulation_budget", "max_considered_candidates", "improvement_scale",
                "reuse_tree", "model_simulations", "proof"},
               "Gumbel search");
    GumbelSearchConfig config;
    config.simulation_budget = uint32(raw, "simulation_budget");
    config.max_considered_candidates = static_cast<std::uint16_t>(
        raw.at("max_considered_candidates").as_uint("max_considered_candidates", 16));
    config.improvement_scale = number(raw, "improvement_scale");
    config.reuse_tree = raw.at("reuse_tree").as_bool("reuse_tree");
    config.model_simulations = uint32(raw, "model_simulations");
    config.proof = parse_proof_config(raw.at("proof"));
    return config;
}

}  // namespace

std::optional<SearchProofConfig> parse_proof_config(const Json& raw) {
    if (raw.is_null()) return std::nullopt;
    raw.closed({"horizon_turns", "root_node_budget", "entry_node_budget"}, "search proof");
    return SearchProofConfig{
        uint32(raw, "horizon_turns"), uint32(raw, "root_node_budget"), uint32(raw, "entry_node_budget")};
}

Json proof_config_json(const std::optional<SearchProofConfig>& proof) {
    if (!proof) return Json();
    return Json(Json::Object{
        {"horizon_turns", proof->horizon_turns},
        {"root_node_budget", proof->root_node_budget},
        {"entry_node_budget", proof->entry_node_budget}});
}

std::optional<PuctCleanupAllocation> parse_cleanup_allocation(const Json& raw) {
    if (raw.is_null()) return std::nullopt;
    raw.closed({"minimum_visits", "additional_simulations"}, "CLEANUP allocation");
    return PuctCleanupAllocation{uint32(raw, "minimum_visits"), uint32(raw, "additional_simulations")};
}

Json cleanup_allocation_json(const std::optional<PuctCleanupAllocation>& cleanup) {
    if (!cleanup) return Json();
    return Json(Json::Object{
        {"minimum_visits", cleanup->minimum_visits},
        {"additional_simulations", cleanup->additional_simulations}});
}

SearchConfig parse_search_config(const Json& raw) {
    raw.as_object("search");
    const std::string& contract = raw.at("contract").as_string("search contract");
    if (contract == kPuctContract) return parse_puct(raw);
    if (contract == kGumbelContract) return parse_gumbel(raw);
    throw std::invalid_argument("unsupported search contract");
}

Json search_config_json(const SearchConfig& config) {
    if (const auto* puct = std::get_if<PuctSearchConfig>(&config)) {
        const auto& opening = puct->move_selection.opening;
        return Json(Json::Object{
            {"contract", kPuctContract},
            {"simulation_budget", puct->simulation_budget},
            {"c_puct", Json(puct->c_puct)},
            {"prior_temperature", Json(puct->prior_temperature)},
            {"prior_opening", puct->prior_opening
                 ? Json(Json::Object{
                       {"before_game_ply", puct->prior_opening->before_game_ply},
                       {"temperature", Json(puct->prior_opening->temperature)}})
                 : Json()},
            {"fpu_reduction", Json(puct->fpu_reduction)},
            {"root_noise", puct->root_noise
                 ? Json(Json::Object{
                       {"alpha", Json(puct->root_noise->alpha)},
                       {"epsilon", Json(puct->root_noise->epsilon)}})
                 : Json()},
            {"move_selection", Json(Json::Object{
                 {"temperature", Json(puct->move_selection.temperature)},
                 {"opening", opening
                      ? Json(Json::Object{
                            {"turns", opening->turns},
                            {"temperature", Json(opening->temperature)}})
                      : Json()}})},
            {"reuse_tree", puct->reuse_tree},
            {"cleanup", cleanup_allocation_json(puct->cleanup)},
            {"model_simulations", puct->model_simulations},
            {"proof", proof_config_json(puct->proof)}});
    }
    const auto& gumbel = std::get<GumbelSearchConfig>(config);
    return Json(Json::Object{
        {"contract", kGumbelContract},
        {"simulation_budget", gumbel.simulation_budget},
        {"max_considered_candidates", gumbel.max_considered_candidates},
        {"improvement_scale", Json(gumbel.improvement_scale)},
        {"reuse_tree", gumbel.reuse_tree},
        {"model_simulations", gumbel.model_simulations},
        {"proof", proof_config_json(gumbel.proof)}});
}

}  // namespace cppsml
