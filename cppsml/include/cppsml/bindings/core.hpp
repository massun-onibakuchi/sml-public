#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cppsml::bindings {

std::uint64_t derive_seed(
    std::uint64_t root,
    const std::string& domain,
    const std::vector<std::uint64_t>& coordinates);

std::string game_contract();
std::string catalog_contract();
std::string eat_feature_contract();
std::string staged_action_contract();
std::string eat_model_contract();
std::string eat_onnx_interface_contract();
std::string seed_contract();
std::string puct_contract();
std::string gumbel_contract();
std::string raw_policy_contract();
std::string search_policy_contract();
std::string random_policy_contract();
std::string teacher_policy_contract();
std::string point_rush_policy_contract();
std::string reserve_anchor_policy_contract();
std::string opponent_denial_policy_contract();
std::string catalog_sha256();

// A named index of the `sml-eat-semantic-v5` layout: a dimension, a row or column base.
struct NamedIndex {
    std::string name;
    std::size_t value;
};

// The entity rows `[first, end)` reference column `column` may name, and their kind.
struct EatReferenceRangeSpec {
    std::size_t column;
    std::size_t first;
    std::size_t end;
    std::string kind;
};

// The feature layout as `cppsml/include/cppsml/eat/features.hpp` defines it;
// Python reads every layout number from here.
std::vector<NamedIndex> eat_layout();
std::vector<NamedIndex> eat_entity_columns();
std::vector<std::string> eat_entity_kinds();
std::vector<std::string> eat_card_zones();
std::vector<EatReferenceRangeSpec> eat_reference_ranges();
// The extractor's pool table (`eat_pool_card_tokens`) of the catalog at `catalog_path`,
// row-major `[card_count, entity_width]`.
std::vector<float> eat_pool_card_tokens(const std::string& catalog_path);

}  // namespace cppsml::bindings
