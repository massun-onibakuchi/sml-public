#include "cppsml/bindings/core.hpp"

#include "cppsml/common/contracts.hpp"
#include "splendor/seed.hpp"
#include "cppsml/eat/features.hpp"
#include "splendor/catalog.hpp"
#include "cppsml/common/game.hpp"

#include <stdexcept>

namespace cppsml::bindings {

std::uint64_t derive_seed(
    const std::uint64_t root,
    const std::string& domain,
    const std::vector<std::uint64_t>& coordinates) {
    return derive64(root, domain, coordinates);
}

std::string game_contract() {
    return std::string(kGameContract);
}

std::string catalog_contract() {
    return std::string(kCatalogContract);
}

std::string eat_feature_contract() {
    return std::string(kEatFeatureContract);
}

std::string staged_action_contract() {
    return std::string(kStagedActionContract);
}

std::string eat_model_contract() {
    return std::string(kEatModelContract);
}

std::string eat_onnx_interface_contract() {
    return std::string(kEatOnnxInterfaceContract);
}

std::string seed_contract() {
    return std::string(kSeedContract);
}

std::string puct_contract() {
    return std::string(kPuctContract);
}

std::string gumbel_contract() {
    return std::string(kGumbelContract);
}

std::string raw_policy_contract() {
    return std::string(kRawPolicyContract);
}

std::string search_policy_contract() {
    return std::string(kSearchPolicyContract);
}

std::string random_policy_contract() {
    return std::string(kRandomPolicyContract);
}

std::string teacher_policy_contract() {
    return std::string(kTeacherPolicyContract);
}

std::string point_rush_policy_contract() {
    return std::string(kPointRushPolicyContract);
}

std::string reserve_anchor_policy_contract() {
    return std::string(kReserveAnchorPolicyContract);
}

std::string opponent_denial_policy_contract() {
    return std::string(kOpponentDenialPolicyContract);
}

std::string catalog_sha256() {
    return std::string(kCatalogPayloadSha256);
}

std::vector<NamedIndex> eat_layout() {
    return {
        {"player_count", kPlayerCount},
        {"tier_count", kTierCount},
        {"reserve_slots_per_player", kReserveSlotsPerPlayer},
        {"visible_noble_count", kVisibleNobleCount},
        {"bank_row", kEatBankRow},
        {"player_row_base", kEatPlayerRowBase},
        {"market_row_base", kEatMarketRowBase},
        {"noble_row_base", kEatNobleRowBase},
        {"reserve_row_base", kEatReserveRowBase},
        {"tier_row_base", kEatTierRowBase},
        {"entity_count", kEatEntityCount},
        {"card_count", kCardCount},
        {"entity_width", kEatEntityWidth},
        {"candidate_width", kEatCandidateWidth},
        {"reference_width", kEatReferenceWidth},
        {"target_reference", kEatTargetReference},
        {"noble_reference", kEatNobleReference},
        {"decision_context_width", kEatDecisionContextWidth},
    };
}

std::vector<NamedIndex> eat_entity_columns() {
    return {
        {"kind", kEatKindColumnBase},
        {"seat", kEatSeatColumnBase},
        {"zone", kEatZoneColumnBase},
        {"tokens", kEatTokenColumnBase},
        {"bonuses", kEatBonusColumnBase},
        {"prestige", kEatPrestigeColumn},
        {"reserve_count", kEatReserveCountColumn},
        {"tier", kEatTierColumnBase},
        {"bonus_color", kEatBonusColorColumnBase},
        {"cost", kEatCostColumnBase},
        {"requirements", kEatRequirementColumnBase},
        {"starting_player", kEatStartingPlayerColumn},
        {"concealed", kEatConcealedColumn},
        {"pool_size", kEatPoolSizeColumn},
        {"deck_count", kEatDeckCountColumn},
    };
}

namespace {

std::string entity_kind_name(const EntityKind kind) {
    switch (kind) {
        case EntityKind::Bank: return "bank";
        case EntityKind::Player: return "player";
        case EntityKind::Card: return "card";
        case EntityKind::Noble: return "noble";
        case EntityKind::Tier: return "tier";
    }
    throw std::logic_error("unknown EAT entity kind");
}

}  // namespace

std::vector<std::string> eat_entity_kinds() {
    std::vector<std::string> names;
    for (std::size_t kind = 0; kind < kEatKindCount; ++kind) {
        names.push_back(entity_kind_name(static_cast<EntityKind>(kind)));
    }
    return names;
}

std::vector<std::string> eat_card_zones() {
    std::vector<std::string> names(kEatZoneCount);
    names[static_cast<std::size_t>(CardZone::Market)] = "market";
    names[static_cast<std::size_t>(CardZone::Reserve)] = "reserve";
    names[static_cast<std::size_t>(CardZone::Unknown)] = "unknown";
    return names;
}

std::vector<EatReferenceRangeSpec> eat_reference_ranges() {
    std::vector<EatReferenceRangeSpec> ranges;
    for (const EatReferenceRange& range : kEatReferenceRanges) {
        ranges.push_back({range.column, range.first, range.end, entity_kind_name(range.kind)});
    }
    return ranges;
}

std::vector<float> eat_pool_card_tokens(const std::string& catalog_path) {
    const EatPoolCardTokens& table = cppsml::eat_pool_card_tokens(Catalog::load(catalog_path));
    std::vector<float> flat;
    flat.reserve(kCardCount * kEatEntityWidth);
    for (const auto& row : table) flat.insert(flat.end(), row.begin(), row.end());
    return flat;
}

}  // namespace cppsml::bindings
