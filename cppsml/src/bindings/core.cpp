#include "cppsml/bindings/core.hpp"

#include "cppsml/eat/features.hpp"
#include "splendor/catalog.hpp"
#include "cppsml/common/game.hpp"

#include <algorithm>
#include <stdexcept>

namespace cppsml::bindings {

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

void write_eat_pool_card_tokens(const std::string& catalog_path, float* out) {
    const Catalog catalog = Catalog::load(catalog_path);
    const EatPoolCardTokens& table = cppsml::eat_pool_card_tokens(catalog);
    for (const auto& row : table) out = std::copy(row.begin(), row.end(), out);
}

}  // namespace cppsml::bindings
