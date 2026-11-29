#include "game_internal.hpp"

#include "splendor/detail/payment.hpp"
#include "splendor/detail/turn.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/common/purchase.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace cppsml::internal {
namespace {

constexpr std::uint8_t kAbsent = 0xFF;

std::uint8_t byte_of(const std::uint32_t value) {
    if (value > 0xFE) throw std::logic_error("a proof key field exceeds one byte");
    return static_cast<std::uint8_t>(value);
}

void erase_unknown(State& state, const std::uint16_t card) {
    if (!state.unknown_card_ids.contains(card)) {
        throw std::logic_error("a concealed identity is not an unknown card");
    }
    state.unknown_card_ids.erase(card);
}

bool buys(const TurnChoice& choice) {
    return choice.phase == DecisionPhase::Main
        && (choice.primary.family == PrimaryFamily::BuyVisible
            || choice.primary.family == PrimaryFamily::BuyReserved);
}

}  // namespace

std::uint64_t LevelKey::hash() const noexcept {
    std::uint64_t hash = 0x9E3779B97F4A7C15ULL;
    const auto mix = [&](std::uint64_t word) {
        hash = (hash ^ word) * 0xBF58476D1CE4E5B9ULL;
        hash ^= hash >> 31;
    };
    constexpr std::size_t whole = sizeof(bytes) / 8 * 8;
    for (std::size_t i = 0; i < whole; i += 8) {
        std::uint64_t word;
        std::memcpy(&word, bytes.data() + i, 8);
        mix(word);
    }
    std::uint64_t tail = 0;
    std::memcpy(&tail, bytes.data() + whole, sizeof(bytes) - whole);
    mix(tail);
    return hash;
}

LevelKey level_key(const ProofNode& node) {
    if (node.kind == ProofNodeKind::Terminal) throw std::logic_error("a terminal node has no key");
    const auto& state = node.decision.state;
    LevelKey key;
    std::size_t at = 0;
    const auto word = [&](std::uint64_t value) {
        std::memcpy(key.bytes.data() + at, &value, sizeof(value));
        at += sizeof(value);
    };

    static_assert(kCardCount <= 96 && kMaxVisibleNobles <= 7 && kMaxPlayers <= 4);
    static_assert(kTierCount <= 3 && kMarketSlotsPerTier <= 4 && kReserveSlotsPerPlayer <= 4);
    static_assert(kGemSupply <= 7 && kGoldSupply <= 7 && kGemColorCount == 5 && kTokenColorCount == 6);
    const auto& support = state.unknown_card_ids.words();
    word(support[0]);
    const auto high = static_cast<std::uint32_t>(support[1]);
    std::memcpy(key.bytes.data() + at, &high, sizeof(high));
    at += sizeof(high);
    unsigned nobles = 0;
    for (std::size_t i = 0; i < kVisibleNobleCount; ++i) nobles |= state.noble_ids[i].has_value() << i;
    const unsigned phase = static_cast<unsigned>(node.kind) | (state.current_player << 2)
        | ((state.endgame_trigger_player ? *state.endgame_trigger_player + 1 : 0) << 4);
    unsigned draw = 0;
    if (node.draw) {
        const auto& d = *node.draw;
        draw = 0x80U | (static_cast<unsigned>(d.kind) << 6) | (d.owner << 4) | (d.slot << 2) | d.tier;
    }
    key.bytes[at++] = static_cast<std::uint8_t>(state.game_ply);
    key.bytes[at++] = nobles;
    key.bytes[at++] = phase;
    key.bytes[at++] = draw;

    for (const auto& card : state.market_card_ids) key.bytes[at++] = card.value_or(kAbsent);
    for (const auto& p : seated(state)) {
        // Bank = supply - hands; purchases = sum of bonuses, at every phase.
        // 3 noble bits, 8 prestige, 5 x 7 bonuses (at most 90 cards), 6 x 3 tokens.
        std::uint64_t counts = (static_cast<unsigned>(p.noble_count) << 8) | byte_of(p.prestige);
        for (const auto b : p.bonuses) counts = (counts << 7) | b;
        for (const auto t : p.tokens) counts = (counts << 3) | t;
        word(counts);
        for (const auto& r : p.reserves) {
            // 0 empty, 1..3 unknown tier; otherwise ID fixes tier, but not visibility.
            key.bytes[at++] = !r ? 0 : !r->card_id ? r->tier
                : static_cast<std::uint8_t>(4 + 2 * *r->card_id + r->concealed);
        }
    }
    return key;
}

ProofKey proof_key(const ProofNode& node) {
    const auto& state = node.decision.state;
    ProofKey key{level_key(node), state.game_ply, state.starting_player};
    for (std::size_t i = 0; i < key.nobles.size(); ++i) key.nobles[i] = state.noble_ids[i].value_or(kAbsent);
    return key;
}

std::uint64_t ProofKey::hash() const noexcept {
    // Equality also checks the detached context. A common local key in another
    // context may share a bucket but never a move.
    return local.hash();
}

void fill_concealed(State& state, const std::uint8_t seat, const Catalog& catalog) {
    for (auto& reserve : state.players[seat].reserves) {
        if (!reserve || reserve->card_id) continue;
        const auto pool = state.unknown_card_ids & catalog.card_ids_for_tier(reserve->tier);
        if (pool.empty()) {
            throw std::logic_error("a concealed reserve has no compatible identity");
        }
        reserve->card_id = pool.front();
        state.unknown_card_ids.erase(*reserve->card_id);
    }
}

ProofGame::ProofGame(
    const std::uint8_t prover,
    const ProverKnowledge knowledge,
    const std::uint32_t max_game_plies,
    const Catalog& catalog)
    : prover_(prover),
      knowledge_(knowledge),
      max_game_plies_(max_game_plies),
      catalog_(&catalog) {
    if (prover_ >= kPlayerCount) throw std::invalid_argument("the prover is not a seat");
}

bool ProofGame::prover_chooses(const ProofNode& node) const noexcept {
    return (node.kind == ProofNodeKind::Main || node.kind == ProofNodeKind::Cleanup)
        && node.actor() == prover_;
}

bool ProofGame::wins(const TerminalFacts& terminal) const noexcept {
    return sole_winner(terminal.winners) == prover_;
}

void ProofGame::project(State& state) const {
    for (std::uint8_t seat = 0; seat < kPlayerCount; ++seat) {
        if (seat == prover_ && knowledge_ == ProverKnowledge::OwnView) continue;
        for (auto& reserve : state.players[seat].reserves) {
            if (!reserve || !reserve->concealed || !reserve->card_id) continue;
            state.unknown_card_ids.insert(*reserve->card_id);
            reserve->card_id.reset();
        }
    }
}

ProofNode decision_node(Decision decision) {
    ProofNode node;
    node.kind = decision.phase == DecisionPhase::Main ? ProofNodeKind::Main : ProofNodeKind::Cleanup;
    node.decision = std::move(decision);
    return node;
}

void ProofGame::choices(const ProofNode& node, std::vector<TurnChoice>& choices) {
    const State& state = node.decision.state;
    const std::uint8_t actor = state.current_player;
    if (node.kind == ProofNodeKind::Cleanup || knows_own_reserves(state, actor)) {
        detail::legal_choices(node.decision, *catalog_, choices);
    } else {
        // Only a concealed purchase reads an identity, and a forced pass is legal exactly
        // where no primary exists: one placeholder world generates every other choice.
        Decision world{state, DecisionPhase::Main};
        fill_concealed(world.state, actor, *catalog_);
        detail::legal_choices(world, *catalog_, choices);
        std::erase_if(choices, [&](const TurnChoice& choice) {
            return choice.primary.family == PrimaryFamily::PassForced
                || (choice.primary.family == PrimaryFamily::BuyReserved
                    && !state.players[actor].reserves[*choice.primary.reserve_slot]->card_id);
        });
        if (choices.empty() && pass_legal(state)) {
            TurnChoice pass;
            pass.phase = DecisionPhase::Main;
            pass.primary.family = PrimaryFamily::PassForced;
            pass.eligible_nobles =
                detail::eligible_noble_mask(state, *catalog_, state.players[actor].bonuses);
            choices.push_back(std::move(pass));
        }
        if (actor != prover_) concealed_purchases(state, choices);
    }
    ordered(choices);
}

// With no public primary, a pass is legal in the worlds where every concealed reserve of
// the actor is unaffordable. The other seat passes when some world allows it (its slots
// of each tier fit among that tier's unaffordable unknown cards; other seats' slots take
// the rest); the prover only when every world does, since it cannot tell them apart.
bool ProofGame::pass_legal(const State& state) const {
    const std::uint8_t actor = state.current_player;
    const PlayerState& player = state.players[actor];
    std::array<std::size_t, kTierCount> slots{};
    for (const auto& reserve : player.reserves) {
        if (reserve && !reserve->card_id) ++slots[reserve->tier - 1];
    }
    std::array<std::size_t, kTierCount> unaffordable{};
    std::array<std::size_t, kTierCount> affordable_cards{};
    for (const std::uint16_t id : state.unknown_card_ids) {
        const Card& card = catalog_->card(id);
        ++(purchase_deficit(player, card) == 0 ? affordable_cards : unaffordable)[card.tier - 1];
    }
    for (std::size_t tier = 0; tier < kTierCount; ++tier) {
        if (slots[tier] == 0) continue;
        if (actor == prover_ ? affordable_cards[tier] != 0 : unaffordable[tier] < slots[tier]) {
            return false;
        }
    }
    return true;
}

// Every purchase of another seat's concealed reserve under each identity the slot may
// hold: any unknown card of its tier, since the other concealed cards can always take
// the rest. Each is the engine's reserved purchase of that card: every payment, and the
// nobles its bonus makes eligible.
void ProofGame::concealed_purchases(const State& state, std::vector<TurnChoice>& choices) {
    const std::uint8_t actor = state.current_player;
    const PlayerState& player = state.players[actor];
    for (std::size_t slot = 0; slot < player.reserves.size(); ++slot) {
        const std::optional<Reserve>& reserve = player.reserves[slot];
        if (!reserve || reserve->card_id) continue;
        for (const std::uint16_t id : state.unknown_card_ids) {
            const Card& card = catalog_->card(id);
            if (card.tier != reserve->tier || purchase_deficit(player, card) != 0) continue;
            detail::payment_variants(player, card, payments_);
            std::array<std::uint8_t, kGemColorCount> bonuses = player.bonuses;
            ++bonuses[static_cast<std::size_t>(card.bonus)];
            for (const auto& payment : payments_) {
                TurnChoice& choice = choices.emplace_back();
                choice.phase = DecisionPhase::Main;
                choice.primary.family = PrimaryFamily::BuyReserved;
                choice.primary.source_tier = reserve->tier;
                choice.primary.target_card_id = id;
                choice.primary.payment = payment;
                choice.primary.reserve_owner = actor;
                choice.primary.reserve_slot = static_cast<std::uint8_t>(slot);
                choice.eligible_nobles = detail::eligible_noble_mask(state, *catalog_, bonuses);
            }
        }
    }
}

// Purchases first, the most prestige (a reachable noble counted) first, then
// reservations of the most valuable cards, then everything else; CLEANUP claims first.
// Ties keep canonical order, so the order is a function of the choice set.
void ProofGame::ordered(std::vector<TurnChoice>& choices) {
    order_.clear();
    for (std::size_t index = 0; index < choices.size(); ++index) {
        const TurnChoice& choice = choices[index];
        std::uint32_t rank = 0;
        if (choice.phase == DecisionPhase::Cleanup) {
            rank = choice.noble_slot ? 0 : 1;
        } else {
            const Primary& primary = choice.primary;
            const std::uint32_t prestige =
                primary.target_card_id ? catalog_->card(*primary.target_card_id).prestige : 0U;
            if (buys(choice)) {
                rank = 16 - prestige - (choice.eligible_nobles == 0 ? 0U : 3U);
            } else if (primary.family == PrimaryFamily::ReserveVisible) {
                rank = 32 - prestige;
            } else if (primary.family == PrimaryFamily::ReserveBlind) {
                rank = 40;
            } else {
                rank = 48 + static_cast<std::uint32_t>(primary.family);
            }
        }
        order_.emplace_back(rank, index);
    }
    std::sort(order_.begin(), order_.end());
    sorted_.resize(choices.size());
    for (std::size_t position = 0; position < order_.size(); ++position) {
        sorted_[position] = std::move(choices[order_[position].second]);
    }
    std::swap(choices, sorted_);
}

void ProofGame::complete_step(TurnStep step, ProofNode& out) const {
    out.draw.reset();
    out.cleanup_count = 0;
    out.terminal = step.terminal;
    out.decision = std::move(step.decision);
    if (step.terminal) {
        out.kind = ProofNodeKind::Terminal;
        return;
    }
    out.kind = out.decision.phase == DecisionPhase::Main ? ProofNodeKind::Main : ProofNodeKind::Cleanup;
    project(out.decision.state);
}

void ProofGame::after_choice(const ProofNode& node, const TurnChoice& choice, ProofNode& out) const {
    if (node.kind == ProofNodeKind::Cleanup) {
        complete_step(apply_cleanup(node.decision, choice, max_game_plies_, *catalog_), out);
        return;
    }
    // A concealed purchase names its card: apply it where the actor holds that card.
    std::optional<Decision> revealed;
    const Primary& primary = choice.primary;
    if (primary.family == PrimaryFamily::BuyReserved
        && !node.decision.state.players[node.actor()].reserves[*primary.reserve_slot]->card_id) {
        revealed = node.decision;
        revealed->state.players[node.actor()].reserves[*primary.reserve_slot]->card_id =
            primary.target_card_id;
        erase_unknown(revealed->state, *primary.target_card_id);
    }
    MainOutcome outcome =
        apply_main(revealed ? *revealed : node.decision, choice, max_game_plies_, *catalog_);
    if (outcome.terminal) {
        out.kind = ProofNodeKind::Terminal;
        out.terminal = outcome.terminal;
        out.draw.reset();
        out.decision.phase = DecisionPhase::Main;
        out.decision.state = std::move(outcome.state);
        return;
    }
    if (!outcome.draw) {
        complete_step(resolve_main(std::move(outcome), std::nullopt, max_game_plies_, *catalog_), out);
        return;
    }
    const bool observed = outcome.draw->kind == DrawKind::Refill
        || (outcome.draw->owner == prover_ && knowledge_ == ProverKnowledge::OwnView);
    if (!observed) {
        // Every card yields the same observation once its identity is concealed again.
        const std::uint16_t card = outcome.outcome_card_ids.front();
        complete_step(resolve_main(std::move(outcome), card, max_game_plies_, *catalog_), out);
        return;
    }
    out.kind = ProofNodeKind::Chance;
    out.terminal.reset();
    out.draw = outcome.draw;
    out.cleanup_count = outcome.cleanup_count;
    out.decision.phase = DecisionPhase::Main;
    out.decision.state = std::move(outcome.state);
}

void ProofGame::outcomes(const ProofNode& node, std::vector<std::uint16_t>& cards) const {
    cards.clear();
    const auto pool = node.decision.state.unknown_card_ids & catalog_->card_ids_for_tier(node.draw->tier);
    for (const auto card : pool) cards.push_back(card);
}

void ProofGame::after_outcome(const ProofNode& node, const std::uint16_t card, ProofNode& out) const {
    MainOutcome outcome;
    outcome.state = node.decision.state;
    outcome.draw = node.draw;
    outcome.cleanup_count = node.cleanup_count;
    complete_step(resolve_main(std::move(outcome), card, max_game_plies_, *catalog_), out);
}

}  // namespace cppsml::internal
