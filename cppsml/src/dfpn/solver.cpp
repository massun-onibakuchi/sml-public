#include "solver_internal.hpp"
#include "cppsml/common/purchase.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

namespace cppsml::internal {
namespace {

// Saturating pn/dn; proven = (0, inf), refuted = (inf, 0).
constexpr std::uint32_t kInfinity = 0x3FFFFFFF;
static_assert(kMaxSureWinHorizonTurns < 256);  // LevelKey retains the low ply byte.
constexpr std::size_t kUnplannedSlots = std::size_t{1} << 13;
// MAIN, observed draw, CLEANUP.
constexpr std::size_t kLevelsPerTurn = 3;

std::uint32_t add(const std::uint32_t left, const std::uint32_t right) {
    return static_cast<std::uint32_t>(
        std::min<std::uint64_t>(kInfinity, std::uint64_t{left} + right));
}

// Last-round class: purchase/visible reserve by card, blind reserve by tier, all takes alike,
// cleanup by noble.
std::uint32_t choice_class(const TurnChoice& choice) {
    if (choice.is_cleanup()) {
        const auto slot = choice.noble_slot();
        return 0x40000U + (slot ? *slot + 1U : 0U);
    }
    switch (choice.family()) {
        case PrimaryFamily::BuyVisible: return 0x10000U + *choice.target_card_id();
        case PrimaryFamily::BuyReserved: return 0x60000U + (*choice.reserve_slot() << 8) + *choice.target_card_id();
        case PrimaryFamily::ReserveVisible: return 0x20000U + *choice.target_card_id();
        case PrimaryFamily::ReserveBlind: return 0x50000U + choice.source_tier().value_or(0);
        case PrimaryFamily::Take:
        case PrimaryFamily::PassForced: return 0x30000U;
    }
    return 0x30000U;
}

std::size_t preferred(const std::vector<TurnChoice>& choices, const std::optional<TurnChoice>& hint) {
    if (!hint) return 0;
    const auto it = std::find(choices.begin(), choices.end(), *hint);
    return it == choices.end() ? 0 : static_cast<std::size_t>(it - choices.begin());
}

std::size_t first_then_rest(std::size_t first, std::size_t pos) {
    return pos == 0 ? first : pos <= first ? pos - 1 : pos;
}

}  // namespace

ProofSolver::ProofSolver(const std::uint32_t max_game_plies, const Catalog& catalog)
    : max_game_plies_(max_game_plies), catalog_(&catalog) {
    if (max_game_plies_ == 0) throw std::invalid_argument("max_game_plies must be positive");
}

std::uint32_t ProofSolver::remaining(const ProofNode& node) const {
    const std::uint32_t used = node.decision.state.game_ply - query_.start_ply;
    return used >= query_.horizon_turns ? 0 : query_.horizon_turns - used;
}

// Exact for terminals, exhausted horizons, stored results and bound verdicts; else an
// ordering-only estimate.
void ProofSolver::evaluate(Child& child) {
    constexpr Numbers kProven{0, kInfinity};
    constexpr Numbers kRefuted{kInfinity, 0};
    if (++nodes_ >= query_.node_budget) exhausted_ = true;
    if (child.node.kind == ProofNodeKind::Terminal) {
        child.numbers = game_->wins(*child.node.terminal) ? kProven : kRefuted;
        return;
    }
    const std::uint32_t left = remaining(child.node);
    if (left == 0) {
        child.numbers = kRefuted;
        return;
    }
    child.key = level_key(child.node);
    child.hash = child.key.hash();
    if (const auto* entry = table_.find(child.key, child.hash)) {
        child.numbers = entry->numbers;
        return;
    }
    OpenEstimate estimate;
    if (query_.bounds) {
        // Skips re-running failed secured-plan searches; a lossy tag collision only withholds a
        // plan verdict.
        std::uint64_t* unplanned = nullptr;
        std::uint64_t tag = 0;
        if (!unplanned_.empty()) {
            tag = (child.hash ^ (std::uint64_t{left} << 56) ^ table_.generation()) | 1U;
            unplanned = &unplanned_[tag & (unplanned_.size() - 1)];
        }
        const bool plans = !unplanned || *unplanned != tag;
        const ProofVerdict verdict =
            bounds_->classify(child.node, left, query_.estimates ? &estimate : nullptr, nullptr,
                              plans);
        if (unplanned && plans && verdict == ProofVerdict::Open) *unplanned = tag;
        switch (verdict) {
            case ProofVerdict::ProverCannotWin:
                child.numbers = kRefuted;
                return;
            case ProofVerdict::ProverWins:
                if (game_->prover_chooses(child.node) && game_->restricted()) {
                    game_->choices(child.node, playable_);
                    if (playable_.empty()) {
                        child.numbers = kRefuted;
                        return;
                    }
                }
                child.numbers = kProven;
                return;
            case ProofVerdict::ClosingChoice:
            case ProofVerdict::ProverSecures:
                child.numbers = kProven;
                return;
            case ProofVerdict::Open:
                break;
        }
    }
    child.numbers = Numbers{1 + estimate.turns, 1 + estimate.excess};
}

// Stops at the first deciding child or when the budget is spent (then incomplete).
void ProofSolver::expand(const Child& parent, const std::size_t depth) {
    const auto& node = parent.node;
    Level& level = levels_[depth];
    level.count = 0;
    level.complete = false;
    const bool chooses = game_->prover_chooses(node);
    const auto next = [&]() -> Child& {
        if (level.children.size() == level.count) level.children.emplace_back();
        return level.children[level.count++];
    };
    const auto decides = [&](const Child& child) {
        return (chooses ? child.numbers.pn : child.numbers.dn) == 0;
    };
    if (node.kind == ProofNodeKind::Chance) {
        game_->outcomes(node, level.cards);
        for (const std::uint16_t card : level.cards) {
            if (exhausted_) return;
            Child& child = next();
            game_->after_outcome(node, card, child.node);
            evaluate(child);
            if (decides(child)) break;
        }
    } else {
        game_->choices(node, level.choices);
        level.indices.clear();
        level.classes.clear();
        const bool merge = query_.classes && query_.bounds && last_round_classes(node);
        for (std::size_t index = 0; index < level.choices.size(); ++index) {
            if (exhausted_) return;
            const TurnChoice& choice = level.choices[index];
            if (merge) {
                const std::uint32_t key = choice_class(choice);
                if (std::find(level.classes.begin(), level.classes.end(), key) != level.classes.end()) {
                    continue;
                }
                level.classes.push_back(key);
            }
            Child& child = next();
            level.indices.push_back(static_cast<std::uint16_t>(index));
            game_->after_choice(node, choice, child.node);
            evaluate(child);
            if (decides(child)) break;
        }
    }
    level.complete = true;
}

// Last round whose one later seat, if any, keeps a legal take whatever this turn does to the
// bank.
bool ProofSolver::last_round_classes(const ProofNode& node) const {
    const State& state = node.decision.state;
    const std::uint32_t window = bounds_->ending_window(state, remaining(node));
    const bool spent = node.kind != ProofNodeKind::Main;
    std::array<std::uint32_t, kPlayerCount> primaries{};
    std::uint32_t later = 0;
    for (std::uint32_t turn = spent ? 1 : 0; turn < window; ++turn) {
        const std::uint32_t seat = (state.current_player + turn) % kPlayerCount;
        if (++primaries[seat] > 1) return false;
        if (spent && seat == state.current_player) return false;
        if (turn > 0) ++later;
    }
    if (later > 1) return false;
    if (later == 0) return true;
    int gems = 0;
    for (std::size_t color = 0; color < kGemColorCount; ++color) gems += state.bank_tokens[color];
    return gems >= (spent ? 1 : 4);
}

// Nagai's MID df-pn.
ProofSolver::Numbers ProofSolver::search(
    const Child& parent, const Numbers thresholds, const std::size_t depth) {
    expand(parent, depth);
    Level& level = levels_[depth];
    const bool chooses = game_->prover_chooses(parent.node);
    Numbers numbers;
    std::size_t best = 0;
    while (true) {
        // OR: pn = min child pn, dn = sum; AND the reverse.
        std::uint32_t& least = chooses ? numbers.pn : numbers.dn;
        std::uint32_t& sum = chooses ? numbers.dn : numbers.pn;
        least = kInfinity;
        sum = 0;
        std::uint32_t second = kInfinity;
        for (std::size_t index = 0; index < level.count; ++index) {
            const Numbers& child = level.children[index].numbers;
            const std::uint32_t own = chooses ? child.pn : child.dn;
            sum = add(sum, chooses ? child.dn : child.pn);
            if (own < least) {
                second = least;
                least = own;
                best = index;
            } else if (own < second) {
                second = own;
            }
        }
        // An ungenerated remainder counts as one unknown child.
        if (!level.complete) {
            least = std::min<std::uint32_t>(least, 1);
            sum = add(sum, 1);
        }
        if (numbers.pn >= thresholds.pn || numbers.dn >= thresholds.dn || exhausted_) break;
        Child& child = level.children[best];
        const Numbers child_thresholds = chooses
            ? Numbers{std::min(thresholds.pn, add(second, 1)),
                      add(thresholds.dn - numbers.dn, child.numbers.dn)}
            : Numbers{add(thresholds.pn - numbers.pn, child.numbers.pn),
                      std::min(thresholds.dn, add(second, 1))};
        child.numbers = search(child, child_thresholds, depth + 1);
    }
    const bool chosen = parent.node.kind != ProofNodeKind::Chance && best < level.indices.size();
    table_.store(parent.key, parent.hash, numbers, chosen ? level.indices[best] : static_cast<std::uint16_t>(best));
    return numbers;
}

ProofOutcome ProofSolver::solve(const ProofNode& root, const ProofQuery& query) {
    if (query.horizon_turns == 0 || query.horizon_turns > kMaxSureWinHorizonTurns
        || query.node_budget == 0) {
        throw std::invalid_argument(
            "a proof needs a horizon within its limit and a positive node budget");
    }
    game_.emplace(query.prover, query.knowledge, max_game_plies_, *catalog_);
    bounds_.emplace(query.prover, max_game_plies_, *catalog_, query.terms);
    query_ = query;
    root_ = root;
    nodes_ = 0;
    exhausted_ = false;
    if (query.bounds && query.terms.secure_plan && unplanned_.empty()) unplanned_.assign(kUnplannedSlots, 0);
    const std::size_t depth = kLevelsPerTurn * (std::size_t{query.horizon_turns} + 1);
    if (levels_.size() < depth) levels_.resize(depth);
    // Horizon deepening: solve each shorter ending window's least horizon first (empty table);
    // the query's own horizon last.
    std::array<std::uint32_t, kMaxSureWinHorizonTurns> horizons{};
    std::size_t count = 0;
    if (query.deepening && root.kind != ProofNodeKind::Terminal) {
        const State& state = root.decision.state;
        const std::uint32_t spent = state.game_ply - query.start_ply;
        const std::uint32_t last = bounds_->ending_window(state, remaining(root));
        std::uint32_t previous = 0;
        for (std::uint32_t horizon = spent + 1; horizon < query.horizon_turns; ++horizon) {
            const std::uint32_t window = bounds_->ending_window(state, horizon - spent);
            if (window <= previous || window >= last) continue;
            horizons[count++] = horizon;
            previous = window;
        }
    }
    horizons[count++] = query.horizon_turns;
    ProofOutcome outcome;
    for (std::size_t level = 0; level < count; ++level) {
        // A shorter-window refutation does not answer the requested horizon.
        if (exhausted_) {
            outcome.status = ProofStatus::Unknown;
            break;
        }
        query_.horizon_turns = horizons[level];
        outcome = solve_level(root);
        if (outcome.status != ProofStatus::Disproven) break;
    }
    outcome.nodes = nodes_;
    return outcome;
}

// Cheap counterexample search before full df-pn; OR nodes must cover every class or return
// open. Only zero numbers are stored.
ProofSolver::Numbers ProofSolver::scout(const Child& parent, std::size_t depth, std::uint64_t stop) {
    constexpr Numbers open{1, 1};
    auto& level = levels_[depth];
    const bool chooses = game_->prover_chooses(parent.node);
    const bool chance = parent.node.kind == ProofNodeKind::Chance;
    if (chance) game_->outcomes(parent.node, level.cards);
    else game_->choices(parent.node, level.choices);
    const bool merge = chooses && query_.classes && last_round_classes(parent.node);
    level.classes.clear();
    if (level.children.empty()) level.children.emplace_back();
    Child& child = level.children.front();
    const auto count = chance ? level.cards.size() : level.choices.size();
    const auto limit = chance ? std::min<std::size_t>(count, 2) : count;
    const std::size_t first = chance ? adverse_draw(parent.node, level.cards)
        : !chooses ? preferred(level.choices, level.reply) : 0;
    bool refuted = true;
    for (std::size_t pos = 0; pos < limit; ++pos) {
        if (nodes_ >= stop) return open;
        const std::size_t index = first_then_rest(first, pos);
        if (merge || (!chance && !chooses
                      && (level.choices[index].is_cleanup()
                          || level.choices[index].family() != PrimaryFamily::Take))) {
            const auto key = choice_class(level.choices[index]);
            if (std::find(level.classes.begin(), level.classes.end(), key) != level.classes.end()) continue;
            level.classes.push_back(key);
        }
        if (chance) game_->after_outcome(parent.node, level.cards[index], child.node);
        else game_->after_choice(parent.node, level.choices[index], child.node);
        evaluate(child);
        auto n = child.numbers;
        if (n.pn && n.dn) {
            // Cap root scouting per action; disproofs still help the full search.
            const auto child_stop = depth == 0 ? nodes_ + std::min<std::uint64_t>(stop - nodes_, 4096) : stop;
            n = scout(child, depth + 1, child_stop);
        }
        if ((chooses && n.pn == 0) || (!chooses && n.dn == 0)) {
            if (!chance && !chooses) level.reply = level.choices[index];
            table_.store(parent.key, parent.hash, n, static_cast<std::uint16_t>(index));
            return n;
        }
        if (chooses && n.dn != 0) {
            if (depth != 0) return open;
            refuted = false;
        }
    }
    if (!chooses || !refuted) return open;
    constexpr Numbers cut{kInfinity, 0};
    table_.store(parent.key, parent.hash, cut, 0);
    return cut;
}

// Ordering only: prefer exposing a card the prover cannot score soon.
std::size_t ProofSolver::adverse_draw(const ProofNode& node, const std::vector<std::uint16_t>& cards) const {
    if (cards.size() < 2) return 0;
    const auto& state = node.decision.state;
    const PurchaseResources ours(state.players[query_.prover], query_.terms, kGemSupply);
    int best = std::numeric_limits<int>::min();
    std::size_t first = 0;
    for (std::size_t i = 0; i < cards.size(); ++i) {
        const auto& card = catalog_->card(cards[i]);
        int rival = 0;
        for (std::size_t seat = 0; seat < state.player_count; ++seat) {
            if (seat != query_.prover && purchase_deficit(state.players[seat], card) == 0) rival = card.prestige;
        }
        const int rank = 4 * rival - (purchase_turns(ours, card) <= 2 ? 6 * card.prestige + 1 : 0);
        if (rank > best) { best = rank; first = i; }
    }
    return first;
}

ProofOutcome ProofSolver::solve_level(const ProofNode& root) {
    table_.clear();
    ProofOutcome outcome;
    Child top;
    top.node = root;
    evaluate(top);
    if (top.numbers.pn != 0 && top.numbers.dn != 0 && !exhausted_) {
        if (query_.bounds && query_.node_budget >= 1000) {
            for (auto& level : levels_) level.reply.reset();
            const auto allowance = std::min<std::uint64_t>(
                {query_.node_budget - nodes_, query_.node_budget / 8, 16'000});
            top.numbers = scout(top, 0, nodes_ + allowance);
        }
        if (top.numbers.pn && top.numbers.dn && !exhausted_) {
            top.numbers = search(top, Numbers{kInfinity, kInfinity}, 0);
        }
    }
    if (top.numbers.pn == 0 && game_->prover_chooses(root)) {
        if (const auto* entry = table_.find(top.key, top.hash)) {
            outcome.choice = levels_[0].choices[entry->best];
        } else {
            game_->choices(root, levels_[0].choices);
            if (levels_[0].choices.empty()) throw std::logic_error("a proven root has no choice");
            SecurePlan plan;
            const auto verdict = query_.bounds ? bounds_->classify(root, remaining(root), nullptr, &plan) : ProofVerdict::Open;
            if (verdict == ProofVerdict::ClosingChoice) {
                outcome.choice = game_->closing_choice(root);
                if (!outcome.choice) throw std::logic_error("a closing proof has no winning action");
            } else if (verdict == ProofVerdict::ProverSecures) {
                const TurnChoice* choice = plan_choice(plan, root, levels_[0].choices);
                if (!choice) throw std::logic_error("a secured plan has no root choice");
                outcome.choice = *choice;
            } else {
                outcome.choice = levels_[0].choices.front();
            }
        }
    }
    outcome.status = top.numbers.pn == 0 ? ProofStatus::Proven
        : top.numbers.dn == 0           ? ProofStatus::Disproven
                                        : ProofStatus::Unknown;
    outcome.nodes = nodes_;
    return outcome;
}

ProofCertificate ProofSolver::certificate() {
    ProofCertificate certificate;
    certificate.prover = game_->prover();
    certificate.knowledge = game_->knowledge();
    certificate.start_ply = query_.start_ply;
    certificate.horizon_turns = query_.horizon_turns;
    std::unordered_set<ProofKey, ProofKeyHash> visited;
    extract(root_, certificate, visited);
    return certificate;
}

// Records the prover's choice at each decision; a proven prover decision without an entry is
// its final turn with a lead.
void ProofSolver::extract(
    const ProofNode& node,
    ProofCertificate& certificate,
    std::unordered_set<ProofKey, ProofKeyHash>& visited) {
    if (node.kind == ProofNodeKind::Terminal) {
        if (!game_->wins(*node.terminal)) {
            throw std::logic_error("a certified play does not end in the prover's win");
        }
        return;
    }
    const ProofKey key = proof_key(node);
    if (!visited.insert(key).second) return;
    const std::uint32_t left = remaining(node);
    if (left == 0) throw std::logic_error("a certified play outlasts the horizon");
    // Proven prefix only; a one-turn closer is checked locally.
    const auto window = bounds_->ending_window(node.decision.state, left);
    if (window == 1 && node.actor() != game_->prover()) return;
    if (game_->prover() == (node.decision.state.starting_player + kPlayerCount - 1) % kPlayerCount
        && window <= kPlayerCount) {
        certificate.has_closing_rule = true;
        return;
    }
    const auto* entry = table_.find(key.local, key.local.hash());
    const bool stored = entry && entry->numbers.pn == 0;
    const std::size_t index = stored ? entry->best : 0;
    if (!stored) {
        SecurePlan plan;
        const ProofVerdict verdict =
            query_.bounds ? bounds_->classify(node, left, nullptr, &plan) : ProofVerdict::Open;
        if (verdict == ProofVerdict::ProverSecures) {
            if (!plan.empty()) certificate.plans.push_back({node, std::move(plan)});
            return;
        }
        if (verdict != ProofVerdict::ProverWins) throw std::logic_error("a certified node is not proven");
        if (node.actor() != game_->prover()) {
            return;
        }
    }
    ProofNode child;
    if (node.kind == ProofNodeKind::Chance) {
        std::vector<std::uint16_t> cards;
        game_->outcomes(node, cards);
        for (const std::uint16_t card : cards) {
            game_->after_outcome(node, card, child);
            extract(child, certificate, visited);
        }
        return;
    }
    std::vector<TurnChoice> choices;
    game_->choices(node, choices);
    if (game_->prover_chooses(node)) {
        if (index >= choices.size()) throw std::logic_error("a certified decision has no choice");
        game_->after_choice(node, choices[index], child);
        certificate.moves.emplace(key, choices[index]);
        extract(child, certificate, visited);
        return;
    }
    for (const TurnChoice& choice : choices) {
        game_->after_choice(node, choice, child);
        extract(child, certificate, visited);
    }
}


}  // namespace cppsml::internal
