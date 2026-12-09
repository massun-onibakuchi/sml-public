#include "cppsml/search/belief_tracker.hpp"

#include "cppsml/common/public_state.hpp"
#include "cppsml/search/worker.hpp"
#include "splendor/detail/payment.hpp"
#include "splendor/detail/turn.hpp"
#include "cppsml/common/game.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace cppsml {
namespace {

constexpr double kImpossible = -std::numeric_limits<double>::infinity();

CardSet public_candidates(const State& public_state, const std::uint8_t tier, const Catalog& catalog) {
    return public_state.unknown_card_ids & catalog.card_ids_for_tier(tier);
}

double log_sum_exp(const std::span<const float> logits) {
    float best = -std::numeric_limits<float>::infinity();
    for (const float logit : logits) {
        if (std::isnan(logit) || logit == std::numeric_limits<float>::infinity()) {
            throw std::invalid_argument("a belief update needs logits below +inf");
        }
        best = std::max(best, logit);
    }
    if (!std::isfinite(best)) throw std::invalid_argument("a belief update needs a finite logit");
    double total = 0.0;
    for (const float logit : logits) total += std::exp(static_cast<double>(logit - best));
    return static_cast<double>(best) + std::log(total);
}

}  // namespace

ValidationResult validate_search_belief(const SearchBeliefConfig& belief) {
    if (!std::isfinite(belief.temperature) || belief.temperature < 0.0) {
        return ValidationResult{false, "belief temperature must be finite and nonnegative"};
    }
    if (!(belief.floor >= 0.0 && belief.floor <= 1.0)) {
        return ValidationResult{false, "belief floor must lie in [0, 1]"};
    }
    if (belief.max_concealed == 0 || belief.max_concealed > kReserveSlotsPerPlayer) {
        return ValidationResult{false, "belief max_concealed must lie in [1, 3]"};
    }
    return ValidationResult{true, {}};
}

BeliefTracker::BeliefTracker(
    Catalog catalog, const std::uint32_t max_game_plies, const double temperature,
    const std::uint8_t max_concealed)
    : catalog_(std::move(catalog)),
      max_game_plies_(max_game_plies),
      temperature_(temperature),
      max_concealed_(max_concealed) {
    if (const ValidationResult valid = validate_search_belief({temperature, 0.0, max_concealed}); !valid) {
        throw std::invalid_argument(valid.message);
    }
}

void BeliefTracker::reset() {
    slots_ = {};
    pending_slot_count_ = 0;
    pending_view_count_ = 0;
    pending_groups_.clear();
    pending_rep_log_weights_.clear();
    inputs_.clear();
    choices_.clear();
    views_.clear();
    policies_.clear();
    missing_inputs_.clear();
    missing_.clear();
}

void BeliefTracker::synchronize(const State& state) {
    for (std::uint8_t seat = 0; seat < state.player_count; ++seat) {
        const auto& reserves = state.players[seat].reserves;
        for (std::uint8_t slot = 0; slot < kReserveSlotsPerPlayer; ++slot) {
            Slot& tracked = slots_[seat][slot];
            const auto& reserve = reserves[slot];
            if (!reserve || !reserve->concealed) {
                tracked.concealed = false;
                continue;
            }
            if (!tracked.concealed || tracked.tier != reserve->tier) {
                tracked = Slot{};
                tracked.concealed = true;
                tracked.tier = reserve->tier;
            }
        }
    }
}

std::span<const SearchEvaluationInput> BeliefTracker::observe(const Decision& decision, const TurnChoice& selected) {
    require_player_count(decision.state);
    synchronize(decision.state);
    pending_slot_count_ = 0;
    pending_view_count_ = 0;
    pending_groups_.clear();
    pending_rep_log_weights_.clear();
    inputs_.clear();
    views_.clear();
    policies_.clear();
    missing_inputs_.clear();
    missing_.clear();
    const std::uint8_t actor = decision.state.current_player;
    const auto& reserves = decision.state.players[actor].reserves;
    std::array<std::uint8_t, kReserveSlotsPerPlayer> concealed_slots{};
    std::size_t concealed = 0;
    for (std::uint8_t slot = 0; slot < kReserveSlotsPerPlayer; ++slot) {
        if (reserves[slot] && reserves[slot]->concealed) {
            concealed_slots[concealed++] = slot;
        }
    }
    if (concealed == 0 || concealed > max_concealed_) return {};

    Decision projection = decision;
    internal::conceal_all(projection.state);

    // Buying a concealed reserve publicly reveals that bought card (`selected.target_card_id()`):
    // if it was the only concealed slot, its posterior ends; if 1..2 other concealed slots remain,
    // fix the publicly revealed bought card and still update the remaining slot(s).
    if (selected.is_main() && selected.family() == PrimaryFamily::BuyReserved) {
        const auto bought = selected.reserve_slot();
        const auto it = std::find(concealed_slots.begin(), concealed_slots.begin() + concealed, bought);
        if (it != concealed_slots.begin() + concealed) {
            if (concealed == 1) return {};
            const auto revealed_card = selected.target_card_id();
            if (!revealed_card || !projection.state.unknown_card_ids.contains(*revealed_card)) {
                return {};
            }
            projection.state.players[actor].reserves[*bought]->card_id = *revealed_card;
            projection.state.unknown_card_ids.erase(*revealed_card);
            std::copy(it + 1, concealed_slots.begin() + concealed, it);
            --concealed;
        }
    }

    selected_ = selected;
    pending_seat_ = actor;
    pending_slot_count_ = concealed;

    // For multi-card factored updates, pick deterministic posterior-weighted diverse
    // representatives per slot (up to R = 2 marginalized partner hypotheses per card, plus backup
    // entries to avoid card-id collisions on same-tier reserves). Pure function of public history.
    constexpr std::size_t kMarginalReps = 2;
    constexpr double kTieEps = 1e-9;
    std::array<std::vector<std::uint16_t>, kReserveSlotsPerPlayer> slot_reps{};
    std::array<double, kReserveSlotsPerPlayer> slot_max_lw{};
    if (concealed > 1) {
        for (std::size_t k = 0; k < concealed; ++k) {
            const std::uint8_t slot = concealed_slots[k];
            const Slot& tracked = slots_[actor][slot];
            const CardSet pool = public_candidates(projection.state, tracked.tier, catalog_);
            std::vector<std::uint16_t> viable;
            viable.reserve(pool.size());
            double max_lw = kImpossible;
            for (const std::uint16_t c : pool) {
                if (tracked.log_weight[c] != kImpossible) {
                    viable.push_back(c);
                    max_lw = std::max(max_lw, tracked.log_weight[c]);
                }
            }
            if (viable.empty()) {
                viable.assign(pool.begin(), pool.end());
                max_lw = 0.0;
            }
            slot_max_lw[slot] = max_lw;
            const std::size_t target_count = std::min(viable.size(), kMarginalReps + concealed - 1);
            auto& reps = slot_reps[slot];
            reps.reserve(target_count);
            std::array<bool, kGemColorCount> used_bonus{};
            std::vector<bool> picked(viable.size(), false);
            for (std::size_t r = 0; r < target_count; ++r) {
                double best_unpicked = kImpossible;
                for (std::size_t i = 0; i < viable.size(); ++i) {
                    if (!picked[i]) {
                        const double lw = tracked.log_weight[viable[i]] == kImpossible
                            ? 0.0 : tracked.log_weight[viable[i]];
                        best_unpicked = std::max(best_unpicked, lw);
                    }
                }
                std::size_t best_idx = viable.size();
                bool best_new_color = false;
                for (std::size_t i = 0; i < viable.size(); ++i) {
                    if (picked[i]) continue;
                    const std::uint16_t c = viable[i];
                    const double lw = tracked.log_weight[c] == kImpossible ? 0.0 : tracked.log_weight[c];
                    if (lw + kTieEps < best_unpicked) continue;
                    const bool new_color = !used_bonus[static_cast<std::size_t>(catalog_.card(c).bonus)];
                    if (best_idx == viable.size() || (new_color && !best_new_color)) {
                        best_idx = i;
                        best_new_color = new_color;
                        if (new_color) break;  // lowest id among top-tied cards with an unseen bonus color
                    }
                }
                if (best_idx == viable.size()) break;
                picked[best_idx] = true;
                const std::uint16_t chosen_card = viable[best_idx];
                used_bonus[static_cast<std::size_t>(catalog_.card(chosen_card).bonus)] = true;
                reps.push_back(chosen_card);
            }
        }
    }

    for (std::size_t k = 0; k < concealed; ++k) {
        const std::uint8_t slot = concealed_slots[k];
        const Slot& tracked = slots_[actor][slot];
        for (const std::uint16_t card : public_candidates(projection.state, tracked.tier, catalog_)) {
            if (tracked.log_weight[card] == kImpossible) continue;
            if (concealed == 1) {
                Decision hypothesis = projection;
                hypothesis.state.players[actor].reserves[slot]->card_id = card;
                hypothesis.state.unknown_card_ids.erase(card);
                const std::size_t begin = views_.size();
                views_.push_back(observe_actor(std::move(hypothesis)));
                pending_rep_log_weights_.push_back(0.0);
                pending_groups_.push_back({slot, card, begin, begin + 1});
                continue;
            }
            const std::size_t group_begin = views_.size();
            std::array<std::array<std::uint16_t, kReserveSlotsPerPlayer>, kMarginalReps> seen_assign{};
            std::size_t emitted = 0;
            std::array<double, kMarginalReps> raw_lws{};
            for (std::size_t r = 0; r < kMarginalReps; ++r) {
                Decision hypothesis = projection;
                hypothesis.state.players[actor].reserves[slot]->card_id = card;
                hypothesis.state.unknown_card_ids.erase(card);
                std::array<std::uint16_t, kReserveSlotsPerPlayer> assign{};
                assign.fill(UINT16_MAX);
                bool complete = true;
                double joint_lw = 0.0;
                for (std::size_t other = 0; other < concealed; ++other) {
                    if (other == k) continue;
                    const std::uint8_t other_slot = concealed_slots[other];
                    const auto& reps = slot_reps[other_slot];
                    std::optional<std::uint16_t> rep;
                    std::optional<std::uint16_t> fallback_rep;
                    std::size_t avail_idx = 0;
                    for (const std::uint16_t candidate : reps) {
                        if (!hypothesis.state.unknown_card_ids.contains(candidate)) continue;
                        if (!fallback_rep) fallback_rep = candidate;
                        if (avail_idx++ == r) {
                            rep = candidate;
                            break;
                        }
                    }
                    if (!rep) rep = fallback_rep;
                    if (!rep) {
                        complete = false;
                        break;
                    }
                    hypothesis.state.players[actor].reserves[other_slot]->card_id = *rep;
                    hypothesis.state.unknown_card_ids.erase(*rep);
                    assign[other_slot] = *rep;
                    const double lw = slots_[actor][other_slot].log_weight[*rep];
                    if (lw != kImpossible) joint_lw += lw - slot_max_lw[other_slot];
                }
                if (!complete) continue;
                bool duplicate = false;
                for (std::size_t prev = 0; prev < emitted; ++prev) {
                    if (seen_assign[prev] == assign) {
                        duplicate = true;
                        break;
                    }
                }
                if (duplicate) continue;
                seen_assign[emitted] = assign;
                raw_lws[emitted++] = joint_lw;
                views_.push_back(observe_actor(std::move(hypothesis)));
            }
            if (emitted == 0) continue;
            double best_lw = raw_lws[0];
            for (std::size_t m = 1; m < emitted; ++m) best_lw = std::max(best_lw, raw_lws[m]);
            double norm = 0.0;
            for (std::size_t m = 0; m < emitted; ++m) norm += std::exp(raw_lws[m] - best_lw);
            const double log_norm = best_lw + std::log(norm);
            for (std::size_t m = 0; m < emitted; ++m) {
                pending_rep_log_weights_.push_back(raw_lws[m] - log_norm);
            }
            pending_groups_.push_back({slot, card, group_begin, group_begin + emitted});
        }
    }
    pending_view_count_ = views_.size();
    // In-tier swaps change no deck size or visible offer: only buying a hypothesized reserve
    // distinguishes legal lists, so unaffordable hypotheses (all at CLEANUP) share one.
    const detail::PaymentBudget budget(projection.state.players[actor]);
    if (choices_.size() < views_.size()) choices_.resize(views_.size());
    const std::vector<TurnChoice>* common = nullptr;
    inputs_.reserve(views_.size());
    for (std::size_t i = 0; i < views_.size(); ++i) {
        bool affordable_concealed = false;
        if (decision.phase != DecisionPhase::Cleanup) {
            const auto& hyp_reserves = views_[i].state().players[actor].reserves;
            for (std::size_t k = 0; k < concealed; ++k) {
                const std::uint16_t card = *hyp_reserves[concealed_slots[k]]->card_id;
                if (budget.affordable(budget.minimum(catalog_.card(card)))) {
                    affordable_concealed = true;
                    break;
                }
            }
        }
        const bool shared = !affordable_concealed;
        if (!shared || !common) {
            detail::legal_choices(views_[i].decision(), catalog_, choices_[i]);
            if (shared) common = &choices_[i];
        }
        inputs_.push_back({views_[i], shared ? *common : choices_[i], EvaluationNeed::Policy});
    }
    return inputs_;
}

std::span<const SearchEvaluationInput> BeliefTracker::observe(
    const Decision& decision, const TurnChoice& selected, const SearchWorker& worker) {
    const std::span<const SearchEvaluationInput> rows = observe(decision, selected);
    if (rows.empty()) return {};
    policies_.resize(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        policies_[i] = worker.recalled_policy(rows[i].view);
        if (policies_[i].empty()) {
            missing_.push_back(i);
            missing_inputs_.push_back(rows[i]);
        }
    }
    if (missing_inputs_.empty()) {
        update_policies(policies_);
        return {};
    }
    return missing_inputs_;
}

void BeliefTracker::update(std::span<const SearchEvaluation> evaluations) {
    if (!missing_.empty()) {
        if (evaluations.size() != missing_.size()) {
            throw std::invalid_argument("belief update needs one evaluation per pending row");
        }
        for (std::size_t i = 0; i < missing_.size(); ++i) {
            policies_[missing_[i]] = evaluations[i].policy_logits;
        }
        missing_.clear();
        missing_inputs_.clear();
        update_policies(policies_);
        return;
    }
    fold_policies(evaluations.size(), [&](const std::size_t i) {
        return std::span<const float>(evaluations[i].policy_logits);
    });
}

void BeliefTracker::update_policies(const std::span<const std::span<const float>> policies) {
    fold_policies(policies.size(), [&](const std::size_t i) { return policies[i]; });
}

template <typename PolicyAt>
void BeliefTracker::fold_policies(const std::size_t count, PolicyAt policy_at) {
    if (count != pending_view_count_) {
        throw std::invalid_argument("belief update needs one evaluation per observed view");
    }
    if (pending_groups_.empty()) return;
    // Temper multi-slot updates by 1 / concealed so a single action explaining one hidden card
    // does not over-penalize the other hidden card(s).
    const double effective_temp = temperature_ / static_cast<double>(pending_slot_count_);
    for (const PendingGroup& group : pending_groups_) {
        Slot& tracked = slots_[pending_seat_][group.slot];
        bool any_legal = false;
        double best_term = kImpossible;
        std::array<double, 4> terms{};
        std::size_t term_count = 0;
        for (std::size_t i = group.begin; i < group.end; ++i) {
            const auto& choices = inputs_[i].choices;
            const auto logits = policy_at(i);
            if (logits.size() != choices.size()) {
                throw std::invalid_argument("belief update evaluation is not aligned with its choices");
            }
            const auto chosen = std::find(choices.begin(), choices.end(), selected_);
            if (chosen == choices.end()) continue;
            any_legal = true;
            if (effective_temp == 0.0) continue;
            const double log_probability =
                static_cast<double>(logits[static_cast<std::size_t>(chosen - choices.begin())])
                - log_sum_exp(logits);
            const double term = pending_rep_log_weights_[i] + log_probability;
            terms[term_count++] = term;
            best_term = std::max(best_term, term);
        }
        double& weight = tracked.log_weight[group.card];
        if (!any_legal) {
            weight = kImpossible;  // illegal under every partner representative
            continue;
        }
        if (effective_temp == 0.0) continue;  // zero temperature only rules out illegal identities
        double marginalized = best_term;
        if (term_count > 1) {
            double total = 0.0;
            for (std::size_t t = 0; t < term_count; ++t) total += std::exp(terms[t] - best_term);
            marginalized = best_term + std::log(total);
        }
        weight += effective_temp * marginalized;
    }
    pending_slot_count_ = 0;
    pending_view_count_ = 0;
    pending_groups_.clear();
    pending_rep_log_weights_.clear();
}

std::vector<ConcealedBelief> BeliefTracker::belief(
    const Decision& decision, const std::uint8_t observer, const double floor) {
    if (!(floor >= 0.0 && floor <= 1.0)) throw std::invalid_argument("belief floor must lie in [0, 1]");
    synchronize(decision.state);
    State projection = decision.state;
    internal::conceal_all(projection);
    std::vector<ConcealedBelief> out;
    for (std::uint8_t seat = 0; seat < projection.player_count; ++seat) {
        if (seat == observer) continue;
        const auto& reserves = projection.players[seat].reserves;
        for (std::uint8_t slot = 0; slot < kReserveSlotsPerPlayer; ++slot) {
            const auto& reserve = reserves[slot];
            const Slot& tracked = slots_[seat][slot];
            if (!reserve || !reserve->concealed || !tracked.concealed || tracked.tier != reserve->tier) continue;
            const CardSet candidates = public_candidates(projection, reserve->tier, catalog_);
            double best = kImpossible;
            for (const std::uint16_t card : candidates) best = std::max(best, tracked.log_weight[card]);
            ConcealedBelief entry{seat, slot, {}};
            const double uniform = 1.0 / static_cast<double>(candidates.size());
            double total = 0.0;
            if (best != kImpossible) {
                for (const std::uint16_t card : candidates) total += std::exp(tracked.log_weight[card] - best);
            }
            for (const std::uint16_t card : candidates) {
                const double posterior = best == kImpossible
                    ? uniform
                    : std::exp(tracked.log_weight[card] - best) / total;
                entry.weight[card] = static_cast<float>((1.0 - floor) * posterior + floor * uniform);
            }
            out.push_back(entry);
        }
    }
    return out;
}

const std::array<double, kCardCount>* BeliefTracker::log_likelihood(
    const std::uint8_t seat, const std::uint8_t slot) const {
    if (seat >= kMaxPlayers || slot >= kReserveSlotsPerPlayer) {
        throw std::out_of_range("belief reserve is out of range");
    }
    const Slot& tracked = slots_[seat][slot];
    return tracked.concealed ? &tracked.log_weight : nullptr;
}

}  // namespace cppsml
