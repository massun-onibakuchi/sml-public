#include "cppsml/dfpn/session.hpp"

#include "solver_internal.hpp"
#include "cppsml/common/public_state.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <utility>

namespace cppsml {
namespace {

const Decision& acting_decision(const PlayerView& view) {
    if (!view.acting()) throw std::invalid_argument("a proof choice needs the acting seat's view");
    return view.decision();
}

internal::ProofOutcome solve_win(internal::ProofSolver& solver, const internal::ProofNode& root,
                                 std::uint8_t prover, const SureWinQuery& query) {
    return solver.solve(root, {.prover = prover,
                               .start_ply = root.decision.state.game_ply,
                               .horizon_turns = query.horizon_turns,
                               .node_budget = query.node_budget});
}

LosingChoiceResult solve_loss(internal::ProofSolver& solver, const Decision& decision,
                              const TurnChoice& choice, const SureWinQuery& query,
                              std::uint64_t total_budget, std::uint32_t max_game_plies,
                              const Catalog& catalog) {
    Decision shared = decision;
    internal::conceal_all(shared.state);
    const internal::ProofNode root = internal::decision_node(std::move(shared));
    internal::ProofNode after;
    LosingChoiceResult result;
    for (std::uint8_t seat = 0; seat < kPlayerCount && result.nodes < total_budget; ++seat) {
        if (seat == decision.state.current_player) continue;
        const internal::ProofGame game(
            seat, internal::ProverKnowledge::Public, max_game_plies, catalog);
        game.after_choice(root, choice, after);
        const auto outcome = solver.solve(after, {
            .prover = seat,
            .knowledge = internal::ProverKnowledge::Public,
            .start_ply = decision.state.game_ply,
            .horizon_turns = query.horizon_turns,
            .node_budget = std::min<std::uint64_t>(query.node_budget, total_budget - result.nodes),
        });
        result.nodes += outcome.nodes;
        if (outcome.status == internal::ProofStatus::Proven) {
            result.losing = true;
            break;
        }
    }
    return result;
}

}  // namespace

ValidationResult validate_sure_win_query(const SureWinQuery& query) {
    if (query.horizon_turns == 0 || query.horizon_turns > kMaxSureWinHorizonTurns) {
        return ValidationResult{
            false, "horizon_turns must be in [1, " + std::to_string(kMaxSureWinHorizonTurns) + "]"};
    }
    if (query.node_budget == 0) return ValidationResult{false, "node_budget must be positive"};
    return ValidationResult{true, {}};
}

SureWinResult prove_sure_win(
    const PlayerView& view,
    const SureWinQuery& query,
    const std::uint32_t max_game_plies,
    const Catalog& catalog) {
    if (const ValidationResult result = validate_sure_win_query(query); !result) {
        throw std::invalid_argument("invalid sure-win query: " + result.message);
    }
    const Decision& decision = view.decision();
    // Some compatible world must hold the decision; the view itself lacks the other seats'
    // concealed identities, which no choice of the prover reads.
    require_player_count(decision.state);
    Decision world = decision;
    for (std::uint8_t seat = 0; seat < kPlayerCount; ++seat) {
        internal::fill_concealed(world.state, seat, catalog);
    }
    if (const ValidationResult result = validate_decision(world, max_game_plies, catalog); !result) {
        throw std::invalid_argument("invalid sure-win decision: " + result.message);
    }
    internal::ProofSolver solver(max_game_plies, catalog);
    const auto outcome = solve_win(solver, internal::decision_node(decision), view.observer(), query);
    SureWinResult result;
    result.nodes = outcome.nodes;
    switch (outcome.status) {
        case internal::ProofStatus::Proven:
            result.status = SureWinStatus::WinProven;
            result.choice = outcome.choice;
            break;
        case internal::ProofStatus::Disproven:
            result.status = SureWinStatus::NoForcedWin;
            break;
        case internal::ProofStatus::Unknown:
            result.status = SureWinStatus::Unknown;
            break;
    }
    return result;
}

LosingChoiceResult prove_losing_choice(
    const PlayerView& view,
    const TurnChoice& choice,
    const SureWinQuery& query,
    const std::uint32_t max_game_plies,
    const Catalog& catalog) {
    if (const ValidationResult result = validate_sure_win_query(query); !result) {
        throw std::invalid_argument("invalid sure-win query: " + result.message);
    }
    const Decision& decision = acting_decision(view);
    internal::ProofSolver solver(max_game_plies, catalog);
    const auto total_budget = std::uint64_t{query.node_budget} * (kPlayerCount - 1);
    return solve_loss(solver, decision, choice, query, total_budget, max_game_plies, catalog);
}

struct ProofSession::Impl {
    std::uint32_t max_game_plies;
    const Catalog& catalog;
    std::uint32_t horizon;
    internal::ProofSolver solver{max_game_plies, catalog};
    std::array<std::optional<internal::ProofCertificate>, kPlayerCount> certificates{};
};

ProofSession::ProofSession(std::uint32_t max_game_plies, const Catalog& catalog, std::uint32_t horizon)
    : impl_(std::make_unique<Impl>(max_game_plies, catalog, horizon)) {}

ProofSession::~ProofSession() = default;

std::optional<TurnChoice> ProofSession::root_choice(const PlayerView& view, std::uint32_t budget) {
    const auto root = internal::decision_node(acting_decision(view));
    const auto seat = view.actor();
    auto& certificate = impl_->certificates[seat];
    if (certificate) {
        internal::ProofGame game(
            seat, internal::ProverKnowledge::OwnView, impl_->max_game_plies, impl_->catalog);
        if (auto choice = certificate->choice(root, game)) return choice;
    }
    auto win = solve_win(impl_->solver, root, seat, {impl_->horizon, budget});
    if (win.choice) certificate = impl_->solver.certificate();
    return win.choice;
}

std::optional<TurnChoice> ProofSession::entry_choice(const PlayerView& view, std::uint32_t budget) {
    return solve_win(impl_->solver, internal::decision_node(acting_decision(view)), view.actor(),
                     {impl_->horizon, budget}).choice;
}

LosingChoiceResult ProofSession::losing_choice(const PlayerView& view, const TurnChoice& choice,
                                             std::uint32_t budget) {
    return solve_loss(impl_->solver, acting_decision(view), choice, {impl_->horizon, budget}, budget,
                      impl_->max_game_plies, impl_->catalog);
}

}  // namespace cppsml
