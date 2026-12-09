#pragma once

#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace cppsml::internal {

// `Public` hides even the prover's own concealed identities: proves wins, never refutes.
enum class ProverKnowledge : std::uint8_t { OwnView, Public };

enum class ProofNodeKind : std::uint8_t { Main, Cleanup, Chance, Terminal };

// Chance node: a MAIN outcome with a draw the prover observes; unobserved draws merge into
// their successor.
struct ProofNode {
    ProofNodeKind kind{};
    Decision decision;
    std::optional<OwedDraw> draw;
    std::size_t cleanup_count{};
    std::optional<TerminalFacts> terminal;
    std::array<std::uint8_t, kTokenColorCount> forced_return{};
    std::optional<std::uint8_t> forced_noble;

    std::uint8_t actor() const noexcept { return decision.state.current_player; }
};

// Assumes fixed starter/noble-slot identities and ply span < 256 (one root and horizon).
struct LevelKey {
    std::array<std::uint8_t, 16 + kMarketSlotCount + (8 + kReserveSlotsPerPlayer) * kPlayerCount> bytes{};
    bool operator==(const LevelKey&) const = default;
    std::uint64_t hash() const noexcept;
};
LevelKey level_key(const ProofNode& node);

struct ProofKey {
    LevelKey local;
    std::uint32_t ply{};
    std::uint8_t starter{};
    std::array<std::uint8_t, kVisibleNobleCount> nobles{};
    bool operator==(const ProofKey&) const = default;
    std::uint64_t hash() const noexcept;
};

ProofKey proof_key(const ProofNode& node);

// `decision` must already be the prover's knowledge.
ProofNode decision_node(Decision decision);

// Others' choices cover every concealed identity; observed draws every compatible card. Native
// transitions are the outcome authority.
class ProofGame {
public:
    ProofGame(
        std::uint8_t prover,
        ProverKnowledge knowledge,
        std::uint32_t max_game_plies,
        const Catalog& catalog);

    std::uint8_t prover() const noexcept { return prover_; }
    ProverKnowledge knowledge() const noexcept { return knowledge_; }

    bool restricted() const noexcept { return knowledge_ == ProverKnowledge::Public; }

    bool prover_chooses(const ProofNode& node) const noexcept;
    bool wins(const TerminalFacts& terminal) const noexcept;

    // Hides identities the knowledge lacks, in place.
    void project(State& state) const;

    std::optional<TurnChoice> closing_choice(const ProofNode& node);

    // Search order: purchases by prestige, reservations, rest; a function of the node alone.
    void choices(const ProofNode& node, std::vector<TurnChoice>& choices);

    // `choice`: one of `choices(node)`, or for a non-prover actor any legal choice of a
    // compatible world.
    void after_choice(const ProofNode& node, const TurnChoice& choice, ProofNode& out) const;

    void outcomes(const ProofNode& node, std::vector<std::uint16_t>& cards) const;
    void after_outcome(const ProofNode& node, std::uint16_t card, ProofNode& out) const;

private:
    void ordered(std::vector<TurnChoice>& choices);
    bool pass_legal(const State& state) const;
    void concealed_purchases(const State& state, std::vector<TurnChoice>& choices);
    void complete_step(TurnStep step, ProofNode& out) const;

    std::uint8_t prover_;
    ProverKnowledge knowledge_;
    std::uint32_t max_game_plies_;
    const Catalog* catalog_;
    std::vector<std::array<std::uint8_t, kTokenColorCount>> payments_;
    std::vector<std::pair<std::uint32_t, std::size_t>> order_;
    std::vector<TurnChoice> sorted_;
};

// Lowest-first distinct unknown tier cards: one compatible world for identity-blind choices.
void fill_concealed(State& state, std::uint8_t seat, const Catalog& catalog);

// Admissible facts (docs/specs/sure-win-proof.md, "Soundness"); `remaining` counts the current
// turn.
enum class ProofVerdict : std::uint8_t {
    Open,
    ProverWins,
    // Secure-plan theorem: plan stays legal and beats every envelope at each possible ending.
    ProverSecures,
    ClosingChoice,
    // Some reply and draw strategy defeats every prover strategy.
    ProverCannotWin,
};

// Each term only tightens a bound; every combination is admissible.
struct BoundTerms {
    bool hold_limit{true};
    bool gem_supply{true};
    bool draws{true};
    bool final_score{true};
    bool race{true};
    bool secure_plan{true};
    bool blocking{true};
    bool operator==(const BoundTerms&) const = default;
};

struct PurchaseResources {
    PurchaseResources(const PlayerState& player, BoundTerms terms, std::uint8_t gem_supply);

    std::array<int, kGemColorCount> bonuses{};
    std::array<int, kGemColorCount> tokens{};
    std::array<int, kGemColorCount> supply_credit{};
    int gold{};
    int hold_limit{};
};

// Least own turns (purchase included) before `card` is buyable: 1 + relaxed `h_res`, raised by
// the enabled terms. Counts from the current turn at the seat's MAIN decision, else from its
// next turn. Valid when only the acting seat, mid-turn, holds more than ten tokens.
std::uint32_t purchase_turns(const PurchaseResources& resources, const Card& card);

struct Release {
    std::uint32_t weight{};
    std::uint32_t release{};
};

// `tokens`: payment (colored before gold) or take gain; `slot`: reserve slot.
struct PlanStep {
    std::uint32_t ply{};
    PrimaryFamily family{};
    std::uint8_t slot{};
    std::uint16_t card{};
    std::array<std::uint8_t, kTokenColorCount> tokens{};
    std::optional<std::uint16_t> noble;
};
using SecurePlan = std::vector<PlanStep>;

// Null when none matches.
const TurnChoice* plan_choice(
    const SecurePlan& plan, const ProofNode& node, const std::vector<TurnChoice>& choices);

struct OpenEstimate {
    std::uint32_t turns{};
    std::uint32_t excess{};
};

class ProofBounds {
public:
    ProofBounds(std::uint8_t prover, std::uint32_t max_game_plies, const Catalog& catalog, BoundTerms terms)
        : prover_(prover), max_game_plies_(max_game_plies), catalog_(&catalog), terms_(terms) {}

    // `plans = false` skips plan searches.
    ProofVerdict classify(const ProofNode& node, std::uint32_t remaining,
                          OpenEstimate* estimate, SecurePlan* plan = nullptr, bool plans = true);

    // Turns (current included) that may complete before the last game-ending turn within
    // `remaining` and the ply cap. Zero when no ending fits.
    std::uint32_t ending_window(const State& state, std::uint32_t remaining) const;

    // Saturated at 255, 0 = not computed. Reads only tokens and bonuses: one memo serves every
    // seat.
    struct ReleaseMemo {
        std::array<std::uint8_t, kTokenColorCount> tokens{};
        std::array<std::uint8_t, kGemColorCount> bonuses{};
        std::array<std::uint8_t, kCardCount> turns{};
    };
    ReleaseMemo& memo_for(const PlayerState& player);
    BoundTerms terms() const noexcept { return terms_; }
    const Catalog& catalog() const noexcept { return *catalog_; }

private:
    bool final_turn(const State& state) const;
    ProofVerdict closing_race(const ProofNode& node, std::uint32_t window) const;
    std::uint32_t blocked_bound(const ProofNode& node, std::uint32_t window,
                                std::uint32_t own_turns, bool mid_turn,
                                const std::vector<Release>& cards, std::vector<Release>& market,
                                std::vector<Release>& nobles);
    std::uint32_t final_turn_prestige_bound(const ProofNode& node) const;
    struct RacePick {
        std::uint8_t seat{};
        std::uint32_t turn{};
        std::uint32_t prestige{};
    };
    std::size_t race_picks(const ProofNode& node, std::uint32_t window,
                           std::array<RacePick, kPlayerCount>& picks) const;
    bool secure_plan(const ProofNode& node, std::uint32_t window, SecurePlan* plan);
    // A refutation.
    bool rival_secures(const ProofNode& node, std::uint32_t window);

    std::uint8_t prover_;
    std::uint32_t max_game_plies_;
    const Catalog* catalog_;
    BoundTerms terms_;
    static constexpr unsigned kReleaseMemoBits = 6;
    std::array<ReleaseMemo, std::size_t{1} << kReleaseMemoBits> releases_{};
    std::vector<Release> cards_;
    std::vector<Release> nobles_;
    std::vector<Release> market_;
    std::vector<Release> blocked_;
};

}  // namespace cppsml::internal
