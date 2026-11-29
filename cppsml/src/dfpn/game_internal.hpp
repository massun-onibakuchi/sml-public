#pragma once

#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

// The game a sure-win proof searches (docs/specs/sure-win-proof.md): every decision and
// draw as the prover knows it, its covered choices, and admissible bounds on its outcome.
namespace cppsml::internal {

// What the prover's knowledge carries. `OwnView` is the prover's own view -- its reserves
// known, every other seat's concealed identity unknown -- which is its exact information.
// `Public` also lacks the prover's own concealed identities: a coarser knowledge under
// which the prover never buys those reserves and never sees its own blind draws, so it
// can prove a win but never refute one.
enum class ProverKnowledge : std::uint8_t { OwnView, Public };

enum class ProofNodeKind : std::uint8_t { Main, Cleanup, Chance, Terminal };

// One node of the proof game as the prover knows it. A chance node is a MAIN outcome
// whose owed draw the prover observes -- a public refill, or under `OwnView` its own
// blind draw -- with `decision.state` the outcome's state. Every other blind draw is
// invisible to the prover, so it is merged into its one successor.
struct ProofNode {
    ProofNodeKind kind{};
    Decision decision;
    std::optional<OwedDraw> draw;
    std::size_t cleanup_count{};
    std::optional<TerminalFacts> terminal;

    std::uint8_t actor() const noexcept { return decision.state.current_player; }
};

// Within one root and horizon the starter and noble-slot identities are fixed,
// and the ply spans fewer than 256 turns. Outside it those facts must be explicit.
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

// The decision node of `decision`, which must already be the prover's knowledge.
ProofNode decision_node(Decision decision);

// The choices and transitions of the proof game. The prover chooses among the choices its
// knowledge supports; every other seat's choices cover every identity its concealed
// reserves may hold, and every observed draw covers every card some compatible world's
// deck may hold. Native transitions are the outcome authority.
class ProofGame {
public:
    ProofGame(
        std::uint8_t prover,
        ProverKnowledge knowledge,
        std::uint32_t max_game_plies,
        const Catalog& catalog);

    std::uint8_t prover() const noexcept { return prover_; }
    ProverKnowledge knowledge() const noexcept { return knowledge_; }

    // Whether some legal choice of the prover may be missing from its covered ones: it
    // lacks its own identities.
    bool restricted() const noexcept { return knowledge_ == ProverKnowledge::Public; }

    // Whether `node` is the prover's own decision (an OR node); every other nonterminal
    // node is an AND node.
    bool prover_chooses(const ProofNode& node) const noexcept;
    bool wins(const TerminalFacts& terminal) const noexcept;

    // `state` as the prover knows it: every concealed identity its knowledge lacks
    // returns to the unknown set. Applies in place.
    void project(State& state) const;

    // An independently winning action at the prover's round-closing decision.
    std::optional<TurnChoice> closing_choice(const ProofNode& node);

    // Every covered choice of a MAIN or CLEANUP node, written over `choices`, in search
    // order: purchases by prestige, then reservations, then the rest, canonical within
    // ties. The order is a function of the node alone.
    void choices(const ProofNode& node, std::vector<TurnChoice>& choices);

    // The node after `choice` of a decision node, written over `out`. `choice` is one of
    // `choices(node)`, or for a non-prover actor any legal choice of a compatible world.
    void after_choice(const ProofNode& node, const TurnChoice& choice, ProofNode& out) const;

    // The observed outcomes of a chance node, ascending.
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

// Fills every unknown-identity concealed reserve of `seat` in `state` with a distinct
// unknown card of its tier, lowest first: one compatible world for the choices that do
// not read those identities.
void fill_concealed(State& state, std::uint8_t seat, const Catalog& catalog);

// Admissible facts about how the game can still end (docs/specs/sure-win-proof.md,
// "Soundness"). `remaining` counts the turns that may still complete within the horizon,
// the current one included.
enum class ProofVerdict : std::uint8_t {
    // Nothing is known.
    Open,
    // Every covered choice wins for the prover by the closing. No particular
    // prover choice is required (a restricted prover must still have a choice).
    ProverWins,
    // A secured plan wins every play (the secure-plan theorem): the prover's choices at its
    // own turns until the game must end stay legal whatever the other seats and the draws
    // do, and its guaranteed score beats every other seat's prestige envelope at each
    // closing that can end the game.
    ProverSecures,
    // The prover closes the round; a winning legal action exists for each final view.
    ClosingChoice,
    // The prover cannot force a win within the horizon: some reply and draw strategy of the
    // proof game defeats each of its strategies. A favourable line may still win.
    ProverCannotWin,
};

// The optional refinements of the bounds (docs/specs/sure-win-proof.md, "Soundness"). Each
// only tightens a bound and every combination is admissible; the solver uses all of them,
// the others exist for ablations.
struct BoundTerms {
    // `h_cap`: a payment fits the ten-token hold limit, so a dearer card needs purchases
    // first, each of which gathers fewer tokens than a take.
    bool hold_limit{true};
    // `h_n`: a color's finite supply allows only so many same-color pairs.
    bool gem_supply{true};
    // Draws reveal, while any remains, an unknown card the prover cannot use in time.
    bool draws{true};
    // Couple the final card's bonus/noble gain and its purchased-card tie-break cost.
    bool final_score{true};
    // Another seat's guaranteed next purchase raises the score the prover must reach at
    // every later closing (the opponent purchase race).
    bool race{true};
    // Decide nodes without search by a plan of one seat's own turns that no other seat or
    // draw can disturb: the prover's proves its win (the secure-plan theorem), another
    // seat's refutes it (denial).
    bool secure_plan{true};
    // Another seat may reserve, at each primary with a free reserve slot, the most valuable
    // face-up card the prover could still use: the prover's face-up acquisitions are then
    // worth at most the greedy alternation's order statistics (denial by reservation).
    bool blocking{true};
    bool operator==(const BoundTerms&) const = default;
};

// A seat's resources as purchase releases read them under `terms`, with `gem_supply`
// tokens of each gem color in play: each color's bonuses and tokens and, for the supply
// term, the units gold and same-color pairs can add, computed once per seat.
struct PurchaseResources {
    PurchaseResources(const PlayerState& player, BoundTerms terms, std::uint8_t gem_supply);

    std::array<int, kGemColorCount> bonuses{};
    std::array<int, kGemColorCount> tokens{};
    std::array<int, kGemColorCount> supply_credit{};
    int gold{};
    int hold_limit{};
};

// The least number of the seat's own turns, the purchase included, before which it cannot
// buy `card`: one plus the relaxed token bound `h_res`, raised by the purchase terms the
// resources were read under. Counts from the current turn at the seat's MAIN decision and
// from its next turn otherwise; one exactly when the card is affordable at a MAIN decision.
// Valid when only the acting seat, mid-turn, holds more than ten tokens.
std::uint32_t purchase_turns(const PurchaseResources& resources, const Card& card);

// One release-time item of a unit-slot schedule: it may occupy any slot at or after
// `release`, and is worth `weight`.
struct Release {
    std::uint32_t weight{};
    std::uint32_t release{};
};

// One own turn of a secured plan, at game ply `ply`: a purchase paying colored tokens
// before gold (`tokens` is the payment; `slot` the reserve slot of a reserved purchase),
// or a take without return (`tokens` is the gain), and the noble its cleanup claims.
struct PlanStep {
    std::uint32_t ply{};
    PrimaryFamily family{};
    std::uint8_t slot{};
    std::uint16_t card{};
    std::array<std::uint8_t, kTokenColorCount> tokens{};
    std::optional<std::uint16_t> noble;
};
using SecurePlan = std::vector<PlanStep>;

// The plan's choice among `choices`, the covered choices of a decision of the prover that
// the plan reaches: its MAIN step, or at its cleanup the planned noble, else the first.
// Null when no choice matches.
const TurnChoice* plan_choice(
    const SecurePlan& plan, const ProofNode& node, const std::vector<TurnChoice>& choices);

// What the prestige envelope says of an open node: the fewest own purchase turns after which
// it reaches the target, and by how much it exceeds the target over the whole window.
struct OpenEstimate {
    std::uint32_t turns{};
    std::uint32_t excess{};
};

class ProofBounds {
public:
    ProofBounds(std::uint8_t prover, std::uint32_t max_game_plies, const Catalog& catalog, BoundTerms terms)
        : prover_(prover), max_game_plies_(max_game_plies), catalog_(&catalog), terms_(terms) {}

    // The verdict at a nonterminal node; `estimate`, when given and the node stays open,
    // receives the envelope's estimate. `plan`, when given, receives the plan behind a
    // `ProverSecures` verdict. Without `plans` the secured-plan searches are skipped: a
    // caller that knows they fail here.
    ProofVerdict classify(const ProofNode& node, std::uint32_t remaining,
                          OpenEstimate* estimate, SecurePlan* plan = nullptr, bool plans = true);

    // How many turns, the current one included, may still complete before the last turn
    // that can end the game inside `remaining` turns and the ply cap: only the round's
    // closing seat ends the game, at its first turn once the endgame is triggered. Zero
    // when no ending fits.
    std::uint32_t ending_window(const State& state, std::uint32_t remaining) const;

    // One holding's purchase release of each card, zero until computed and saturated at
    // 255. A release reads only the holding's tokens and bonuses, so one memo serves every
    // seat; a query meets few distinct holdings, so a small direct-mapped table serves most
    // nodes.
    struct ReleaseMemo {
        std::array<std::uint8_t, kTokenColorCount> tokens{};
        std::array<std::uint8_t, kGemColorCount> bonuses{};
        std::array<std::uint8_t, kCardCount> turns{};
    };
    // The memo slot of `player`'s holding, cleared if it held another.
    ReleaseMemo& memo_for(const PlayerState& player);
    BoundTerms terms() const noexcept { return terms_; }
    const Catalog& catalog() const noexcept { return *catalog_; }

private:
    bool final_turn(const State& state) const;
    ProofVerdict closing_race(const ProofNode& node, std::uint32_t window) const;
    // The prestige envelope against blocking reservations (BoundTerms::blocking).
    std::uint32_t blocked_bound(const ProofNode& node, std::uint32_t window,
                                std::uint32_t own_turns, bool mid_turn,
                                const std::vector<Release>& cards, std::vector<Release>& market,
                                std::vector<Release>& nobles);
    std::uint32_t final_turn_prestige_bound(const ProofNode& node) const;
    // Another seat's guaranteed score once its first purchase turn inside the window has
    // passed: that turn's offset from the current one, and the score.
    struct RacePick {
        std::uint8_t seat{};
        std::uint32_t turn{};
        std::uint32_t prestige{};
    };
    // Every other seat whose guaranteed purchase can reach the target, written over
    // `picks`; returns how many.
    std::size_t race_picks(const ProofNode& node, std::uint32_t window,
                           std::array<RacePick, kPlayerCount>& picks) const;
    // A secured plan of the prover at `node` inside `window`, written over `plan` when
    // given: the secure-plan theorem's sufficient condition for a win.
    bool secure_plan(const ProofNode& node, std::uint32_t window, SecurePlan* plan);
    // Whether another seat's secured plan holds a lead the prover cannot pass at any
    // closing of `window`: one strategy of the other seats that defeats every prover play.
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
