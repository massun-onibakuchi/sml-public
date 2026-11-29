#pragma once

#include "cppsml/dfpn/proof.hpp"
#include "table_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Depth-first proof-number search for a sure win (docs/specs/sure-win-proof.md): the
// prover's decisions are OR nodes, every other decision and every observed draw AND nodes.
namespace cppsml::internal {

struct ProofKeyHash {
    std::size_t operator()(const ProofKey& key) const noexcept {
        return static_cast<std::size_t>(key.hash());
    }
};

enum class ProofStatus : std::uint8_t { Proven, Disproven, Unknown };

// One proof query: the prover and its knowledge, the ply its horizon of completed turns
// counts from, and the most generated nodes it may spend.
// `bounds`, `estimates` and `terms` exist for ablations: without bounds the search is
// plain DFPN over the same game, and every setting decides the same answers.
struct ProofQuery {
    std::uint8_t prover{};
    ProverKnowledge knowledge{ProverKnowledge::OwnView};
    std::uint32_t start_ply{};
    std::uint32_t horizon_turns{};
    std::uint64_t node_budget{};
    bool bounds{true};
    bool estimates{true};
    BoundTerms terms{};
    // Solve the least horizon of every shorter ending window first (horizon deepening).
    bool deepening{true};
    // Generate one choice per last-round class at a take-safe decision.
    bool classes{true};
};

struct ProofOutcome {
    ProofStatus status{ProofStatus::Unknown};
    // A proven root decision of the prover: its proof choice.
    std::optional<TurnChoice> choice;
    std::uint64_t nodes{};
};

// The explicit proof prefix ends at each secured plan's exact observation. Its suffix
// is an executable policy, not a table of every decision it could reach.
struct ProofCertificate {
    std::uint8_t prover{};
    ProverKnowledge knowledge{};
    std::uint32_t start_ply{};
    std::uint32_t horizon_turns{};
    struct PlanCut {
        ProofNode origin;
        SecurePlan plan;
    };
    std::unordered_map<ProofKey, TurnChoice, ProofKeyHash> moves;
    std::vector<PlanCut> plans;
    bool has_closing_rule{};

    // Detached roots need not follow the preceding invocation. Accept a plan step only
    // on an observation actually reachable from its cut under that plan.
    std::optional<TurnChoice> choice(const ProofNode& target, ProofGame& game) const;
};

class ProofSolver {
public:
    // `catalog` must outlive the solver.
    ProofSolver(std::uint32_t max_game_plies, const Catalog& catalog);
    ProofSolver(std::uint32_t, Catalog&&) = delete;

    // Searches from `root`, a node of the query's knowledge. The table starts empty, so the
    // outcome is a function of the root and the query.
    ProofOutcome solve(const ProofNode& root, const ProofQuery& query);

    // The strategy of the last proven solve. Does not expand secured plans.
    ProofCertificate certificate();

private:
    using Numbers = ProofNumbers;
    struct Child {
        ProofNode node;
        LevelKey key;
        std::uint64_t hash{};
        Numbers numbers;
    };
    struct Level {
        std::vector<Child> children;
        std::size_t count{};
        // Whether every child was generated, or one decided the node.
        bool complete{};
        std::vector<TurnChoice> choices;
        std::vector<std::uint16_t> cards;
        // The choice each child follows: children skip choices of a class already generated.
        std::vector<std::uint16_t> indices;
        std::vector<std::uint32_t> classes;
        std::optional<TurnChoice> reply;  // last decisive sibling action, an ordering hint
    };

    std::uint32_t remaining(const ProofNode& node) const;
    void evaluate(Child& child);
    void expand(const Child& parent, std::size_t depth);
    bool last_round_classes(const ProofNode& node) const;
    ProofOutcome solve_level(const ProofNode& root);
    Numbers scout(const Child& parent, std::size_t depth, std::uint64_t stop);
    std::size_t adverse_draw(const ProofNode& node, const std::vector<std::uint16_t>& cards) const;
    Numbers search(const Child& parent, Numbers thresholds, std::size_t depth);
    void extract(const ProofNode& node, ProofCertificate& certificate,
                 std::unordered_set<ProofKey, ProofKeyHash>& visited);

    std::uint32_t max_game_plies_;
    const Catalog* catalog_;
    std::optional<ProofGame> game_;
    std::optional<ProofBounds> bounds_;
    ProofQuery query_;
    // The last solve's root, which its certificate starts from.
    ProofNode root_;
    std::uint64_t nodes_{};
    bool exhausted_{};
    ProofTable table_;
    std::vector<Level> levels_;
    // A restricted prover's covered choices at a node its bounds call won.
    std::vector<TurnChoice> playable_;
    // Tags of nodes whose secured-plan searches failed under the current stamp and
    // horizon, direct-mapped and lossy; allocated by the first query that plans.
    std::vector<std::uint64_t> unplanned_;
};

// The certificate's verdict over complete worlds, independent of the solver's merging,
// generation and bounds: every world compatible with `root` (the prover's knowledge),
// every legal reply there, every card of the world's deck; the prover plays the
// certificate's choice for its observation at each of its decisions.
enum class CertificateVerdict : std::uint8_t { Valid, Invalid, Incomplete };
struct CertificateCheck {
    CertificateVerdict verdict{};
    std::string failure;
    std::uint64_t worlds{};
    std::uint64_t nodes{};
    // Exact only after a complete, valid world traversal.
    std::optional<std::uint32_t> longest_win;
};
CertificateCheck check_certificate(
    const ProofCertificate& certificate,
    const Decision& root,
    std::uint32_t max_game_plies,
    const Catalog& catalog,
    std::uint64_t node_limit);

// Plain AND/OR evaluation of the proof game: no table, bounds, estimates or lazy cuts.
// Null when `node_limit` generated nodes do not suffice.
std::optional<bool> exhaustive_win(
    ProofGame& game,
    const ProofNode& root,
    std::uint32_t start_ply,
    std::uint32_t horizon_turns,
    std::uint64_t node_limit);

}  // namespace cppsml::internal
