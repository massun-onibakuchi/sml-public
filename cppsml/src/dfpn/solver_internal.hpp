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

// Df-pn sure-win search (docs/specs/sure-win-proof.md): prover decisions OR, others and draws
// AND.
namespace cppsml::internal {

struct ProofKeyHash {
    std::size_t operator()(const ProofKey& key) const noexcept {
        return static_cast<std::size_t>(key.hash());
    }
};

enum class ProofStatus : std::uint8_t { Proven, Disproven, Unknown };

// Ablation switches; every setting decides the same answers.
struct ProofQuery {
    std::uint8_t prover{};
    ProverKnowledge knowledge{ProverKnowledge::OwnView};
    std::uint32_t start_ply{};
    std::uint32_t horizon_turns{};
    std::uint64_t node_budget{};
    bool bounds{true};
    bool estimates{true};
    BoundTerms terms{};
    bool deepening{true};
    bool classes{true};
};

struct ProofOutcome {
    ProofStatus status{ProofStatus::Unknown};
    std::optional<TurnChoice> choice;
    std::uint64_t nodes{};
};

// Proof prefix ends at each secured plan's observation; the suffix is an executable policy.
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

    // Accepts a plan step only on an observation reachable from its cut under that plan.
    std::optional<TurnChoice> choice(const ProofNode& target, ProofGame& game) const;
};

class ProofSolver {
public:
    // `catalog` must outlive the solver.
    ProofSolver(std::uint32_t max_game_plies, const Catalog& catalog);
    ProofSolver(std::uint32_t, Catalog&&) = delete;

    // Table starts empty: the outcome depends only on root and query.
    ProofOutcome solve(const ProofNode& root, const ProofQuery& query);

    // Last proven solve's strategy; secured plans unexpanded.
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
        bool complete{};
        std::vector<TurnChoice> choices;
        std::vector<std::uint16_t> cards;
        std::vector<std::uint16_t> indices;
        std::vector<std::uint32_t> classes;
        std::optional<TurnChoice> reply;  // ordering hint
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
    ProofNode root_;
    std::uint64_t nodes_{};
    bool exhausted_{};
    ProofTable table_;
    std::vector<Level> levels_;
    std::vector<TurnChoice> playable_;
    // Failed secured-plan tags; direct-mapped, lossy.
    std::vector<std::uint64_t> unplanned_;
};

// Independent verdict over every world compatible with `root`, every legal reply and every deck
// card.
enum class CertificateVerdict : std::uint8_t { Valid, Invalid, Incomplete };
struct CertificateCheck {
    CertificateVerdict verdict{};
    std::string failure;
    std::uint64_t worlds{};
    std::uint64_t nodes{};
    // Exact only after a complete, valid traversal.
    std::optional<std::uint32_t> longest_win;
};
CertificateCheck check_certificate(
    const ProofCertificate& certificate,
    const Decision& root,
    std::uint32_t max_game_plies,
    const Catalog& catalog,
    std::uint64_t node_limit);

// Plain AND/OR evaluation; null when `node_limit` nodes do not suffice.
std::optional<bool> exhaustive_win(
    ProofGame& game,
    const ProofNode& root,
    std::uint32_t start_ply,
    std::uint32_t horizon_turns,
    std::uint64_t node_limit);

enum class SureWinStatus : std::uint8_t {
    WinProven,
    NoForcedWin,
    Unknown,
};

struct SureWinResult {
    SureWinStatus status{SureWinStatus::Unknown};
    std::optional<TurnChoice> choice;
    std::uint64_t nodes{};
};

SureWinResult prove_sure_win(
    const PlayerView& view,
    const SureWinQuery& query,
    std::uint32_t max_game_plies,
    const Catalog& catalog);

LosingChoiceResult prove_losing_choice(
    const PlayerView& view,
    const TurnChoice& choice,
    const SureWinQuery& query,
    std::uint32_t max_game_plies,
    const Catalog& catalog);

}  // namespace cppsml::internal
