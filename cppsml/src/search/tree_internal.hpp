#pragma once

#include "splendor/turn.hpp"
#include "cppsml/search/search.hpp"
#include "cppsml/common/game.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <variant>
#include <vector>

// The search tree: one public tree whose decisions keep their statistics per acting
// seat's information (docs/specs/search.md, "Public tree and information entries").
namespace cppsml::internal {

// Seat-indexed utilities of the seats search plays (`require_player_count`), stored at that
// width: entries, memo records and backups hold no unseated seats.
using Utility = std::array<double, kPlayerCount>;

// The seated entries of the engine's seat-array utilities.
Utility to_utility(const std::array<double, kMaxPlayers>& utility);

// A seat's concealed identities, aligned with its reserve slots; `kNoCard` where a slot
// holds no concealed card. Its other reserves are public and need no key.
inline constexpr std::uint16_t kNoCard = UINT16_MAX;
using SeatType = std::array<std::uint16_t, kReserveSlotsPerPlayer>;
inline constexpr SeatType kNoConcealedCard{kNoCard, kNoCard, kNoCard};

struct Successor;
struct PublicNode;

// One choice's statistics: selection reads every edge of an entry, so an edge holds only
// what a descent touches.
struct Edge {
    std::uint64_t visits{};
    // Total utility of the entry's actor over its visits; every backup adds that seat's
    // component of the simulation's utility vector, never a negated value.
    double value_total{};
    // Simulations that selected the choice and have not backed up yet. A leaf batch's
    // later simulations read each as one visit at the choice's current estimate (a
    // virtual visit), so they spread over the tree instead of repeating the first one's
    // path; backup releases it, and no result or retained statistic ever holds one.
    std::uint32_t in_flight{};
    // The choice's public consequence, shared by every type that holds the choice; set
    // on the entry's first traversal of the edge.
    Successor* successor{};

    // The visits selection reads: the real ones plus the in-flight ones, each a virtual
    // visit. Only exploration terms and CLEANUP forcing read them; estimates read `visits`.
    std::uint64_t selection_visits() const { return visits + in_flight; }
};

// Most choices of a wide MAIN entry have no descents. They all read the same zero
// statistic. Slot numbers are local to one type and layer, never public action IDs.
class ChoiceEdges {
public:
    void reset(std::size_t count);
    std::size_t size() const { return slots_.size(); }
    std::span<const Edge> traversed() const { return traversed_; }
    const Edge& operator[](std::size_t action) const {
        const auto slot = slots_[action];
        return slot ? traversed_[slot - 1] : unseen_;
    }
    // Materialize before registering the path; take the virtual visit only after
    // both potentially allocating operations succeed. Paths store action indices.
    Edge& materialize(std::size_t action);
    void start(Edge& edge) noexcept {
        ++edge.in_flight;
        ++selection_total_;
    }
    void cancel(std::size_t action) {
        --traversed_[slots_[action] - 1].in_flight;
        --selection_total_;
    }
    void backup(std::size_t action, double value) {
        Edge& edge = traversed_[slots_[action] - 1];
        --edge.in_flight;
        ++edge.visits;
        edge.value_total += value;
    }
    std::uint64_t selection_total() const { return selection_total_; }

private:
    inline static constexpr Edge unseen_{};
    std::vector<std::uint16_t> slots_;
    std::vector<Edge> traversed_;
    std::uint64_t selection_total_{};
};

// Whether a choice's turn decides the game regardless of the draw, checked once from the
// entry's own view, and its exact utilities when it does.
struct ExactOutcome {
    bool checked{};
    std::optional<Utility> utility;
};

// The statistics of one decision as one type of its actor knows it: the actor's view,
// its authoritative choices, the evaluator's output for that view, and the edges'
// visits and values. A resolved entry below the root carries no evaluator output:
// selection, sampling and backup read only its resolution.
struct InfoEntry {
    // Public nodes outlive their entries, including across a re-root. Only an actor
    // with a concealed identity needs a private copy of the public decision.
    const Decision* view{};
    std::unique_ptr<Decision> private_view;
    std::vector<TurnChoice> choices;
    // Empty until the evaluator supplies the logits, which a deferring evaluator does
    // only when a descent first selects among the entry's choices.
    std::shared_ptr<const std::vector<float>> logits;
    std::vector<double> priors;
    // Empty at T=1 (and for Gumbel); model-policy sampling always reads raw `priors`.
    std::vector<double> tempered_priors;
    // The evaluator's seat-indexed utilities, and the actor's own component.
    Utility evaluator_utility{};
    float evaluator_value{};
    // Whether the evaluator values hold an evaluation.
    bool evaluated{};
    ChoiceEdges edges;
    // Choice-aligned from the first exact-outcome check, which only a seat that can end
    // the game (the round's closing seat, or any seat at the cap) reaches; else empty.
    std::vector<ExactOutcome> exact;
    // Set when the entry's value is exact on expansion: some choice wins for the actor
    // (decisive), or every choice ends the game (final), or a sure-win proof certifies a
    // choice (`proven`). `utility` is the best outcome to the actor and `action` the
    // lowest-index choice attaining it, or the certified choice; every selection takes it,
    // so every backup through the entry carries that utility. A proven choice's turn need
    // not end the game, so traversal stops at the entry.
    struct Resolution {
        Utility utility{};
        std::size_t action{};
        bool proven{};
    };
    std::optional<Resolution> resolved;

    std::uint8_t actor() const { return view->state.current_player; }
    double resolved_value() const { return resolved->utility[actor()]; }
    const std::vector<double>& puct_priors() const {
        return tempered_priors.empty() ? priors : tempered_priors;
    }
    bool has_priors() const { return !priors.empty(); }
};

// Which population writes an entry. Root simulations hold the root seat's own concealed
// cards at their true identities; model simulations draw every concealed card from the
// public belief. Neither population reads the other's entries for its own statistics.
enum class Layer : std::uint8_t { Root, Model };

// An unresolved leaf that deferred policy has no visited edges. Its actor view
// is already encoded by the public node and type; only its seated utilities are new.
using Frontier = std::array<float, kPlayerCount>;
using Expanded = std::unique_ptr<InfoEntry>;
using EntrySlot = std::variant<Expanded, Frontier>;

struct TypedEntries {
    SeatType type{};
    EntrySlot root;
    EntrySlot model;

    EntrySlot& at(const Layer layer) {
        return layer == Layer::Root ? root : model;
    }
};

struct OutcomeBranch {
    std::uint16_t card{};
    std::unique_ptr<PublicNode> node;
};

// What a choice does to the public decision: the terminal facts of an ending turn, the
// public refill whose placed card selects the next public decision, or the next public
// decision itself. A private blind draw keeps `next`: no other seat can tell its
// outcomes apart, so they extend the owner's type instead of branching the tree.
struct Successor {
    TurnChoice choice;
    std::optional<TerminalFacts> terminal;
    // The MAIN outcome awaiting its draw, as the public knows it: the owed draw and the
    // tier's public unknown cards, of which each world's deck is a subset.
    std::unique_ptr<MainOutcome> draw;
    std::vector<OutcomeBranch> refills;
    std::unique_ptr<PublicNode> next;
};

// A decision as every seat knows it: each concealed reserve without its identity, which
// stays in the unknown set. Its entries hold statistics per acting type and layer.
struct PublicNode {
    Decision decision;
    std::vector<TypedEntries> entries;
    std::vector<std::unique_ptr<Successor>> successors;

    // The entries of `type`, added empty on first use.
    TypedEntries& entries_of(const SeatType& type);
    // The entries of `type`, or null.
    TypedEntries* find_entries(const SeatType& type);
    std::uint8_t actor() const { return decision.state.current_player; }
};

// Decisions only advance along a game: by ply, and within one turn from MAIN to CLEANUP.
std::uint64_t progress(const Decision& decision);

// `choice`'s successor at `node` when some simulation already created it, else null.
Successor* find_successor(PublicNode& node, const TurnChoice& choice);

class SuccessorBuilder {
public:
    SuccessorBuilder(std::uint32_t max_game_plies, const Catalog& catalog)
        : max_game_plies_(max_game_plies), catalog_(&catalog) {}

    // `choice`'s successor at `node`, created on first use. `choice` is a legal choice
    // of some type of the node's actor; a purchase of a concealed reserve names its card.
    Successor& successor(PublicNode& node, const TurnChoice& choice) const;
    // The public decision after `card` refills the market slot `successor` owes.
    PublicNode& refill(Successor& successor, std::uint16_t card) const;

private:
    std::uint32_t max_game_plies_;
    const Catalog* catalog_;
};

// The descendant of `node` (or `node` itself) whose public decision is `observed`, moved
// out of the tree; null when the tree holds none. Progress bounds the descent.
std::unique_ptr<PublicNode> extract_public(
    std::unique_ptr<PublicNode>& node, const Decision& observed);
std::unique_ptr<PublicNode> extract_below(Successor& successor, const Decision& observed);

// Released entries, kept per thread with their capacity for that thread's later
// expansions. Slots move between pool threads, so an entry may be released on one thread
// and reused on another. MAIN and CLEANUP choice sets differ widely in size, so each phase
// reuses its own entries. The limit, about two default-budget MAIN trees, bounds what an
// idle thread holds: a retained MAIN entry keeps roughly 20 KB of choice and edge capacity.
class EntryPool {
public:
    static EntryPool& local();

    // A released entry of `phase` when one is spare, else a new one. Every field but its
    // capacity is stale until the caller overwrites it.
    std::unique_ptr<InfoEntry> take(DecisionPhase phase);
    void release(std::unique_ptr<InfoEntry> entry);
    // Destroys a public tree, keeping its entries up to the limit.
    void release(std::unique_ptr<PublicNode> root);

private:
    std::array<std::vector<std::unique_ptr<InfoEntry>>, 2> spare_;
    std::vector<std::unique_ptr<PublicNode>> stack_;
};

}  // namespace cppsml::internal
