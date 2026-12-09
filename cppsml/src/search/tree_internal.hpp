#pragma once

#include "memo_internal.hpp"
#include "splendor/turn.hpp"
#include "cppsml/search/search.hpp"
#include "cppsml/common/game.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

// One public tree; decisions keep statistics per actor information (docs/specs/search.md,
// "Public tree and information entries").
namespace cppsml::internal {

// Seat-indexed over seated players only (`require_player_count`).
using Utility = std::array<double, kPlayerCount>;

Utility to_utility(const std::array<double, kMaxPlayers>& utility);

// Concealed identities per reserve slot; `kNoCard` where not concealed.
inline constexpr std::uint16_t kNoCard = UINT16_MAX;
using SeatType = std::array<std::uint16_t, kReserveSlotsPerPlayer>;
inline constexpr SeatType kNoConcealedCard{kNoCard, kNoCard, kNoCard};

struct Successor;
struct PublicNode;

// Holds only what a descent touches; selection reads every edge.
struct Edge {
    std::uint64_t visits{};
    // Actor's utility component summed over visits, never negated.
    double value_total{};
    // Unbacked-up selections; later batch simulations read each as a virtual visit at the
    // current estimate. Released on backup; never in results or retained statistics.
    std::uint32_t in_flight{};
    // Shared across types; set on first traversal.
    Successor* successor{};

    // Real plus virtual visits; only exploration terms and CLEANUP forcing read them, estimates
    // read `visits`.
    std::uint64_t selection_visits() const { return visits + in_flight; }
};

// Unvisited choices share one zero statistic. Slot numbers are local to a type and layer, not
// action IDs.
class ChoiceEdges {
public:
    void reset(std::size_t count);
    std::size_t size() const { return slots_.size(); }
    std::span<const Edge> traversed() const { return traversed_; }
    const Edge& operator[](std::size_t action) const {
        const auto slot = slots_[action];
        return slot ? traversed_[slot - 1] : unseen_;
    }
    // Take the virtual visit only after both allocating operations succeed. Paths store action
    // indices.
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

// Whether the choice's turn decides the game regardless of draw, checked once from the entry's
// view.
struct ExactOutcome {
    bool checked{};
    std::optional<Utility> utility;
};

// One decision as one actor type knows it. A resolved non-root entry carries no evaluator
// output; only its resolution is read.
struct InfoEntry {
    // Public nodes outlive entries, across re-roots too; only concealed-identity actors need a
    // private copy.
    const Decision* view{};
    std::unique_ptr<Decision> private_view;
    std::vector<TurnChoice> choices;
    // Empty until a deferring evaluator supplies logits on first selection.
    SharedLogits logits;
    std::vector<double> priors;
    // Empty at T=1 (and for Gumbel); model-policy sampling always reads raw `priors`.
    std::vector<double> tempered_priors;
    Utility evaluator_utility{};
    float evaluator_value{};
    bool evaluated{};
    ChoiceEdges edges;
    // Choice-aligned once checked (only seats that can end the game); else empty.
    std::vector<ExactOutcome> exact;
    // Exact on expansion: decisive win, all choices final, or `proven`. `action` is the
    // lowest-index best choice or the certified one; every selection takes it. A proven turn
    // need not end the game, so traversal stops here.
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

// Root simulations hold the root seat's true concealed cards; model ones draw all from the
// public belief. Neither reads the other's entries for its own statistics.
enum class Layer : std::uint8_t { Root, Model };

// Unresolved deferred-policy leaf: only seated utilities are new.
using Frontier = std::array<float, kPlayerCount>;

// Compact inline slot: empty/expanded InfoEntry, value-only Frontier, or eager PolicyFrontier
// with no separate heap allocation.
class EntrySlot {
public:
    enum class Kind : std::uint8_t { Expanded, Frontier, PolicyFrontier };

    EntrySlot() noexcept : expanded_(nullptr), kind_(Kind::Expanded) {}
    ~EntrySlot() { reset(); }

    EntrySlot(EntrySlot&& other) noexcept
        : logits_(std::move(other.logits_)),
          logits_size_(other.logits_size_),
          kind_(other.kind_) {
        if (kind_ == Kind::Expanded) {
            expanded_ = other.expanded_;
        } else {
            utility_ = other.utility_;
        }
        other.expanded_ = nullptr;
        other.logits_size_ = 0;
        other.kind_ = Kind::Expanded;
    }

    EntrySlot& operator=(EntrySlot&& other) noexcept {
        if (this == &other) return *this;
        reset();
        logits_ = std::move(other.logits_);
        logits_size_ = other.logits_size_;
        kind_ = other.kind_;
        if (kind_ == Kind::Expanded) {
            expanded_ = other.expanded_;
        } else {
            utility_ = other.utility_;
        }
        other.expanded_ = nullptr;
        other.logits_size_ = 0;
        other.kind_ = Kind::Expanded;
        return *this;
    }

    EntrySlot(const EntrySlot&) = delete;
    EntrySlot& operator=(const EntrySlot&) = delete;

    void reset() noexcept {
        if (kind_ == Kind::Expanded && expanded_ != nullptr) {
            delete expanded_;
        }
        expanded_ = nullptr;
        logits_.reset();
        logits_size_ = 0;
        kind_ = Kind::Expanded;
    }

    bool is_expanded() const noexcept { return kind_ == Kind::Expanded; }
    bool is_frontier() const noexcept { return kind_ == Kind::Frontier; }
    bool is_policy_frontier() const noexcept { return kind_ == Kind::PolicyFrontier; }

    InfoEntry* expanded() const noexcept {
        return kind_ == Kind::Expanded ? expanded_ : nullptr;
    }

    std::unique_ptr<InfoEntry> take_expanded() noexcept {
        if (kind_ != Kind::Expanded) return nullptr;
        std::unique_ptr<InfoEntry> out(expanded_);
        expanded_ = nullptr;
        return out;
    }

    const Frontier& frontier() const noexcept { return utility_; }

    SharedLogits take_logits() noexcept {
        SharedLogits out{std::move(logits_), logits_size_};
        logits_size_ = 0;
        return out;
    }

    void set_expanded(std::unique_ptr<InfoEntry> entry) noexcept {
        reset();
        expanded_ = entry.release();
        kind_ = Kind::Expanded;
    }

    void set_frontier(const Frontier& value) noexcept {
        reset();
        utility_ = value;
        kind_ = Kind::Frontier;
    }

    void set_policy_frontier(const Frontier& value, SharedLogits logits) noexcept {
        reset();
        utility_ = value;
        logits_ = std::move(logits.data);
        logits_size_ = logits.size;
        kind_ = Kind::PolicyFrontier;
    }

private:
    std::shared_ptr<const float[]> logits_;
    union {
        InfoEntry* expanded_;
        Frontier utility_;
    };
    std::uint32_t logits_size_{};
    Kind kind_{Kind::Expanded};
};

static_assert(sizeof(EntrySlot) == 32);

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

// Terminal facts, a public refill, or the next decision. A private blind draw keeps `next`:
// indistinguishable to others, so it extends the owner's type instead of branching.
struct Successor {
    TurnChoice choice;
    std::optional<TerminalFacts> terminal;
    // Pending MAIN draw: owed draw and the tier's public unknowns (each world's deck is a
    // subset).
    std::unique_ptr<MainOutcome> draw;
    std::vector<OutcomeBranch> refills;
    std::unique_ptr<PublicNode> next;
};

// Concealed reserves without identity. Stores the first actor type's root slot inline; model
// entries and additional actor types spill to `overflow` only when needed.
struct PublicNode {
    struct Overflow {
        EntrySlot primary_model;
        std::vector<TypedEntries> others;
    };

    Decision decision;
    EntrySlot primary_root;
    SeatType primary_type{};
    bool has_primary{};
    std::unique_ptr<Overflow> overflow;
    std::vector<std::unique_ptr<Successor>> successors;

    // Added empty on first use.
    EntrySlot& entry_at(const SeatType& type, Layer layer);
    EntrySlot* find_entry_at(const SeatType& type, Layer layer) noexcept;
    std::uint8_t actor() const { return decision.state.current_player; }
};

// Monotone along a game: by ply, then MAIN to CLEANUP.
std::uint64_t progress(const Decision& decision);

Successor* find_successor(PublicNode& node, const TurnChoice& choice);

class EntryPool;

class SuccessorBuilder {
public:
    SuccessorBuilder(std::uint32_t max_game_plies, const Catalog& catalog)
        : max_game_plies_(max_game_plies), catalog_(&catalog) {}

    // Created on first use. `choice` is legal for some actor type; a concealed-reserve purchase
    // names its card. `pool` supplies nodes and successors: the caller's own (a worker advances
    // on any thread, and a pool belongs to one).
    Successor& successor(PublicNode& node, const TurnChoice& choice, EntryPool& pool) const;
    PublicNode& refill(Successor& successor, std::uint16_t card, EntryPool& pool) const;

private:
    std::uint32_t max_game_plies_;
    const Catalog* catalog_;
};

// Moved out of the tree; null if absent. Progress bounds the descent.
std::unique_ptr<PublicNode> extract_public(
    std::unique_ptr<PublicNode>& node, const Decision& observed);
std::unique_ptr<PublicNode> extract_below(Successor& successor, const Decision& observed);

// Released entries, nodes and successors, per thread with capacity; may cross threads. Per
// phase since MAIN/CLEANUP sizes differ. Limits bound idle-thread memory.
class EntryPool {
public:
    static EntryPool& local();

    // Fields other than capacity are stale until overwritten.
    std::unique_ptr<InfoEntry> take(DecisionPhase phase);
    std::unique_ptr<PublicNode> take_node();
    std::unique_ptr<Successor> take_successor();
    void release(std::unique_ptr<InfoEntry> entry);
    // Keeps entries, nodes and successors up to their limits.
    void release(std::unique_ptr<PublicNode> root);

private:
    std::array<std::vector<std::unique_ptr<InfoEntry>>, 2> spare_;
    std::vector<std::unique_ptr<PublicNode>> spare_nodes_;
    std::vector<std::unique_ptr<Successor>> spare_successors_;
    std::vector<std::unique_ptr<PublicNode>> stack_;
};

}  // namespace cppsml::internal
