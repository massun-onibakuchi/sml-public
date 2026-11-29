#pragma once

#include "cppsml/dfpn/session.hpp"
#include "belief_internal.hpp"
#include "memo_internal.hpp"
#include "policy_internal.hpp"
#include "tree_internal.hpp"

#include "cppsml/search/worker.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace cppsml::internal {

// Root allocation state for Sequential Halving, advanced one simulation at a time so the
// invocation can suspend between forced simulations.
struct GumbelSchedule {
    std::vector<double> z;
    std::vector<std::size_t> active;
    std::vector<std::uint32_t> local;
    std::uint32_t phases{};
    std::uint32_t phase{};
    std::uint32_t allocation{};
    std::uint32_t repetition{};
    std::size_t cursor{};
    bool exhaustive{};
    bool remainder{};
};

// One level of a simulation's descent that its backup writes: the entry and the edge
// taken. Backup adds the entry actor's component of the simulation's utility vector.
struct PathStep {
    InfoEntry* entry;
    std::size_t action;
};

// A leaf the round has not installed yet: the public node, type and layer it completes,
// the acting seat's view of it, the only form an evaluator ever receives, the view's memo
// key and what the evaluation must hold: utilities (`Utility`), or the deferred priors of
// an installed entry (`Policy`). `entry` is the new entry below the root, holding only
// its choices and resolution until the evaluation completes it, or null when the leaf
// completes an entry already installed: the invocation's root, or one a descent must
// select in. `view` is empty once a new entry is complete, from the memo or an
// evaluation, and awaits only the round's settlement.
struct PendingLeaf {
    std::unique_ptr<InfoEntry> entry;
    PublicNode* node;
    SeatType type;
    Layer layer;
    std::optional<PlayerView> view;
    ViewKey key;
    EvaluationNeed need;

    InfoEntry& target() const {
        return entry ? *entry : *std::get<Expanded>(node->entries_of(type).at(layer));
    }
};

// One simulation from the root to a leaf, suspended at the leaf while it awaits
// evaluation, or at an entry while it awaits that entry's deferred priors. A Gumbel worker
// descends every simulation of a Sequential Halving round before any of their leaves is
// evaluated; a PUCT worker descends a leaf batch of them under virtual visits (see
// `round_size`). Within a round an earlier simulation is visible to a later one only as a
// virtual visit: its backup lands with the round's, in simulation order, whether its leaf
// was evaluated, served from the memo, resolved or terminal.
struct Simulation {
    std::vector<PathStep> path;
    // The population's simulation ordinal, forced simulations included, and the ordinal
    // of the next draw within this simulation: the draw's address.
    std::uint64_t ordinal{};
    std::uint64_t draw_ordinal{};
    // A model simulation: its world comes from the public belief and it writes only
    // model entries.
    bool model{};
    std::optional<std::size_t> forced;
    std::optional<std::size_t> noise_action;
    std::optional<PendingLeaf> leaf;
    // The public node whose entry for this simulation's world an earlier simulation of
    // the round is expanding: the descent resumes there once that entry is installed.
    PublicNode* waits{};
    // The public node where this simulation awaits deferred priors, requested by its own
    // leaf for its entry there or by an earlier simulation's for any entry there: the
    // descent resumes at the node as soon as the round's call installs them.
    PublicNode* awaits_priors{};
    // The utility the simulation backs up when the round settles.
    std::optional<Utility> outcome;
    // The concealed identities of this simulation's world.
    Allocation world;
};

enum class Stage { Idle, Root, Leaf, Complete };

// A resolved entry is worth its exact outcome; any other leaf is worth its evaluation.
const Utility& leaf_utility(const InfoEntry& entry);

class SearchWorkerImpl {
public:
    SearchWorkerImpl(
        SearchConfig config,
        std::uint32_t max_game_plies,
        Catalog catalog,
        SearchUse use,
        SearchWorkerOptions options);
    // `active_config_` points into this object.
    SearchWorkerImpl(const SearchWorkerImpl&) = delete;
    SearchWorkerImpl& operator=(const SearchWorkerImpl&) = delete;

    void begin(const PlayerView& root, std::uint64_t decision_seed, std::uint32_t turn_ordinal);
    void begin_fast(
        const PlayerView& root, std::uint64_t decision_seed, std::uint32_t turn_ordinal);
    void begin_open_ended(
        const PlayerView& root,
        std::uint64_t decision_seed,
        std::uint32_t turn_ordinal,
        const SearchStop& stop,
        std::uint32_t root_visit_limit,
        SearchLimit* limit);
    std::span<const SearchEvaluationInput> pending() const { return pending_inputs_; }
    void supply(std::span<SearchEvaluation> evaluations);
    bool complete() const { return stage_ == Stage::Complete; }
    SearchResult take_result();
    const TurnChoice& selected_choice() const;
    std::uint32_t completed_simulations() const;
    std::uint64_t evaluations() const;
    std::uint64_t calls() const;

private:
    // The worker's configuration, its playout-capped fast search if any, and the one the
    // current invocation runs under.
    SearchConfig full_config_;
    std::optional<SearchConfig> fast_config_;
    const SearchConfig* active_config_;
    std::uint32_t max_game_plies_;
    Catalog catalog_;
    SearchUse use_;
    // PUCT simulations that descend together before their leaves are evaluated.
    std::uint32_t leaf_batch_;
    SuccessorBuilder successors_;
#ifdef __EMSCRIPTEN__
    // Browser seats keep independent byte budgets on a single thread. A thread
    // pool would hand buffers paid for by one tree to another (or a later match).
    EntryPool seat_pool_;
    EntryPool& entry_pool() { return seat_pool_; }
#else
    static EntryPool& entry_pool() { return EntryPool::local(); }
#endif
    bool stops_when_decided_{};
    // Set while the root is a CLEANUP decision searched under the CLEANUP allocation.
    std::optional<PuctCleanupAllocation> cleanup_root_;
    std::uint32_t budget_{};
    Stage stage_{Stage::Idle};
    std::uint64_t decision_seed_{};
    std::uint32_t turn_ordinal_{};
    // Root simulations completed by this invocation; model simulations likewise.
    std::uint32_t completed_{};
    std::uint32_t model_completed_{};
    // Backed-up PUCT visits at invocation start, credited toward fixed work.
    // Open-ended headroom reads the live root total; Gumbel credits nothing.
    std::uint64_t inherited_visits_{};
    bool reused_{};
    // Consecutive completed open-ended invocations of the exact same actor view.
    // Root proofs and certified losing choices remain valid across their slices.
    bool resumes_root_{};
    // The root seat, its own concealed identities, and whether another seat conceals a
    // card a root simulation must draw.
    std::uint8_t root_seat_{};
    Allocation secrets_;
    bool others_conceal_{};
    // Where model simulations start their stratified draws of the root seat's identity.
    double stratum_offset_{};
    // This invocation's key per simulation draw domain: root simulations draw chance,
    // belief and model-policy, model simulations model-chance and public-belief.
    struct DrawKeys {
        std::uint64_t chance{};
        std::uint64_t belief{};
        std::uint64_t model_policy{};
        std::uint64_t model_chance{};
        std::uint64_t public_belief{};
    };
    DrawKeys keys_;
    std::unique_ptr<PublicNode> tree_;
    // The root seat's own entry at the tree's root.
    InfoEntry* root_{};
    std::optional<std::size_t> selected_action_;
    // The seat whose invocation built `tree_`, and whether it held concealed identities
    // its root statistics depend on.
    std::uint8_t tree_seat_{};
    bool tree_private_{};
    // The first `simulation_count_` entries are in flight, in start order; later entries
    // only keep their capacity for the next round.
    std::vector<Simulation> simulations_;
    std::size_t simulation_count_{};
    // The in-flight simulations' unevaluated leaves, in simulation order.
    std::vector<SearchEvaluationInput> pending_inputs_;
    std::vector<std::size_t> pending_simulations_;
    std::vector<double> selection_priors_;
    std::vector<std::uint64_t> noise_visit_counts_;
    GumbelSchedule schedule_;
    // Scratch reused so a descent never allocates once grown: non-root Gumbel's improved
    // policy and a hidden-sensitive entry's sampling weights.
    std::vector<double> gumbel_scratch_;
    std::vector<double> policy_scratch_;
    // State-only value evaluators do not consume a list of actions.
    bool state_only_value_{};
    unsigned max_turn_prestige_{};  // one card plus one noble, over this catalog
    std::optional<SearchResult> result_;
    TurnChoice selected_choice_;
    // Evaluations this worker already received, by actor view. A decision's tree
    // re-expands many views its predecessor's tree evaluated, and hypothetical worlds
    // share views; the memo serves them without an evaluator call. One evaluator feeds a
    // worker for its lifetime, so the memo never mixes evaluator identities.
    EvaluationMemo memo_;
    // Set during an open-ended invocation; null for a fixed-budget one. Its limit, if
    // any, and whether that limit has been due: it is asked no more.
    const SearchStop* stop_{};
    std::uint32_t root_visit_limit_{};
    SearchLimit* limit_{};
    bool limit_due_{};
    // Evaluator rows this invocation requested, and the rounds that requested any.
    std::uint64_t evaluations_{};
    std::uint64_t calls_{};
    // Deferred-priors requests below the root awaiting the next call; every one is in
    // that call, so a supply or an abandoned round clears them all.
    std::size_t pending_priors_{};
    // Draws already addressed in the current tree by open-ended invocations, per
    // population, so a resumed root continues with fresh draws instead of repeating them.
    std::uint64_t chance_address_base_{};
    std::uint64_t model_address_base_{};
    // Set by a complete open-ended invocation: the next re-roots anywhere in its tree.
    bool retains_whole_tree_{};
    std::optional<ProofSession> prover_;
    std::vector<bool> losing_;
    bool excludes_losing_{};
    // While exclusion applies, the root choices still in play.
    std::vector<bool> eligible_;
    // The root's proof allowance left for verifying its selection.
    std::uint32_t proof_allowance_{};

    void start_invocation(
        const PlayerView& root, std::uint64_t decision_seed, std::uint32_t turn_ordinal);
    void adopt_tree(const Decision& public_root);
    bool reuse_enabled() const;
    std::uint32_t budget() const { return budget_; }
    const SearchConfig& config() const { return *active_config_; }
    bool is_puct() const { return std::holds_alternative<PuctSearchConfig>(config()); }
    double puct_temperature() const;
    bool selection_can_stop_early() const;
    bool selection_decided() const;
    void require_complete() const;
    std::uint64_t address(const Simulation& simulation) const;
    DrawCursor draws(Simulation& simulation, std::uint64_t key) const;
    void draw_world(Simulation& simulation) const;
    std::size_t select(
        InfoEntry& entry, Simulation& simulation, std::optional<std::size_t>& forced);
    std::uint16_t draw_card(Simulation& simulation, const MainOutcome& outcome);
    bool expanding(const PublicNode& node, const SeatType& type, Layer layer) const;
    bool priming(const PublicNode& node) const;
    bool primed(
        InfoEntry& entry, PublicNode& node, Simulation& simulation, const SeatType& type,
        Layer layer);
    void descend(Simulation& simulation);
    void descend_from(
        Simulation& simulation, PublicNode* node, std::optional<std::size_t> forced);
    void backup(Simulation& simulation, const Utility& utility);

    // `root` marks the invocation's own root entry, evaluated even when resolved.
    bool expand(PublicNode& node, Simulation& simulation, Layer layer, bool root);
    bool ready_root(Simulation& simulation);
    void materialize_choices(InfoEntry& entry);
    std::unique_ptr<InfoEntry> new_entry(const PublicNode& node, const SeatType& type);
    InfoEntry* promote(EntrySlot& slot, PublicNode& node, const SeatType& type);
    InfoEntry* activate(EntrySlot& slot, PublicNode& node, const SeatType& type) {
        if (auto* active = std::get_if<Expanded>(&slot)) return active->get();
        return promote(slot, node, type);
    }
    bool complete_from_memo(InfoEntry& entry, const ViewKey& key);
    void complete_value(InfoEntry& entry, std::span<const float, kPlayerCount> utility) const;
    void complete_priors(InfoEntry& entry) const;
    std::optional<Utility> exact_outcome(const InfoEntry& entry, std::size_t action) const;
    std::optional<Utility> immediate_outcome(InfoEntry& entry, std::size_t action) const;
    void mark_resolved(InfoEntry& entry) const;
    const Utility& install(Simulation& simulation, SearchEvaluation evaluation);
    void install_priors(Simulation& simulation, SearchEvaluation evaluation);

    std::size_t in_flight(bool model) const;
    std::size_t round_room() const;
    std::uint64_t root_work();
    std::uint64_t visit_headroom() const;
    // The invocation's progress as its limit reads it between rounds.
    class Progress final : public SearchProgress {
    public:
        Progress(const SearchWorkerImpl& worker, std::uint64_t remaining);
        RootStanding standing(double support) const override;

    private:
        const SearchWorkerImpl& worker_;
    };
    std::uint64_t readiness_deficit() const;
    std::size_t round_size(std::uint64_t owed) const;
    std::size_t models_due(std::uint64_t root_simulation) const;
    Simulation& start_simulations(std::size_t count, bool model);
    void drop_root_simulation();
    void discard_simulations();
    bool collect_pending();
    void settle();
    void resume_primed();
    void advance();
    void close_settled();

    const SearchProofConfig* proof_config() const;
    void prove_entry(InfoEntry& entry);
    void prove_root();
    void refresh_exclusion();
    std::size_t verify_selection(std::size_t selected);
    void resolve_proven(InfoEntry& entry, const TurnChoice& choice) const;
    bool excluded(std::size_t action) const { return excludes_losing_ && !eligible_[action]; }
    const std::vector<bool>* root_mask() const { return excludes_losing_ ? &eligible_ : nullptr; }

    void start_algorithm();
    void start_cleanup_allocation();
    std::optional<std::size_t> next_cleanup_forced_action() const;
    std::uint64_t cleanup_coverage_deficit() const;
    void start_gumbel(const GumbelSearchConfig& config);
    void begin_phase();
    void halve();
    std::size_t remainder_action() const;
    std::size_t next_forced_action();
    void close_completed_phase();
    void finalize();
    std::size_t select_root_action() const;
    std::size_t select_puct_action() const;
    std::size_t select_gumbel_action() const;
    std::vector<double> root_target() const;
    SearchResult make_result(std::size_t selected) const;
};

}  // namespace cppsml::internal
