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

// One descent level: entry and edge taken. Backup adds the entry actor's utility component.
struct PathStep {
    InfoEntry* entry;
    std::size_t action;
};

// `entry` owns a new frontier until settlement; `target_entry` is always the target `InfoEntry`
// (`entry.get()` for a new frontier, or the already-installed expanded entry). World leaf:
// only its utility is consumed.
struct PendingLeaf {
    std::unique_ptr<InfoEntry> entry;
    InfoEntry* target_entry;
    PublicNode* node;
    SeatType type;
    Layer layer;
    std::optional<PlayerView> view;
    ViewKey key;
    EvaluationNeed need;
    bool world{};
    // That row's utility feeds only the actor-view memo.
    std::unique_ptr<PlayerView> actor_row{};

    InfoEntry& target() const {
        return *target_entry;
    }
};

// Suspended awaiting evaluation or deferred priors. Earlier simulations of a round are visible
// only as virtual visits; backups land in simulation order.
struct Simulation {
    std::vector<PathStep> path;
    // Population ordinal (forced included) and next draw ordinal: the draw's address.
    std::uint64_t ordinal{};
    std::uint64_t draw_ordinal{};
    bool model{};
    std::optional<std::size_t> forced;
    std::optional<std::size_t> noise_action;
    std::optional<PendingLeaf> leaf;
    // Resumes here once an earlier simulation installs this world's entry.
    PublicNode* waits{};
    // Resumes here once the round's call installs deferred priors.
    PublicNode* awaits_priors{};
    std::optional<Utility> outcome;
    Allocation world;
};

enum class Stage { Idle, Root, Leaf, Complete };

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
    void set_belief(std::vector<ConcealedBelief> belief) { belief_ = std::move(belief); }
    std::span<const SearchEvaluationInput> pending() const { return pending_inputs_; }
    std::span<const float> recalled_policy(const PlayerView& view) const;
    void supply(std::span<SearchEvaluation> evaluations);
    bool complete() const { return stage_ == Stage::Complete; }
    SearchResult take_result();
    const TurnChoice& selected_choice() const;
    std::uint32_t completed_simulations() const;
    std::uint64_t evaluations() const;
    std::uint64_t calls() const;

private:
    SearchConfig full_config_;
    std::optional<SearchConfig> fast_config_;
    const SearchConfig* active_config_;
    std::uint32_t max_game_plies_;
    Catalog catalog_;
    SearchUse use_;
    std::uint32_t leaf_batch_;
#ifdef __EMSCRIPTEN__
    // Per-seat pool: browser seats keep independent byte budgets on one thread.
    EntryPool seat_pool_;
    EntryPool& entry_pool() { return seat_pool_; }
#else
    static EntryPool& entry_pool() { return EntryPool::local(); }
#endif
    SuccessorBuilder successors_;
    bool stops_when_decided_{};
    std::optional<PuctCleanupAllocation> cleanup_root_;
    std::uint32_t budget_{};
    Stage stage_{Stage::Idle};
    std::uint64_t decision_seed_{};
    std::uint32_t turn_ordinal_{};
    std::uint32_t completed_{};
    std::uint32_t model_completed_{};
    // Credited toward fixed work (PUCT only).
    std::uint64_t inherited_visits_{};
    bool reused_{};
    // Root proofs and certified losses stay valid across these.
    bool resumes_root_{};
    std::uint8_t root_seat_{};
    Allocation secrets_;
    bool others_conceal_{};
    std::vector<ConcealedBelief> belief_;
    double stratum_offset_{};
    struct DrawKeys {
        std::uint64_t chance{};
        std::uint64_t belief{};
        std::uint64_t model_policy{};
        std::uint64_t model_chance{};
        std::uint64_t public_belief{};
    };
    DrawKeys keys_;
    std::unique_ptr<PublicNode> tree_;
    InfoEntry* root_{};
    std::optional<std::size_t> selected_action_;
    std::uint8_t tree_seat_{};
    bool tree_private_{};
    // First `simulation_count_` in flight; the rest keep capacity.
    std::vector<Simulation> simulations_;
    std::size_t simulation_count_{};
    std::vector<SearchEvaluationInput> pending_inputs_;
    std::vector<std::size_t> pending_simulations_;
    std::vector<double> selection_priors_;
    std::vector<std::uint64_t> noise_visit_counts_;
    GumbelSchedule schedule_;
    // Descent scratch; never reallocates once grown.
    std::vector<double> gumbel_scratch_;
    std::vector<double> policy_scratch_;
    bool state_only_value_{};
    bool prefetch_world_policy_{};
    unsigned max_turn_prestige_{};
    std::optional<SearchResult> result_;
    TurnChoice selected_choice_;
    // One evaluator per worker lifetime, so identities never mix.
    EvaluationMemo memo_;
    // Null for fixed-budget invocations.
    const SearchStop* stop_{};
    std::uint32_t root_visit_limit_{};
    SearchLimit* limit_{};
    bool limit_due_{};
    std::uint64_t evaluations_{};
    std::uint64_t calls_{};
    // All ride the next call, so supply or abandon clears them.
    std::size_t pending_priors_{};
    // So a resumed root draws fresh.
    std::uint64_t chance_address_base_{};
    std::uint64_t model_address_base_{};
    bool retains_whole_tree_{};
    std::optional<ProofSession> prover_;
    std::vector<bool> losing_;
    bool excludes_losing_{};
    std::vector<bool> eligible_;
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
    bool selection_decided();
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

    // `root`: evaluated even when resolved.
    bool expand(PublicNode& node, Simulation& simulation, Layer layer, bool root);
    bool world_valued(const Simulation& simulation, std::uint8_t actor) const;
    bool ready_root(Simulation& simulation);
    void materialize_choices(InfoEntry& entry);
    std::unique_ptr<InfoEntry> new_entry(const PublicNode& node, const SeatType& type);
    InfoEntry* promote(EntrySlot& slot, PublicNode& node, const SeatType& type);
    InfoEntry* activate(EntrySlot& slot, PublicNode& node, const SeatType& type) {
        if (slot.is_expanded()) return slot.expanded();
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
    void install_actor_row(PendingLeaf& leaf, SearchEvaluation evaluation);
    void finish_priors(Simulation& simulation);
    bool resume_cached_priors();

    std::size_t in_flight(bool model) const;
    std::size_t round_room() const;
    std::uint64_t root_work();
    std::uint64_t visit_headroom() const;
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
