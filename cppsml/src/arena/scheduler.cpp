#include "scheduler_internal.hpp"

#include "raw_policy_internal.hpp"
#include "trajectory_internal.hpp"

#include "cppsml/common/start.hpp"
#include "cppsml/policy/action_law.hpp"
#include "cppsml/search/belief_tracker.hpp"
#include "cppsml/search/turn_timer.hpp"
#include "cppsml/search/worker.hpp"

#include "splendor/detail/episode.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <deque>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>

namespace cppsml {

namespace {

// Caps a clocked search's retained tree (~17 KB per root visit on CPU), as the localhost versus
// board does.
constexpr std::uint32_t kClockedRootVisitLimit = 120'000;

double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// Player-indexed fields per matchup entrant; `recorded` by seat.
struct Slot {
    const ArenaJob* job{};  // Borrowed; null between games.
    std::vector<std::unique_ptr<SearchWorker>> workers;
    Decision decision;
    detail::EpisodeSeeds seeds;
    std::vector<ArenaPlayerWork> work;
    std::vector<std::string> choices;
    std::vector<std::optional<double>> choice_log_probabilities;
    std::optional<std::uint8_t> searching_player;
    std::optional<std::uint8_t> raw_player;
    std::optional<PlayerView> raw_view;
    std::vector<TurnChoice> raw_choices;
    std::vector<ArenaTrajectory> recorded;
    // Believing players' trackers and their unfolded observations, in play order.
    std::vector<std::unique_ptr<BeliefTracker>> trackers;
    std::vector<std::deque<std::pair<Decision, TurnChoice>>> unobserved;
    std::optional<std::uint8_t> belief_player;
    std::span<const SearchEvaluationInput> tracker_rows;
    std::optional<GameClock> clock;
    double simulated_now_ms{};
    double decision_start_ms{};
    std::vector<double> clock_used_ms;
    std::unique_ptr<SearchStop> stop;
    std::unique_ptr<TurnTimer> timer;
};

// One request per actor per step; offsets route policy rows to waiting slots.
struct ActorBatch {
    explicit ActorBatch(std::size_t slots) : rows(slots) {}
    SearchEvaluationBatch rows;
    std::vector<std::pair<Slot*, std::size_t>> policy_offsets;
    std::vector<SearchEvaluation> results;
};

class Scheduler {
public:
    Scheduler(
        const Catalog& catalog,
        const std::uint32_t max_game_plies,
        std::span<const std::shared_ptr<SearchEvaluator>> evaluators,
        std::span<const ArenaJob> jobs,
        const std::uint16_t concurrent_games,
        TaskPool& pool,
        TaskPool& actor_pool)
        : catalog_(catalog),
          max_game_plies_(max_game_plies),
          evaluators_(evaluators),
          jobs_(jobs),
          recorder_(catalog),
          pool_(pool),
          actor_pool_(actor_pool) {
        slots_.resize(std::min<std::size_t>(concurrent_games, jobs_.size()));
    }

    void run() {
        warm();
        std::vector<ActorBatch> batches;
        batches.reserve(evaluators_.size());
        for (std::size_t actor = 0; actor < evaluators_.size(); ++actor) {
            batches.emplace_back(slots_.size());
        }
        while (completed_count_ != jobs_.size()) {
            // Searches advance in parallel; claims and rule turns then run in slot order,
            // matching one sequential pass.
            pool_.for_each(slots_.size(), [this](const std::size_t slot) {
                advance_searches(slots_[slot]);
            });
            for (Slot& slot : slots_) {
                advance(slot);
                if (slot.searching_player) {
                    const auto player = *slot.searching_player;
                    batches[actor_index(slot, player)].rows.add_pending(*slot.workers[player]);
                } else if (slot.raw_player) {
                    auto& batch = batches[actor_index(slot, *slot.raw_player)];
                    const SearchEvaluationInput input{
                        *slot.raw_view, slot.raw_choices, EvaluationNeed::Policy};
                    batch.policy_offsets.emplace_back(&slot, batch.rows.add(std::span(&input, 1)));
                } else if (slot.belief_player) {
                    auto& batch = batches[actor_index(slot, *slot.belief_player)];
                    batch.policy_offsets.emplace_back(&slot, batch.rows.add(slot.tracker_rows));
                }
            }
            actor_pool_.for_each(batches.size(), [&](const std::size_t actor) {
                auto& batch = batches[actor];
                if (!batch.rows.empty()) batch.results = batch.rows.request(*evaluators_[actor]);
            });
            bool has_pending = false;
            for (auto& batch : batches) {
                if (batch.rows.empty()) continue;
                has_pending = true;
                for (const auto& [slot, offset] : batch.policy_offsets) {
                    if (slot->raw_player) {
                        play_raw(*slot, *slot->raw_player, batch.results[offset]);
                    } else {
                        apply_belief_evaluations(*slot, std::span(batch.results).subspan(
                            offset, slot->tracker_rows.size()));
                    }
                }
                batch.policy_offsets.clear();
                batch.rows.supply(std::move(batch.results), &pool_);
            }
            if (!has_pending && completed_count_ != jobs_.size()) {
                throw std::logic_error("arena scheduler made no progress");
            }
        }
    }

private:
    const Catalog& catalog_;
    std::uint32_t max_game_plies_;
    std::span<const std::shared_ptr<SearchEvaluator>> evaluators_;
    std::span<const ArenaJob> jobs_;
    std::vector<Slot> slots_;
    std::size_t next_job_{};
    std::atomic<std::size_t> completed_count_{};
    // Raw decisions play on the scheduler thread.
    TrajectoryRecorder recorder_;
    std::vector<ActionNode> tree_;
    TaskPool& pool_;
    TaskPool& actor_pool_;

    static const ArenaMatchup& matchup(const Slot& slot) { return slot.job->schedule.matchup; }

    static std::size_t actor_index(const Slot& slot, const std::uint8_t player) {
        return *slot.job->schedule.actors[player];
    }

    // Warm every runtime with one root so no clocked game pays a session's first call.
    void warm() const {
        const auto timed = std::find_if(jobs_.begin(), jobs_.end(), [](const ArenaJob& job) {
            const auto& clock = job.schedule.matchup.clock;
            return clock && !clock->simulated;
        });
        if (timed == jobs_.end()) return;
        const Decision decision{timed->start.state, DecisionPhase::Main};
        const PlayerView view = observe_actor(decision);
        const std::vector<TurnChoice> choices =
            decision_choices(decision, max_game_plies_, catalog_);
        const SearchEvaluationInput input{view, choices};
        for (const auto& evaluator : evaluators_) evaluator->evaluate(std::span(&input, 1));
    }

    std::uint8_t player_at(const Slot& slot, const std::uint8_t seat) const {
        const std::size_t players = slot.workers.size();
        return static_cast<std::uint8_t>((seat + players - slot.job->rotation) % players);
    }

    std::uint8_t seat_of(const Slot& slot, const std::uint8_t player) const {
        return static_cast<std::uint8_t>((player + slot.job->rotation) % slot.workers.size());
    }

    std::uint8_t acting_player(const Slot& slot) const {
        return player_at(slot, slot.decision.state.current_player);
    }

    void advance(Slot& slot) {
        while (true) {
            if (!slot.job && !claim(slot)) return;
            advance_searches(slot);
            if (!slot.job) continue;
            if (slot.searching_player || slot.raw_player || slot.belief_player) return;
            play_direct(slot);
        }
    }

    // Advances while the acting seat searches or is forced; touches only the slot and its job's
    // result.
    void advance_searches(Slot& slot) {
        while (slot.job) {
            if (slot.belief_player) return;
            const std::uint8_t player = acting_player(slot);
            SearchWorker* worker = slot.workers[player].get();
            if (!worker) return;
            if (!slot.searching_player) {
                const std::vector<TurnChoice> choices =
                    decision_choices(slot.decision, max_game_plies_, catalog_);
                if (choices.size() == 1) {
                    play(slot, std::nullopt, choices.front());
                    continue;
                }
                // The decision's time runs from here, once: a believing player pays for
                // folding the choices it has not observed yet and for its belief before
                // its search. The turn's budget counts from its start: a CLEANUP gets what
                // its MAIN left.
                if (slot.clock && !slot.clock->running()) start_clock(slot, now(slot));
                if (BeliefTracker* tracker = slot.trackers[player].get()) {
                    // Fold opponents' choices before searching; hypotheses are built in the
                    // worker pass so a no-Run observation burns no scheduler round.
                    slot.tracker_rows = next_belief_inputs(slot, player);
                    if (!slot.tracker_rows.empty()) {
                        slot.belief_player = player;
                        return;
                    }
                    const auto& policy =
                        std::get<ModelSearchArenaPlayer>(matchup(slot).entrants[player].player);
                    worker->set_belief(tracker->belief(
                        slot.decision, seat_of(slot, player), policy.belief->floor));
                }
                const PlayerView root = observe_actor(slot.decision);
                const std::uint64_t seed = slot.seeds.decision(slot.decision);
                const std::uint32_t ordinal =
                    slot.decision.state.game_ply - slot.job->start.state.game_ply;
                if (slot.clock) {
                    // The timer counts the turn's time so far, the belief's included.
                    slot.stop = std::make_unique<SearchStop>();
                    slot.timer = std::make_unique<TurnTimer>(
                        matchup(slot).entrants[player].allocation, *slot.clock, now(slot),
                        matchup(slot).clock->simulated);
                    worker->begin_open_ended(
                        root, seed, ordinal, *slot.stop, kClockedRootVisitLimit,
                        slot.timer.get());
                } else {
                    worker->begin(root, seed, ordinal);
                }
                slot.searching_player = player;
            }
            if (!worker->pending().empty()) return;
            slot.searching_player.reset();
            ArenaPlayerWork& work = slot.work[player];
            work.simulations += worker->completed_simulations();
            work.evaluations += worker->evaluations();
            work.evaluator_calls += worker->calls();
            if (slot.clock) {
                const TurnTimer& timer = *slot.timer;
                work.settled_stops += timer.end() == TurnTimerEnd::Settled;
                work.resolved_stops += timer.end() == TurnTimerEnd::Resolved;
                work.limit_stops += timer.end() == TurnTimerEnd::None;
                work.extensions += timer.extended();
                slot.simulated_now_ms += timer.elapsed_ms();
                if (!stop_clock(slot, player)) return;
            }
            play(slot, player, worker->selected_choice());
        }
    }

    // Forced, rule, or pending raw-policy decision (batched later).
    void play_direct(Slot& slot) {
        const std::uint8_t player = acting_player(slot);
        const auto& policy = matchup(slot).entrants[player].player;
        std::vector<TurnChoice> choices =
            decision_choices(slot.decision, max_game_plies_, catalog_);
        if (choices.size() == 1) {
            play(slot, std::nullopt, choices.front());
            return;
        }
        if (slot.clock) start_clock(slot, now(slot));
        if (const auto* rule = std::get_if<RulePolicy>(&policy)) {
            const auto selected = select_rule_choice(
                *rule, observe_actor(slot.decision), max_game_plies_, catalog_, choices,
                slot.seeds.decision(slot.decision));
            if (slot.clock && !stop_clock(slot, player)) return;
            play(slot, player, choices[selected]);
            return;
        }
        slot.raw_choices = std::move(choices);
        slot.raw_view = observe_actor(slot.decision);
        slot.raw_player = player;
    }

    void play_raw(Slot& slot, const std::uint8_t player, const SearchEvaluation& evaluation) {
        const ArenaMatchup& matchup = this->matchup(slot);
        action_tree(slot.raw_choices, tree_);
        const auto& policy = std::get<ModelRawArenaPlayer>(matchup.entrants[player].player);
        const auto [selected, log_probability] = select_raw_choice(
            policy, catalog_, max_game_plies_, evaluation, *slot.raw_view, slot.raw_choices, tree_,
            slot.seeds.decision(slot.decision));
        const auto settle = [&slot] {
            slot.raw_player.reset();
            slot.raw_view.reset();
        };
        if (slot.clock) {
            if (const auto& simulated = matchup.clock->simulated) {
                slot.simulated_now_ms += simulated->evaluation_ms + simulated->call_ms;
            }
            if (!stop_clock(slot, player)) {
                settle();
                return;
            }
        }
        if (matchup.entrants[player].recorded) {
            recorder_.append(
                RecordedDecision{
                    slot.decision, *slot.raw_view, slot.raw_choices, tree_, selected,
                    log_probability},
                slot.recorded[slot.decision.state.current_player]);
        }
        settle();
        play(slot, player, slot.raw_choices[selected], log_probability);
    }

    double now(const Slot& slot) const {
        return matchup(slot).clock->simulated ? slot.simulated_now_ms : now_ms();
    }

    static void start_clock(Slot& slot, const double started) {
        slot.decision_start_ms = started;
        slot.clock->run(
            slot.decision.state.current_player, slot.decision.state.game_ply,
            slot.decision_start_ms);
    }

    // Returns whether the game goes on; bank out loses, turn-allowance overtime is free.
    bool stop_clock(Slot& slot, const std::uint8_t player) {
        const double now = this->now(slot);
        slot.clock->stop(now);
        slot.clock_used_ms[player] += now - slot.decision_start_ms;
        const auto result = adjudicate_timeout(*slot.clock, slot.decision.state, now);
        if (!result) return true;
        complete(slot, *result);
        return false;
    }

    bool claim(Slot& slot) {
        if (next_job_ == jobs_.size()) return false;
        const ArenaJob& job = jobs_[next_job_++];
        const ArenaMatchup& matchup = job.schedule.matchup;
        const std::size_t players = matchup.entrants.size();
        slot.job = &job;
        slot.seeds = internal::addressed_episode_seeds(
            matchup.arena_root, "arena-episode", job.start.coordinate, job.start_index,
            job.rotation);
        slot.workers.clear();
        slot.workers.resize(players);
        slot.trackers.clear();
        slot.trackers.resize(players);
        slot.unobserved.assign(players, {});
        for (std::uint8_t player = 0; player < players; ++player) {
            const auto& entrant = matchup.entrants[player];
            const auto* search = std::get_if<ModelSearchArenaPlayer>(&entrant.player);
            if (!search) continue;
            const auto& evaluator = evaluators_[actor_index(slot, player)];
            slot.workers[player] = std::make_unique<SearchWorker>(
                search->search, max_game_plies_, catalog_,
                matchup.clock ? SearchUse::FullResult : SearchUse::SelectedAction,
                SearchWorkerOptions{.leaf_batch = entrant.leaf_batch,
                                    .state_only_value = evaluator->state_only_value()});
            if (search->belief) {
                slot.trackers[player] = std::make_unique<BeliefTracker>(
                    catalog_, max_game_plies_, search->belief->temperature, search->belief->max_concealed);
            }
        }
        slot.belief_player.reset();
        slot.tracker_rows = {};
        slot.clock.reset();
        if (matchup.clock) {
            // Clock is seat-indexed; allowances are by player.
            const TimeControl& control = matchup.clock->control;
            TimeControl seats = control;
            for (std::uint8_t player = 0; player < players; ++player) {
                const std::uint8_t seat = seat_of(slot, player);
                seats.allowance_ms[seat] = control.allowance_ms[player];
                if (!control.forfeit_on_timeout.empty()) {
                    seats.forfeit_on_timeout[seat] = control.forfeit_on_timeout[player];
                }
            }
            slot.clock.emplace(std::move(seats));
        }
        slot.simulated_now_ms = 0.0;
        slot.clock_used_ms.assign(players, 0.0);
        slot.decision = Decision{job.start.state, DecisionPhase::Main};
        slot.work.assign(players, ArenaPlayerWork{});
        slot.choices.clear();
        slot.choice_log_probabilities.clear();
        slot.recorded.assign(players, ArenaTrajectory{});
        slot.searching_player.reset();
        slot.raw_player.reset();
        return true;
    }

    // `player`: the asking model seat, none if forced.
    void play(
        Slot& slot, const std::optional<std::uint8_t> player, const TurnChoice& selected,
        const std::optional<double> log_probability = std::nullopt) {
        if (player) {
            ArenaPlayerWork& work = slot.work[*player];
            ++(slot.decision.phase == DecisionPhase::Main
                ? work.main_decisions : work.cleanup_decisions);
            work.blind_reservations += is_blind_reservation(selected);
            work.null_takes += selected.is_null_take();
            if (matchup(slot).record_choices) {
                slot.choices.push_back(choice_key(selected));
                slot.choice_log_probabilities.push_back(log_probability);
            }
            for (std::size_t other = 0; other < slot.trackers.size(); ++other) {
                if (other != *player && slot.trackers[other]) {
                    slot.unobserved[other].emplace_back(slot.decision, selected);
                }
            }
        }
        if (const std::optional<TerminalFacts> terminal = detail::play_choice(
                slot.decision, selected, slot.seeds, max_game_plies_, catalog_)) {
            complete(slot, match_result(*terminal));
        }
    }

    // Folds observations needing no evaluation; returns the next one's tracker inputs, valid
    // until that tracker's next call, or empty when the player may search.
    static std::span<const SearchEvaluationInput> next_belief_inputs(Slot& slot, const std::uint8_t player) {
        BeliefTracker& tracker = *slot.trackers[player];
        const SearchWorker& worker = *slot.workers[player];
        auto& queue = slot.unobserved[player];
        while (!queue.empty()) {
            const auto inputs = tracker.observe(queue.front().first, queue.front().second, worker);
            if (!inputs.empty()) return inputs;
            queue.pop_front();
        }
        return {};
    }

    void apply_belief_evaluations(Slot& slot, const std::span<const SearchEvaluation> evaluations) {
        const std::uint8_t player = *slot.belief_player;
        auto& queue = slot.unobserved[player];
        slot.trackers[player]->update(evaluations);
        queue.pop_front();
        ArenaPlayerWork& work = slot.work[player];
        ++work.belief_updates;
        work.belief_evaluations += evaluations.size();
        ++work.belief_calls;
        // On a clock this is the deciding player's time: under simulated time, one call of
        // the update's rows, charged once as its result lands (a wall clock runs through it).
        if (slot.clock) {
            if (const auto& simulated = matchup(slot).clock->simulated) {
                slot.simulated_now_ms += simulated->evaluation_ms
                        * static_cast<double>(evaluations.size())
                    + simulated->call_ms;
            }
        }
        slot.belief_player.reset();
        slot.tracker_rows = {};
    }

    void complete(Slot& slot, const MatchResult& match) {
        const ArenaJob& job = *slot.job;
        const auto players = static_cast<std::uint8_t>(slot.workers.size());
        const std::optional<std::uint8_t> sole = sole_winner(match.winners);
        const SeatMask all = static_cast<SeatMask>((1U << players) - 1);
        const SeatMask sharing = match.winners == 0 ? all : match.winners;
        ArenaGameResult& game = job.result;
        game.episode_seed = slot.seeds.episode();
        game.terminal_reason = match.reason;
        game.results.assign(players, ArenaResult::Loss);
        for (std::uint8_t player = 0; player < players; ++player) {
            const std::uint8_t seat = seat_of(slot, player);
            if (sole ? *sole == seat : contains(sharing, seat)) {
                game.results[player] = sole ? ArenaResult::Win : ArenaResult::Draw;
            }
        }
        const State& start = job.start.state;
        for (std::uint32_t ply = start.game_ply; ply < slot.decision.state.game_ply; ++ply) {
            const auto seat =
                static_cast<std::uint8_t>((start.starting_player + ply) % start.player_count);
            ++slot.work[player_at(slot, seat)].turns;
        }
        for (std::uint8_t player = 0; player < players; ++player) {
            slot.work[player].clock_ms =
                static_cast<std::uint64_t>(std::llround(slot.clock_used_ms[player]));
        }
        // A capped game is nobody's win.
        for (std::uint8_t seat = 0; seat < players; ++seat) {
            ArenaTrajectory& rows = slot.recorded[seat];
            if (rows.phase.empty()) continue;
            rows.seat = seat;
            const ArenaResult result = game.results[player_at(slot, seat)];
            rows.reward = match.reason == MatchTermination::MaxGamePlies
                    || result == ArenaResult::Draw
                ? 0.0F
                : (result == ArenaResult::Win ? 1.0F : -1.0F);
            game.trajectories.push_back(std::move(rows));
        }
        game.work = std::move(slot.work);
        game.choices = std::move(slot.choices);
        game.choice_log_probabilities = std::move(slot.choice_log_probabilities);
        game.final_prestige.assign(
            match.final_prestige.begin(), match.final_prestige.begin() + players);
        game.purchased_cards.assign(
            match.purchased_cards.begin(), match.purchased_cards.begin() + players);
        ++completed_count_;
        slot.job = nullptr;
    }
};

}  // namespace

void play_jobs(
    const Catalog& catalog,
    const std::uint32_t max_game_plies,
    const std::span<const std::shared_ptr<SearchEvaluator>> evaluators,
    const std::span<const ArenaJob> jobs,
    const std::uint16_t concurrent_games,
    TaskPool& pool,
    TaskPool& actor_pool) {
    Scheduler(catalog, max_game_plies, evaluators, jobs, concurrent_games, pool, actor_pool).run();
}

}  // namespace cppsml
