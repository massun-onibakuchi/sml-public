#include "scheduler_internal.hpp"

#include "trajectory_internal.hpp"

#include "cppsml/episode/start.hpp"
#include "cppsml/policy/action_law.hpp"
#include "cppsml/search/turn_timer.hpp"

#include "splendor/detail/episode.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

namespace cppsml {

namespace {

// Bounds a clocked searched player's retained tree as the localhost versus board does
// (about 17 KB per root visit on CPU): its search ends there even with time to spare.
constexpr std::uint32_t kClockedRootVisitLimit = 120'000;

// The arena's monotonic clock, in a `GameClock`'s milliseconds.
double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// One concurrent game of a worker. Player-indexed fields hold one entry per entrant of
// the game's matchup; `recorded` is indexed by physical seat.
struct Slot {
    std::optional<std::size_t> job;
    std::vector<std::unique_ptr<SearchWorker>> workers;
    Decision decision;
    detail::EpisodeSeeds seeds;
    std::vector<ArenaPlayerWork> work;
    std::vector<std::string> choices;
    std::vector<std::optional<double>> choice_log_probabilities;
    std::optional<std::uint8_t> searching_player;
    // A raw-policy seat's multi-choice decision, as that seat sees it, awaiting this
    // step's batched evaluation.
    std::optional<std::uint8_t> raw_player;
    std::optional<PlayerView> raw_view;
    std::vector<TurnChoice> raw_choices;
    std::vector<ArenaTrajectory> recorded;
    // A time-controlled game's clock; its time now when simulated, when the acting
    // player's decision began, the time charged to each player, and a running open-ended
    // search's stop (never requested: its timer ends it) and timer.
    std::optional<GameClock> clock;
    double simulated_now_ms{};
    double decision_start_ms{};
    std::vector<double> clock_used_ms;
    std::unique_ptr<SearchStop> stop;
    std::unique_ptr<TurnTimer> timer;
};

class Scheduler {
public:
    Scheduler(
        const Catalog& catalog,
        const std::uint32_t max_game_plies,
        const std::vector<ArenaMatchup>& matchups,
        const std::vector<std::vector<std::size_t>>& roles,
        std::vector<const PlayerRuntime*> runtimes,
        std::vector<ArenaJob> jobs,
        const std::uint16_t concurrent_games,
        TaskPool& pool,
        TaskPool& player_pool)
        : catalog_(catalog),
          max_game_plies_(max_game_plies),
          matchups_(matchups),
          roles_(roles),
          runtimes_(std::move(runtimes)),
          jobs_(std::move(jobs)),
          recorder_(catalog),
          pool_(pool),
          player_pool_(player_pool) {
        slots_.resize(std::min<std::size_t>(concurrent_games, jobs_.size()));
    }

    void run() {
        warm();
        const std::size_t count = runtimes_.size();
        std::vector<SearchEvaluationBatch> batches;
        batches.reserve(count);
        for (std::size_t runtime = 0; runtime < count; ++runtime) {
            batches.emplace_back(slots_.size());
        }
        std::vector<std::vector<SearchEvaluationInput>> raw_inputs(count);
        std::vector<std::vector<std::pair<Slot*, std::uint8_t>>> raw_slots(count);
        std::vector<std::vector<SearchEvaluation>> evaluations(count);
        while (completed_count_ != jobs_.size()) {
            // Searches advance independently; claims and rule turns then run in slot order,
            // exactly as one sequential pass would make them. A raw-policy decision waits
            // for this step's batched request.
            pool_.for_each(slots_.size(), [this](const std::size_t slot) {
                advance_searches(slots_[slot]);
            });
            for (std::size_t runtime = 0; runtime < count; ++runtime) {
                raw_inputs[runtime].clear();
                raw_slots[runtime].clear();
            }
            for (Slot& slot : slots_) {
                advance(slot);
                if (slot.searching_player) {
                    const std::uint8_t player = *slot.searching_player;
                    batches[runtime_index(slot, player)].add_pending(*slot.workers[player]);
                } else if (slot.raw_player) {
                    const std::uint8_t player = *slot.raw_player;
                    const std::size_t runtime = runtime_index(slot, player);
                    // A raw seat reads only the logits.
                    raw_inputs[runtime].push_back(
                        {*slot.raw_view, slot.raw_choices, EvaluationNeed::Policy});
                    raw_slots[runtime].emplace_back(&slot, player);
                }
            }
            // One request per runtime, whichever matchups and seats its rows come from: each
            // goes to its own session, the requests share no state, so they run concurrently
            // when `player_pool_` has a helper, and every slot is supplied afterwards in
            // runtime and slot order, exactly as a sequential pass would.
            player_pool_.for_each(count, [&](const std::size_t runtime) {
                if (!batches[runtime].empty()) {
                    evaluations[runtime] = runtimes_[runtime]->request(batches[runtime]);
                } else if (!raw_inputs[runtime].empty()) {
                    evaluations[runtime] = runtimes_[runtime]->evaluate_raw(raw_inputs[runtime]);
                }
            });
            bool has_pending = false;
            for (std::size_t runtime = 0; runtime < count; ++runtime) {
                if (!batches[runtime].empty()) {
                    has_pending = true;
                    batches[runtime].supply(std::move(evaluations[runtime]), &pool_);
                    continue;
                }
                for (std::size_t row = 0; row < raw_slots[runtime].size(); ++row) {
                    has_pending = true;
                    const auto [slot, player] = raw_slots[runtime][row];
                    play_raw(*slot, player, evaluations[runtime][row]);
                }
            }
            if (!has_pending && completed_count_ != jobs_.size()) {
                throw std::logic_error("arena scheduler made no progress");
            }
        }
    }

private:
    const Catalog& catalog_;
    std::uint32_t max_game_plies_;
    const std::vector<ArenaMatchup>& matchups_;
    const std::vector<std::vector<std::size_t>>& roles_;
    std::vector<const PlayerRuntime*> runtimes_;
    std::vector<ArenaJob> jobs_;
    std::vector<Slot> slots_;
    std::size_t next_job_{};
    std::atomic<std::size_t> completed_count_{};
    // Recorded decisions and the tree of the raw decision being played: raw decisions play
    // on the scheduler thread.
    TrajectoryRecorder recorder_;
    std::vector<ActionNode> tree_;
    TaskPool& pool_;
    // Requests the runtimes' batches; a helper only when CUDA sessions can overlap.
    TaskPool& player_pool_;

    const ArenaJob& job(const Slot& slot) const { return jobs_[*slot.job]; }
    const ArenaMatchup& matchup(const Slot& slot) const { return matchups_[job(slot).matchup]; }

    // A game on the host's time must not pay for a session's first call: every model
    // runtime this worker plays evaluates one root before any clock runs.
    void warm() const {
        const auto timed = std::find_if(jobs_.begin(), jobs_.end(), [this](const ArenaJob& job) {
            const std::optional<ArenaClock>& clock = matchups_[job.matchup].clock;
            return clock && !clock->simulated;
        });
        if (timed == jobs_.end()) return;
        const Decision decision{timed->start.state, DecisionPhase::Main};
        const PlayerView view = observe_actor(decision);
        const std::vector<TurnChoice> choices =
            decision_choices(decision, max_game_plies_, catalog_);
        for (const PlayerRuntime* runtime : runtimes_) {
            if (runtime) runtime->warm(SearchEvaluationInput{view, choices});
        }
    }

    std::size_t runtime_index(const Slot& slot, const std::uint8_t player) const {
        return roles_[job(slot).matchup][player];
    }

    const PlayerRuntime& runtime(const Slot& slot, const std::uint8_t player) const {
        return *runtimes_[runtime_index(slot, player)];
    }

    // Player `p` sits at seat `(p + rotation) % N`.
    std::uint8_t player_at(const Slot& slot, const std::uint8_t seat) const {
        const std::size_t players = slot.workers.size();
        return static_cast<std::uint8_t>((seat + players - job(slot).rotation) % players);
    }

    std::uint8_t seat_of(const Slot& slot, const std::uint8_t player) const {
        return static_cast<std::uint8_t>((player + job(slot).rotation) % slot.workers.size());
    }

    std::uint8_t acting_player(const Slot& slot) const {
        return player_at(slot, slot.decision.state.current_player);
    }

    // A player asks at every decision with more than one legal choice.
    void advance(Slot& slot) {
        while (true) {
            if (!slot.job && !claim(slot)) return;
            advance_searches(slot);
            if (!slot.job) continue;
            if (slot.searching_player || slot.raw_player) return;
            play_direct(slot);
        }
    }

    // Runs a claimed game forward while the acting seat searches or is forced. Stops at a
    // pending leaf, the game's end, or a rule or raw-policy turn. Touches only the slot
    // and its own job's result.
    void advance_searches(Slot& slot) {
        while (slot.job) {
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
                const PlayerView root = observe_actor(slot.decision);
                const std::uint64_t seed = slot.seeds.decision(slot.decision);
                const std::uint32_t ordinal =
                    slot.decision.state.game_ply - job(slot).start.state.game_ply;
                if (slot.clock) {
                    // The turn's budget counts from its start: a CLEANUP gets what its
                    // MAIN left.
                    start_clock(slot, now(slot));
                    slot.stop = std::make_unique<SearchStop>();
                    slot.timer = std::make_unique<TurnTimer>(
                        matchup(slot).entrants[player].allocation, *slot.clock,
                        slot.decision_start_ms, matchup(slot).clock->simulated);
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

    // One decision of a seat without a search worker: a forced choice, a rule player's
    // choice, or a raw policy's multi-choice decision left pending for the step's batched
    // request. A rule choice is recorded without a behavior log-probability.
    void play_direct(Slot& slot) {
        const std::uint8_t player = acting_player(slot);
        const PlayerRuntime& runtime = this->runtime(slot, player);
        std::vector<TurnChoice> choices =
            decision_choices(slot.decision, max_game_plies_, catalog_);
        if (choices.size() == 1) {
            play(slot, std::nullopt, choices.front());
            return;
        }
        if (slot.clock) start_clock(slot, now(slot));
        if (runtime.rule()) {
            const std::size_t selected = runtime.select_rule(
                observe_actor(slot.decision), choices, slot.seeds.decision(slot.decision));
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
        const auto [selected, log_probability] = runtime(slot, player).select_raw(
            evaluation, *slot.raw_view, slot.raw_choices, tree_,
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
                matchup.privileged, slot.recorded[slot.decision.state.current_player]);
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

    // Stops the clock once `player` has chosen. A seat whose bank ran out loses on time;
    // overtime under a turn allowance costs nothing. Whether the game goes on.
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
        const std::size_t index = next_job_++;
        const ArenaJob& job = jobs_[index];
        const ArenaMatchup& matchup = matchups_[job.matchup];
        const std::size_t players = matchup.entrants.size();
        slot.job = index;
        slot.seeds = internal::addressed_episode_seeds(
            matchup.arena_root, "arena-episode", job.start.coordinate, job.start_index,
            job.rotation);
        slot.workers.resize(players);
        for (std::uint8_t player = 0; player < players; ++player) {
            slot.workers[player] = runtime(slot, player).make_worker(
                matchup.entrants[player].leaf_batch, matchup.clock.has_value());
        }
        slot.clock.reset();
        if (matchup.clock) {
            // The clock is seat-indexed; the matchup's allowances are by player.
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

    // `player` is the model seat that asked, or none for a forced choice. A search player's
    // choice carries no behavior log-probability.
    void play(
        Slot& slot, const std::optional<std::uint8_t> player, const TurnChoice& selected,
        const std::optional<double> log_probability = std::nullopt) {
        if (player) {
            ArenaPlayerWork& work = slot.work[*player];
            ++(slot.decision.phase == DecisionPhase::Main
                ? work.main_decisions : work.cleanup_decisions);
            work.blind_reservations += is_blind_reservation(selected);
            work.null_takes +=
                selected.phase == DecisionPhase::Main && is_null_take(selected.primary);
            slot.choices.push_back(choice_key(selected));
            slot.choice_log_probabilities.push_back(log_probability);
        }
        if (const std::optional<TerminalFacts> terminal = detail::play_choice(
                slot.decision, selected, slot.seeds, max_game_plies_, catalog_)) {
            complete(slot, match_result(*terminal));
        }
    }

    // Each completed turn from the start belongs to the player at the seat that moved at
    // its ply. A sole winner wins and every other seat loses; without one, the seats sharing
    // the win (every seat when nobody won) draw and the rest lose.
    void complete(Slot& slot, const MatchResult& match) {
        const ArenaJob& job = jobs_[*slot.job];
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
        // A recorded seat's terminal utility; a capped game is nobody's win.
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
        std::copy_n(match.final_prestige.begin(), kPlayerCount, game.final_prestige.begin());
        std::copy_n(match.purchased_cards.begin(), kPlayerCount, game.purchased_cards.begin());
        ++completed_count_;
        slot.job.reset();
    }
};

}  // namespace

void play_jobs(
    const Catalog& catalog,
    const std::uint32_t max_game_plies,
    const std::vector<ArenaMatchup>& matchups,
    const std::vector<std::vector<std::size_t>>& roles,
    std::vector<const PlayerRuntime*> runtimes,
    std::vector<ArenaJob> jobs,
    const std::uint16_t concurrent_games,
    TaskPool& pool,
    TaskPool& player_pool) {
    Scheduler(
        catalog, max_game_plies, matchups, roles, std::move(runtimes), std::move(jobs),
        concurrent_games, pool, player_pool).run();
}

}  // namespace cppsml
