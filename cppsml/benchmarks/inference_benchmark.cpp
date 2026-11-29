// Diagnostic: where does native search time go, and how far does inference batching amortize it?
#include "cppsml/eat/features.hpp"
#include "splendor/detail/episode.hpp"
#include "cppsml/episode/self_play.hpp"
#include "cppsml/inference/onnx.hpp"
#include "cppsml/inference/search_evaluator.hpp"
#include "cppsml/search/worker.hpp"
#include "splendor/seed.hpp"
#include "cppsml/common/game.hpp"

#include <algorithm>
#include <atomic>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(const Clock::time_point started) {
    return std::chrono::duration<double, std::milli>(Clock::now() - started).count();
}

std::string required_environment(const char* name) {
    const char* value = std::getenv(name);
    if (!value || *value == 0) {
        std::cerr << name << " must be set\n";
        std::exit(2);
    }
    return value;
}

// Turn starts of uniform staged playouts, from their fifth turn to their twenty-fourth.
std::vector<splendor::State> sample_states(
    const splendor::Catalog& catalog,
    const std::uint32_t max_game_plies,
    const std::size_t count) {
    std::vector<splendor::State> states;
    std::vector<splendor::TurnChoice> choices;
    std::uint64_t seed = 4242;
    while (states.size() < count) {
        splendor::Decision decision{
            splendor::initial_state(catalog, cppsml::kPlayerCount, max_game_plies, seed),
            splendor::DecisionPhase::Main};
        const splendor::detail::EpisodeSeeds seeds(seed);
        while (decision.state.game_ply < 24 && states.size() < count) {
            if (splendor::detail::play_forced(decision, choices, seeds, max_game_plies, catalog)) {
                break;
            }
            if (decision.phase == splendor::DecisionPhase::Main && decision.state.game_ply >= 4) {
                states.push_back(decision.state);
            }
            const double draw = splendor::u01(splendor::derive64(seeds.decision(decision), "bench"));
            const std::size_t action = std::min<std::size_t>(
                choices.size() - 1, static_cast<std::size_t>(draw * static_cast<double>(choices.size())));
            if (splendor::detail::play_choice(
                    decision, choices[action], seeds, max_game_plies, catalog)) {
                break;
            }
        }
        ++seed;
    }
    return states;
}

std::vector<const cppsml::EatFeatureRow*> row_pointers(
    const std::vector<cppsml::EatFeatureRow>& rows) {
    std::vector<const cppsml::EatFeatureRow*> pointers;
    pointers.reserve(rows.size());
    for (const cppsml::EatFeatureRow& row : rows) pointers.push_back(&row);
    return pointers;
}

// `row` with exactly `width` legal candidates, repeating complete candidate rows
// cyclically so references and eligible-noble sets stay aligned.
cppsml::EatFeatureRow with_width(const cppsml::EatFeatureRow& row, const std::size_t width) {
    cppsml::EatFeatureRow widened = row;
    widened.candidate_action_tokens.clear();
    widened.entity_reference_indices.clear();
    widened.eligible_nobles.clear();
    for (std::size_t index = 0; index < width; ++index) {
        const std::size_t source = index % row.candidate_action_tokens.size();
        widened.candidate_action_tokens.push_back(row.candidate_action_tokens[source]);
        widened.entity_reference_indices.push_back(row.entity_reference_indices[source]);
        widened.eligible_nobles.push_back(row.eligible_nobles[source]);
    }
    return widened;
}

// Fits one-thread Run() time = call + rows * row_cost + legal_cells * legal_cost
// + padding_cells * padding_cost by least squares, over chunks of narrow rows plus one
// wide row, and prints the packed CPU evaluator's call cost in padding cells.
void calibrate_chunk_policy(
    const cppsml::EatOnnxEvaluator& evaluator, const cppsml::EatFeatureRow& row) {
    constexpr std::size_t terms = 4;
    std::array<std::array<double, terms>, terms> normal{};
    std::array<double, terms> moment{};
    for (std::size_t repeat = 0; repeat < 3; ++repeat) {
        for (const std::size_t rows : {1, 2, 4, 8, 16, 32, 64}) {
            for (const std::size_t narrow : {8, 24}) {
                for (const std::size_t width : {8, 24, 48, 96}) {
                    if (width < narrow) continue;
                    std::vector<cppsml::EatFeatureRow> request(
                        rows - 1, with_width(row, narrow));
                    request.push_back(with_width(row, width));
                    const auto request_rows = row_pointers(request);
                    for (std::size_t warmup = 0; warmup < 2; ++warmup) {
                        evaluator.evaluate(request_rows);
                    }
                    const std::size_t calls = std::max<std::size_t>(4, 256 / rows);
                    const auto started = Clock::now();
                    for (std::size_t call = 0; call < calls; ++call) {
                        evaluator.evaluate(request_rows);
                    }
                    const double ms = ms_since(started) / static_cast<double>(calls);
                    const std::array<double, terms> x{
                        1.0, static_cast<double>(rows),
                        static_cast<double>((rows - 1) * narrow + width),
                        static_cast<double>((rows - 1) * (width - narrow))};
                    for (std::size_t i = 0; i < terms; ++i) {
                        moment[i] += x[i] * ms;
                        for (std::size_t j = 0; j < terms; ++j) {
                            normal[i][j] += x[i] * x[j];
                        }
                    }
                }
            }
        }
    }
    // Gaussian elimination on the normal equations.
    for (std::size_t pivot = 0; pivot < terms; ++pivot) {
        for (std::size_t row_index = pivot + 1; row_index < terms; ++row_index) {
            const double factor = normal[row_index][pivot] / normal[pivot][pivot];
            for (std::size_t column = pivot; column < terms; ++column) {
                normal[row_index][column] -= factor * normal[pivot][column];
            }
            moment[row_index] -= factor * moment[pivot];
        }
    }
    std::array<double, terms> cost{};
    for (std::size_t index = terms; index-- > 0;) {
        double value = moment[index];
        for (std::size_t column = index + 1; column < terms; ++column) {
            value -= normal[index][column] * cost[column];
        }
        cost[index] = value / normal[index][index];
    }
    std::cout << "chunk_policy call_ms=" << cost[0] << " row_ms=" << cost[1]
              << " legal_cell_ms=" << cost[2] << " padding_cell_ms=" << cost[3]
              << " call_cost_cells=" << std::lround(cost[0] / cost[3]) << '\n';
}

// Every self-play decision of a run, in source order.
struct SelfPlayRows final : cppsml::SelfPlayEpisodeSink {
    explicit SelfPlayRows(const std::size_t episodes) : by_episode(episodes) {}

    void finish(
        const std::size_t job,
        cppsml::SelfPlayEpisodeRecord,
        std::vector<cppsml::SelfPlayDecisionRecord> rows) override {
        const std::lock_guard lock(mutex);
        by_episode[job] = std::move(rows);
    }

    std::vector<cppsml::SelfPlayDecisionRecord> decisions() const {
        std::vector<cppsml::SelfPlayDecisionRecord> output;
        for (const auto& rows : by_episode) output.insert(output.end(), rows.begin(), rows.end());
        return output;
    }

    std::mutex mutex;
    std::vector<std::vector<cppsml::SelfPlayDecisionRecord>> by_episode;
};

std::vector<cppsml::SelfPlayDecisionRecord> self_play_decisions(
    const splendor::Catalog& catalog,
    const std::uint32_t max_game_plies,
    const std::string& graph,
    const std::string& runtime,
    const cppsml::SearchConfig& settings,
    const std::uint64_t group_count,
    const std::uint16_t concurrent,
    const std::uint16_t parallel_workers) {
    const cppsml::SelfPlayRun run(
        catalog, max_game_plies,
        cppsml::ActorSource{cppsml::EatOnnxActorFiles{graph, cppsml::PolicyLaw::Leaf},
                            "benchmark-identity"},
        runtime, settings, std::nullopt, 7,
        cppsml::self_play_initial_setup_starts(catalog, max_game_plies, 7, group_count),
        concurrent, parallel_workers);
    SelfPlayRows rows(run.episode_count());
    const std::atomic<bool> stop{false};
    run.run(rows, stop);
    return rows.decisions();
}

// Epoch timestamps let a host monitor align GPU samples with the measured region
// (not setup, engine build or warmup). CPU is process core-equivalents, not host %.
struct Region {
    Clock::time_point start = Clock::now();
    std::clock_t cpu = std::clock();
    double epoch = std::chrono::duration<double>(
        std::chrono::system_clock::now().time_since_epoch()).count();

    void report(std::size_t rows, std::size_t calls, std::size_t moves = 0) const {
        const double ms = ms_since(start);
        std::cout << std::fixed << " start=" << epoch << " seconds=" << ms / 1000.0
                  << " cpu_cores=" << (std::clock() - cpu) / (CLOCKS_PER_SEC * ms / 1000.0)
                  << " rows=" << rows << " calls=" << calls
                  << " rows_per_second=" << rows * 1000.0 / ms;
        if (moves) std::cout << " moves=" << moves << " ms_per_move=" << ms / moves;
        else std::cout << " ms_per_call=" << ms / calls;
        std::cout << std::endl;
    }
};

void profile_batches(const splendor::Catalog& catalog, const std::string& graph,
                     const std::string& runtime, const bool only_128 = false) {
    constexpr std::uint32_t cap = 160;
    const auto states = sample_states(catalog, cap, 512);
    std::vector<cppsml::EatFeatureRow> rows(states.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const splendor::Decision decision{states[i], splendor::DecisionPhase::Main};
        cppsml::extract_eat_features(splendor::observe_actor(decision),
            splendor::decision_choices(decision, cap, catalog), cap, catalog, rows[i]);
    }
    const auto ptrs = row_pointers(rows);
    const cppsml::EatOnnxEvaluator evaluator(graph, runtime, cppsml::eat_pool_card_tokens(catalog));
    for (const std::size_t batch : {1, 8, 32, 128, 512}) {
        if (only_128 && batch != 128) continue;
        std::size_t calls = 0;
        auto run = [&] {
            const auto offset = batch * (calls % (ptrs.size() / batch));
            return evaluator.evaluate(std::span(ptrs).subspan(offset, batch)).inference_calls;
        };
        run();
        std::size_t runs = 0;
        const Region region;
        do { runs += run(); ++calls; } while (ms_since(region.start) < 2500.0);
        std::cout << "batch=" << batch << " inference_runs=" << runs;
        region.report(batch * calls, calls);
    }
}

// Compare providers on the same addressed roots, not on trajectories that diverge
// once a move changes. One root per uniform playout, varying its ply within the window.
void root_results(const splendor::Catalog& catalog, const std::string& graph,
                  const std::string& runtime) {
    constexpr std::uint32_t cap = 160;
    const auto states = sample_states(catalog, cap, 640);
    cppsml::EatOnnxSearchEvaluator evaluator(graph, runtime, "probe", cppsml::PolicyLaw::Leaf, catalog);
    const cppsml::PuctSearchConfig settings{128, 0.75, 0, {}, {0, {}}, true,
        cppsml::PuctCleanupAllocation{128, 0}, 128, cppsml::SearchProofConfig{4, 100000, 0}};
    for (std::size_t i = 0; i < 32; ++i) {
        const auto& state = states[20 * i + i % 20];
        cppsml::SearchWorker worker(settings, cap, catalog, cppsml::SearchUse::FullResult);
        worker.begin(splendor::observe_actor({state, splendor::DecisionPhase::Main}), 7000 + i, state.game_ply);
        while (!worker.pending().empty()) {
            auto outputs = evaluator.evaluate(worker.pending());
            worker.supply(outputs);
        }
        const auto result = worker.take_result();
        for (std::size_t j = 0; j < result.visit_counts.size(); ++j) {
            std::cout << i << '\t' << result.candidate_keys[j] << '\t' << result.root_priors[j]
                      << '\t' << result.visit_counts[j] << '\n';
        }
    }
}

void profile_moves(const splendor::Catalog& catalog, const std::string& graph,
                   const std::string& runtime, const bool latency_grid = false) {
    constexpr std::uint32_t cap = 160;
    const auto states = sample_states(catalog, cap, 16);
    cppsml::EatOnnxSearchEvaluator evaluator(graph, runtime, "probe", cppsml::PolicyLaw::Leaf, catalog);
    for (const std::uint32_t sims : {128, 512}) {
        if (latency_grid && sims != 512) continue;
        const cppsml::PuctSearchConfig settings{sims, 0.75, 0, {}, {0, {}}, true,
            cppsml::PuctCleanupAllocation{128, 0}, sims, cppsml::SearchProofConfig{4, 100000, 0}};
        for (const std::uint32_t leaf : {1, 8, 16, 32}) {
            if (latency_grid && leaf != 1 && leaf != 16) continue;
            auto move = [&](std::size_t i) {
                cppsml::SearchWorker worker(settings, cap, catalog, cppsml::SearchUse::FullResult,
                                            {.leaf_batch = leaf});
                worker.begin(splendor::observe_actor({states[i], splendor::DecisionPhase::Main}),
                             7000 + i, states[i].game_ply);
                while (!worker.pending().empty()) {
                    auto outputs = evaluator.evaluate(worker.pending());
                    worker.supply(outputs);
                }
            };
            move(0);
            const auto before = cppsml::evaluator_work();
            const Region region;
            for (std::size_t i = 1; i < states.size(); ++i) move(i);
            const auto after = cppsml::evaluator_work();
            std::cout << "simulations=" << sims << " leaf_batch=" << leaf;
            region.report(after.rows - before.rows, after.calls - before.calls, states.size() - 1);
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    const std::string graph = required_environment("CPPSML_ONNX_MODEL");
    const std::string runtime = required_environment("CPPSML_ORT_LIB");
    const splendor::Catalog catalog = splendor::Catalog::load(
        CPPSML_CATALOG);
    constexpr std::uint32_t max_game_plies = 160;

    // One real feature row at a controlled (B,K), for engine-profile coverage.
    if (argc == 4 && std::string(argv[1]) == "shape") {
        const std::size_t b = std::stoul(argv[2]), k = std::stoul(argv[3]);
        if (!b || !k) return 2;
        const splendor::Decision d{sample_states(catalog, max_game_plies, 1).front(),
                                   splendor::DecisionPhase::Main};
        cppsml::EatFeatureRow row;
        cppsml::extract_eat_features(splendor::observe_actor(d),
            splendor::decision_choices(d, max_game_plies, catalog), max_game_plies, catalog, row);
        const auto widened = with_width(row, k);
        const cppsml::EatOnnxEvaluator evaluator(graph, runtime, cppsml::eat_pool_card_tokens(catalog));
        const auto result = evaluator.evaluate(std::vector<const cppsml::EatFeatureRow*>(b, &widened));
        if (result.batch_size != b || result.candidate_width != k
            || result.policy_logits.size() != b*k || result.wdl_logits.size() != b) return 1;
        for (float x : result.policy_logits) if (!std::isfinite(x)) return 1;
        for (const auto& w : result.wdl_logits) for (float x : w) if (!std::isfinite(x)) return 1;
        std::cout << "batch=" << b << " width=" << k << " runs=" << result.inference_calls
                  << " last_policy=" << result.policy_logits.back()
                  << " last_wdl=" << result.wdl_logits.back()[2] << std::endl;
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "batches") {
        profile_batches(catalog, graph, runtime);
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "roots") {
        root_results(catalog, graph, runtime);
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "batch-128") {
        profile_batches(catalog, graph, runtime, true);
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "moves-512") {
        profile_moves(catalog, graph, runtime, true);
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "moves") {
        profile_moves(catalog, graph, runtime);
        return 0;
    }
    if (argc != 1) return 2;
    const char* calibrate = std::getenv("CPPSML_BENCH_CALIBRATE");
    if (calibrate && *calibrate == '1') {
        const splendor::Decision decision{
            sample_states(catalog, max_game_plies, 1).front(), splendor::DecisionPhase::Main};
        cppsml::EatFeatureRow row;
        cppsml::extract_eat_features(
            splendor::observe_actor(decision),
            splendor::decision_choices(decision, max_game_plies, catalog),
            max_game_plies, catalog, row);
        calibrate_chunk_policy(
            cppsml::EatOnnxEvaluator(graph, runtime, cppsml::eat_pool_card_tokens(catalog)),
            row);
        return 0;
    }

    const char* only = std::getenv("CPPSML_BENCH_SELF_PLAY_ONLY");
    if (only && *only == '1') {
        const char* simulations = std::getenv("CPPSML_BENCH_SIMULATIONS");
        const auto simulation_budget = static_cast<std::uint32_t>(
            simulations ? std::atoi(simulations) : 32);
        const cppsml::PuctSearchConfig settings{
            simulation_budget,
            1.5,
            0.25,
            cppsml::PuctRootNoise{0.3, 0.25},
            cppsml::PuctMoveSelection{1.0, {}},
            true};
        const char* width = std::getenv("CPPSML_BENCH_CONCURRENT_GAMES");
        const auto concurrent = static_cast<std::uint16_t>(width ? std::atoi(width) : 1);
        const char* workers = std::getenv("CPPSML_BENCH_PARALLEL_WORKERS");
        const auto parallel_workers = static_cast<std::uint16_t>(
            workers ? std::atoi(workers) : 1);
        const char* groups = std::getenv("CPPSML_BENCH_GROUPS");
        const auto group_count = static_cast<std::uint64_t>(groups ? std::atoi(groups) : 8);
        const auto begun = Clock::now();
        const std::vector<cppsml::SelfPlayDecisionRecord> decisions = self_play_decisions(
            catalog, max_game_plies, graph, runtime, settings, group_count, concurrent,
            parallel_workers);
        const double elapsed = ms_since(begun);
        const std::uint64_t games = 2 * group_count;
        std::uint64_t digest = 1'469'598'103'934'665'603ULL;
        for (const cppsml::SelfPlayDecisionRecord& row : decisions) {
            for (const unsigned char byte : row.decision.selected_action_key) {
                digest = (digest ^ byte) * 1'099'511'628'211ULL;
            }
            digest = (digest ^ row.decision.candidate_count)
                * 1'099'511'628'211ULL;
        }
        std::cout << "self_play simulations=" << simulation_budget
                  << " concurrent_games=" << concurrent
                  << " parallel_workers=" << parallel_workers
                  << " games=" << games
                  << " decisions=" << decisions.size()
                  << " seconds=" << elapsed / 1000.0
                  << " games_per_hour=" << games / (elapsed / 3'600'000.0)
                  << " decisions_per_second=" << decisions.size() / (elapsed / 1000.0)
                  << " digest=" << digest << '\n';
        return 0;
    }

    constexpr std::size_t kStates = 64;
    const std::vector<splendor::State> states = sample_states(
        catalog, max_game_plies, kStates);

    // Per-state CPU cost that inference batching does NOT remove.
    constexpr std::size_t kCpuRepeats = 40;
    std::vector<std::vector<splendor::TurnChoice>> batches;
    batches.reserve(kStates);
    auto started = Clock::now();
    for (std::size_t repeat = 0; repeat < kCpuRepeats; ++repeat) {
        for (const splendor::State& state : states) {
            std::vector<splendor::TurnChoice> choices = splendor::decision_choices(
                splendor::Decision{state, splendor::DecisionPhase::Main}, max_game_plies, catalog);
            if (repeat == 0) batches.push_back(std::move(choices));
        }
    }
    const double candidate_ms = ms_since(started) / (kCpuRepeats * kStates);

    started = Clock::now();
    std::vector<cppsml::EatFeatureRow> rows(kStates);
    for (std::size_t repeat = 0; repeat < kCpuRepeats; ++repeat) {
        for (std::size_t index = 0; index < kStates; ++index) {
            cppsml::extract_eat_features(
                splendor::observe_actor(
                    splendor::Decision{states[index], splendor::DecisionPhase::Main}),
                batches[index], max_game_plies, catalog, rows[index]);
        }
    }
    const double feature_ms = ms_since(started) / (kCpuRepeats * kStates);

    std::cout << "candidate_generation_ms_per_state=" << candidate_ms
              << " feature_extraction_ms_per_state=" << feature_ms << '\n';

    const auto width = [](const cppsml::EatFeatureRow& row) {
        return row.candidate_action_tokens.size();
    };
    std::size_t narrowest = width(rows[0]);
    std::size_t widest = 0;
    for (const cppsml::EatFeatureRow& row : rows) {
        narrowest = std::min(narrowest, width(row));
        widest = std::max(widest, width(row));
    }
    std::cout << "candidate_width min=" << narrowest << " max=" << widest << '\n';

    std::vector<std::size_t> ordered(rows.size());
    for (std::size_t index = 0; index < rows.size(); ++index) ordered[index] = index;
    std::sort(ordered.begin(), ordered.end(), [&](const std::size_t a, const std::size_t b) {
        return width(rows[a]) < width(rows[b]);
    });
    const cppsml::EatFeatureRow& median = rows[ordered[rows.size() / 2]];
    std::cout << "median_candidate_width=" << width(median) << '\n';

    const cppsml::EatOnnxEvaluator evaluator(
        graph, runtime, cppsml::eat_pool_card_tokens(catalog));
    for (const std::size_t batch : {std::size_t{1}, std::size_t{2}, std::size_t{4},
                                    std::size_t{8}, std::size_t{16}, std::size_t{32},
                                    std::size_t{64}}) {
        const std::vector<cppsml::EatFeatureRow> request(batch, median);
        const auto request_rows = row_pointers(request);
        const std::size_t calls = std::max<std::size_t>(4, 512 / batch);
        for (std::size_t warmup = 0; warmup < 3; ++warmup) evaluator.evaluate(request_rows);
        started = Clock::now();
        for (std::size_t call = 0; call < calls; ++call) evaluator.evaluate(request_rows);
        const double elapsed = ms_since(started);
        std::cout << "onnx batch=" << batch
                  << " ms_per_call=" << elapsed / calls
                  << " ms_per_row=" << elapsed / (calls * batch)
                  << " rows_per_second=" << (calls * batch) / (elapsed / 1000.0) << '\n';
    }

    // Does concurrency recover throughput beyond one already-batched call? The 128 row
    // batch is the shipped collection width, where the intra-op pool amortizes.
    for (const std::size_t batch : {std::size_t{1}, std::size_t{32},
                                    std::size_t{128}}) {
        for (const std::size_t threads : {
                 std::size_t{2}, std::size_t{4}, std::size_t{8}}) {
            const std::vector<cppsml::EatFeatureRow> request(batch, median);
            const auto request_rows = row_pointers(request);
            const std::size_t calls_per_thread = std::max<std::size_t>(
                32, 512 / batch);
            started = Clock::now();
            std::vector<std::thread> workers;
            workers.reserve(threads);
            for (std::size_t worker = 0; worker < threads; ++worker) {
                workers.emplace_back([&] {
                    for (std::size_t call = 0; call < calls_per_thread; ++call) {
                        evaluator.evaluate(request_rows);
                    }
                });
            }
            for (std::thread& worker : workers) worker.join();
            const double elapsed = ms_since(started);
            std::cout << "onnx concurrent batch=" << batch
                      << " threads=" << threads
                      << " rows_per_second="
                      << (batch * threads * calls_per_thread) / (elapsed / 1000.0) << '\n';
        }
    }

    // End-to-end self-play at the retained loop's resolved PUCT settings.
    const cppsml::PuctSearchConfig puct{
        32,
        1.5,
        0.25,
        cppsml::PuctRootNoise{0.3, 0.25},
        cppsml::PuctMoveSelection{1.0, {}},
        true};
    constexpr std::uint64_t kGroups = 8;
    started = Clock::now();
    const std::vector<cppsml::SelfPlayDecisionRecord> produced = self_play_decisions(
        catalog, max_game_plies, graph, runtime, puct, kGroups, 1, 1);
    const double self_play_ms = ms_since(started);
    const double games = static_cast<double>(2 * kGroups);
    std::cout << "self_play games=" << games
              << " decisions=" << produced.size()
              << " seconds=" << self_play_ms / 1000.0
              << " games_per_hour=" << games / (self_play_ms / 3'600'000.0)
              << " decisions_per_second="
              << produced.size() / (self_play_ms / 1000.0) << '\n';
    return 0;
}
