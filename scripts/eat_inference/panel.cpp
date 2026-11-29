// Study-only entry point, run in a fresh process for each provider configuration.
#include "decision_internal.hpp"
#include "cppsml/common/task_pool.hpp"
#include "cppsml/inference/onnx.hpp"
#include "cppsml/inference/search_evaluator.hpp"
#include "cppsml/search/worker.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
using Clock = std::chrono::steady_clock;
using Path = std::filesystem::path;
constexpr unsigned cap = 160;
constexpr std::size_t panel_size = 512, roots = 256;

std::ofstream output(const Path& path) {
    std::ofstream stream;
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream.open(path);
    return stream;
}

double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void run(void* stream, const std::string& graph, const std::string& runtime, const Path& out) {
    const auto catalog = splendor::Catalog::load(CPPSML_CATALOG);
    std::vector<splendor::Decision> decisions;
    cppsml::arrow_internal::DecisionBatches reader(stream);
    while (reader.next()) {
        for (std::size_t i = 0; i < reader.rows(); ++i) {
            decisions.push_back(reader.decision(i, cap, catalog, "precision probes"));
        }
    }
    if (decisions.size() != panel_size) throw std::runtime_error("incomplete precision panel");
    std::vector<cppsml::EatFeatureRow> features(panel_size);
    std::vector<const cppsml::EatFeatureRow*> rows;
    for (std::size_t i = 0; i < panel_size; ++i) {
        const auto& d = decisions[i];
        cppsml::extract_eat_features(splendor::observe_actor(d), splendor::decision_choices(d, cap, catalog),
                                     cap, catalog, features[i]);
        rows.push_back(&features[i]);
    }
    const auto info = cppsml::onnx_execution_info(runtime);
    output(out / "configuration.txt") << info.configuration << '\n';
    {
        output(out / "stage.txt") << "warmup\n";
        const cppsml::EatOnnxEvaluator evaluator(graph, runtime, cppsml::eat_pool_card_tokens(catalog));
        // Build the whole-graph engine and prime the largest shape outside the timer.
        evaluator.evaluate(rows);
        output(out / "stage.txt") << "timing\n";
        auto timed = output(out / "batches.tsv");
        timed << "batch\trequests\truns\tseconds\n" << std::setprecision(12);
        for (std::size_t b : {128, 512}) {
            std::size_t calls = 0, runs = 0;
            auto request = [&](std::size_t i) {
                return evaluator.evaluate(std::span(rows).subspan((i*b) % panel_size, b)).inference_calls;
            };
            for (std::size_t i = 0; i < panel_size/b; ++i) request(i);
            const auto start = Clock::now();
            do { runs += request(calls++); } while (seconds(start) < 3.0 || calls % (panel_size/b) != 0);
            timed << b << '\t' << calls << '\t' << runs << '\t' << seconds(start) << '\n';
        }
    }
    output(out / "stage.txt") << "search\n";
    // Fresh noise-free PUCT-128 per real MAIN observation, leaf batch 1. Batch
    // across independent roots only. Keep addresses, groups and order across modes.
    const cppsml::PuctSearchConfig cfg{128, 0.75, 0, {}, {0, {}}, true,
        cppsml::PuctCleanupAllocation{128, 0}, 128, cppsml::SearchProofConfig{4, 100000, 0}};
    cppsml::EatOnnxSearchEvaluator evaluator(graph, runtime, "panel", cppsml::PolicyLaw::Leaf, catalog, 4);
    cppsml::TaskPool pool(3);
    auto result = output(out / "visits.tsv");
    result << "root\tkey\tvisits\tselected\n";
    constexpr std::size_t width = 64;
    for (std::size_t first = 0; first < roots; first += width) {
        std::vector<cppsml::SearchWorker> workers;
        workers.reserve(width);
        for (std::size_t i = 0; i < width; ++i) {
            workers.emplace_back(cfg, cap, catalog, cppsml::SearchUse::FullResult);
        }
        pool.for_each(width, [&](std::size_t i) {
            const auto& d = decisions[first + i];
            workers[i].begin(splendor::observe_actor(d), 7000 + first + i, d.state.game_ply);
        });
        cppsml::SearchEvaluationBatch batch(width);
        for (;;) {
            for (auto& w : workers) batch.add_pending(w);
            if (batch.empty()) break;
            batch.evaluate(evaluator, &pool);
        }
        for (std::size_t i = 0; i < width; ++i) {
            const auto r = workers[i].take_result();
            const auto selected = splendor::choice_key(r.selected_choice);
            for (std::size_t j = 0; j < r.visit_counts.size(); ++j) {
                result << first+i << '\t' << r.candidate_keys.at(j) << '\t' << r.visit_counts[j]
                       << '\t' << (r.candidate_keys[j] == selected) << '\n';
            }
        }
    }
    result.close();
    output(out / "stage.txt") << "finished\n";
}
}  // namespace

extern "C" int eat_precision_panel(void* stream, const char* graph, const char* runtime, const char* out) {
    try {
        run(stream, graph, runtime, out);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "native panel: " << e.what() << std::endl;
        return 1;
    }
}
