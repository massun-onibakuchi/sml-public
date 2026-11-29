// Cost of the NNUE-form actor (docs/specs/nnue.md#actor): its parts per evaluation at
// several policy widths, what incremental accumulators could save on real transitions, and
// the actor inside the search. Weights are random: costs do not depend on their values.
//
//   cppsml_nnue_benchmark <catalog.json> <games> <simulations> <policy widths, comma-separated> [seed]
//
// Prints one JSON object.
#include "splendor/detail/episode.hpp"
#include "splendor/detail/turn.hpp"
#include "splendor/seed.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/nnue/choice_rows.hpp"
#include "cppsml/nnue/actor.hpp"
#include "cppsml/search/search.hpp"
#include "nnue/arithmetic_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace cppsml;
using Clock = std::chrono::steady_clock;
constexpr std::uint32_t kPlies = 160;

// Turn-start and cleanup decisions of uniformly random two-seat games, in play order, as
// complete worlds; `next[i]` is true when decision `i + 1` follows decision `i` in its game.
struct Played {
    std::vector<Decision> decisions;
    std::vector<bool> next;
};

Played random_games(const Catalog& catalog, const std::size_t games, const std::uint64_t seed) {
    Played out;
    std::vector<TurnChoice> choices;
    for (std::size_t game = 0; game < games; ++game) {
        const std::uint64_t game_seed = splendor::derive64(seed, "nnue-benchmark", {{game}});
        Decision decision{initial_state(catalog, 2, kPlies, game_seed), DecisionPhase::Main};
        const detail::EpisodeSeeds seeds(game_seed);
        std::uint64_t ordinal = 0;
        bool first = true;
        while (!detail::play_forced(decision, choices, seeds, kPlies, catalog)) {
            if (!first) out.next.back() = true;
            out.decisions.push_back(decision);
            out.next.push_back(false);
            first = false;
            const std::size_t pick = static_cast<std::size_t>(
                splendor::u01(splendor::derive64(game_seed, "pick", {{ordinal++}}))
                * static_cast<double>(choices.size()));
            if (detail::play_choice(decision, choices[pick], seeds, kPlies, catalog)) break;
        }
    }
    return out;
}

template <typename Function>
double nanoseconds_each(const std::size_t count, const int repeats, Function&& function) {
    const auto started = Clock::now();
    for (int repeat = 0; repeat < repeats; ++repeat) {
        for (std::size_t index = 0; index < count; ++index) function(index);
    }
    const double elapsed = std::chrono::duration<double, std::nano>(Clock::now() - started).count();
    return elapsed / static_cast<double>(count * static_cast<std::size_t>(repeats));
}

std::vector<float> normal(const std::size_t count, const float scale, std::mt19937_64& engine) {
    std::normal_distribution<float> distribution;
    std::vector<float> values(count);
    for (float& value : values) value = scale * distribution(engine);
    return values;
}

NnueNetwork random_value(const Catalog& catalog, std::mt19937_64& engine) {
    constexpr std::uint32_t kWidth = 256, kHidden = 32;
    const std::size_t rows = NnueRowLayout(2).size();
    const std::vector<float> table = normal(rows * kWidth, 0.03F, engine), bias = normal(kWidth, 0.3F, engine);
    const std::vector<float> weights1 = normal(kHidden * 2 * kWidth, 0.1F, engine), bias1 = normal(kHidden, 0.1F, engine);
    const std::vector<float> weights2 = normal(kHidden * kHidden, 0.2F, engine), bias2 = normal(kHidden, 0.1F, engine);
    const std::vector<float> weights3 = normal(kHidden, 0.5F, engine);
    return NnueNetwork(quantize_nnue({2, kWidth, kHidden, kHidden, table, bias, weights1, bias1, weights2,
                                      bias2, weights3, 0.0F}),
                       catalog);
}

NnuePolicyNetwork random_policy(const Catalog& catalog, const std::uint32_t width, std::mt19937_64& engine) {
    const NnueChoiceLayout layout(2);
    const std::vector<float> table = normal(layout.state().size() * width, 0.03F, engine);
    const std::vector<float> bias = normal(width, 0.3F, engine);
    const std::vector<float> choice_table = normal(layout.size() * width, 0.05F, engine);
    const std::vector<float> choice_bias = normal(layout.size(), 0.1F, engine);
    return NnuePolicyNetwork(quantize_nnue_policy({2, width, table, bias, choice_table, choice_bias}), catalog);
}

class TimedEvaluator final : public SearchEvaluator {
public:
    explicit TimedEvaluator(std::shared_ptr<SearchEvaluator> inner) : inner_(std::move(inner)) {}
    std::vector<SearchEvaluation> evaluate(const std::span<const SearchEvaluationInput> inputs) override {
        const auto started = Clock::now();
        std::vector<SearchEvaluation> out = inner_->evaluate(inputs);
        nanoseconds += std::chrono::duration<double, std::nano>(Clock::now() - started).count();
        rows += inputs.size();
        ++calls;
        for (const SearchEvaluationInput& input : inputs) {
            policy_rows += input.need != EvaluationNeed::Utility ? 1 : 0;
        }
        return out;
    }
    std::string identity() const override { return inner_->identity(); }
    double nanoseconds{};
    std::uint64_t rows{};
    // Rows that ask for logits, which the actor computes only for them.
    std::uint64_t policy_rows{};
    std::uint64_t calls{};

private:
    std::shared_ptr<SearchEvaluator> inner_;
};

std::size_t symmetric_difference(const NnueFrame& left, const NnueFrame& right) {
    std::vector<std::uint16_t> a(left.rows.begin(), left.rows.begin() + left.count);
    std::vector<std::uint16_t> b(right.rows.begin(), right.rows.begin() + right.count);
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    std::vector<std::uint16_t> out;
    std::set_symmetric_difference(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out));
    return out.size();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5 || argc > 6) {
        std::cerr << "usage: cppsml_nnue_benchmark <catalog.json> <games> <simulations> <widths> [seed]\n";
        return 2;
    }
    const Catalog catalog = Catalog::load(argv[1]);
    const std::size_t games = std::stoull(argv[2]);
    const auto simulations = static_cast<std::uint32_t>(std::stoul(argv[3]));
    std::vector<std::uint32_t> widths;
    {
        std::stringstream list(argv[4]);
        for (std::string item; std::getline(list, item, ',');) widths.push_back(static_cast<std::uint32_t>(std::stoul(item)));
    }
    const std::uint64_t seed = argc > 5 ? std::stoull(argv[5]) : 20261118;
    std::mt19937_64 engine(seed);

    const Played played = random_games(catalog, games, seed);
    std::vector<PlayerView> views;
    std::vector<std::vector<TurnChoice>> choices;
    views.reserve(played.decisions.size());
    std::size_t choice_total = 0;
    for (const Decision& decision : played.decisions) {
        views.push_back(observe_actor(decision));
        choices.push_back(decision_choices(decision, kPlies, catalog));
        choice_total += choices.back().size();
    }
    const std::size_t count = views.size();
    const NnueNetwork value = random_value(catalog, engine);
    const NnueChoiceLayout layout(2);

    std::vector<NnueFrames> frames(count);
    for (std::size_t index = 0; index < count; ++index) extract_nnue_rows(views[index], catalog, layout.state(), frames[index]);
    std::size_t active = 0;
    for (const NnueFrames& decision : frames) active += decision.frames[0].count;
    NnueChoiceRows choice_rows;
    std::size_t entries = 0;
    for (std::size_t index = 0; index < count; ++index) {
        extract_nnue_choice_rows(views[index], choices[index], catalog, layout, choice_rows);
        entries += choice_rows.entries.size();
    }

    constexpr int kRepeats = 3;
    NnueFrames scratch;
    const double frames_ns = nanoseconds_each(count, kRepeats, [&](const std::size_t index) {
        extract_nnue_rows(views[index], catalog, layout.state(), scratch);
    });
    // The engine's legal choices: a search pays this per expanded entry, a fit per decision.
    std::vector<TurnChoice> generated;
    const double legal_choices_ns = nanoseconds_each(count, kRepeats, [&](const std::size_t index) {
        detail::legal_choices(played.decisions[index], catalog, generated);
    });
    const double value_ns = nanoseconds_each(count, kRepeats, [&](const std::size_t index) {
        (void)value.scores(frames[index]);
    });
    const double choice_rows_ns = nanoseconds_each(count, kRepeats, [&](const std::size_t index) {
        extract_nnue_choice_rows(views[index], choices[index], catalog, layout, choice_rows);
    });
    std::vector<std::int16_t> value_out(value.weights().width);
    const double value_accumulate_ns = nanoseconds_each(count, kRepeats, [&](const std::size_t index) {
        for (std::uint8_t frame = 0; frame < frames[index].count; ++frame) {
            const NnueFrame& rows = frames[index].frames[frame];
            nnue_internal::accumulate(value.weights().table.data(), value.weights().bias.data(), rows.rows.data(),
                                      rows.count, value.weights().width, value.weights().fraction_bits,
                                      value_out.data());
        }
    });

    // Real transitions: rows each seat's frame changes from a decision to the next.
    std::size_t transitions = 0, changed = 0, frame_rows = 0;
    for (std::size_t index = 0; index + 1 < count; ++index) {
        if (!played.next[index]) continue;
        ++transitions;
        const std::uint8_t parent = views[index].actor(), child = views[index + 1].actor();
        for (std::uint8_t seat = 0; seat < 2; ++seat) {
            const NnueFrame& before = frames[index].frames[(seat + 2 - parent) % 2];
            const NnueFrame& after = frames[index + 1].frames[(seat + 2 - child) % 2];
            changed += symmetric_difference(before, after);
            frame_rows += after.count;
        }
    }

    std::ostringstream json;
    json << "{\"decisions\":" << count << ",\"choices_per_decision\":" << static_cast<double>(choice_total) / count
         << ",\"actor_frame_rows\":" << static_cast<double>(active) / count
         << ",\"choice_entries_per_decision\":" << static_cast<double>(entries) / count
         << ",\"transitions\":" << transitions
         << ",\"changed_rows_per_frame\":" << static_cast<double>(changed) / std::max<std::size_t>(1, 2 * transitions)
         << ",\"rows_per_frame\":" << static_cast<double>(frame_rows) / std::max<std::size_t>(1, 2 * transitions)
         << ",\"ns\":{\"frames\":" << frames_ns << ",\"value\":" << value_ns
         << ",\"value_accumulate\":" << value_accumulate_ns << ",\"choice_rows\":" << choice_rows_ns
         << ",\"legal_choices\":" << legal_choices_ns
         << "},\"policy\":[";
    for (std::size_t w = 0; w < widths.size(); ++w) {
        const std::uint32_t width = widths[w];
        const NnuePolicyNetwork policy = random_policy(catalog, width, engine);
        std::vector<float> logits;
        const double policy_ns = nanoseconds_each(count, kRepeats, [&](const std::size_t index) {
            policy.logits(views[index], choices[index], frames[index].frames[0], logits);
        });
        std::vector<std::int16_t> out(width);
        const double accumulate_ns = nanoseconds_each(count, kRepeats, [&](const std::size_t index) {
            const NnueFrame& frame = frames[index].frames[0];
            nnue_internal::accumulate(policy.weights().table.data(), policy.weights().bias.data(),
                                      frame.rows.data(), frame.count, width, policy.weights().fraction_bits,
                                      out.data());
        });

        // The actor in the search: arena PUCT, tree reuse off, from every decision of a few
        // games; evaluator time measured inside.
        auto timed = std::make_shared<TimedEvaluator>(
            std::make_shared<NnueActorEvaluator>(value, policy, "nnue-benchmark"));
        const PuctSearchConfig config{simulations, 0.75, 0.0, std::nullopt, PuctMoveSelection{0.0, std::nullopt},
                                      false, PuctCleanupAllocation{std::min<std::uint32_t>(simulations, 64), 0},
                                      simulations};
        SearchSession session(config, timed, kPlies, catalog);
        const std::size_t searched = std::min<std::size_t>(count, 200);
        std::uint64_t completed = 0;
        const auto started = Clock::now();
        for (std::size_t index = 0; index < searched; ++index) {
            completed += session.run(views[index], splendor::derive64(seed, "search", {{index}}), 0).completed_simulations;
        }
        const double search_ns = std::chrono::duration<double, std::nano>(Clock::now() - started).count();
        json << (w ? "," : "") << "{\"width\":" << width << ",\"ns_per_decision\":" << policy_ns
             << ",\"accumulate_ns\":" << accumulate_ns << ",\"search\":{\"decisions\":" << searched
             << ",\"simulations\":" << completed << ",\"us_per_simulation\":" << search_ns / 1000.0 / completed
             << ",\"evaluator_share\":" << timed->nanoseconds / search_ns
             << ",\"evaluations_per_simulation\":" << static_cast<double>(timed->rows) / completed
             << ",\"policy_rows_per_simulation\":" << static_cast<double>(timed->policy_rows) / completed
             << ",\"calls_per_simulation\":" << static_cast<double>(timed->calls) / completed
             << ",\"us_per_evaluation\":" << timed->nanoseconds / 1000.0 / timed->rows << "}}";
    }
    json << "]}";
    std::cout << json.str() << '\n';
    return 0;
}
