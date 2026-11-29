// Reproducible style and shared-state diagnostics for the native rule policies.
// No model, Python, or hosted compute is required.

#include "splendor/seed.hpp"
#include "cppsml/episode/start.hpp"
#include "splendor/catalog.hpp"
#include "splendor/state.hpp"
#include "splendor/turn.hpp"
#include "splendor/detail/episode.hpp"
#include "cppsml/rule/rule_policy.hpp"
#include "cppsml/common/categorical.hpp"
#include "cppsml/common/game.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using splendor::PrimaryFamily;
using splendor::Catalog;
using splendor::Decision;
using splendor::DecisionPhase;
using splendor::State;
using splendor::TurnChoice;

struct Options {
    std::string catalog;
    std::string output;
    std::string policy = "reserve-anchor";
    std::string opponent = "teacher";
    std::string opponent_profile = "engine-builder";
    std::uint64_t root = 1;
    std::uint64_t pairs = 32;
    std::uint32_t max_game_plies = 160;
};

// The named rule policy at its default configuration.
cppsml::RulePolicy named_policy(const std::string& policy, const std::string& opponent_profile) {
    if (policy == "opponent-denial") {
        const auto profile = opponent_profile == "engine-builder"
            ? cppsml::DenialOpponentProfile::EngineBuilder
            : opponent_profile == "reserve-anchor"
                ? cppsml::DenialOpponentProfile::ReserveAnchor
                : cppsml::DenialOpponentProfile::PointRush;
        return cppsml::OpponentDenialConfig{profile, 1.0};
    }
    if (policy == "reserve-anchor") return cppsml::ReserveAnchorConfig{};
    if (policy == "point-rush") return cppsml::PointRushConfig{};
    return cppsml::TeacherConfig{};
}

std::vector<float> policy_probabilities(const std::string& policy, const Decision& decision,
                                        const std::uint32_t max_game_plies, const Catalog& catalog,
                                        const std::vector<TurnChoice>& choices,
                                        const std::string& opponent_profile) {
    return cppsml::rule_policy_law(
        named_policy(policy, opponent_profile), splendor::observe_actor(decision), max_game_plies,
        catalog, choices);
}

Options parse(const int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(std::string(flag) + " needs a value");
            return argv[++i];
        };
        if (flag == "--catalog") options.catalog = value();
        else if (flag == "--output") options.output = value();
        else if (flag == "--policy") options.policy = value();
        else if (flag == "--opponent") options.opponent = value();
        else if (flag == "--opponent-profile") options.opponent_profile = value();
        else if (flag == "--root") options.root = std::stoull(value());
        else if (flag == "--pairs") options.pairs = std::stoull(value());
        else if (flag == "--max-game-plies") options.max_game_plies = std::stoul(value());
        else if (flag == "--help") {
            std::cout << "usage: cppsml_rule_policy_diagnostics --catalog PATH --output PATH "
                         "[--policy reserve-anchor|point-rush|opponent-denial] "
                         "[--opponent teacher|reserve-anchor|point-rush] "
                         "[--opponent-profile engine-builder|reserve-anchor|point-rush] "
                         "[--root N] [--pairs N] [--max-game-plies N]\n";
            std::exit(0);
        } else throw std::invalid_argument("unknown flag " + std::string(flag));
    }
    if (options.catalog.empty()) throw std::invalid_argument("--catalog is required");
    if (options.output.empty()) throw std::invalid_argument("--output is required");
    if (options.policy != "reserve-anchor" && options.policy != "point-rush"
        && options.policy != "opponent-denial") {
        throw std::invalid_argument("unsupported --policy");
    }
    if (options.opponent != "teacher" && options.opponent != "reserve-anchor"
        && options.opponent != "point-rush") {
        throw std::invalid_argument("unsupported --opponent");
    }
    if (options.opponent_profile != "engine-builder"
        && options.opponent_profile != "reserve-anchor"
        && options.opponent_profile != "point-rush") {
        throw std::invalid_argument("unsupported --opponent-profile");
    }
    if (options.pairs == 0 || options.max_game_plies == 0) {
        throw std::invalid_argument("--pairs and --max-game-plies must be positive");
    }
    return options;
}

// The profiled seat's turns, from its MAIN choices.
struct Style {
    std::array<std::uint64_t, splendor::kTierCount> bought_by_tier{};
    std::uint64_t cards_bought{};
    std::uint64_t reserves{};
    std::uint64_t nobles{};
    std::uint64_t current_non_buy_run{};
    std::uint64_t longest_non_buy_run{};

    void observe(const TurnChoice& main, const Catalog& catalog) {
        const auto family = main.primary.family;
        if (family == PrimaryFamily::BuyVisible || family == PrimaryFamily::BuyReserved) {
            current_non_buy_run = 0;
            ++cards_bought;
            if (!main.primary.target_card_id) throw std::logic_error("buy action has no card id");
            const auto tier = catalog.card(*main.primary.target_card_id).tier;
            ++bought_by_tier[tier - 1];
        } else {
            ++current_non_buy_run;
            longest_non_buy_run = std::max(longest_non_buy_run, current_non_buy_run);
            if (family == PrimaryFamily::ReserveVisible || family == PrimaryFamily::ReserveBlind) {
                ++reserves;
            }
        }
    }
};

// The profiled seat's MAIN decisions and how the rule policies agree on them.
struct Coverage {
    std::vector<std::size_t> candidate_counts;
    std::uint64_t late_states{};
    std::uint64_t full_hand_states{};
    std::uint64_t teacher_rush_agree{};
    std::uint64_t profiled_teacher_agree{};
    std::uint64_t profiled_rush_agree{};
    std::uint64_t profiled_anchor_agree{};
    std::uint64_t compared_states{};

    void observe(const Decision& decision, const std::vector<TurnChoice>& choices,
                 const Catalog& catalog, const std::uint32_t max_game_plies,
                 const std::vector<float>& profiled) {
        const State& state = decision.state;
        candidate_counts.push_back(choices.size());
        late_states += state.game_ply >= 64;
        full_hand_states += splendor::token_count(state.players[state.current_player]) == 10;
        const splendor::PlayerView view = splendor::observe_actor(decision);
        const auto teacher = cppsml::rule_policy_law(
            cppsml::TeacherConfig{}, view, max_game_plies, catalog, choices);
        const auto rush = cppsml::rule_policy_law(
            cppsml::PointRushConfig{}, view, max_game_plies, catalog, choices);
        const auto anchor = cppsml::rule_policy_law(
            cppsml::ReserveAnchorConfig{}, view, max_game_plies, catalog, choices);
        const auto teacher_action = greedy_action(teacher, choices);
        const auto rush_action = greedy_action(rush, choices);
        const auto profiled_action = greedy_action(profiled, choices);
        teacher_rush_agree += teacher_action == rush_action;
        profiled_teacher_agree += profiled_action == teacher_action;
        profiled_rush_agree += profiled_action == rush_action;
        profiled_anchor_agree += profiled_action == greedy_action(anchor, choices);
        ++compared_states;
    }

    // A MAIN choice's action apart from its payment.
    static std::string action_group(const TurnChoice& choice) {
        TurnChoice collapsed = choice;
        collapsed.primary.payment.fill(0);
        return splendor::choice_key(collapsed);
    }

    static std::string greedy_action(const std::vector<float>& probabilities,
                                     const std::vector<TurnChoice>& choices) {
        if (probabilities.size() != choices.size() || probabilities.empty()) {
            throw std::logic_error("policy probabilities do not match the choices");
        }
        std::map<std::string, double> mass_by_action;
        for (std::size_t i = 0; i < probabilities.size(); ++i) {
            mass_by_action[action_group(choices[i])] += probabilities[i];
        }
        return std::max_element(mass_by_action.begin(), mass_by_action.end(),
            [](const auto& left, const auto& right) {
                return left.second == right.second ? left.first > right.first
                                                   : left.second < right.second;
            })->first;
    }

    std::size_t quantile(const double probability) const {
        if (candidate_counts.empty()) return 0;
        auto sorted = candidate_counts;
        std::sort(sorted.begin(), sorted.end());
        const auto rank = static_cast<std::size_t>(
            std::ceil(probability * static_cast<double>(sorted.size())));
        return sorted[std::max<std::size_t>(1, rank) - 1];
    }
};

void print_style(std::ostream& out, const Style& style) {
    out << "\"cards_bought\":" << style.cards_bought << ",\"bought_by_tier\":["
        << style.bought_by_tier[0] << ',' << style.bought_by_tier[1] << ','
        << style.bought_by_tier[2] << "],\"reserves\":" << style.reserves
        << ",\"nobles\":" << style.nobles
        << ",\"longest_non_buy_run\":" << style.longest_non_buy_run;
}

void print_coverage(std::ostream& out, const Coverage& coverage) {
    const double denominator = static_cast<double>(std::max<std::uint64_t>(1, coverage.compared_states));
    out << "\"state_count\":" << coverage.compared_states
        << ",\"candidate_count_quantiles\":{"
        << "\"p50\":" << coverage.quantile(0.50)
        << ",\"p90\":" << coverage.quantile(0.90)
        << ",\"p99\":" << coverage.quantile(0.99) << "}"
        << ",\"ply_64_or_later_share\":" << coverage.late_states / denominator
        << ",\"full_hand_share\":" << coverage.full_hand_states / denominator
        << ",\"teacher_point_rush_argmax_agreement\":"
        << coverage.teacher_rush_agree / denominator
        << ",\"profiled_teacher_argmax_agreement\":"
        << coverage.profiled_teacher_agree / denominator
        << ",\"profiled_point_rush_argmax_agreement\":"
        << coverage.profiled_rush_agree / denominator
        << ",\"profiled_reserve_anchor_argmax_agreement\":"
        << coverage.profiled_anchor_agree / denominator;
}

void play_game(std::ostream& out, const Options& options, const Catalog& catalog,
               const cppsml::EpisodeStart& start, const std::uint64_t pair,
               const std::uint8_t orientation) {
    const std::uint8_t profiled_seat = orientation;
    const std::string profiled_policy = options.policy;
    const std::array<std::uint64_t, 3> episode_address{start.coordinate, pair, orientation};
    const splendor::detail::EpisodeSeeds seeds(
        splendor::derive64(options.root, "arena-episode", episode_address));

    Decision decision{start.state, DecisionPhase::Main};
    Style style;
    Coverage coverage;
    std::optional<splendor::TerminalFacts> terminal;
    while (!terminal) {
        const std::vector<TurnChoice> choices =
            splendor::decision_choices(decision, options.max_game_plies, catalog);
        const std::uint8_t seat = decision.state.current_player;
        const bool main = decision.phase == DecisionPhase::Main;
        std::size_t selected = 0;
        if (choices.size() > 1 || (main && seat == profiled_seat)) {
            const std::string& acting_policy =
                seat == profiled_seat ? profiled_policy : options.opponent;
            const auto probabilities = policy_probabilities(
                acting_policy, decision, options.max_game_plies, catalog, choices,
                options.opponent_profile);
            if (main && seat == profiled_seat) {
                coverage.observe(decision, choices, catalog, options.max_game_plies, probabilities);
            }
            const std::vector<double> weights(probabilities.begin(), probabilities.end());
            selected = cppsml::sample_categorical(
                weights, splendor::derive64(seeds.decision(decision), "teacher-selection"));
        }
        if (main && seat == profiled_seat) style.observe(choices.at(selected), catalog);
        terminal = splendor::detail::play_choice(
            decision, choices.at(selected), seeds, options.max_game_plies, catalog);
    }
    style.nobles = decision.state.players[profiled_seat].noble_count;
    std::string result = "draw";
    if (const auto winner = splendor::sole_winner(terminal->winners)) result = *winner == profiled_seat ? "win" : "loss";
    out << "{\"kind\":\"game\",\"pair\":" << pair
        << ",\"orientation\":" << static_cast<unsigned>(orientation)
        << ",\"root\":" << options.root
        << ",\"start_coordinate\":" << start.coordinate
        << ",\"max_game_plies\":" << options.max_game_plies
        << ",\"catalog_sha256\":\"" << catalog.payload_sha256() << '\"'
        << ",\"opponent\":\"" << options.opponent << '\"'
        << ",\"opponent_profile\":\"" << options.opponent_profile << '\"'
        << ",\"target_score_terminal\":"
        << (terminal->reason == splendor::TerminalReason::TargetScoreEqualTurns ? "true" : "false")
        << ",\"final_prestige\":[" << terminal->final_prestige[0] << ','
        << terminal->final_prestige[1] << ']'
        << ",\"profiled_policy\":\"" << options.policy << "\",\"result\":\""
        << result << "\",\"style\":{";
    print_style(out, style);
    out << "},\"coverage\":{";
    print_coverage(out, coverage);
    out << "}}\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse(argc, argv);
        const Catalog catalog = Catalog::load(options.catalog);
        std::ofstream output(options.output);
        if (!output) throw std::runtime_error("cannot open output file " + options.output);
        for (std::uint64_t pair = 0; pair < options.pairs; ++pair) {
            const std::array<std::uint64_t, 1> setup_coordinate{pair};
            const auto setup_seed = splendor::derive64(options.root, "setup", setup_coordinate);
            const cppsml::EpisodeStart start{
                pair, splendor::initial_state(catalog, cppsml::kPlayerCount, options.max_game_plies, setup_seed)};
            for (std::uint8_t orientation = 0; orientation < 2; ++orientation) {
                play_game(output, options, catalog, start, pair, orientation);
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 2;
    }
}
