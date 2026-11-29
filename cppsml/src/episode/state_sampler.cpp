#include "cppsml/episode/state_sampler.hpp"

#include "cppsml/rule/rule_policy.hpp"
#include "splendor/seed.hpp"
#include "splendor/detail/episode.hpp"
#include "cppsml/common/categorical.hpp"
#include "cppsml/episode/start.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/common/partition.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace cppsml {
namespace {

template <typename Item>
std::vector<double> draw_weights(const std::vector<Item>& items) {
    std::vector<double> weights;
    weights.reserve(items.size());
    for (const Item& item : items) weights.push_back(static_cast<double>(item.weight));
    return weights;
}

std::uint16_t leader_prestige(const State& state) {
    return std::max(state.players[0].prestige, state.players[1].prestige);
}

std::optional<SampledState> sample_trajectory(
    const Catalog& catalog,
    const std::uint32_t max_game_plies,
    const std::uint64_t sampling_root,
    const StateSamplerConfig& config,
    const std::vector<double>& behavior_weights,
    const std::vector<double>& stratum_weights,
    const std::uint64_t trajectory,
    const EpisodeStart& start,
    std::uint32_t& stratum_index) {
    const std::array<std::uint64_t, 1> trajectory_coordinate{trajectory};
    const std::uint64_t plan = derive64(sampling_root, "sampler-trajectory", trajectory_coordinate);
    stratum_index = static_cast<std::uint32_t>(
        sample_categorical(stratum_weights, derive64(plan, "stratum")));
    const SamplerStratum& stratum = config.strata[stratum_index];

    SampledState draw;
    draw.trajectory = trajectory;
    draw.start_coordinate = start.coordinate;
    draw.stratum = stratum_index;
    for (std::uint8_t seat = 0; seat < kPlayerCount; ++seat) {
        const std::array<std::uint64_t, 1> seat_coordinate{seat};
        draw.seat_behaviors[seat] = static_cast<std::uint32_t>(sample_categorical(
            behavior_weights, derive64(plan, "behavior", seat_coordinate)));
        draw.seat_uniform_mix[seat] =
            config.max_uniform_mix * u01(derive64(plan, "uniform-mix", seat_coordinate));
    }

    const detail::EpisodeSeeds seeds = internal::addressed_episode_seeds(
        sampling_root, "episode", start.coordinate, trajectory, 0);
    Decision decision{start.state, DecisionPhase::Main};
    std::uint64_t eligible = 0;
    std::optional<SampledState> chosen;
    for (;;) {
        const State& state = decision.state;
        // The sampler plays the complete world; its rule policies see only their seat.
        const std::vector<TurnChoice> choices =
            decision_choices(decision, max_game_plies, catalog);
        if (decision.phase == DecisionPhase::Main) {
            // Leader prestige never decreases, so a trajectory past the stratum ceiling or
            // the ply bound can no longer produce an eligible state.
            if (state.game_ply > config.max_start_ply
                || leader_prestige(state) > stratum.max_leader_prestige) {
                break;
            }
            if (choices.size() > std::numeric_limits<std::uint16_t>::max()) {
                throw std::logic_error("sampler choice count exceeds uint16");
            }
            const auto count = static_cast<std::uint16_t>(choices.size());
            const std::uint32_t rollout_plies = state.game_ply - start.state.game_ply;
            if (rollout_plies >= config.min_rollout_plies
                && leader_prestige(state) >= stratum.min_leader_prestige
                && count >= stratum.min_candidate_count
                && count <= stratum.max_candidate_count) {
                ++eligible;
                const std::array<std::uint64_t, 1> eligible_coordinate{eligible};
                if (u01(derive64(plan, "emission", eligible_coordinate))
                    < 1.0 / static_cast<double>(eligible)) {
                    chosen = draw;
                    chosen->rollout_plies = rollout_plies;
                    chosen->candidate_count = count;
                    chosen->state = state;
                }
            }
        }
        std::size_t selected = 0;
        if (choices.size() > 1) {
            const std::uint8_t seat = state.current_player;
            const std::uint64_t decision_seed = seeds.decision(decision);
            selected = u01(derive64(decision_seed, "uniform-mix")) < draw.seat_uniform_mix[seat]
                ? sample_uniform_choice(choices.size(), decision_seed)
                : select_rule_choice(
                      config.behaviors[draw.seat_behaviors[seat]].policy,
                      observe_actor(decision), max_game_plies, catalog, choices, decision_seed);
        }
        if (detail::play_choice(decision, choices[selected], seeds, max_game_plies, catalog)) {
            break;
        }
    }
    return chosen;
}

}  // namespace

ValidationResult validate_state_sampler_config(
    const StateSamplerConfig& config, const std::uint32_t max_game_plies) {
    const auto invalid = [](std::string message) {
        return ValidationResult{false, std::move(message)};
    };
    if (max_game_plies == 0) return invalid("max_game_plies must be positive");
    if (config.max_start_ply >= max_game_plies) {
        return invalid("max_start_ply must be below max_game_plies");
    }
    if (!std::isfinite(config.max_uniform_mix) || config.max_uniform_mix < 0.0
        || config.max_uniform_mix > 1.0) {
        return invalid("max_uniform_mix must be within [0, 1]");
    }
    if (config.behaviors.empty()) return invalid("sampler behaviors are empty");
    for (const SamplerBehavior& behavior : config.behaviors) {
        if (behavior.weight == 0) return invalid("sampler behavior weight must be positive");
        if (ValidationResult result = validate_rule_policy(behavior.policy); !result) {
            result.message = "sampler behavior " + result.message;
            return result;
        }
    }
    if (config.strata.empty()) return invalid("sampler strata are empty");
    for (const SamplerStratum& stratum : config.strata) {
        if (stratum.weight == 0) return invalid("sampler stratum weight must be positive");
        if (stratum.min_leader_prestige > stratum.max_leader_prestige
            || stratum.min_candidate_count > stratum.max_candidate_count
            || stratum.min_candidate_count == 0) {
            return invalid("sampler stratum bounds are invalid");
        }
    }
    return ValidationResult{true, {}};
}

SampledStates sample_reachable_states(
    const Catalog& catalog,
    const std::uint32_t max_game_plies,
    const std::uint64_t sampling_root,
    const StateSamplerConfig& config,
    const std::vector<EpisodeStart>& window_starts,
    const std::uint64_t window_begin,
    const std::uint16_t parallel_workers) {
    if (const ValidationResult result = validate_state_sampler_config(config, max_game_plies);
        !result) {
        throw std::invalid_argument(result.message);
    }
    if (parallel_workers == 0) {
        throw std::invalid_argument("sampler parallel_workers must be positive");
    }
    if (window_starts.size() > std::numeric_limits<std::uint64_t>::max() - window_begin) {
        throw std::invalid_argument("sampler trajectory window overflows uint64");
    }
    const std::vector<double> behavior_weights = draw_weights(config.behaviors);
    const std::vector<double> stratum_weights = draw_weights(config.strata);
    const std::size_t worker_count = std::max<std::size_t>(
        1, std::min<std::size_t>(parallel_workers, window_starts.size()));
    std::vector<SampledStates> batches(worker_count);
    internal::run_index_partitions(
        window_starts.size(),
        parallel_workers,
        [&](const std::size_t worker, const std::size_t begin, const std::size_t end) {
            SampledStates& batch = batches[worker];
            batch.stratum_attempts.assign(config.strata.size(), 0);
            for (std::size_t index = begin; index < end; ++index) {
                std::uint32_t stratum = 0;
                std::optional<SampledState> sampled = sample_trajectory(
                    catalog, max_game_plies, sampling_root, config,
                    behavior_weights, stratum_weights,
                    window_begin + index, window_starts[index], stratum);
                ++batch.stratum_attempts[stratum];
                if (sampled) batch.states.push_back(std::move(*sampled));
            }
        });

    SampledStates output;
    output.stratum_attempts.assign(config.strata.size(), 0);
    for (SampledStates& batch : batches) {
        for (std::size_t stratum = 0; stratum < batch.stratum_attempts.size(); ++stratum) {
            output.stratum_attempts[stratum] += batch.stratum_attempts[stratum];
        }
        std::move(batch.states.begin(), batch.states.end(), std::back_inserter(output.states));
    }
    return output;
}

}  // namespace cppsml
