#include "cppsml/bindings/arena.hpp"

#include "cppsml/arrow/states.hpp"
#include "splendor/detail/episode.hpp"
#include "cppsml/policy/action_law.hpp"
#include "cppsml/episode/start.hpp"
#include "cppsml/common/game.hpp"
#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace cppsml::bindings {

ArenaEntrant make_rule_arena_entrant(const RulePolicy& policy) {
    return ArenaEntrant{policy};
}

ArenaEntrant make_model_raw_arena_entrant(
    const ActorSource& actor,
    const std::string& selection,
    const double exploration_floor,
    const bool has_null_share,
    const double null_share,
    const bool has_proof,
    const SearchProofConfig& proof) {
    RawSelection decoded;
    if (selection == "greedy") {
        decoded = RawSelection::Greedy;
    } else if (selection == "stage_greedy") {
        decoded = RawSelection::StageGreedy;
    } else if (selection == "sampled") {
        decoded = RawSelection::Sampled;
    } else {
        throw std::invalid_argument("unknown raw selection: " + selection);
    }
    ModelRawArenaPlayer player{actor, decoded, exploration_floor};
    if (has_null_share) player.exploration_reference.null_share = null_share;
    if (has_proof) player.proof = proof;
    return ArenaEntrant{std::move(player)};
}

ArenaEntrant make_model_search_arena_entrant(const ActorSource& actor, const SearchConfig& search) {
    return ArenaEntrant{ModelSearchArenaPlayer{actor, search}};
}

ValidationResult validate_entrant(const ArenaEntrant& entrant) {
    return validate_arena_player(entrant.player);
}

ValidationResult validate_clocked_entrant(const ArenaEntrant& entrant) {
    return validate_clocked_arena_player(entrant.player);
}

std::vector<std::vector<ArenaStartResult>> run_arenas(
    const std::string& catalog_path,
    const std::uint32_t max_game_plies,
    const std::string& runtime_library_path,
    const std::vector<ArenaMatchupRequest>& matchups,
    const std::uint16_t concurrent_games,
    const std::uint16_t parallel_workers) {
    const Catalog catalog = Catalog::load(catalog_path);
    std::vector<ArenaMatchup> resolved;
    resolved.reserve(matchups.size());
    for (const ArenaMatchupRequest& request : matchups) {
        if (request.start_count == 0) throw std::invalid_argument("arena start_count is invalid");
        resolved.push_back(ArenaMatchup{
            request.entrants,
            request.arena_root,
            request.selected_state_stream
                ? arrow::decode_selected_start_states(
                      request.selected_state_stream,
                      selected_start_coordinates(
                          request.arena_root, "arena-start", 0, request.start_count,
                          request.state_count))
                : internal::initial_setup_starts(
                      catalog, max_game_plies, request.arena_root, 0, request.start_count),
            request.privileged,
            request.clock,
        });
    }
    return run_arenas_from_starts(
        catalog, max_game_plies, runtime_library_path, resolved, concurrent_games,
        parallel_workers);
}

std::vector<std::string> arena_work_fields() {
    return {
        "turns", "main_decisions", "cleanup_decisions", "simulations", "evaluations",
        "evaluator_calls", "blind_reservations", "null_takes", "clock_ms", "settled_stops",
        "resolved_stops", "limit_stops", "extensions"};
}

ArenaGameCounts count_arena_games(const std::vector<ArenaStartResult>& starts) {
    ArenaGameCounts counts;
    for (const ArenaStartResult& start : starts) {
        for (const ArenaGameResult& game : start.games) {
            counts.choices += game.choices.size();
            for (const std::string& key : game.choices) counts.key_bytes += key.size();
        }
    }
    return counts;
}

void write_arena_games(
    const std::vector<ArenaStartResult>& starts, const ArenaGameColumns& columns) {
    ArenaGameColumns out = columns;
    std::int64_t choices = 0;
    std::int64_t key_bytes = 0;
    *out.choice_offsets++ = 0;
    *out.key_offsets++ = 0;
    for (const ArenaStartResult& start : starts) {
        *out.start_coordinate++ = start.start_coordinate;
        for (const ArenaGameResult& game : start.games) {
            *out.episode_seed++ = game.episode_seed;
            *out.terminal_reason++ = static_cast<std::uint8_t>(game.terminal_reason);
            for (const ArenaResult result : game.results) {
                *out.result++ = static_cast<std::uint8_t>(result);
            }
            out.final_prestige = std::copy(
                game.final_prestige.begin(), game.final_prestige.end(), out.final_prestige);
            out.purchased_cards = std::copy(
                game.purchased_cards.begin(), game.purchased_cards.end(), out.purchased_cards);
            for (const ArenaPlayerWork& work : game.work) {
                *out.work++ = work.turns;
                *out.work++ = work.main_decisions;
                *out.work++ = work.cleanup_decisions;
                *out.work++ = work.simulations;
                *out.work++ = work.evaluations;
                *out.work++ = work.evaluator_calls;
                *out.work++ = work.blind_reservations;
                *out.work++ = work.null_takes;
                *out.work++ = work.clock_ms;
                *out.work++ = work.settled_stops;
                *out.work++ = work.resolved_stops;
                *out.work++ = work.limit_stops;
                *out.work++ = work.extensions;
            }
            for (std::size_t index = 0; index < game.choices.size(); ++index) {
                const std::string& key = game.choices[index];
                out.keys = std::copy(key.begin(), key.end(), out.keys);
                key_bytes += static_cast<std::int64_t>(key.size());
                *out.key_offsets++ = key_bytes;
                const std::optional<double>& log_probability =
                    game.choice_log_probabilities[index];
                *out.log_probability++ = log_probability.value_or(0.0);
                *out.has_log_probability++ = log_probability.has_value() ? 1 : 0;
            }
            choices += static_cast<std::int64_t>(game.choices.size());
            *out.choice_offsets++ = choices;
        }
    }
}

namespace {

template <typename Source, typename Target>
Target* append(const std::vector<Source>& source, Target* target) {
    return std::copy(source.begin(), source.end(), target);
}

}  // namespace

ArenaRowCounts count_arena_rows(const std::vector<std::vector<ArenaStartResult>>& matchups) {
    ArenaRowCounts counts;
    for (const std::vector<ArenaStartResult>& starts : matchups) {
        for (const ArenaStartResult& start : starts) {
            for (const ArenaGameResult& game : start.games) {
                for (const ArenaTrajectory& rows : game.trajectories) {
                    counts.decisions += rows.phase.size();
                    counts.candidates += rows.blind.size();
                }
            }
        }
    }
    return counts;
}

void write_arena_rows(
    std::vector<std::vector<ArenaStartResult>>& matchups, const ArenaRowColumns& columns) {
    ArenaRowColumns out = columns;
    std::int64_t candidates = 0;
    std::int64_t game = 0;
    *out.candidate_offsets++ = 0;
    for (std::vector<ArenaStartResult>& starts : matchups) {
        for (ArenaStartResult& start : starts) {
            for (ArenaGameResult& played : start.games) {
                for (ArenaTrajectory& rows : played.trajectories) {
                    const std::size_t decisions = rows.phase.size();
                    if (out.privileged_entity_tokens
                        && rows.privileged_entity_masks.size() != rows.entity_masks.size()) {
                        throw std::invalid_argument("the arena recorded no privileged view");
                    }
                    out.game = std::fill_n(out.game, decisions, game);
                    out.seat = std::fill_n(out.seat, decisions, rows.seat);
                    out.reward = std::fill_n(out.reward, decisions, rows.reward);
                    out.phase = append(rows.phase, out.phase);
                    out.turn = append(rows.turn, out.turn);
                    out.chosen = append(rows.chosen, out.chosen);
                    out.behavior_log_probability =
                        append(rows.behavior_log_probability, out.behavior_log_probability);
                    out.entity_tokens = append(rows.entity_tokens, out.entity_tokens);
                    out.entity_masks = append(rows.entity_masks, out.entity_masks);
                    out.unknown_cards = append(rows.unknown_cards, out.unknown_cards);
                    out.decision_context = append(rows.decision_context, out.decision_context);
                    out.leader_prestige = append(rows.leader_prestige, out.leader_prestige);
                    out.bonuses = append(rows.bonuses, out.bonuses);
                    if (out.privileged_entity_tokens) {
                        out.privileged_entity_tokens =
                            append(rows.privileged_entity_tokens, out.privileged_entity_tokens);
                        out.privileged_entity_masks =
                            append(rows.privileged_entity_masks, out.privileged_entity_masks);
                        out.privileged_unknown_cards =
                            append(rows.privileged_unknown_cards, out.privileged_unknown_cards);
                    }
                    for (const std::uint32_t count : rows.candidate_count) {
                        candidates += count;
                        *out.candidate_offsets++ = candidates;
                    }
                    out.candidate_action_tokens =
                        append(rows.candidate_action_tokens, out.candidate_action_tokens);
                    out.entity_reference_indices =
                        append(rows.entity_reference_indices, out.entity_reference_indices);
                    out.eligible_nobles = append(rows.eligible_nobles, out.eligible_nobles);
                    out.blind = append(rows.blind, out.blind);
                    out.finishing = append(rows.finishing, out.finishing);
                    out.tree_family = append(rows.tree_family, out.tree_family);
                    out.tree_intent = append(rows.tree_intent, out.tree_intent);
                    out.null_take = append(rows.null_take, out.null_take);
                    rows = ArenaTrajectory{};  // copied: release its storage
                }
                ++game;
            }
        }
    }
}

void write_stage_reference(
    const std::size_t decisions,
    const std::int64_t* candidate_offsets,
    const std::uint8_t* tree_family,
    const std::uint16_t* tree_intent,
    const std::uint8_t* null_take,
    const StageReference& reference,
    float* log_masses) {
    if (const ValidationResult valid = validate_stage_reference(reference); !valid) {
        throw std::invalid_argument(valid.message);
    }
    std::vector<ActionNode> nodes;
    std::vector<StageLogMass> masses;
    for (std::size_t decision = 0; decision < decisions; ++decision) {
        const std::int64_t first = candidate_offsets[decision];
        const std::int64_t last = candidate_offsets[decision + 1];
        if (first < 0 || last <= first) throw std::invalid_argument("candidate offsets are invalid");
        nodes.clear();
        for (std::int64_t candidate = first; candidate < last; ++candidate) {
            if (tree_family[candidate] >= kActionFamilyCount) {
                throw std::invalid_argument("unknown action family code");
            }
            nodes.push_back(ActionNode{
                static_cast<ActionFamily>(tree_family[candidate]), tree_intent[candidate],
                null_take[candidate] != 0});
        }
        masses.resize(nodes.size());
        stage_reference(nodes, reference, masses);
        for (const StageLogMass& mass : masses) {
            *log_masses++ = static_cast<float>(mass.family);
            *log_masses++ = static_cast<float>(mass.intent);
            *log_masses++ = static_cast<float>(mass.parameter);
        }
    }
}

}  // namespace cppsml::bindings
