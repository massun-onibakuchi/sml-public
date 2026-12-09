#include "cppsml/arrow/trajectory_targets.hpp"

#include "cppsml/eat/features.hpp"
#include "decision_internal.hpp"
#include "splendor/detail/episode.hpp"
#include "splendor/detail/turn.hpp"

#include <algorithm>
#include <limits>
#include <span>
#include <stdexcept>

namespace cppsml::arrow {
namespace {

std::string_view string_at(const ArrowArrayView* column, std::int64_t row) {
    const auto s = ArrowArrayViewGetStringUnsafe(column, row);
    return {s.data, static_cast<std::size_t>(s.size_bytes)};
}

std::int16_t played_index(const ArrowArrayView* lists, std::int64_t row, std::string_view selected) {
    const auto begin = ArrowArrayViewListChildOffset(lists, lists->offset + row);
    const auto end = ArrowArrayViewListChildOffset(lists, lists->offset + row + 1);
    for (auto i = begin; i < end; ++i) {
        if (string_at(lists->children[0], i) == selected) {
            if (i - begin > std::numeric_limits<std::int16_t>::max()) throw std::length_error("played index overflow");
            return static_cast<std::int16_t>(i - begin);
        }
    }
    throw std::invalid_argument("selected_action_key is absent from candidate_keys");
}

std::int8_t family_label(PrimaryFamily family) {
    switch (family) {
        case PrimaryFamily::BuyVisible: return 0;
        case PrimaryFamily::BuyReserved: return 1;
        case PrimaryFamily::ReserveVisible: return 2;
        case PrimaryFamily::ReserveBlind: return 3;
        case PrimaryFamily::Take: return 4;
        default: throw std::invalid_argument("unexpected family of a recorded MAIN choice");
    }
}

constexpr std::size_t kFamilyCount = 5;

using Standing = std::array<std::array<std::int16_t, 1 + kGemColorCount>, kPlayerCount>;
constexpr std::uint32_t kNever = std::numeric_limits<std::uint32_t>::max();
constexpr std::size_t kConcealedWidth = (kPlayerCount - 1) * kReserveSlotsPerPlayer;
constexpr std::size_t kSeatFutureWidth = kPlayerCount * 2 * (1 + kGemColorCount);

Standing standing(const State& state) {
    Standing out{};
    for (std::size_t seat = 0; seat < kPlayerCount; ++seat) {
        out[seat][0] = static_cast<std::int16_t>(state.players[seat].prestige);
        for (std::size_t c = 0; c < kGemColorCount; ++c) out[seat][1 + c] = state.players[seat].bonuses[c];
    }
    return out;
}

struct Row {
    EatTargetIds ids;
    std::array<int, kTokenColorCount> delta{};
    std::array<std::int16_t, kConcealedWidth> concealed;
    Standing now{};
    std::optional<std::uint16_t> market;
    std::array<float, kFamilyCount> family_mass{};
    std::array<float, kMarketSlotCount> market_mass{};
    std::uint32_t ply{};
    std::uint8_t actor{};
    std::int8_t family{-1};
    bool massed{};
};

// Fold backwards so a MAIN's target is the next seat's next recorded MAIN, not the next row or
// cleanup.
struct Game {
    std::vector<Row> rows;
    std::array<std::optional<std::uint8_t>, kCardCount> buyers{};
    std::array<std::optional<std::uint8_t>, kNobleCount> claimers{};
    // Standings at each ply start, plus at game end.
    std::array<std::uint32_t, kCardCount> buy_ply;
    std::array<std::uint32_t, kNobleCount> claim_ply;
    std::vector<Standing> timeline;
    Standing final{};
    std::uint32_t final_ply{};

    Decision world;
    detail::EpisodeSeeds seeds;
    std::vector<TurnChoice> choices;
    std::string played_key;
    bool ended{};

    Game(Decision initial, std::uint64_t seed, const Catalog& catalog)
        : world(std::move(initial)), seeds(seed) {
        if (world.state.game_ply != 0 || world.phase != DecisionPhase::Main || !omniscient(world.state)) {
            throw std::invalid_argument("trajectory targets require initial-setup games");
        }
        buy_ply.fill(kNever);
        claim_ply.fill(kNever);
        timeline.push_back(standing(world.state));
        detail::legal_choices(world, catalog, choices);
    }

    // Replay transitions: the source omits forced decisions.
    void play(const TurnChoice& choice, std::uint32_t plies, const Catalog& catalog) {
        const State before = world.state;
        const auto seat = before.current_player;
        ended = detail::play_choice(world, choice, seeds, plies, catalog).has_value();
        const State& after = world.state;
        if (after.players[seat].purchased_cards != before.players[seat].purchased_cards) {
            const auto bought = [&](const std::uint16_t card) {
                buyers.at(card) = seat;
                buy_ply.at(card) = before.game_ply;
            };
            for (std::size_t j = 0; j < kMarketSlotCount; ++j) {
                const auto card = before.market_card_ids[j];
                if (card && after.market_card_ids[j] != card) bought(*card);
            }
            for (std::size_t j = 0; j < kReserveSlotsPerPlayer; ++j) {
                const auto& reserve = before.players[seat].reserves[j];
                if (reserve && !after.players[seat].reserves[j]) bought(reserve->card_id.value());
            }
        }
        for (std::size_t i = 0; i < kVisibleNobleCount; ++i) {
            if (before.noble_ids[i] && !after.noble_ids[i]) {
                claimers.at(*before.noble_ids[i]) = seat;
                claim_ply.at(*before.noble_ids[i]) = before.game_ply;
            }
        }
        if (ended) {
            final = standing(after);
            final_ply = before.game_ply;
        } else if (after.game_ply != before.game_ply) {
            if (after.game_ply != timeline.size()) throw std::logic_error("a turn advances one ply");
            timeline.push_back(standing(after));
        }
    }

    void append(const Decision& recorded, std::string_view key, std::size_t played,
                std::span<const float> policy, std::uint32_t plies, const Catalog& catalog) {
        const PlayerView view = observe_actor(world);
        if (ended || view.decision() != recorded) {
            throw std::invalid_argument("trajectory departs from its recorded observation");
        }
        Row& row = rows.emplace_back();
        row.ids = eat_target_ids(view, catalog);
        row.actor = recorded.state.current_player;
        row.ply = recorded.state.game_ply;
        row.now = standing(world.state);
        row.concealed.fill(-1);
        for (std::size_t relative = 1; relative < kPlayerCount; ++relative) {
            const auto& reserves = world.state.players[(row.actor + relative) % kPlayerCount].reserves;
            const auto begin = row.concealed.begin() + (relative - 1) * kReserveSlotsPerPlayer;
            auto end = begin;
            for (const auto& reserve : reserves) {
                if (reserve && reserve->concealed) *end++ = static_cast<std::int16_t>(reserve->card_id.value());
            }
            std::sort(begin, end);
        }
        const auto tokens = recorded.state.players[row.actor].tokens;
        // Verify the located row against the replay rather than re-searching formatted keys.
        if (policy.size() != choices.size()) {
            throw std::invalid_argument("recorded candidates are not the legal choices in order");
        }
        const auto& chosen = choices.at(played);
        played_key.clear();
        detail::append_choice_key(played_key, chosen);
        if (played_key != key) {
            throw std::invalid_argument("recorded candidates are not the legal choices in order");
        }
        if (chosen.is_main()) {
            const PrimaryFamily chosen_family = chosen.family();
            row.family = family_label(chosen_family);
            if (chosen_family == PrimaryFamily::BuyVisible
                || chosen_family == PrimaryFamily::ReserveVisible) {
                row.market = chosen.target_card_id();
            }
            row.massed = true;
            for (std::size_t i = 0; i < choices.size(); ++i) {
                const PrimaryFamily other_family = choices[i].family();
                row.family_mass[static_cast<std::size_t>(family_label(other_family))] += policy[i];
                if (other_family != PrimaryFamily::BuyVisible
                    && other_family != PrimaryFamily::ReserveVisible) continue;
                const auto other_target = choices[i].target_card_id();
                for (std::size_t j = 0; j < kMarketSlotCount; ++j) {
                    if (row.ids[j] == other_target) row.market_mass[j] += policy[i];
                }
            }
        }
        // Read this turn's delta (including forced cleanup) before unrecorded turns are played.
        play(chosen, plies, catalog);
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            row.delta[i] = world.state.players[row.actor].tokens[i] - tokens[i];
        }
        if (row.family < 0 && rows.size() >= 2) {
            Row& main = rows[rows.size() - 2];
            if (main.ply == row.ply && main.family >= 0) {
                for (std::size_t i = 0; i < tokens.size(); ++i) main.delta[i] += row.delta[i];
            }
        }
        while (!ended) {
            detail::legal_choices(world, catalog, choices);
            if (choices.size() != 1) break;
            play(choices.front(), plies, catalog);
        }
    }

    void finish(bool natural, TrajectoryTargets& out) const {
        const auto base = out.opp_family.size();
        const auto end = base + rows.size();
        const std::size_t entities = EatTargetIds{}.size();
        out.opp_family.resize(end, -1);
        out.opp_tokens.resize(end * kTokenColorCount, std::numeric_limits<float>::quiet_NaN());
        out.opp_market.resize(end, 0);
        out.fate.resize(end * entities, -1);
        out.opp_row.resize(end, -1);
        out.opp_family_mass.resize(end * kFamilyCount, std::numeric_limits<float>::quiet_NaN());
        out.opp_market_mass.resize(end * kMarketSlotCount, 0.0F);
        out.fate_plies.resize(end * entities, kNoPly);
        out.concealed.resize(end * kConcealedWidth, -1);
        out.seat_future.resize(end * kSeatFutureWidth, 0);
        out.plies_left.resize(end, kNoPly);
        std::array<const Row*, kPlayerCount> next{};
        for (std::size_t i = rows.size(); i-- > 0;) {
            const Row& r = rows[i];
            const std::size_t t = base + i;
            if (r.family >= 0) {
                if (const Row* opp = next[(r.actor + 1) % kPlayerCount]; opp && opp->ply == r.ply + 1) {
                    out.opp_family[t] = opp->family;
                    out.opp_row[t] = static_cast<std::int32_t>(base + static_cast<std::size_t>(opp - rows.data()));
                    for (std::size_t k = 0; k < kTokenColorCount; ++k) out.opp_tokens[t * kTokenColorCount + k] = opp->delta[k] / 7.0F;
                    static_assert(kMarketSlotCount <= std::numeric_limits<std::uint16_t>::digits);
                    for (std::size_t j = 0; opp->market && j < kMarketSlotCount; ++j) {
                        if (r.ids[j] == *opp->market) out.opp_market[t] |= std::uint16_t{1} << j;
                    }
                    // Mass on cards this view does not show is dropped.
                    std::copy(opp->family_mass.begin(), opp->family_mass.end(),
                              out.opp_family_mass.begin() + static_cast<std::ptrdiff_t>(t * kFamilyCount));
                    for (std::size_t j = 0; j < kMarketSlotCount; ++j) {
                        if (r.ids[j] < 0) continue;
                        for (std::size_t k = 0; k < kMarketSlotCount; ++k) {
                            if (opp->ids[k] == r.ids[j]) out.opp_market_mass[t * kMarketSlotCount + j] = opp->market_mass[k];
                        }
                    }
                }
                next[r.actor] = &r;
            }
            std::copy(r.concealed.begin(), r.concealed.end(),
                      out.concealed.begin() + static_cast<std::ptrdiff_t>(t * kConcealedWidth));
            if (!natural) continue;
            for (std::size_t j = 0; j < entities; ++j) {
                if (r.ids[j] < 0) continue;
                const auto entity = kEatMarketRowBase + j;
                const bool noble = entity >= kEatNobleRowBase && entity < kEatReserveRowBase;
                const auto owner = noble ? claimers.at(r.ids[j]) : buyers.at(r.ids[j]);
                out.fate[t * entities + j] = owner ? 1 + (*owner + kPlayerCount - r.actor) % kPlayerCount : 0;
                if (owner) {
                    const std::uint32_t ply = noble ? claim_ply.at(r.ids[j]) : buy_ply.at(r.ids[j]);
                    out.fate_plies[t * entities + j] =
                        static_cast<std::uint8_t>(std::min<std::uint32_t>(ply - r.ply + 1, kNoPly - 1));
                }
            }
            out.plies_left[t] = static_cast<std::uint8_t>(std::min<std::uint32_t>(final_ply - r.ply, kNoPly - 1));
            const std::uint32_t ahead = r.ply + kTrajectoryHorizon;
            const Standing& later = ahead < timeline.size() ? timeline[ahead] : final;
            auto future = out.seat_future.begin() + static_cast<std::ptrdiff_t>(t * kSeatFutureWidth);
            for (std::size_t relative = 0; relative < kPlayerCount; ++relative) {
                const std::size_t seat = (r.actor + relative) % kPlayerCount;
                for (const Standing* at : {&later, &final}) {
                    for (std::size_t k = 0; k < r.now[seat].size(); ++k) {
                        *future++ = static_cast<std::int8_t>((*at)[seat][k] - r.now[seat][k]);
                    }
                }
            }
        }
    }
};

}  // namespace

TrajectoryTargets trajectory_targets_arrow(void* decisions, const std::string& catalog_path,
                                          std::uint32_t max_game_plies, std::span<const std::uint8_t> reasons,
                                          std::span<const std::uint64_t> seeds, std::span<const float> policy) {
    const auto episode_entry = [](const auto table, const std::uint64_t id) {
        if (id >= table.size()) throw std::out_of_range("decision outside the episode tables");
        return table[id];
    };
    const Catalog catalog = Catalog::load(catalog_path);
    arrow_internal::DecisionBatches batches(decisions);
    arrow_internal::SchemaGuard schema;
    arrow_internal::configure_self_play_decision_schema(&schema.value);
    const auto field = [&](int index) { return batches.field(*schema.value.children[index]); };
    const auto group = field(0), orientation = field(1), selected = field(5), candidates = field(14);
    std::size_t candidate = 0;
    std::optional<std::uint64_t> episode;
    std::optional<Game> game;
    TrajectoryTargets out;
    const auto finish = [&] {
        if (!episode) return;
        const bool natural = episode_entry(reasons, *episode)
            == static_cast<std::uint8_t>(TerminalReason::TargetScoreEqualTurns);
        if (natural && !game->ended) throw std::invalid_argument("recorded natural game is incomplete");
        game->finish(natural, out);
    };
    while (batches.next()) {
        for (std::size_t i = 0; i < batches.rows(); ++i) {
            const auto id = ArrowArrayViewGetUIntUnsafe(batches.column(group), i) * kPlayerCount
                + ArrowArrayViewGetUIntUnsafe(batches.column(orientation), i);
            const Decision decision = batches.decision(i, max_game_plies, catalog, "trajectory targets");
            if (episode != id) {
                if (episode && id < *episode) throw std::invalid_argument("decisions out of episode order");
                finish();
                episode = id;
                if (episode_entry(reasons, id) == 255) throw std::invalid_argument("decision without matching episode");
                game.emplace(decision, episode_entry(seeds, id), catalog);
            }
            const auto key = string_at(batches.column(selected), i);
            out.played.push_back(played_index(batches.column(candidates), i, key));
            const ArrowArrayView* lists = batches.column(candidates);
            const auto count = static_cast<std::size_t>(
                ArrowArrayViewListChildOffset(lists, lists->offset + static_cast<std::int64_t>(i) + 1)
                - ArrowArrayViewListChildOffset(lists, lists->offset + static_cast<std::int64_t>(i)));
            if (count > policy.size() - candidate) throw std::invalid_argument("policy is shorter than the candidates");
            game->append(decision, key, static_cast<std::size_t>(out.played.back()), policy.subspan(candidate, count),
                         max_game_plies, catalog);
            candidate += count;
        }
    }
    if (candidate != policy.size()) throw std::invalid_argument("policy is longer than the candidates");
    finish();
    return out;
}

}  // namespace cppsml::arrow
