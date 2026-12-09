#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace cppsml::arrow {

inline constexpr std::uint32_t kTrajectoryHorizon = 8;
// Never acquired, or no target-score end.
inline constexpr std::uint8_t kNoPly = 255;

// Per decision, table order. `E`: EAT market/noble/reserve rows; `S`: seats relative to actor.
struct TrajectoryTargets {
    // Played candidate; next seat's MAIN one ply later (`opp_row` -1 if none); each row's final
    // owner (-1 masked).
    std::vector<std::int16_t> played;
    std::vector<std::int8_t> opp_family, fate;
    std::vector<float> opp_tokens;
    std::vector<std::uint16_t> opp_market;
    std::vector<std::int32_t> opp_row;
    // Opponent MAIN policy mass per family (NaN masked) and per market row.
    std::vector<float> opp_family_mass, opp_market_mass;
    // 1: this turn.
    std::vector<std::uint8_t> fate_plies;
    // Other seats' concealed card ids, ascending, -1 padded.
    std::vector<std::int16_t> concealed;
    // Gains at horizon (clamped) and at end; `plies_left` after this turn (`kNoPly`/zero unless
    // target-score end).
    std::vector<std::int8_t> seat_future;
    std::vector<std::uint8_t> plies_left;
};

// `reasons` and `episode_seeds` indexed by group_id * kPlayerCount + orientation (reason 255: no
// episode); `policy` flat in table order.
TrajectoryTargets trajectory_targets_arrow(void* decisions, const std::string& catalog_path,
                                          std::uint32_t max_game_plies,
                                          std::span<const std::uint8_t> reasons,
                                          std::span<const std::uint64_t> episode_seeds,
                                          std::span<const float> policy);

}  // namespace cppsml::arrow
