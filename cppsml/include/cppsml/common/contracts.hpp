#pragma once

#include "splendor/contracts.hpp"
#include "cppsml/common/game.hpp"

namespace cppsml {

// The names this repository's artifacts record for the game they were produced under, each
// bound to the engine contract it denotes: an engine that changes one needs a new name here.
inline constexpr std::string_view kGameContract = "sml-game-2p-blind-v1";
static_assert(splendor::game_contract(kPlayerCount) == "splendor-game-2p-v1");
inline constexpr std::string_view kStagedActionContract = "sml-staged-action-v3";
static_assert(splendor::kStagedActionContract == "splendor-staged-action-v1");
// The catalog in cppsml/data: the standard cards under this repository's own name.
inline constexpr std::string_view kCatalogContract = "sml-standard-catalog-v1";
inline constexpr std::string_view kCatalogPayloadSha256 =
    "9f3682c637b2d765494140620ca0bfb1ba44440460b054f7b96b9922efc5b078";
// Every seed this repository published derives under this tag.
inline constexpr std::string_view kSeedContract = "sml-native-seed-derivation-v1";
static_assert(
    splendor::kSeedContract == kSeedContract,
    "build splendor-game with SPLENDOR_GAME_SEED_NAMESPACE=sml-native-seed-derivation-v1");

inline constexpr std::string_view kEatFeatureContract = "sml-eat-semantic-v5";
inline constexpr std::string_view kEatModelContract = "sml-eat-policy-value-v6";
inline constexpr std::string_view kEatOnnxInterfaceContract = "sml-eat-onnx-interface-v4";
inline constexpr std::string_view kPuctContract = "sml-puct-v12";
inline constexpr std::string_view kGumbelContract = "sml-gumbel-alphazero-v8";
// A model's raw and searched policies over any published actor (arena players).
inline constexpr std::string_view kRawPolicyContract = "sml-pv-raw-policy-v7";
inline constexpr std::string_view kSearchPolicyContract = "sml-pv-search-policy-v3";
inline constexpr std::string_view kRandomPolicyContract = "sml-uniform-random-policy-v2";
inline constexpr std::string_view kTeacherPolicyContract =
    "teacher-engine-builder-topk-minimax-v2";
inline constexpr std::string_view kPointRushPolicyContract = "sml-point-rush-policy-v2";
inline constexpr std::string_view kReserveAnchorPolicyContract = "sml-reserve-anchor-policy-v2";
inline constexpr std::string_view kOpponentDenialPolicyContract = "sml-opponent-denial-policy-v2";

}  // namespace cppsml
