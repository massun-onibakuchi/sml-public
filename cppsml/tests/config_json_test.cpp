#include "cppsml/actor/actor.hpp"
#include "cppsml/common/contracts.hpp"
#include "cppsml/episode/self_play.hpp"
#include "cppsml/search/search.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

namespace {

using splendor::Json;

constexpr const char* kPuct = R"({"contract":"sml-puct-v12","simulation_budget":64,"c_puct":0.75,
  "prior_temperature":1,"prior_opening":{"before_game_ply":8,"temperature":1.5},"fpu_reduction":0,
  "root_noise":{"alpha":0.3,"epsilon":0.25},"move_selection":{"temperature":1,"opening":{"turns":4,"temperature":0.5}},
  "reuse_tree":true,"cleanup":{"minimum_visits":2,"additional_simulations":16},"model_simulations":1,
  "proof":{"horizon_turns":2,"root_node_budget":1000,"entry_node_budget":100}})";

// Integral doubles stay doubles; an absent prior opening is null.
TEST(ConfigJson, SearchConfigurationsRoundTripThroughTheirCanonicalForm) {
    const cppsml::SearchConfig puct = cppsml::parse_search_config(Json::parse(kPuct));
    EXPECT_TRUE(cppsml::validate_search_config(puct).valid);
    const Json canonical = cppsml::search_config_json(puct);
    EXPECT_EQ(cppsml::parse_search_config(canonical), puct);
    EXPECT_EQ(canonical.at("prior_temperature").dump(), "1.0");
    EXPECT_EQ(canonical.at("simulation_budget").dump(), "64");

    Json bare = Json::parse(kPuct);
    Json::Object& members = bare.as_object("search");
    std::erase_if(members, [](const auto& member) { return member.first == "prior_opening"; });
    EXPECT_TRUE(cppsml::search_config_json(cppsml::parse_search_config(bare)).at("prior_opening").is_null());

    EXPECT_EQ(canonical.find("world_leaves"), nullptr);
    members.emplace_back("world_leaves", Json("own"));
    const cppsml::SearchConfig valued = cppsml::parse_search_config(bare);
    EXPECT_EQ(std::get<cppsml::PuctSearchConfig>(valued).world_leaves, cppsml::WorldLeaves::Own);
    EXPECT_EQ(cppsml::search_config_json(valued).at("world_leaves").dump(), R"("own")");
    members.back().second = Json("own_known");
    const cppsml::SearchConfig known = cppsml::parse_search_config(bare);
    EXPECT_EQ(std::get<cppsml::PuctSearchConfig>(known).world_leaves, cppsml::WorldLeaves::OwnKnown);
    EXPECT_EQ(cppsml::search_config_json(known).at("world_leaves").dump(), R"("own_known")");
    members.back().second = Json("public");
    EXPECT_THROW(static_cast<void>(cppsml::parse_search_config(bare)), std::invalid_argument);

    // Banded world-leaf calibration and multi-card belief round-trip canonically.
    Json banded = Json::parse(kPuct);
    banded.as_object("search").emplace_back("world_leaves", Json("own"));
    banded.as_object("search").emplace_back(
        "world_leaf_calibration",
        Json(Json::Object{{"scale", Json(1.03)}, {"bias", Json(-0.09)},
                          {"two_plus_bias", Json(-0.11)}, {"progress_bias", Json(-0.05)}}));
    const cppsml::SearchConfig cal_cfg = cppsml::parse_search_config(banded);
    EXPECT_TRUE(cppsml::validate_search_config(cal_cfg).valid);
    EXPECT_EQ(cppsml::parse_search_config(cppsml::search_config_json(cal_cfg)), cal_cfg);
    EXPECT_EQ(cppsml::search_config_json(cal_cfg).at("world_leaf_calibration").at("two_plus_bias").dump(), "-0.11");

    const auto belief1 = cppsml::parse_search_belief(Json::parse(R"({"temperature":1.0,"floor":0.01})"));
    ASSERT_TRUE(belief1);
    EXPECT_EQ(belief1->max_concealed, 1U);
    EXPECT_EQ(cppsml::search_belief_json(belief1).find("max_concealed"), nullptr);
    const auto belief3 = cppsml::parse_search_belief(
        Json::parse(R"({"temperature":1.0,"floor":0.01,"max_concealed":3})"));
    ASSERT_TRUE(belief3);
    EXPECT_EQ(belief3->max_concealed, 3U);
    EXPECT_EQ(cppsml::parse_search_belief(cppsml::search_belief_json(belief3)), belief3);
    EXPECT_THROW(static_cast<void>(cppsml::parse_search_belief(
                     Json::parse(R"({"temperature":1.0,"floor":0.01,"max_concealed":4})"))),
                 std::invalid_argument);

    const Json gumbel = Json::parse(R"({"contract":"sml-gumbel-alphazero-v8","simulation_budget":32,
      "max_considered_candidates":16,"improvement_scale":1,"reuse_tree":false,"model_simulations":0,"proof":null})");
    EXPECT_EQ(cppsml::search_config_json(cppsml::parse_search_config(gumbel)).dump(),
              R"({"contract":"sml-gumbel-alphazero-v8","simulation_budget":32,"max_considered_candidates":16,)"
              R"("improvement_scale":1.0,"reuse_tree":false,"model_simulations":0,"proof":null})");
}

TEST(ConfigJson, SearchShapesAreClosedAndTyped) {
    const auto rejects = [](const std::string& from, const std::string& to) {
        std::string text = kPuct;
        text.replace(text.find(from), from.size(), to);
        EXPECT_THROW(static_cast<void>(cppsml::parse_search_config(Json::parse(text))), std::invalid_argument)
            << to;
    };
    rejects(R"("simulation_budget":64)", R"("simulation_budget":64.0)");
    rejects(R"("simulation_budget":64)", R"("simulation_budget":4294967296)");
    rejects(R"("reuse_tree":true)", R"("reuse_tree":1)");
    rejects(R"("c_puct":0.75)", R"("c_puct":true)");
    rejects(R"("model_simulations":1)", R"("model_simulations":1,"extra":0)");
    rejects(R"("alpha":0.3,)", "");
    rejects("sml-puct-v12", "sml-puct-v0");
    EXPECT_THROW(static_cast<void>(cppsml::parse_search_config(Json::parse("[]"))), std::invalid_argument);
}

TEST(ConfigJson, PlayoutCapsAndActorSourcesParseTheirResolvedForms) {
    const Json cap = Json::parse(
        R"({"full_search_probability":0.25,"fast_search":{"simulation_budget":8,"model_simulations":0,)"
        R"("cleanup":{"minimum_visits":1,"additional_simulations":4}}})");
    const auto parsed = cppsml::parse_playout_cap(cap);
    ASSERT_TRUE(parsed);
    EXPECT_EQ(parsed->simulation_budget, 8U);
    EXPECT_EQ(cppsml::playout_cap_json(parsed), cap);
    EXPECT_FALSE(cppsml::parse_playout_cap(Json()));

    const cppsml::ActorSource nnue = cppsml::parse_actor_source(
        Json::parse(R"({"family":"nnue","value":"v.nnue","policy":"p.nnue","identity":"abc"})"));
    EXPECT_EQ(nnue, (cppsml::ActorSource{cppsml::NnueActorFiles{"v.nnue", "p.nnue"}, "abc"}));
    EXPECT_THROW(static_cast<void>(cppsml::parse_actor_source(
                     Json::parse(R"({"family":"eat","graph":"g","law":"other","identity":"abc"})"))),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(cppsml::parse_actor_source(
                     Json::parse(R"({"family":"nnue","value":"v","policy":"p","identity":"a","x":1})"))),
                 std::invalid_argument);
}

}  // namespace
