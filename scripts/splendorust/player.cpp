#include "sml-splendorust/match.rs.h"
#include "cppsml/actor/actor.hpp"
#include "cppsml/inference/onnx.hpp"
#include "cppsml/search/search.hpp"
#include "splendor/play/json.hpp"

#include <algorithm>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace {
using namespace cppsml;
using splendor::play::Json;
constexpr std::uint8_t absent = 255;

Decision decision_of(const duel::Board& b, const Catalog& catalog) {
    Decision d;
    d.phase = b.cleanup ? DecisionPhase::Cleanup : DecisionPhase::Main;
    auto& s = d.state;
    s.player_count = 2;
    s.game_ply = b.ply;
    s.current_player = b.actor;
    s.endgame_triggered = b.final_round;
    if (b.final_round) s.endgame_trigger_player = 0; // two seats, seat 0 opens every deal
    s.bank_tokens = b.bank;
    for (std::size_t i = 0; i < b.unknown.size(); ++i) if (b.unknown[i]) s.unknown_card_ids.insert(i);
    for (std::size_t i = 0; i < b.market.size(); ++i) if (b.market[i] != absent) s.market_card_ids[i] = b.market[i];
    for (std::size_t i = 0; i < b.nobles.size(); ++i) if (b.nobles[i] != absent) s.noble_ids[i] = b.nobles[i];
    for (std::size_t seat = 0; seat < b.seats.size(); ++seat) {
        const auto& source = b.seats[seat];
        auto& p = s.players[seat];
        p.tokens = source.tokens;
        p.bonuses = source.bonuses;
        p.purchased_cards = std::accumulate(p.bonuses.begin(), p.bonuses.end(), 0);
        p.prestige = source.score;
        p.noble_count = source.noble_count;
        for (std::size_t j = 0; j < source.tier.size(); ++j) {
            if (!source.tier[j]) continue;
            splendor::Reserve r{source.tier[j], std::nullopt, source.concealed[j]};
            if (source.card[j] != absent) r.card_id = source.card[j];
            p.reserves[j] = r;
        }
    }
    if (!splendor::observed_by(s, b.actor) || !std::ranges::equal(tier_counts(s, catalog).deck, b.deck)) {
        throw std::runtime_error("observation disagrees on concealed reserves or remaining deck sizes");
    }
    return d;
}

duel::Choice encode(const TurnChoice& c, const State& state) {
    duel::Choice out{};
    out.noble = absent;
    if (c.phase == DecisionPhase::Cleanup) {
        out.kind = duel::Kind::Cleanup;
        out.returned = c.returned;
        if (c.noble_slot) out.noble = state.noble_ids[*c.noble_slot].value();
        return out;
    }
    const auto& p = c.primary;
    switch (p.family) {
        case PrimaryFamily::Take: out.kind = duel::Kind::Take; out.delta = p.token_delta; break;
        case PrimaryFamily::ReserveBlind: out.kind = duel::Kind::ReserveDeck; out.slot = *p.source_tier - 1; break;
        case PrimaryFamily::BuyReserved: out.kind = duel::Kind::BuyReserve; out.slot = *p.reserve_slot; break;
        case PrimaryFamily::BuyVisible:
        case PrimaryFamily::ReserveVisible:
            out.kind = p.family == PrimaryFamily::BuyVisible ? duel::Kind::BuyMarket : duel::Kind::ReserveMarket;
            out.slot = (*p.source_tier - 1) * splendor::kMarketSlotsPerTier + *p.source_slot;
            break;
        case PrimaryFamily::PassForced: throw std::logic_error("blocked games have no decision in SplendoRust");
    }
    std::copy_n(p.payment.begin(), out.payment.size(), out.payment.begin());
    return out;
}

class Deadline final : public SearchLimit {
public:
    explicit Deadline(double end) : end_(end) {}
    bool due(const SearchProgress& progress) override { return progress.resolved || duel::now_ms() >= end_; }
    void closed(const SearchProgress&) override {}
private:
    double end_;
};

class SmlPlayer final : public duel::Player {
public:
    SmlPlayer(const char* catalog, const ActorSource& actor, const char* ort, unsigned batch, unsigned cap, bool greedy, const Json& tactics)
        : cap_(cap), batch_(batch), catalog_(Catalog::load(catalog)), evaluator_(open_actor(actor, catalog_, {ort}).evaluator) {
        if (!greedy) {
            PuctSearchConfig config{.simulation_budget = 128, .c_puct = 0.75, .reuse_tree = true, .model_simulations = 128};
            if (!tactics.is_null()) {
                const auto count = [](const Json& j, const char* k) {
                    return static_cast<std::uint32_t>(j.at(k).as_uint(k, 32));
                };
                const auto& p = tactics.at("proof");
                config.proof = SearchProofConfig{count(p, "horizon_turns"), count(p, "root_node_budget"), count(p, "entry_node_budget")};
                const auto& c = tactics.at("cleanup");
                config.cleanup = PuctCleanupAllocation{count(c, "minimum_visits"), count(c, "additional_simulations")};
            }
            search_ = std::make_unique<SearchSession>(config, evaluator_, cap, catalog_, batch);
        }
    }

    duel::Choice choose(const duel::Board& b, double end, bool warm) override {
        const auto d = decision_of(b, catalog_);
        const auto choices = decision_choices(d, cap_, catalog_);
        const auto view = observe_actor(d);
        if (warm || !search_) {
            const SearchEvaluationInput input{view, choices, EvaluationNeed::Policy};
            const auto evaluations = warm && search_ && batch_ > 1
                ? evaluator_->evaluate(std::vector<SearchEvaluationInput>(batch_, input))
                : evaluator_->evaluate({&input, 1});
            const auto& logits = evaluations.front().policy_logits;
            return encode(choices.at(std::ranges::max_element(logits) - logits.begin()), d.state);
        }
        if (choices.size() == 1) return encode(choices.front(), d.state);
        Deadline limit(end);
        const auto report = search_->run_open_ended(view, 2ULL * b.ply + b.cleanup, b.ply,
            SearchStop{}, std::numeric_limits<std::uint32_t>::max(), &limit);
        auto result = encode(report.selected_choice, d.state);
        result.simulations = report.completed_simulations;
        return result;
    }
private:
    std::uint32_t cap_, batch_;
    Catalog catalog_;
    std::shared_ptr<SearchEvaluator> evaluator_;
    std::unique_ptr<SearchSession> search_;
};

ActorSource source(const Json& j) {
    const auto str = [&](const char* key) { return j.at(key).as_string(key); };
    if (str("family") == "eat") return {EatOnnxActorFiles{str("graph"), policy_law_named(str("law"))}, str("identity")};
    if (str("family") == "nnue") return {NnueActorFiles{str("value"), str("policy")}, str("identity")};
    throw std::invalid_argument("unknown actor family");
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 12) throw std::invalid_argument("expected catalog graph actor-json ort-library batch cap seed seat turn-ms mode tactics-json");
    const std::string mode = argv[10];
    if (mode != "search" && mode != "greedy") throw std::invalid_argument("expected search or greedy");
    const auto batch = Json::parse(argv[5]).as_uint("leaf batch", 32, true);
    const auto cap = Json::parse(argv[6]).as_uint("cap", 32, true);
    const auto actor = source(Json::parse(argv[3]));
    const auto provider = onnx_execution_info(argv[4]).resolved_provider;
    duel::Conditions conditions;
    conditions.setup = Json::parse(argv[7]).as_uint("seed");
    conditions.sml_seat = Json::parse(argv[8]).as_uint("seat", 1);
    conditions.turn_ms = Json::parse(argv[9]).as_uint("turn ms", 32, true);
    conditions.cap = cap;
    conditions.greedy = mode == "greedy";
    conditions.leaf_batch = batch;
    conditions.actor_id = actor.identity;
    conditions.sml_provider = actor_uses_onnx_runtime(actor) ? provider : "NNUE";
    conditions.sr_cuda = provider != "CPUExecutionProvider";
    const auto tactics = Json::parse(argv[11]);
    conditions.sml_tactics = tactics.dump();
    SmlPlayer player(argv[1], actor, argv[4], batch, cap, conditions.greedy, tactics);
    const auto result = duel::game(player, argv[1], argv[2], argv[4], conditions);
    std::cout << std::string(result) << '\n';
} catch (const std::exception& e) {
    std::cerr << "match: " << e.what() << '\n';
    return 1;
}
