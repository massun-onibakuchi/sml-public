#include "sml-splendorust/match.rs.h"
#include "cppsml/actor/actor.hpp"
#include "cppsml/inference/onnx.hpp"
#include "cppsml/search/search.hpp"
#include "splendor/json.hpp"

#include <algorithm>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace {
using namespace cppsml;
using splendor::Json;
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
    if (c.is_cleanup()) {
        out.kind = duel::Kind::Cleanup;
        out.returned = c.returned();
        if (const auto slot = c.noble_slot()) out.noble = state.noble_ids[*slot].value();
        return out;
    }
    const auto p = c.primary();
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
    // Positive `budget`: root and model simulations per decision, no tree reuse or clock. Zero
    // searches until deadline.
    SmlPlayer(const char* catalog, const ActorSource& actor, const ActorRuntime& runtime, unsigned batch, unsigned cap,
              bool greedy, const Json& tactics, std::uint32_t budget)
        : cap_(cap), batch_(batch), budget_(budget), catalog_(Catalog::load(catalog)),
          evaluator_(open_actor(actor, catalog_, runtime).evaluator) {
        if (!greedy) {
            const std::uint32_t simulations = budget ? budget : 128;
            PuctSearchConfig config{.simulation_budget = simulations, .c_puct = 0.75, .reuse_tree = budget == 0,
                                    .model_simulations = simulations};
            if (!tactics.is_null()) {
                tactics.closed({"proof", "cleanup"}, "sml tactics");
                config.proof = parse_proof_config(tactics.at("proof"));
                config.cleanup = parse_cleanup_allocation(tactics.at("cleanup"));
            }
            search_ = std::make_unique<SearchSession>(config, evaluator_, cap, catalog_, batch);
        }
    }

    duel::Choice choose(const duel::Board& b, double end, bool warm) override {
        const auto d = decision_of(b, catalog_);
        const auto choices = decision_choices(d, cap_, catalog_);
        const auto view = observe_actor(d);
        // Skip expired CLEANUP search: root proof and readiness work would still run.
        const bool expired = !warm && search_ && !budget_ && b.cleanup && duel::now_ms() >= end;
        if (warm || !search_ || expired) {
            const SearchEvaluationInput input{view, choices, EvaluationNeed::Policy};
            const auto evaluations = warm && search_ && batch_ > 1
                ? evaluator_->evaluate(std::vector<SearchEvaluationInput>(batch_, input))
                : evaluator_->evaluate({&input, 1});
            const auto& logits = evaluations.front().policy_logits;
            auto result = encode(choices.at(std::ranges::max_element(logits) - logits.begin()), d.state);
            result.expired = expired;
            return result;
        }
        if (choices.size() == 1) return encode(choices.front(), d.state);
        Deadline limit(end);
        const auto seed = 2ULL * b.ply + b.cleanup;
        const auto report = budget_ ? search_->run(view, seed, b.ply)
            : search_->run_open_ended(view, seed, b.ply, SearchStop{}, std::numeric_limits<std::uint32_t>::max(), &limit);
        auto result = encode(report.selected_choice, d.state);
        result.simulations = report.completed_simulations;
        result.model_simulations = report.model_simulations;
        return result;
    }
private:
    std::uint32_t cap_, batch_, budget_;
    Catalog catalog_;
    std::shared_ptr<SearchEvaluator> evaluator_;
    std::unique_ptr<SearchSession> search_;
};
} // namespace

int main(int argc, char** argv) try {
    if (argc != 8) throw std::invalid_argument("expected catalog graphs-json actor-json ort-library settings-json seed seat");
    const auto settings = Json::parse(argv[5]);
    settings.closed({"mode", "turn_ms", "cap", "leaf_batch", "sml_tactics", "sml_threads", "sml_reserve_ms",
                     "sml_budget", "sr_iterations", "sr_threads", "sr_reserve_ms"}, "match settings");
    const std::string mode = settings.at("mode").as_string("mode");
    if (mode != "search" && mode != "greedy") throw std::invalid_argument("expected search or greedy");
    const auto actor = parse_actor_source(Json::parse(argv[3]));
    const auto provider = onnx_execution_info(argv[4]).resolved_provider;
    duel::Conditions conditions;
    conditions.setup = Json::parse(argv[6]).as_uint("seed");
    conditions.sml_seat = Json::parse(argv[7]).as_uint("seat", 1);
    conditions.turn_ms = settings.at("turn_ms").as_uint("turn ms", 32, true);
    conditions.cap = settings.at("cap").as_uint("cap", 32, true);
    conditions.greedy = mode == "greedy";
    conditions.leaf_batch = settings.at("leaf_batch").as_uint("leaf batch", 32, true);
    conditions.actor_id = actor.identity;
    conditions.sml_provider = std::holds_alternative<EatOnnxActorFiles>(actor.files) ? provider : "NNUE";
    conditions.sml_threads = settings.at("sml_threads").as_uint("sml threads", 32, true);
    conditions.sml_budget = settings.at("sml_budget").as_uint("sml budget", 32);
    conditions.sr_cuda = provider != "CPUExecutionProvider";
    conditions.sr_iterations = settings.at("sr_iterations").as_uint("SplendoRust iterations", 32, true);
    conditions.sr_threads = settings.at("sr_threads").as_uint("SplendoRust threads", 32, true);
    conditions.sml_reserve_ms = static_cast<double>(settings.at("sml_reserve_ms").as_uint("sml reserve ms", 32));
    conditions.sr_reserve_ms = static_cast<double>(settings.at("sr_reserve_ms").as_uint("SplendoRust reserve ms", 32));
    const auto& tactics = settings.at("sml_tactics");
    conditions.sml_tactics = tactics.dump();
    // Per evaluation, ONNX Runtime (CPU) or feature extraction (CUDA) may use `sml_threads`
    // threads.
    const ActorRuntime runtime{argv[4], conditions.sml_threads, conditions.sml_threads};
    SmlPlayer player(argv[1], actor, runtime,
                     conditions.leaf_batch, conditions.cap,
                     conditions.greedy, tactics, conditions.sml_budget);
    const auto result = duel::game(player, argv[1], argv[2], argv[4], conditions);
    std::cout << std::string(result) << '\n';
} catch (const std::exception& e) {
    std::cerr << "match: " << e.what() << '\n';
    return 1;
}
