// Browser bindings for the native match host (`splendor::play::Match`), the open-ended PUCT
// search that plays its agent seats, and their turn timer.
//
// Search yields native decision views. NNUE evaluates them inside this module; EAT packs
// the same pending decisions for asynchronous ONNX Runtime Web. The worker supplies time,
// yields for commands between rounds, and stores logs.

#include "search_heap.hpp"
#include "cppsml/play/turn.hpp"
#include "cppsml/common/contracts.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/eat/evaluation.hpp"
#include "cppsml/eat/graph.hpp"
#include "cppsml/nnue/actor.hpp"
#include "cppsml/search/turn_timer.hpp"
#include "splendor/play/match.hpp"
#include "splendor/play/render.hpp"

#include <emscripten/bind.h>
#include <emscripten/emscripten.h>
#include <emscripten/val.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using cppsml::TurnSearchDriver;
using emscripten::val;
using splendor::play::Json;

// Embedded at link time (`--embed-file`); every match and driver shares one catalog.
constexpr const char* kCatalogPath = "/catalog.json";

const splendor::Catalog& catalog() {
    static const splendor::Catalog loaded = splendor::Catalog::load(kCatalogPath);
    return loaded;
}

// A JavaScript copy of `values`, detached from wasm memory (which moves as it grows).
template <typename T>
val copied(const std::vector<T>& values) {
    return val(emscripten::typed_memory_view(values.size(), values.data())).call<val>("slice");
}

val dims(std::initializer_list<std::size_t> sizes) {
    val out = val::array();
    for (const std::size_t size : sizes) out.call<void>("push", static_cast<double>(size));
    return out;
}

val tensor(const char* type, val data, val shape) {
    val out = val::object();
    out.set("type", type);
    out.set("data", data);
    out.set("dims", shape);
    return out;
}

// One match between seats of any kind; the worker serializes every call. Times are the
// worker's `performance.now()` milliseconds.
class HostMatch {
public:
    static HostMatch* create(const std::string& host, const std::string& settings, const double unix_ms) {
        const splendor::play::MatchHost resolved = splendor::play::parse_host(Json::parse(host));
        return new HostMatch(std::make_unique<splendor::play::Match>(
            catalog(), resolved, splendor::play::parse_settings(Json::parse(settings), resolved),
            static_cast<std::uint64_t>(unix_ms)));
    }
    static HostMatch* restore(const std::string& host, const std::string& log, const double now_ms) {
        return new HostMatch(splendor::play::Match::restore(
            catalog(), splendor::play::parse_host(Json::parse(host)), Json::parse(log), now_ms));
    }

    void start(const double now_ms) { match_->start(now_ms); }
    void pause(const double now_ms) { match_->pause(now_ms); }
    void resume(const double now_ms) { match_->resume(now_ms); }
    void close(const double now_ms) { match_->close(now_ms); }
    void play(const std::string& key, const double revision, const double now_ms) {
        match_->play(key, static_cast<std::uint64_t>(revision), now_ms);
    }
    // A finished game's reviewed position; a negative one stops the analysis.
    void analyze(const double position) {
        match_->analyze(position < 0 ? std::nullopt : std::optional<std::size_t>(static_cast<std::size_t>(position)));
    }

    // Only the scheduling fields the worker needs; the native match owns the job's root.
    val job() const {
        const std::optional<splendor::play::Job>& job = match_->job();
        if (!job) return val::null();
        static constexpr const char* kKinds[] = {"move", "ponder", "review"};
        val out = val::object();
        out.set("id", static_cast<double>(job->id));
        out.set("kind", std::string(kKinds[static_cast<int>(job->kind)]));
        out.set("seat", job->seat);
        return out;
    }
    // A bank allocates search time cooperatively; only a per-turn move has a fixed cutoff.
    double move_deadline(const double now_ms) const {
        const auto& clock = match_->clock();
        return clock.control().kind == splendor::ClockKind::Turn
            ? now_ms + clock.limit_ms() - clock.used_ms(now_ms) : -1.0;
    }
    // A detached root of the due job's decision, and of the live decision.
    cppsml::TurnSearchRoot job_root() const { return cppsml::turn_search_root(*match_->job_episode()); }
    cppsml::TurnSearchRoot root() const { return cppsml::turn_search_root(match_->episode()); }
    void publish(const double job, const std::string& report, const double simulations) {
        match_->publish(static_cast<std::uint64_t>(job), report, static_cast<std::uint64_t>(simulations));
    }
    void finish(const double job, const double now_ms) { match_->finish(static_cast<std::uint64_t>(job), now_ms); }
    void play_agent(const double job, const double choice, const val& report, const double now_ms) {
        const std::optional<std::string> text =
            report.isNull() || report.isUndefined() ? std::nullopt : std::optional(report.as<std::string>());
        match_->play_agent(
            static_cast<std::uint64_t>(job), static_cast<std::size_t>(choice),
            text ? std::optional<std::string_view>(*text) : std::nullopt, now_ms);
    }
    void fail(const double job, const std::string& error, const double now_ms) {
        match_->fail(static_cast<std::uint64_t>(job), error, now_ms);
    }

    // The board's state JSON for `seat`; `since` (negative for none) as the match's version
    // returns only the moving parts.
    std::string state(const double seat, const double since, const double now_ms) {
        return match_->state(static_cast<std::uint8_t>(seat),
                             since < 0 ? std::nullopt : std::optional<std::uint64_t>(static_cast<std::uint64_t>(since)),
                             now_ms);
    }
    std::string export_log(const double seat, const double now_ms) {
        return match_->export_log(static_cast<std::uint8_t>(seat), now_ms);
    }
    std::string export_text(const double seat, const double now_ms) {
        return match_->export_text(static_cast<std::uint8_t>(seat), now_ms);
    }
    std::string archive_log(const double now_ms) { return match_->archive_log(now_ms); }
    bool take_unsaved() { return match_->take_unsaved(); }
    std::string game_id() const { return match_->game_id(); }
    double default_perspective() const { return match_->default_perspective(); }
    // Each seat's `{kind, identity}`, in seat order.
    val seats() const {
        val seats = val::array();
        for (const splendor::play::Seat& seat : match_->seats()) {
            val entry = val::object();
            entry.set("kind", std::string(seat.kind == splendor::play::SeatKind::Human ? "human" : "agent"));
            entry.set("identity", seat.identity);
            seats.call<void>("push", entry);
        }
        return seats;
    }
    const splendor::play::Match& native() const { return *match_; }

private:
    explicit HostMatch(std::unique_ptr<splendor::play::Match> match) : match_(std::move(match)) {}

    std::unique_ptr<splendor::play::Match> match_;
};

cppsml::SearchConfig puct_config(const val& raw) {
    if (raw["contract"].as<std::string>() != cppsml::kPuctContract) {
        throw std::invalid_argument("browser play needs a PUCT search");
    }
    cppsml::PuctSearchConfig config;
    config.simulation_budget = raw["simulation_budget"].as<std::uint32_t>();
    config.c_puct = raw["c_puct"].as<double>();
    config.prior_temperature = raw["prior_temperature"].as<double>();
    const val prior_opening = raw["prior_opening"];
    if (!prior_opening.isUndefined() && !prior_opening.isNull()) {
        const double cutoff = prior_opening["before_game_ply"].as<double>();
        if (!std::isfinite(cutoff) || cutoff < 1.0
            || cutoff > std::numeric_limits<std::uint32_t>::max()
            || cutoff != std::floor(cutoff)) {
            throw std::invalid_argument("prior_opening.before_game_ply must be a positive uint32");
        }
        config.prior_opening = cppsml::PuctPriorOpening{
            static_cast<std::uint32_t>(cutoff), prior_opening["temperature"].as<double>()};
    }
    config.fpu_reduction = raw["fpu_reduction"].as<double>();
    const val selection = raw["move_selection"];
    config.move_selection.temperature = selection["temperature"].as<double>();
    if (!selection["opening"].isNull()) {
        config.move_selection.opening = cppsml::PuctOpeningMoveSelection{
            selection["opening"]["turns"].as<std::uint32_t>(),
            selection["opening"]["temperature"].as<double>()};
    }
    config.reuse_tree = raw["reuse_tree"].as<bool>();
    if (!raw["root_noise"].isNull()) {
        config.root_noise = cppsml::PuctRootNoise{
            raw["root_noise"]["alpha"].as<double>(), raw["root_noise"]["epsilon"].as<double>()};
    }
    if (!raw["cleanup"].isNull()) {
        config.cleanup = cppsml::PuctCleanupAllocation{
            raw["cleanup"]["minimum_visits"].as<std::uint32_t>(),
            raw["cleanup"]["additional_simulations"].as<std::uint32_t>()};
    }
    config.model_simulations = raw["model_simulations"].as<std::uint32_t>();
    if (!raw["proof"].isNull()) {
        config.proof = cppsml::SearchProofConfig{
            raw["proof"]["horizon_turns"].as<std::uint32_t>(),
            raw["proof"]["root_node_budget"].as<std::uint32_t>(),
            raw["proof"]["entry_node_budget"].as<std::uint32_t>()};
    }
    return config;
}

// Every browser job, including untimed review, returns a ready move/report at
// pressure or exact resolution. Only the clock (if present) judges time allocation.
class PlayLimit final : public cppsml::SearchLimit {
public:
    void start(const sml_web::SearchHeap& heap, std::uint32_t bytes, cppsml::TurnTimer* timer) {
        heap_ = &heap;
        budget_ = bytes;
        timer_ = timer;
        next_check_ = last_calls_ = 0;
        end_ = "";
    }
    const std::string& end() const { return end_; }
private:
    bool due(const cppsml::SearchProgress& p) override {
        if (timer_ && timer_->due(p)) { end_ = p.resolved ? "resolved" : "clock"; return true; }
        if (p.resolved) { end_ = "resolved"; return true; }
        if (heap_->bytes() >= budget_) { end_ = "memory"; return true; }
        if (!p.headroom) { end_ = "counter"; return true; } // native counter representation
        const auto work = p.simulations + p.model_simulations;
        if (work < next_check_) return false;
        // A memo/terminal-only run never returns a pending evaluator to JS. End
        // the slice, NOT the job, so even such a review can receive cancellation.
        const double now = emscripten_get_now();
        if (!next_check_ || last_calls_ != p.calls) last_evaluator_ms_ = now;
        last_calls_ = p.calls;
        next_check_ = work + 256;
        return now - last_evaluator_ms_ >= 12.0;
    }
    void closed(const cppsml::SearchProgress& p) override { if (timer_) timer_->closed(p); }
    const sml_web::SearchHeap* heap_{};
    cppsml::TurnTimer* timer_{};
    std::size_t budget_{};
    std::uint64_t next_check_{}, last_calls_{};
    double last_evaluator_ms_{};
    std::string end_;
};

// Destroy the driver and its tree before closing their allocation account.
class SearchDriver : private sml_web::SearchHeap, public TurnSearchDriver {
public:
    SearchDriver(const std::uint32_t max_game_plies, const val& search, const std::uint32_t leaf_batch,
                 const bool state_only_value = true)
        : TurnSearchDriver(kCatalogPath, max_game_plies, puct_config(search), leaf_batch, state_only_value) {}

    Scope enter() const { return Scope(*this); }
    void begin_play(const cppsml::TurnSearchRoot& root, std::uint32_t budget, cppsml::TurnTimer* timer) {
        auto scope = enter();
        limit_.start(*this, budget, timer);
        begin(root, std::numeric_limits<std::uint32_t>::max(), &limit_);
    }
    std::string play_end() const { return limit_.end(); }
    std::size_t search_bytes() const { return bytes(); }
    std::string seat_summary(const std::uint32_t seat) const { return summary(static_cast<std::uint8_t>(seat)); }
    double completed_simulations() const { return report().completed_simulations; }
    double visits() const { return static_cast<double>(cppsml::root_visits(report())); }
    double selected_index() const { return static_cast<double>(report().selected_index); }
private:
    PlayLimit limit_;
};

class EatSearchDriver : public SearchDriver {
public:
    EatSearchDriver(const std::uint32_t max_game_plies, const std::string& law, const val& search,
                    const std::uint32_t leaf_batch)
        : SearchDriver(max_game_plies, search, leaf_batch, false), law_(cppsml::policy_law_named(law)) {}

    // The pending leaves' inputs as one `sml-eat-onnx-interface-v4` batch, keyed by graph
    // input name: one tensor per input, whichever the number of leaves.
    val inputs() {
        auto scope = enter();
        auto& batch = batch_;
        batch.pack(pending(), catalog());
        const std::size_t rows = batch.batch_size;
        const std::size_t width = batch.candidate_width;
        val out = val::object();
        out.set("entity_tokens", tensor("float32", copied(batch.entity_tokens),
            dims({rows, cppsml::kEatEntityCount, cppsml::kEatEntityWidth})));
        out.set("entity_masks", tensor("bool", copied(batch.entity_masks),
            dims({rows, cppsml::kEatEntityCount})));
        out.set("candidate_action_tokens", tensor("float32",
            copied(batch.candidate_action_tokens),
            dims({rows, width, cppsml::kEatCandidateWidth})));
        out.set("entity_reference_indices", tensor("int64",
            copied(batch.entity_reference_indices),
            dims({rows, width, cppsml::kEatReferenceWidth})));
        out.set("action_masks", tensor("bool", copied(batch.action_masks), dims({rows, width})));
        out.set("decision_context", tensor("float32", copied(batch.decision_context),
            dims({rows, cppsml::kEatDecisionContextWidth})));
        out.set("eligible_nobles", tensor("bool", copied(batch.eligible_nobles),
            dims({rows, width, cppsml::kVisibleNobleCount})));
        out.set("unknown_cards", tensor("bool", copied(batch.unknown_cards),
            dims({rows, splendor::kCardCount})));
        return out;
    }

    // Supplies the batch's `[B, W]` policy scores and `[B, 3]` WDL logits, as `Float32Array`s.
    void supply(const val& policy_logits, const val& wdl_logits) {
        auto scope = enter();
        receive(policy_logits, policy_logits_);
        receive(wdl_logits, wdl_logits_);
        SearchDriver::supply(batch_.decode(pending(), law_, policy_logits_, wdl_logits_));
    }

private:
    // Copies a JavaScript `Float32Array` into `target` as one block, not element by element.
    static void receive(const val& source, std::vector<float>& target) {
        target.resize(source["length"].as<std::size_t>());
        val(emscripten::typed_memory_view(target.size(), target.data())).call<void>("set", source);
    }

    cppsml::PolicyLaw law_;
    cppsml::EatExternalBatch batch_;
    std::vector<float> policy_logits_;
    std::vector<float> wdl_logits_;
};

// Loaded once per actor, shared by seats. Advance whole rounds on the WASM side until
// the search completes or it is time to service the worker queue.
class NnueActor {
public:
    NnueActor(const std::string& value, const std::string& policy, const std::string& identity)
        : evaluator_(cppsml::NnueNetwork::load(value, catalog()),
                     cppsml::NnuePolicyNetwork::load(policy, catalog()), identity) {}

    void advance(SearchDriver& driver, const double milliseconds) {
        auto scope = driver.enter();
        const double deadline = emscripten_get_now() + milliseconds;
        do {
            auto results = evaluator_.evaluate(driver.pending());
            driver.supply(results);
        } while (driver.running() && emscripten_get_now() < deadline);
    }

private:
    cppsml::NnueActorEvaluator evaluator_;
};

// One clocked agent decision's search limit (`cppsml::TurnTimer`), built from the match's
// running clock at `now_ms` when the decision's search starts; it serves every slice over
// that decision under the default time allocation.
class TurnTimer {
public:
    TurnTimer(const HostMatch& match, const double now_ms)
        : timer_(cppsml::TimeAllocation{}, match.native().clock(), now_ms) {}

    cppsml::TurnTimer& native() { return timer_; }

private:
    cppsml::TurnTimer timer_;
};

void begin_search(
    SearchDriver& driver, const cppsml::TurnSearchRoot& root,
    const std::uint32_t root_visit_limit) {
    auto scope = driver.enter();
    driver.begin(root, root_visit_limit);
}

void begin_play(SearchDriver& driver, const cppsml::TurnSearchRoot& root,
                const std::uint32_t bytes, TurnTimer* timer) {
    driver.begin_play(root, bytes, timer ? &timer->native() : nullptr);
}

val bound_graph(const val& graph) {
    std::vector<char> bytes(graph["length"].as<std::size_t>());
    val(emscripten::typed_memory_view(bytes.size(), reinterpret_cast<std::uint8_t*>(bytes.data())))
        .call<void>("set", graph);
    const std::vector<char> bound = cppsml::bind_eat_pool_table(bytes, cppsml::eat_pool_card_tokens(catalog()));
    return val(emscripten::typed_memory_view(bound.size(), reinterpret_cast<const std::uint8_t*>(bound.data())))
        .call<val>("slice");
}

// The embedded catalog's display records, as JSON text.
std::string catalog_view() { return splendor::play::catalog_json(catalog()); }

// An archived log's listing entry, and each agent's record from a JSON array of entries.
std::string log_summary(const std::string& log, const std::string& log_contract) {
    return splendor::play::log_summary(Json::parse(log), log_contract).dump();
}
std::string archive_records(const std::string& summaries) {
    return splendor::play::archive_records(Json::parse(summaries).as_array("summaries")).dump();
}

// The native contracts the browser checks its staged setup and catalog against.
val contracts() {
    val out = val::object();
    out.set("game", std::string(splendor::game_contract(cppsml::kPlayerCount)));
    // The embedded catalog (cppsml/data).
    out.set("catalog", std::string(cppsml::kCatalogContract));
    out.set("catalog_sha256", std::string(cppsml::kCatalogPayloadSha256));
    out.set("staged_action", std::string(splendor::kStagedActionContract));
    out.set("feature", std::string(cppsml::kEatFeatureContract));
    out.set("onnx_interface", std::string(cppsml::kEatOnnxInterfaceContract));
    out.set("puct", std::string(cppsml::kPuctContract));
    return out;
}

}  // namespace

EMSCRIPTEN_BINDINGS(sml_engine) {
    emscripten::function("contracts", &contracts);
    emscripten::function("catalogView", &catalog_view);
    emscripten::function("logSummary", &log_summary);
    emscripten::function("archiveRecords", &archive_records);
    emscripten::function("boundGraph", &bound_graph);

    emscripten::class_<cppsml::TurnSearchRoot>("SearchRoot");

    emscripten::class_<HostMatch>("HostMatch")
        .class_function("create", &HostMatch::create, emscripten::allow_raw_pointers())
        .class_function("restore", &HostMatch::restore, emscripten::allow_raw_pointers())
        .function("start", &HostMatch::start)
        .function("pause", &HostMatch::pause)
        .function("resume", &HostMatch::resume)
        .function("close", &HostMatch::close)
        .function("play", &HostMatch::play)
        .function("analyze", &HostMatch::analyze)
        .function("job", &HostMatch::job)
        .function("moveDeadline", &HostMatch::move_deadline)
        .function("jobRoot", &HostMatch::job_root)
        .function("root", &HostMatch::root)
        .function("publish", &HostMatch::publish)
        .function("finish", &HostMatch::finish)
        .function("playAgent", &HostMatch::play_agent)
        .function("fail", &HostMatch::fail)
        .function("state", &HostMatch::state)
        .function("exportLog", &HostMatch::export_log)
        .function("exportText", &HostMatch::export_text)
        .function("archiveLog", &HostMatch::archive_log)
        .function("takeUnsaved", &HostMatch::take_unsaved)
        .function("gameId", &HostMatch::game_id)
        .function("defaultPerspective", &HostMatch::default_perspective)
        .function("seats", &HostMatch::seats);

    emscripten::class_<SearchDriver>("SearchDriver")
        .constructor<std::uint32_t, val, std::uint32_t>()
        .function("begin", &begin_search)
        .function("beginPlay", &begin_play, emscripten::allow_raw_pointers())
        .function("playEnd", &SearchDriver::play_end)
        .function("searchBytes", &SearchDriver::search_bytes)
        .function("stop", emscripten::optional_override([](SearchDriver& driver) { driver.stop(); }))
        .function("running", emscripten::optional_override([](const SearchDriver& driver) { return driver.running(); }))
        .function("summary", &SearchDriver::seat_summary)
        .function("completedSimulations", &SearchDriver::completed_simulations)
        .function("rootVisits", &SearchDriver::visits)
        .function("selectedIndex", &SearchDriver::selected_index);

    emscripten::class_<EatSearchDriver, emscripten::base<SearchDriver>>("EatSearchDriver")
        .constructor<std::uint32_t, std::string, val, std::uint32_t>()
        .function("inputs", &EatSearchDriver::inputs)
        .function("supply", &EatSearchDriver::supply);

    emscripten::class_<NnueActor>("NnueActor")
        .constructor<std::string, std::string, std::string>()
        .function("advance", &NnueActor::advance);

    emscripten::class_<TurnTimer>("TurnTimer")
        .constructor<const HostMatch&, double>();
}
