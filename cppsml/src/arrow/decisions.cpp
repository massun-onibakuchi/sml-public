#include "decision_internal.hpp"

#include "state_internal.hpp"

#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace cppsml::arrow_internal {
namespace {

constexpr std::int64_t kObservationField = 3;
constexpr std::int64_t kPhaseField = 7;

}  // namespace

std::int32_t offset_of(const std::size_t value, const std::string_view what) {
    if (value > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::length_error(std::string(what) + " exceeds Arrow int32 offsets; split the batch");
    }
    return static_cast<std::int32_t>(value);
}

DecisionBatches::DecisionBatches(void* decision_stream)
    : stream_(static_cast<ArrowArrayStream*>(decision_stream)) {
    if (!stream_) throw std::invalid_argument("decision Arrow stream is null");
    ArrowError error{};
    check(ArrowArrayStreamGetSchema(stream_, &schema_.value, &error), "read decision schema");
    SchemaGuard expected;
    configure_decision_schema(&expected.value);
    observation_ = field(*expected.value.children[kObservationField]);
    phase_ = field(*expected.value.children[kPhaseField]);
    check(ArrowArrayViewInitFromSchema(&view_.value, &schema_.value, &error),
          "initialize decision view");
}

std::int64_t DecisionBatches::field(const ArrowSchema& wanted) const {
    for (std::int64_t index = 0; index < schema_.value.n_children; ++index) {
        const ArrowSchema& candidate = *schema_.value.children[index];
        if (candidate.name && std::strcmp(candidate.name, wanted.name) == 0) {
            if (schema_equal(candidate, wanted)) return index;
            throw std::invalid_argument(std::string("decision field ") + wanted.name
                                        + " does not match the staged-decision schema");
        }
    }
    throw std::invalid_argument(std::string("decision Arrow stream has no ") + wanted.name + " field");
}

bool DecisionBatches::next() {
    ArrowError error{};
    while (true) {
        if (input_.value.release) input_.value.release(&input_.value);
        check(ArrowArrayStreamGetNext(stream_, &input_.value, &error), "read decision batch");
        if (!input_.value.release) return false;
        if (input_.value.length == 0) continue;
        check(ArrowArrayViewSetArray(&view_.value, &input_.value, &error), "set decision batch");
        return true;
    }
}

Decision DecisionBatches::decision(
    const std::size_t row, const std::uint32_t max_game_plies, const Catalog& catalog,
    const std::string_view consumer) const {
    const ArrowArrayView* const state = view_.value.children[observation_];
    const auto offset = static_cast<std::int64_t>(row);
    Decision decision{decode_state(state, state->offset + offset), DecisionPhase::Main};
    switch (ArrowArrayViewGetUIntUnsafe(view_.value.children[phase_], offset)) {
        case 0: break;
        case 1: decision.phase = DecisionPhase::Cleanup; break;
        default: throw std::invalid_argument("decision_phase is not 0 (MAIN) or 1 (CLEANUP)");
    }
    if (const ValidationResult validation = validate_decision(decision, max_game_plies, catalog);
        !validation) {
        throw std::invalid_argument(
            std::string(consumer) + " require a valid decision: " + validation.message);
    }
    if (!observed_by(decision.state, decision.state.current_player)) {
        throw std::invalid_argument(
            std::string(consumer) + " require the acting seat's own observation");
    }
    return decision;
}

void* release_batches(const ArrowSchema& schema, BatchList& batches, const std::string_view what) {
    if (batches.arrays.empty()) throw std::invalid_argument("decision stream is empty");
    SchemaGuard owned;
    check(ArrowSchemaDeepCopy(&schema, &owned.value), "copy " + std::string(what) + " schema");
    return make_stream(owned.value, batches.arrays, what);
}

}  // namespace cppsml::arrow_internal
