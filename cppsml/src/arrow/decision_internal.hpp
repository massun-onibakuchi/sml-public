#pragma once

#include "schema_internal.hpp"
#include "stream_internal.hpp"
#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace cppsml::arrow_internal {

// Arrow offsets are int32; `what` names the batch in the overflow error.
std::int32_t offset_of(std::size_t value, std::string_view what);

// Never resized after workers hold pointers.
template <typename T>
T* allocate(ArrowArray* array, const std::int64_t buffer, const std::size_t count) {
    check(ArrowBufferResize(
              ArrowArrayBuffer(array, buffer), static_cast<std::int64_t>(count * sizeof(T)), false),
          "allocate feature buffer");
    return reinterpret_cast<T*>(ArrowArrayBuffer(array, buffer)->data);
}

// Any stream with `observation` and `decision_phase` under the staged-decision schemas. Must
// outlive the reader.
class DecisionBatches {
public:
    explicit DecisionBatches(void* decision_stream);

    bool next();
    // Index stable across batches; column() is current-batch only.
    std::int64_t field(const ArrowSchema& wanted) const;
    const ArrowArrayView* column(std::int64_t index) const { return view_.value.children[index]; }
    std::size_t rows() const noexcept { return static_cast<std::size_t>(input_.value.length); }
    // Validated actor-own decision; `consumer` names the caller in errors. Thread-safe.
    Decision decision(
        std::size_t row, std::uint32_t max_game_plies, const Catalog& catalog,
        std::string_view consumer) const;

private:
    ArrowArrayStream* stream_;
    SchemaGuard schema_;
    ViewGuard view_;
    ArrayGuard input_;
    std::int64_t observation_{};
    std::int64_t phase_{};
};

// `schema` takes the batches; `what` null-terminated. Throws when empty.
void* release_batches(const ArrowSchema& schema, BatchList& batches, std::string_view what);

template <typename Batch>
void* map_decision_batches(
    void* decision_stream, void (*configure)(ArrowSchema*), const Batch& batch,
    const std::string_view what) {
    DecisionBatches decisions(decision_stream);
    SchemaGuard schema;
    configure(&schema.value);
    BatchList batches;
    while (decisions.next()) {
        batches.arrays.push_back(ArrowArray{});
        batches.arrays.back() = batch(schema.value, decisions);
    }
    return release_batches(schema.value, batches, what);
}

}  // namespace cppsml::arrow_internal
