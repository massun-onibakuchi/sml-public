#pragma once

#include "schema_internal.hpp"
#include "stream_internal.hpp"
#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

// The decision side of the bulk feature paths: a stream of staged decisions in, a stream
// of finished feature batches out.
namespace cppsml::arrow_internal {

// Arrow list and string offsets are int32 element counts; `what` names the batch in the
// error of one that exceeds them.
std::int32_t offset_of(std::size_t value, std::string_view what);

// Sizes one buffer before any worker holds a pointer into it; it is never resized again.
template <typename T>
T* allocate(ArrowArray* array, const std::int64_t buffer, const std::size_t count) {
    check(ArrowBufferResize(
              ArrowArrayBuffer(array, buffer), static_cast<std::int64_t>(count * sizeof(T)), false),
          "allocate feature buffer");
    return reinterpret_cast<T*>(ArrowArrayBuffer(array, buffer)->data);
}

// The staged decisions of an Arrow stream, batch by batch. Any stream qualifies that
// carries `observation` and `decision_phase` under the staged-decision field schemas,
// whatever else it holds. The stream must outlive the reader.
class DecisionBatches {
public:
    explicit DecisionBatches(void* decision_stream);

    // Advances to the next nonempty batch; false once the stream ends.
    bool next();
    std::size_t rows() const noexcept { return static_cast<std::size_t>(input_.value.length); }
    // Row `row` of the current batch as the acting seat's validated own decision; `consumer`
    // names the caller in the error of a row that is not one. Safe from several threads.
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

// A stream of `batches` under `schema`, which takes them; null-terminated `what` names the
// stream in errors. Throws when there is no batch.
void* release_batches(const ArrowSchema& schema, BatchList& batches, std::string_view what);

}  // namespace cppsml::arrow_internal
