#include "cppsml/arrow/stream.hpp"

#include "schema_internal.hpp"
#include "stream_internal.hpp"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace cppsml::arrow {

void release_arrow_stream(void* stream) noexcept {
    auto* arrow_stream = static_cast<ArrowArrayStream*>(stream);
    if (!arrow_stream) return;
    if (arrow_stream->release) arrow_stream->release(arrow_stream);
    delete arrow_stream;
}

}  // namespace cppsml::arrow

namespace cppsml::arrow_internal {

void* make_stream(ArrowSchema& schema, const std::span<ArrowArray> arrays, const std::string_view what) {
    const std::string name(what);
    if (arrays.empty()) throw std::invalid_argument(name + " stream is empty");
    std::unique_ptr<ArrowArrayStream, decltype(&arrow::release_arrow_stream)> stream(
        new ArrowArrayStream{}, &arrow::release_arrow_stream);
    check(ArrowBasicArrayStreamInit(stream.get(), &schema, static_cast<std::int64_t>(arrays.size())),
          "initialize " + name + " stream");
    for (std::size_t index = 0; index < arrays.size(); ++index) {
        ArrowBasicArrayStreamSetArray(stream.get(), static_cast<std::int64_t>(index), &arrays[index]);
    }
    ArrowError error{};
    check(ArrowBasicArrayStreamValidate(stream.get(), &error), "validate " + name + " stream");
    return stream.release();
}

}  // namespace cppsml::arrow_internal
