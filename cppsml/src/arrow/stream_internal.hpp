#pragma once

#include "nanoarrow/nanoarrow.h"

#include <span>
#include <string_view>
#include <vector>

// Ownership of Arrow C structures while a native adapter builds them, and their handoff as
// one stream.
namespace cppsml::arrow_internal {

struct SchemaGuard {
    ArrowSchema value{};
    SchemaGuard() { ArrowSchemaInit(&value); }
    SchemaGuard(SchemaGuard&& other) noexcept {
        value.release = nullptr;
        ArrowSchemaMove(&other.value, &value);
    }
    ~SchemaGuard() {
        if (value.release) value.release(&value);
    }
    SchemaGuard(const SchemaGuard&) = delete;
    SchemaGuard& operator=(const SchemaGuard&) = delete;
};

struct ArrayGuard {
    ArrowArray value{};
    ArrayGuard() = default;
    ~ArrayGuard() {
        if (value.release) value.release(&value);
    }
    ArrayGuard(const ArrayGuard&) = delete;
    ArrayGuard& operator=(const ArrayGuard&) = delete;
};

struct ViewGuard {
    ArrowArrayView value{};
    ~ViewGuard() { ArrowArrayViewReset(&value); }
};

// Finished output batches, released unless handed to the output stream.
struct BatchList {
    std::vector<ArrowArray> arrays;
    ~BatchList() {
        for (ArrowArray& array : arrays) {
            if (array.release) array.release(&array);
        }
    }
};

// A validated basic stream of `arrays` under `schema`, returned as an owned
// `ArrowArrayStream*` (`release_arrow_stream`). The stream takes the schema and each array
// it accepts, leaving them released (`release == nullptr`) in place; on failure the
// caller's guards still own whatever the stream did not take. `what` names the stream in
// errors. Throws when there is no array.
void* make_stream(ArrowSchema& schema, std::span<ArrowArray> arrays, std::string_view what);

}  // namespace cppsml::arrow_internal
