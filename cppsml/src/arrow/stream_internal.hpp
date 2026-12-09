#pragma once

#include "nanoarrow/nanoarrow.h"

#include <span>
#include <string_view>
#include <vector>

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

// Released unless handed to the output stream.
struct BatchList {
    std::vector<ArrowArray> arrays;
    ~BatchList() {
        for (ArrowArray& array : arrays) {
            if (array.release) array.release(&array);
        }
    }
};

// Owned `ArrowArrayStream*`. Takes the schema and accepted arrays (left released in place); on
// failure caller guards own the rest. Throws when empty.
void* make_stream(ArrowSchema& schema, std::span<ArrowArray> arrays, std::string_view what);

}  // namespace cppsml::arrow_internal
