#pragma once

// Every `void*` stream returned is an owned `ArrowArrayStream*` the receiver releases.
namespace cppsml::arrow {

struct ArrowStreamPair {
    void* episodes{};
    void* decisions{};
};

// Null is a no-op.
void release_arrow_stream(void* stream) noexcept;

}  // namespace cppsml::arrow
