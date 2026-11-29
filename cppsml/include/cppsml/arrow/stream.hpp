#pragma once

// Arrow C stream handoff: every `void*` stream a native producer returns is an owned
// `ArrowArrayStream*` (Arrow C stream interface) that its receiver releases.
namespace cppsml::arrow {

// The paired episode and decision streams of one episode producer.
struct ArrowStreamPair {
    void* episodes{};
    void* decisions{};
};

// Releases and frees one producer-owned stream; null is a no-op.
void release_arrow_stream(void* stream) noexcept;

}  // namespace cppsml::arrow
