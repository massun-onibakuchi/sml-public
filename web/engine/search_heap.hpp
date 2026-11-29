#pragma once

#include <cstddef>

namespace sml_web {
struct AllocationAccount;

// One seat's outstanding ordinary C++ allocations. Enter only during synchronous
// engine calls; an ORT await must never lend another job this seat's account.
class SearchHeap {
public:
    SearchHeap();
    ~SearchHeap();
    SearchHeap(const SearchHeap&) = delete;
    SearchHeap& operator=(const SearchHeap&) = delete;
    std::size_t bytes() const;

    class Scope {
    public:
        explicit Scope(const SearchHeap& heap);
        ~Scope();
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
    private:
        AllocationAccount* previous_;
    };
private:
    AllocationAccount* account_;
};
}  // namespace sml_web
