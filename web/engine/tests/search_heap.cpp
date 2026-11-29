#include "../search_heap.hpp"

#include <cstddef>
#include <new>

// Exercise the linked WASM libc++ ABI, not just the counter. Allocations can
// escape an async driver's call, be freed by a different seat, or outlive it.
int main() {
    sml_web::SearchHeap first;
    void* survivor;
    {
        sml_web::SearchHeap second;
        sml_web::SearchHeap::Scope outer(first);
        void* array = ::operator new[](4096, std::nothrow);
        if (!array || first.bytes() < 4096 || second.bytes()) return 1;
        {
            sml_web::SearchHeap::Scope inner(second);
            survivor = ::operator new(2048);
            ::operator delete[](array);
            if (first.bytes() || second.bytes() < 2048) return 2;
        }
        const auto before = second.bytes();
        void* next = ::operator new(512);
        if (first.bytes() < 512 || second.bytes() != before) return 3;
        ::operator delete(next);
    }
    ::operator delete(survivor);
    return first.bytes() != 0;
}
