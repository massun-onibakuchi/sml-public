#include "search_heap.hpp"

#include <cstdlib>
#include <limits>
#include <malloc.h>
#include <new>
#include <utility>

namespace sml_web {
struct AllocationAccount {
    std::size_t bytes{};
    bool closed{};
};

// Single-threaded: ORT threads use a separate module.
static AllocationAccount* current{};
SearchHeap::Scope::Scope(const SearchHeap& heap) : previous_(std::exchange(current, heap.account_)) {}
SearchHeap::Scope::~Scope() { current = previous_; }
SearchHeap::SearchHeap() : account_(new AllocationAccount) {}
SearchHeap::~SearchHeap() {
    // A pooled entry can outlive its driver and be freed in another seat.
    account_->closed = true;
    if (!account_->bytes) delete account_;
}
std::size_t SearchHeap::bytes() const { return account_->bytes; }
}

namespace {
// A prefix identifies the original payer even when the C++ owner moves.
struct alignas(__STDCPP_DEFAULT_NEW_ALIGNMENT__) Prefix {
    sml_web::AllocationAccount* account;
    std::size_t charge;
};
void* allocate(std::size_t size) noexcept {
    if (size > std::numeric_limits<std::size_t>::max() - sizeof(Prefix)) return nullptr;
    if (!size) size = 1;
    void* raw = std::malloc(sizeof(Prefix) + size);
    if (!raw) return nullptr;
    auto* account = sml_web::current;
    const std::size_t charge = account ? malloc_usable_size(raw) : 0;
    if (account) account->bytes += charge;
    return new (raw) Prefix{account, charge} + 1;
}
}

// libc++'s array, sized and nothrow forms delegate here; retained tree storage never requests
// extended alignment.
void* operator new(std::size_t size) {
    for (;;) {
        if (void* p = allocate(size)) return p;
        auto handler = std::get_new_handler();
        if (!handler) throw std::bad_alloc();
        handler();
    }
}
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    try { return ::operator new(size); } catch (...) { return nullptr; }
}
void operator delete(void* p) noexcept {
    if (!p) return;
    auto* prefix = static_cast<Prefix*>(p) - 1;
    if (auto* account = prefix->account) {
        account->bytes -= prefix->charge;
        if (!account->bytes && account->closed) delete account;
    }
    std::free(prefix);
}
