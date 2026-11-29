#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace cppsml {

// Runs index loops on the calling thread plus `helpers` resident threads that sleep between
// loops. One caller at a time. Items run in no particular order or thread, so a loop body
// must touch only state its own index owns; results then do not depend on the pool size.
class TaskPool {
public:
    explicit TaskPool(const std::size_t helpers) {
        try {
            threads_.reserve(helpers);
            for (std::size_t helper = 0; helper < helpers; ++helper) {
                threads_.emplace_back([this] { serve(); });
            }
        } catch (...) {
            stop();
            throw;
        }
    }

    ~TaskPool() { stop(); }

    TaskPool(const TaskPool&) = delete;
    TaskPool& operator=(const TaskPool&) = delete;

    // Calls `body(index)` for each index in [0, count), unless a call throws, and waits for
    // started calls to finish. After a failure, indices may be skipped; the exception of
    // the lowest index that threw is rethrown.
    template <typename Body>
    void for_each(const std::size_t count, Body&& body) {
        using Callable = std::remove_reference_t<Body>;
        if (threads_.empty() || count < 2) {
            for (std::size_t index = 0; index < count; ++index) body(index);
            return;
        }
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            context_ = const_cast<void*>(static_cast<const void*>(std::addressof(body)));
            invoke_ = [](void* context, const std::size_t index) {
                (*static_cast<Callable*>(context))(index);
            };
            count_ = count;
            next_.store(0, std::memory_order_relaxed);
            failed_.store(false, std::memory_order_relaxed);
            error_ = nullptr;
            error_index_ = count;
            busy_helpers_ = threads_.size();
            ++generation_;
        }
        wake_.notify_all();
        drain();
        std::unique_lock<std::mutex> lock(mutex_);
        finished_.wait(lock, [this] { return busy_helpers_ == 0; });
        if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
    }

private:
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::condition_variable finished_;
    std::uint64_t generation_{};
    bool stopping_{};
    std::size_t busy_helpers_{};
    void* context_{};
    void (*invoke_)(void*, std::size_t){};
    std::size_t count_{};
    std::atomic<std::size_t> next_{};
    std::atomic<bool> failed_{};
    std::exception_ptr error_;
    std::size_t error_index_{};

    void stop() noexcept {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        wake_.notify_all();
        for (std::thread& thread : threads_) thread.join();
    }

    void drain() {
        while (!failed_.load(std::memory_order_relaxed)) {
            const std::size_t index = next_.fetch_add(1, std::memory_order_relaxed);
            if (index >= count_) return;
            try {
                invoke_(context_, index);
            } catch (...) {
                const std::lock_guard<std::mutex> lock(mutex_);
                if (index < error_index_) {
                    error_index_ = index;
                    error_ = std::current_exception();
                }
                failed_.store(true, std::memory_order_relaxed);
            }
        }
    }

    void serve() {
        std::uint64_t seen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [&] { return stopping_ || generation_ != seen; });
                if (stopping_) return;
                seen = generation_;
            }
            drain();
            {
                const std::lock_guard<std::mutex> lock(mutex_);
                if (--busy_helpers_ != 0) continue;
            }
            finished_.notify_one();
        }
    }
};

}  // namespace cppsml
