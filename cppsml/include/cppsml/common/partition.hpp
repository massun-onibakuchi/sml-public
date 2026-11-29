#pragma once

#include <algorithm>
#include <cstddef>
#include <exception>
#include <thread>
#include <vector>

namespace cppsml::internal {

template <typename RunChunk>
void run_index_partitions(
    const std::size_t index_count,
    const std::size_t requested_worker_count,
    RunChunk&& run_chunk) {
    if (index_count == 0) return;

    const std::size_t worker_count = std::min(requested_worker_count, index_count);
    const std::size_t base = index_count / worker_count;
    const std::size_t remainder = index_count % worker_count;
    const auto chunk_begin = [base, remainder](const std::size_t worker) {
        return worker * base + std::min(worker, remainder);
    };

    std::vector<std::exception_ptr> errors(worker_count);
    std::vector<std::jthread> workers;
    workers.reserve(worker_count - 1);
    for (std::size_t worker = 1; worker < worker_count; ++worker) {
        workers.emplace_back([&, worker] {
            try {
                run_chunk(worker, chunk_begin(worker), chunk_begin(worker + 1));
            } catch (...) {
                errors[worker] = std::current_exception();
            }
        });
    }
    try {
        run_chunk(0, 0, chunk_begin(1));
    } catch (...) {
        errors[0] = std::current_exception();
    }
    for (std::jthread& worker : workers) worker.join();
    for (const std::exception_ptr& error : errors) {
        if (error) std::rethrow_exception(error);
    }
}

}  // namespace cppsml::internal
