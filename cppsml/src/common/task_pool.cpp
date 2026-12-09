#include "cppsml/common/task_pool.hpp"

#include <algorithm>

#ifdef __linux__
#include <sched.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#endif

namespace cppsml::internal {
namespace {

#ifdef __linux__
// Standard cgroup mounts may expose the host hierarchy, or just the container's
// subtree at the mount root. Inspect ancestors: a child's 'max' cannot undo a parent cap.
void limit_by_quota(std::size_t& cpus, const std::filesystem::path& root,
                    const std::filesystem::path& membership, const bool unified) {
    auto directory = root / membership.lexically_normal().relative_path();
    for (;;) {
        std::int64_t quota = 0;
        std::int64_t period = 0;
        if (unified) {
            std::ifstream(directory / "cpu.max") >> quota >> period;
        } else {
            std::ifstream(directory / "cpu.cfs_quota_us") >> quota;
            std::ifstream(directory / "cpu.cfs_period_us") >> period;
        }
        if (quota > 0 && period > 0) {
            cpus = std::min(cpus, static_cast<std::size_t>(1 + (quota - 1) / period));
        }
        if (directory == root) break;
        directory = directory.parent_path();
    }
}
#endif

}  // namespace

std::size_t threads_per_worker(const std::size_t workers) {
    std::size_t cpus = std::max(1u, std::thread::hardware_concurrency());
#ifdef __linux__
    cpu_set_t affinity;
    if (sched_getaffinity(0, sizeof(affinity), &affinity) == 0) {
        cpus = std::min(cpus, static_cast<std::size_t>(CPU_COUNT(&affinity)));
    }
    std::ifstream groups("/proc/self/cgroup");
    std::string line;
    while (std::getline(groups, line)) {
        const auto first = line.find(':');
        if (first == std::string::npos) continue;
        const auto last = line.find(':', first + 1);
        if (last == std::string::npos || line[last + 1] != '/') continue;
        const auto controllers = line.substr(first + 1, last - first - 1);
        const auto membership = line.substr(last + 1);
        if (controllers.empty()) {
            limit_by_quota(cpus, "/sys/fs/cgroup", membership, true);
        } else if (("," + controllers + ",").find(",cpu,") != std::string::npos) {
            limit_by_quota(cpus, "/sys/fs/cgroup/cpu", membership, false);
        }
    }
#endif
    return std::max<std::size_t>(1, cpus / workers);
}

}  // namespace cppsml::internal
