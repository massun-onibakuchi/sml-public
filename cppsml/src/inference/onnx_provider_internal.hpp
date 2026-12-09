#pragma once

#include <cstddef>
#include <filesystem>
#include <span>
#include <string>
#include <utility>
#include <vector>

struct OrtApi;

namespace cppsml::internal {

// Bounded execution profiles, not interface limits.
inline constexpr std::size_t kTensorRtRowCap = 512;
inline constexpr std::size_t kTensorRtInitialWidth = 554;
inline constexpr std::size_t kTensorRtWorkspaceBytes = 1073741824ULL;

enum class OnnxProvider { Cpu, Cuda, TensorRt };

struct OnnxExecution {
    OnnxProvider provider;
    std::string resolved_provider;
    std::string configuration;
    bool permits_cuda_fp16;
};

// Loaded ORT core only; no CUDA/TensorRT initialization.
OnnxExecution resolve_onnx_execution(const OrtApi* api);
std::size_t tensorrt_profile_width(std::size_t candidate_width);
std::size_t tensorrt_profile_rows(std::size_t profile_width);

using ProviderOptions = std::vector<std::pair<std::string, std::string>>;
ProviderOptions cuda_provider_options();
ProviderOptions tensorrt_provider_options(
    const std::filesystem::path& cache_directory, std::size_t profile_width);
// Also writes an embedded EPContext model that skips ORT's graph parse later.
ProviderOptions tensorrt_build_options(
    const std::filesystem::path& cache_directory, std::size_t profile_width,
    const std::filesystem::path& context_model);

// Per-key cross-process first-use fence: hold across session construction and first successful
// Run only. Builds seed from and atomically publish the shared timing cache.
class TensorRtCacheLock {
public:
    TensorRtCacheLock(
        std::span<const char> graph_bytes,
        const std::string& runtime_library_path,
        const std::string& runtime_version,
        const std::string& configuration,
        std::size_t profile_width);
    ~TensorRtCacheLock();
    TensorRtCacheLock(const TensorRtCacheLock&) = delete;
    TensorRtCacheLock& operator=(const TensorRtCacheLock&) = delete;

    const std::filesystem::path& directory() const noexcept { return directory_; }
    std::filesystem::path context_model() const;
    bool completed() const noexcept { return completed_; }
    void complete();

private:
    std::filesystem::path directory_;
    std::filesystem::path timing_directory_;
    int descriptor_{-1};
    bool completed_{};
};

}  // namespace cppsml::internal
