#pragma once

#include <cstddef>
#include <filesystem>
#include <span>
#include <string>
#include <utility>
#include <vector>

struct OrtApi;

namespace cppsml::internal {

// Bounded execution profiles, not model-interface limits or runtime tuning knobs.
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

// Queries only the already-loaded ORT core. Does not initialize CUDA or load TensorRT.
OnnxExecution resolve_onnx_execution(const OrtApi* api);
std::size_t tensorrt_profile_width(std::size_t candidate_width);
std::size_t tensorrt_profile_rows(std::size_t profile_width);

using ProviderOptions = std::vector<std::pair<std::string, std::string>>;
ProviderOptions cuda_provider_options();
ProviderOptions tensorrt_provider_options(
    const std::filesystem::path& cache_directory, std::size_t profile_width);
// A build session also writes the engine as an embedded EPContext model, whose later
// sessions skip ORT's whole-graph TensorRT parse.
ProviderOptions tensorrt_build_options(
    const std::filesystem::path& cache_directory, std::size_t profile_width,
    const std::filesystem::path& context_model);

// A per-key cross-process first-use fence. Session construction and its first successful
// Run must both happen while this object is alive. No lock is held across ordinary Runs.
// An incomplete key starts its build from the shared timing cache of the same stack and
// configuration; completion publishes the build's timing cache back atomically.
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
    // The sealed EPContext model of a completed key; written by its build session.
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
