#include "onnx_provider_internal.hpp"

#include "cppsml/eat/features.hpp"

#include "onnxruntime/onnxruntime_c_api.h"
#include "splendor/sha256.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace cppsml::internal {
namespace {

struct Library {
    explicit Library(const char* name) : handle(dlopen(name, RTLD_NOW | RTLD_LOCAL)) {
        if (!handle) throw std::runtime_error(std::string("cannot load ") + name + ": " + dlerror());
    }
    ~Library() { dlclose(handle); }
    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;

    template <typename Function>
    Function symbol(const char* name) const {
        dlerror();
        void* address = dlsym(handle, name);
        if (const char* error = dlerror()) {
            throw std::runtime_error(std::string("missing GPU library symbol ") + name + ": " + error);
        }
        return reinterpret_cast<Function>(address);
    }

    void* handle;
};

using splendor::Sha256;

std::string sha256_hex(const std::string_view bytes) { return Sha256::hex(Sha256::digest(bytes)); }

std::string hash_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot hash ONNX cache input: " + path.string());
    Sha256 hash;
    std::array<char, 65536> buffer{};
    while (input) {
        input.read(buffer.data(), buffer.size());
        const std::streamsize count = input.gcount();
        if (count > 0) hash.update(std::string_view(buffer.data(), static_cast<std::size_t>(count)));
    }
    if (!input.eof()) throw std::runtime_error("cannot read ONNX cache input: " + path.string());
    return Sha256::hex(hash.finish());
}

std::filesystem::path cache_root();

std::string file_signature(const std::filesystem::path& path) {
    struct stat status{};
    if (stat(path.c_str(), &status) != 0) {
        throw std::runtime_error("cannot stat ONNX cache input: " + path.string());
    }
#ifdef __APPLE__
    const timespec modified = status.st_mtimespec;
    const timespec changed = status.st_ctimespec;
#else
    const timespec modified = status.st_mtim;
    const timespec changed = status.st_ctim;
#endif
    return std::to_string(status.st_dev) + ":" + std::to_string(status.st_ino) + ":"
        + std::to_string(status.st_size) + ":" + std::to_string(modified.tv_sec) + "."
        + std::to_string(modified.tv_nsec) + ":" + std::to_string(changed.tv_sec) + "."
        + std::to_string(changed.tv_nsec);
}

bool is_sha256_hex(const std::string_view text) {
    return text.size() == 64 && std::all_of(text.begin(), text.end(), [](const char digit) {
        return (digit >= '0' && digit <= '9') || (digit >= 'a' && digit <= 'f');
    });
}

// Full content digest of a runtime binary, memoized under its inode metadata. Any
// replacement or rewrite changes the inode, size, mtime or (user-unsettable) ctime, so a
// memo can only answer for the exact bytes it hashed. Hashing ~700 MB of TensorRT
// otherwise costs seconds in every process.
std::string hash_stack_file(const std::filesystem::path& path) {
    const std::filesystem::path canonical = std::filesystem::canonical(path);
    const std::string signature = file_signature(canonical);
    const std::filesystem::path memo = cache_root() / "file-digests"
        / sha256_hex(canonical.string() + "\n" + signature);
    if (std::ifstream input(memo, std::ios::binary); input) {
        std::string digest;
        if (std::getline(input, digest) && is_sha256_hex(digest)) return digest;
    }
    const std::string digest = hash_file(canonical);
    if (file_signature(canonical) != signature) return digest;  // changed while hashing
    // A memo is never required for correctness: failing to store one only costs a rehash.
    std::error_code error;
    std::filesystem::create_directories(memo.parent_path(), error);
    std::string temporary = memo.string() + ".XXXXXX";
    const int descriptor = error ? -1 : mkstemp(temporary.data());
    if (descriptor < 0) return digest;
    const std::string line = digest + "\n";
    const bool written = write(descriptor, line.data(), line.size())
        == static_cast<ssize_t>(line.size());
    close(descriptor);
    if (written) std::filesystem::rename(temporary, memo, error);
    if (!written || error) std::filesystem::remove(temporary, error);
    return digest;
}

std::string stack_identity(
    const std::string& runtime_library_path,
    const std::string& runtime_version) {
    // The ORT core and its EP plugin can be replaced independently under the same version.
    const std::filesystem::path plugin =
        std::filesystem::path(runtime_library_path).parent_path()
        / "libonnxruntime_providers_tensorrt.so";
    Library tensorrt("libnvinfer.so.10");
    const auto infer_version = tensorrt.symbol<int (*)()>("getInferLibVersion");
    Dl_info tensorrt_info{};
    if (!dladdr(reinterpret_cast<void*>(infer_version), &tensorrt_info)
        || !tensorrt_info.dli_fname) {
        throw std::runtime_error("cannot identify loaded TensorRT library");
    }
    Library cuda("libcuda.so.1");
    using Device = int;
    struct Uuid { char bytes[16]; };
    const auto init = cuda.symbol<int (*)(unsigned int)>("cuInit");
    const auto get_device = cuda.symbol<int (*)(Device*, int)>("cuDeviceGet");
    const auto get_uuid = cuda.symbol<int (*)(Uuid*, Device)>("cuDeviceGetUuid_v2");
    if (init(0) != 0) throw std::runtime_error("cannot initialize CUDA for TensorRT cache identity");
    Device device{};
    Uuid uuid{};
    if (get_device(&device, 0) != 0 || get_uuid(&uuid, device) != 0) {
        throw std::runtime_error("cannot identify TensorRT CUDA device 0");
    }
    Library nvml("libnvidia-ml.so.1");
    const auto nvml_init = nvml.symbol<int (*)()>("nvmlInit_v2");
    const auto driver_version = nvml.symbol<int (*)(char*, unsigned int)>("nvmlSystemGetDriverVersion");
    const auto nvml_shutdown = nvml.symbol<int (*)()>("nvmlShutdown");
    if (nvml_init() != 0) throw std::runtime_error("cannot initialize NVML for TensorRT cache identity");
    std::array<char, 80> driver{};
    const int status = driver_version(driver.data(), driver.size());
    nvml_shutdown();
    if (status != 0 || !driver[0]) {
        throw std::runtime_error("cannot identify NVIDIA driver for TensorRT cache");
    }
    return "ort=" + runtime_version + ":" + hash_stack_file(runtime_library_path)
        + ";ort_trt=" + hash_stack_file(plugin)
        + ";trt=" + std::to_string(infer_version()) + ":"
        + hash_stack_file(tensorrt_info.dli_fname)
        + ";driver=" + driver.data()
        + ";gpu=" + [&uuid] {
              // The v4 cache key spells each UUID `char` as `%02x` of its `unsigned int`
              // conversion, sign-extended where `char` is signed; existing caches key on it.
              std::string out;
              char digits[9];
              for (const char byte : uuid.bytes) {
                  std::snprintf(digits, sizeof digits, "%02x", static_cast<unsigned int>(byte));
                  out += digits;
              }
              return out;
          }();
}

std::filesystem::path cache_root() {
    if (const char* configured = std::getenv("SML_ONNX_CACHE_DIR")) {
        if (!*configured) throw std::invalid_argument("SML_ONNX_CACHE_DIR cannot be empty");
        return configured;
    }
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) {
        return std::filesystem::path(xdg) / "sml/onnx";
    }
    if (const char* home = std::getenv("HOME"); home && *home) {
        return std::filesystem::path(home) / ".cache/sml/onnx";
    }
    return std::filesystem::temp_directory_path() / ("sml-onnx-" + std::to_string(getuid()));
}

const std::string& loaded_stack_identity(
    const std::string& runtime_library_path,
    const std::string& runtime_version) {
    static const std::string stack = stack_identity(runtime_library_path, runtime_version);
    return stack;
}

std::filesystem::path cache_directory_for_graph_hash(
    const std::string& graph,
    const std::string& stack,
    const std::string& configuration,
    const std::size_t profile_width) {
    const std::string identity = "sml-trt-cache-v4;graph=" + graph + ";" + stack
        + ";" + configuration + ";profile_maxK=" + std::to_string(profile_width);
    return cache_root() / sha256_hex(identity);
}

// Timing records describe layer/tactic measurements, not weights, so every graph built
// by one stack and provider configuration shares them. Engines remain per graph.
std::filesystem::path timing_directory(
    const std::string& stack, const std::string& configuration) {
    const std::string identity = "sml-trt-timing-v1;" + stack + ";" + configuration;
    return cache_root() / ("timing-" + sha256_hex(identity));
}

constexpr std::string_view kContextModelName = "context.onnx";

bool engine_file(const std::filesystem::path& path) {
    return path.extension() == ".engine";
}

bool profile_file(const std::filesystem::path& path) {
    return path.extension() == ".profile";
}

bool timing_file(const std::filesystem::path& path) {
    return path.extension() == ".timing";
}

bool context_file(const std::filesystem::path& path) {
    return path.filename() == kContextModelName;
}

bool cache_file(const std::filesystem::path& path) {
    return engine_file(path) || profile_file(path) || timing_file(path) || context_file(path);
}

struct CacheEntry {
    std::string name;
    std::uintmax_t size;
    std::string sha256;
    bool operator==(const CacheEntry&) const = default;
};

[[noreturn]] void corrupt_cache(const std::filesystem::path& directory) {
    throw std::runtime_error(
        "completed TensorRT cache is corrupt: " + directory.string()
        + "; remove it only after all sessions exit");
}

std::vector<CacheEntry> cache_inventory(const std::filesystem::path& directory) {
    std::vector<CacheEntry> entries;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        if (!cache_file(entry.path())) continue;
        if (entry.is_symlink() || !entry.is_regular_file() || entry.file_size() == 0) {
            corrupt_cache(directory);
        }
        const std::string name = entry.path().filename().string();
        if (name.find_first_of("\r\n") != std::string::npos) corrupt_cache(directory);
        entries.push_back({name, entry.file_size(), hash_file(entry.path())});
    }
    std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
        return a.name < b.name;
    });
    return entries;
}

constexpr std::string_view kSealVersion = "sml-trt-cache-v3";

// A whole-graph build leaves one engine/profile pair and its embedded EPContext model.
bool complete_inventory(const std::vector<CacheEntry>& entries) {
    const auto count = [&](bool (*kind)(const std::filesystem::path&)) {
        return std::count_if(entries.begin(), entries.end(), [&](const CacheEntry& item) {
            return kind(item.name);
        });
    };
    return count(engine_file) == 1 && count(profile_file) == 1 && count(context_file) == 1;
}

std::uintmax_t parse_decimal(
    const std::string_view text, const std::filesystem::path& directory) {
    std::uintmax_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (text.empty() || text[0] == '0' || error != std::errc{}
        || end != text.data() + text.size() || value == 0) {
        corrupt_cache(directory);
    }
    return value;
}

bool seal_exists(const std::filesystem::path& directory) {
    const auto seal = directory / ".ready";
    return std::filesystem::is_symlink(seal) || std::filesystem::exists(seal);
}

bool cache_complete(const std::filesystem::path& directory) {
    const auto seal = directory / ".ready";
    if (!seal_exists(directory)) return false;
    if (std::filesystem::is_symlink(seal) || !std::filesystem::is_regular_file(seal)) {
        corrupt_cache(directory);
    }
    std::ifstream input(seal, std::ios::binary);
    std::string line;
    if (!std::getline(input, line) || line != kSealVersion
        || !std::getline(input, line)) {
        corrupt_cache(directory);
    }
    const std::uintmax_t count = parse_decimal(line, directory);
    std::vector<CacheEntry> sealed;
    for (std::uintmax_t row = 0; row < count; ++row) {
        if (!std::getline(input, line) || line.empty() || line[0] != '"') {
            corrupt_cache(directory);
        }
        std::istringstream record(line);
        CacheEntry item;
        std::string size;
        std::string extra;
        if (!(record >> std::quoted(item.name) >> size >> item.sha256)
            || (record >> extra)
            || item.name.empty() || item.name.find_first_of("/\r\n") != std::string::npos
            || !cache_file(item.name)
            || item.sha256.size() != 64
            || !std::all_of(item.sha256.begin(), item.sha256.end(), [](const char digit) {
                return (digit >= '0' && digit <= '9') || (digit >= 'a' && digit <= 'f');
            })
            || (!sealed.empty() && sealed.back().name >= item.name)) {
            corrupt_cache(directory);
        }
        item.size = parse_decimal(size, directory);
        sealed.push_back(std::move(item));
    }
    if (!complete_inventory(sealed)) corrupt_cache(directory);
    if (std::getline(input, line) || !input.eof() || sealed != cache_inventory(directory)) {
        corrupt_cache(directory);
    }
    return true;
}

void clear_incomplete_cache(const std::filesystem::path& directory) {
    std::filesystem::remove(directory / ".ready.tmp");
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        if (cache_file(entry.path())) std::filesystem::remove(entry.path());
    }
}

// Shared timing records only accelerate builds, so their I/O failures are cache misses or
// skipped publications; per-key engine sealing stays strict.
//
// Seeds an incomplete key with the shared records. ORT rewrites its timing file in place
// when a build ends, so it only ever writes this private copy.
void import_timing(const std::filesystem::path& shared, const std::filesystem::path& directory) {
    std::error_code error;
    for (std::filesystem::directory_iterator entry(shared, error), end;
         !error && entry != end; entry.increment(error)) {
        const std::filesystem::path& source = entry->path();
        std::error_code copy_error;
        if (!timing_file(source) || entry->is_symlink(copy_error)
            || !entry->is_regular_file(copy_error)) {
            continue;
        }
        const std::filesystem::path destination = directory / source.filename();
        std::filesystem::copy_file(
            source, destination, std::filesystem::copy_options::overwrite_existing, copy_error);
        if (copy_error) std::filesystem::remove(destination, copy_error);
    }
}

// Readers only ever see whole files: each one is renamed into place from a unique
// temporary. Concurrent builds may drop each other's new records, never corrupt them.
void publish_timing(const std::filesystem::path& directory, const std::filesystem::path& shared) {
    std::error_code error;
    std::filesystem::create_directories(shared, error);
    if (error) return;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        if (!timing_file(entry.path())) continue;
        std::string temporary =
            (shared / ("." + entry.path().filename().string() + ".XXXXXX")).string();
        const int descriptor = mkstemp(temporary.data());
        if (descriptor < 0) continue;
        close(descriptor);
        std::filesystem::copy_file(
            entry.path(), temporary, std::filesystem::copy_options::overwrite_existing, error);
        if (!error) std::filesystem::rename(temporary, shared / entry.path().filename(), error);
        if (error) std::filesystem::remove(temporary, error);
    }
}

}  // namespace

OnnxExecution resolve_onnx_execution(const OrtApi* api) {
    static const std::string requested = [] {
        const char* value = std::getenv("SML_ONNX_PROVIDER");
        std::string result = value ? value : "auto";
        if (result != "auto" && result != "cpu"
            && result != "cuda" && result != "cuda-fp16" && result != "tensorrt") {
            throw std::invalid_argument("SML_ONNX_PROVIDER must be auto, cpu, cuda, cuda-fp16, or tensorrt");
        }
        return result;
    }();
    char** available = nullptr;
    int count = 0;
    if (OrtStatus* status = api->GetAvailableProviders(&available, &count)) {
        const std::string message = api->GetErrorMessage(status);
        api->ReleaseStatus(status);
        throw std::runtime_error("ONNX Runtime: " + message);
    }
    bool cuda = false;
    bool trt = false;
    bool cpu = false;
    for (int index = 0; index < count; ++index) {
        const std::string_view name = available[index] ? available[index] : "";
        cuda |= name == "CUDAExecutionProvider";
        trt |= name == "TensorrtExecutionProvider";
        cpu |= name == "CPUExecutionProvider";
    }
    if (OrtStatus* status = api->ReleaseAvailableProviders(available, count)) {
        const std::string message = api->GetErrorMessage(status);
        api->ReleaseStatus(status);
        throw std::runtime_error("ONNX Runtime: " + message);
    }
    if (!cpu) throw std::runtime_error("ONNX Runtime CPU provider is unavailable");
    const bool permits_cuda_fp16 = requested == "cuda-fp16";
    const bool requested_cuda = requested == "cuda" || permits_cuda_fp16;
    if (requested_cuda && !cuda) {
        throw std::runtime_error("requested CUDAExecutionProvider is unavailable");
    }
    if (requested == "tensorrt" && !trt) {
        throw std::runtime_error("requested TensorrtExecutionProvider is unavailable");
    }
    if (requested == "tensorrt") {
        const char* tf32 = std::getenv("NVIDIA_TF32_OVERRIDE");
        if (!tf32 || std::strcmp(tf32, "0") != 0) {
            throw std::runtime_error(
                "TensorRT FP32 requires NVIDIA_TF32_OVERRIDE=0 before process startup");
        }
    }
    const OnnxProvider provider = requested == "tensorrt" ? OnnxProvider::TensorRt
        : requested_cuda || (requested == "auto" && cuda) ? OnnxProvider::Cuda
        : OnnxProvider::Cpu;
    const std::string resolved = provider == OnnxProvider::TensorRt ? "TensorrtExecutionProvider"
        : provider == OnnxProvider::Cuda ? "CUDAExecutionProvider" : "CPUExecutionProvider";
    // Derive this substantive identity from the same settings passed to ORT. Paths
    // and the path-derived cache prefix are intentionally not execution identity.
    std::string configuration = "ort.graph_optimization=all;ort.intra_op_threads=1;provider=" + resolved;
    if (provider == OnnxProvider::TensorRt) {
        configuration += ";session.disable_cpu_ep_fallback=1"
            ";provider_chain=TensorrtExecutionProvider;NVIDIA_TF32_OVERRIDE=0;trt.row_cap="
            + std::to_string(kTensorRtRowCap) + ";trt.width_growth=x2;trt.cell_budget="
            + std::to_string(kTensorRtRowCap * kTensorRtInitialWidth);
        for (const auto& [key, value] :
             tensorrt_provider_options("/cache-root-not-part-of-identity", kTensorRtInitialWidth)) {
            if (key != "trt_engine_cache_path" && key != "trt_engine_cache_prefix"
                && key != "trt_timing_cache_path") {
                configuration += ";" + key + "=" + value;
            }
        }
    }
    if (provider == OnnxProvider::Cuda) {
        for (const auto& [key, value] : cuda_provider_options()) {
            configuration += ";cuda." + key + "=" + value;
        }
    }
    if (permits_cuda_fp16) configuration += ";cuda.precision=mixed-fp16";
    return {provider, resolved, configuration, permits_cuda_fp16};
}

std::size_t tensorrt_profile_width(const std::size_t candidate_width) {
    std::size_t width = kTensorRtInitialWidth;
    while (width < candidate_width) {
        if (width > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()) / 2) {
            return candidate_width;
        }
        width *= 2;
    }
    return width;
}

std::size_t tensorrt_profile_rows(const std::size_t profile_width) {
    // Wider-than-game interface inputs keep roughly the same maximum profile cells.
    // A single exceptionally wide row remains possible, subject to actual GPU resources.
    return std::min<std::size_t>(
        kTensorRtRowCap,
        std::max<std::size_t>(
            1, (kTensorRtRowCap * kTensorRtInitialWidth) / profile_width));
}

namespace {

std::string tensorrt_profile_shapes(const std::size_t batch, const std::size_t width) {
    const std::string b = std::to_string(batch);
    const std::string k = std::to_string(width);
    const std::string entities = std::to_string(kEatEntityCount);
    return "entity_tokens:" + b + "x" + entities + "x" + std::to_string(kEatEntityWidth)
        + ",entity_masks:" + b + "x" + entities
        + ",candidate_action_tokens:" + b + "x" + k + "x"
        + std::to_string(kEatCandidateWidth)
        + ",entity_reference_indices:" + b + "x" + k + "x"
        + std::to_string(kEatReferenceWidth)
        + ",action_masks:" + b + "x" + k
        + ",decision_context:" + b + "x" + std::to_string(kEatDecisionContextWidth)
        + ",eligible_nobles:" + b + "x" + k + "x"
        + std::to_string(kVisibleNobleCount)
        + ",unknown_cards:" + b + "x" + std::to_string(kCardCount);
}

}  // namespace

ProviderOptions cuda_provider_options() {
    return {{"device_id", "0"}, {"use_tf32", "0"}};
}

ProviderOptions tensorrt_provider_options(
    const std::filesystem::path& cache_directory, const std::size_t profile_width) {
    const std::string path = cache_directory.string();
    return {
        {"device_id", "0"},
        {"trt_fp16_enable", "0"},
        {"trt_int8_enable", "0"},
        {"trt_max_workspace_size", std::to_string(kTensorRtWorkspaceBytes)},
        {"trt_engine_cache_enable", "1"},
        {"trt_engine_cache_path", path},
        {"trt_engine_cache_prefix", cache_directory.filename().string()},
        {"trt_timing_cache_enable", "1"},
        {"trt_timing_cache_path", path},
        {"trt_profile_min_shapes", tensorrt_profile_shapes(1, 1)},
        {"trt_profile_opt_shapes", tensorrt_profile_shapes(
            std::min<std::size_t>(16, tensorrt_profile_rows(profile_width)), 32)},
        {"trt_profile_max_shapes", tensorrt_profile_shapes(
            tensorrt_profile_rows(profile_width), profile_width)},
        {"trt_force_sequential_engine_build", "1"},
    };
}

ProviderOptions tensorrt_build_options(
    const std::filesystem::path& cache_directory, const std::size_t profile_width,
    const std::filesystem::path& context_model) {
    ProviderOptions options = tensorrt_provider_options(cache_directory, profile_width);
    for (auto& [key, value] : options) {
        // With a context model, ORT resolves the engine cache path relative to the
        // model's directory (the key directory) and rejects absolute paths.
        if (key == "trt_engine_cache_path") value = ".";
    }
    options.insert(options.end(), {
        {"trt_dump_ep_context_model", "1"},
        {"trt_ep_context_file_path", context_model.string()},
        // Embedded, so the sealed model depends on no other file.
        {"trt_ep_context_embed_mode", "1"},
    });
    return options;
}

TensorRtCacheLock::TensorRtCacheLock(
    const std::span<const char> graph_bytes,
    const std::string& runtime_library_path,
    const std::string& runtime_version,
    const std::string& configuration,
    const std::size_t profile_width)
    : directory_(cache_directory_for_graph_hash(
        sha256_hex(std::string_view(graph_bytes.data(), graph_bytes.size())),
        loaded_stack_identity(runtime_library_path, runtime_version),
        configuration, profile_width)),
      timing_directory_(timing_directory(
          loaded_stack_identity(runtime_library_path, runtime_version), configuration)) {
    std::filesystem::create_directories(directory_);
    descriptor_ = open((directory_ / ".lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (descriptor_ < 0) {
        throw std::runtime_error(
            "cannot open TensorRT cache lock: " + std::string(std::strerror(errno)));
    }
    if (flock(descriptor_, LOCK_EX) != 0) {
        const std::string error = std::strerror(errno);
        close(descriptor_);
        descriptor_ = -1;
        throw std::runtime_error("cannot lock TensorRT cache: " + error);
    }
    try {
        if (seal_exists(directory_)) {
            completed_ = cache_complete(directory_);
        } else {
            clear_incomplete_cache(directory_);
            import_timing(timing_directory_, directory_);
        }
    } catch (...) {
        flock(descriptor_, LOCK_UN);
        close(descriptor_);
        descriptor_ = -1;
        throw;
    }
}

TensorRtCacheLock::~TensorRtCacheLock() {
    if (descriptor_ >= 0) {
        flock(descriptor_, LOCK_UN);
        close(descriptor_);
    }
}

std::filesystem::path TensorRtCacheLock::context_model() const {
    return directory_ / kContextModelName;
}

void TensorRtCacheLock::complete() {
    if (completed_) return;
    if (seal_exists(directory_)) corrupt_cache(directory_);
    const std::vector<CacheEntry> entries = cache_inventory(directory_);
    if (!complete_inventory(entries)) {
        throw std::runtime_error(
            "TensorRT cache requires exactly one engine/profile pair and context model; "
            "check full provider assignment");
    }
    publish_timing(directory_, timing_directory_);
    const auto temporary = directory_ / ".ready.tmp";
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        output << kSealVersion << '\n' << std::to_string(entries.size()) << '\n';
        for (const CacheEntry& entry : entries) {
            output << std::quoted(entry.name) << ' ' << std::to_string(entry.size) << ' '
                   << entry.sha256 << '\n';
        }
        output.flush();
        if (!output) throw std::runtime_error("cannot write TensorRT cache completion seal");
    }
    std::filesystem::rename(temporary, directory_ / ".ready");
    completed_ = true;
}

}  // namespace cppsml::internal
