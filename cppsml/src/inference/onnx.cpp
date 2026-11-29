#include "cppsml/inference/onnx.hpp"

#include "cppsml/common/contracts.hpp"
#include "cppsml/eat/graph.hpp"
#include "cppsml/eat/evaluation.hpp"
#include "onnxruntime/onnxruntime_c_api.h"
#include "onnx_provider_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <functional>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cppsml {
namespace {

// ORT registers TensorRT's plugin domain in process-global state while creating
// sessions. Independent model/cache keys must not initialize that state together.
std::mutex trt_session_initialization_mutex;

constexpr std::array<const char*, 8> kEatInputNames{
        "entity_tokens",
        "entity_masks",
        "candidate_action_tokens",
        "entity_reference_indices",
        "action_masks",
        "decision_context",
        "eligible_nobles",
        "unknown_cards",
};
constexpr std::array<const char*, 2> kOutputNames{
        "policy_logits",
        "wdl_logits",
};
constexpr std::size_t kEatNobleKindIndex =
    kEatKindColumnBase + static_cast<std::size_t>(EntityKind::Noble);

// The kind column a reference in `column` must find at row `reference`; empty when the
// column may not name that row.
std::optional<std::size_t> reference_kind_column(
    const std::size_t column, const std::int64_t reference) {
    for (const EatReferenceRange& range : kEatReferenceRanges) {
        if (range.column == column && reference >= static_cast<std::int64_t>(range.first)
            && reference < static_cast<std::int64_t>(range.end)) {
            return kEatKindColumnBase + static_cast<std::size_t>(range.kind);
        }
    }
    return std::nullopt;
}

using internal::checked_product;

std::vector<char> read_graph_bytes(const std::string& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("cannot open ONNX graph: " + path);
    const std::streamsize length = input.tellg();
    if (length <= 0) throw std::runtime_error("cannot read ONNX graph: " + path);
    std::vector<char> bytes(static_cast<std::size_t>(length));
    input.seekg(0);
    if (!input.read(bytes.data(), length)) {
        throw std::runtime_error("cannot read ONNX graph: " + path);
    }
    if (std::string_view(bytes.data(), bytes.size()).starts_with("version https://git-lfs.github.com/spec/v1\n")) {
        throw std::runtime_error("ONNX graph is a Git LFS pointer: " + path
                                 + "; run `git lfs pull` in its checkout");
    }
    return bytes;
}

template <typename Values>
void require_size(
    const Values& values,
    const std::size_t expected,
    const char* field) {
    if (values.size() != expected) {
        throw std::invalid_argument(std::string(field) + " has an invalid size");
    }
}

// Host memory for ONNX inputs: pageable by default, or page-locked from a CUDA session's
// pinned allocator, whose input copies are then DMA rather than staged driver copies.
template <typename T>
class HostAllocator {
public:
    using value_type = T;

    HostAllocator() noexcept = default;
    HostAllocator(const OrtApi* api, OrtAllocator* pinned) noexcept : api_(api), pinned_(pinned) {}
    template <typename U>
    HostAllocator(const HostAllocator<U>& other) noexcept  // NOLINT(google-explicit-constructor)
        : api_(other.api()), pinned_(other.pinned()) {}

    T* allocate(const std::size_t count) {
        if (!pinned_) return std::allocator<T>{}.allocate(count);
        void* data = nullptr;
        if (OrtStatus* status = api_->AllocatorAlloc(pinned_, count * sizeof(T), &data)) {
            const std::string message = api_->GetErrorMessage(status);
            api_->ReleaseStatus(status);
            throw std::runtime_error("ONNX Runtime pinned allocation failed: " + message);
        }
        if (!data) throw std::bad_alloc();
        return static_cast<T*>(data);
    }

    void deallocate(T* data, const std::size_t count) noexcept {
        if (!pinned_) {
            std::allocator<T>{}.deallocate(data, count);
        } else if (OrtStatus* status = api_->AllocatorFree(pinned_, data)) {
            api_->ReleaseStatus(status);
        }
    }

    const OrtApi* api() const noexcept { return api_; }
    OrtAllocator* pinned() const noexcept { return pinned_; }

    friend bool operator==(const HostAllocator& left, const HostAllocator& right) noexcept {
        return left.pinned_ == right.pinned_;
    }

private:
    const OrtApi* api_{};
    OrtAllocator* pinned_{};
};

template <typename T>
using HostVector = std::vector<T, HostAllocator<T>>;

struct EatTensorBatch {
    EatTensorBatch() = default;
    // Buffers from `pinned`; they must be released before it.
    EatTensorBatch(const OrtApi* api, OrtAllocator* pinned)
        : entity_tokens(HostAllocator<float>(api, pinned)),
          entity_masks(HostAllocator<std::uint8_t>(api, pinned)),
          candidate_action_tokens(HostAllocator<float>(api, pinned)),
          entity_reference_indices(HostAllocator<std::int64_t>(api, pinned)),
          action_masks(HostAllocator<std::uint8_t>(api, pinned)),
          decision_context(HostAllocator<float>(api, pinned)),
          eligible_nobles(HostAllocator<std::uint8_t>(api, pinned)),
          unknown_cards(HostAllocator<std::uint8_t>(api, pinned)) {}

    std::size_t batch_size{};
    std::size_t candidate_width{};
    HostVector<float> entity_tokens;
    HostVector<std::uint8_t> entity_masks;
    HostVector<float> candidate_action_tokens;
    HostVector<std::int64_t> entity_reference_indices;
    HostVector<std::uint8_t> action_masks;
    HostVector<float> decision_context;
    HostVector<std::uint8_t> eligible_nobles;
    HostVector<std::uint8_t> unknown_cards;

    // Every batch handed to a session is shape-checked; its rows are checked by
    // validate_row(), which packing runs per row and validate() runs for supplied tensors.
    void validate() const {
        validate_shape();
        for (std::size_t row = 0; row < batch_size; ++row) validate_row(row);
    }

    void validate_shape() const {
        if (batch_size == 0 || candidate_width == 0) {
            throw std::invalid_argument("EAT ONNX batch dimensions must be positive");
        }
        require_size(
            entity_tokens,
            checked_product(
                {batch_size, kEatEntityCount, kEatEntityWidth}, "entity_tokens"),
            "entity_tokens");
        require_size(
            entity_masks,
            checked_product({batch_size, kEatEntityCount}, "entity_masks"),
            "entity_masks");
        require_size(
            candidate_action_tokens,
            checked_product(
                {batch_size, candidate_width, kEatCandidateWidth},
                "candidate_action_tokens"),
            "candidate_action_tokens");
        require_size(
            entity_reference_indices,
            checked_product(
                {batch_size, candidate_width, kEatReferenceWidth},
                "entity_reference_indices"),
            "entity_reference_indices");
        require_size(
            action_masks,
            checked_product({batch_size, candidate_width}, "action_masks"),
            "action_masks");
        require_size(
            decision_context,
            checked_product({batch_size, kEatDecisionContextWidth}, "decision_context"),
            "decision_context");
        require_size(
            eligible_nobles,
            checked_product({batch_size, candidate_width, kVisibleNobleCount}, "eligible_nobles"),
            "eligible_nobles");
        require_size(
            unknown_cards, checked_product({batch_size, kCardCount}, "unknown_cards"),
            "unknown_cards");
    }

    void validate_row(const std::size_t row) const {
        std::size_t present_entities = 0;
        for (std::size_t entity = 0; entity < kEatEntityCount; ++entity) {
            const std::size_t flat_entity = row * kEatEntityCount + entity;
            if (entity_masks[flat_entity] > 1) {
                throw std::invalid_argument("entity_masks is not boolean");
            }
            if (entity_masks[flat_entity] != 0) ++present_entities;
        }
        if (present_entities == 0) {
            throw std::invalid_argument("each EAT ONNX batch row needs a present entity");
        }
        const std::uint8_t* pool = unknown_cards.data() + row * kCardCount;
        if (std::any_of(pool, pool + kCardCount, [](const std::uint8_t bit) { return bit > 1; })) {
            throw std::invalid_argument("unknown_cards is not boolean");
        }
        const float* context = decision_context.data() + row * kEatDecisionContextWidth;
        const bool main = context[0] == 1.0F && context[1] == 0.0F;
        if (!main && !(context[0] == 0.0F && context[1] == 1.0F)) {
            throw std::invalid_argument("decision_context is not a phase one-hot");
        }
        bool has_action = false;
        for (std::size_t action = 0; action < candidate_width; ++action) {
            const std::size_t index = row * candidate_width + action;
            const std::uint8_t present = action_masks[index];
            if (present > 1) {
                throw std::invalid_argument("action_masks is not boolean");
            }
            has_action = has_action || present != 0;
            const std::int64_t target =
                entity_reference_indices[index * kEatReferenceWidth + kEatTargetReference];
            const std::int64_t noble =
                entity_reference_indices[index * kEatReferenceWidth + kEatNobleReference];
            const std::uint8_t* eligible = eligible_nobles.data() + index * kVisibleNobleCount;
            bool any_eligible = false;
            for (std::size_t slot = 0; slot < kVisibleNobleCount; ++slot) {
                if (eligible[slot] > 1) {
                    throw std::invalid_argument("eligible_nobles is not boolean");
                }
                if (eligible[slot] == 0) continue;
                any_eligible = true;
                const auto row_index = static_cast<std::int64_t>(kEatNobleRowBase + slot);
                if (!entity_present(row, row_index)
                    || !entity_has_kind(row, row_index, kEatNobleKindIndex)) {
                    throw std::invalid_argument(
                        "an eligible noble names an absent or non-noble entity");
                }
            }
            if (present == 0) {
                if (target != kEatNullReference || noble != kEatNullReference || any_eligible) {
                    throw std::invalid_argument(
                        "a padded EAT action contains an entity reference");
                }
                continue;
            }
            // MAIN routes the eligible set and never a selected noble; CLEANUP
            // routes its selected noble and no eligible set.
            if ((main && noble != kEatNullReference) || (!main && any_eligible)) {
                throw std::invalid_argument(
                    "an EAT action's noble routing disagrees with its phase");
            }
            if (target != kEatNullReference) {
                const std::optional<std::size_t> kind =
                    reference_kind_column(kEatTargetReference, target);
                if (!kind) {
                    throw std::invalid_argument(
                        "entity_reference_indices contains an invalid target reference");
                }
                if (!entity_present(row, target) || !entity_has_kind(row, target, *kind)) {
                    throw std::invalid_argument(
                        "an EAT target reference names an absent entity or one of another kind");
                }
            }
            if (noble != kEatNullReference) {
                const std::optional<std::size_t> kind =
                    reference_kind_column(kEatNobleReference, noble);
                if (!kind) {
                    throw std::invalid_argument(
                        "entity_reference_indices contains an invalid noble reference");
                }
                if (!entity_present(row, noble) || !entity_has_kind(row, noble, *kind)) {
                    throw std::invalid_argument(
                        "an EAT noble reference names an absent or non-noble entity");
                }
            }
        }
        if (!has_action) {
            throw std::invalid_argument("each EAT ONNX batch row needs a valid action");
        }
    }

    bool entity_present(
        const std::size_t row, const std::int64_t reference) const {
        return entity_masks
                   [row * kEatEntityCount + static_cast<std::size_t>(reference)]
            != 0;
    }

    bool entity_has_kind(
        const std::size_t row,
        const std::int64_t reference,
        const std::size_t column) const {
        const std::size_t token =
            (row * kEatEntityCount + static_cast<std::size_t>(reference))
            * kEatEntityWidth;
        return entity_tokens[token + column] > 0.5F;
    }
};

// Packs `rows` into `batch`, validating each row as it is written.
void pack_eat_features(
    const std::span<const EatFeatureRow* const> rows,
    const RowLoop& loop,
    EatTensorBatch& batch) {
    pack_eat_batch(
        rows, loop, batch, [&](const std::size_t row) { batch.validate_row(row); });
}

struct TensorSpec {
    const char* name;
    ONNXTensorElementDataType type;
    std::vector<std::int64_t> dimensions;
    std::vector<std::string> symbols;
};

std::vector<TensorSpec> eat_input_specs() {
    return {
        {"entity_tokens", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
         {-1, static_cast<std::int64_t>(kEatEntityCount),
          static_cast<std::int64_t>(kEatEntityWidth)}, {"B", "", ""}},
        {"entity_masks", ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL,
         {-1, static_cast<std::int64_t>(kEatEntityCount)}, {"B", ""}},
        {"candidate_action_tokens", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
         {-1, -1, static_cast<std::int64_t>(kEatCandidateWidth)},
         {"B", "K", ""}},
        {"entity_reference_indices", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
         {-1, -1, static_cast<std::int64_t>(kEatReferenceWidth)},
         {"B", "K", ""}},
        {"action_masks", ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL,
         {-1, -1}, {"B", "K"}},
        {"decision_context", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
         {-1, static_cast<std::int64_t>(kEatDecisionContextWidth)}, {"B", ""}},
        {"eligible_nobles", ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL,
         {-1, -1, static_cast<std::int64_t>(kVisibleNobleCount)}, {"B", "K", ""}},
        {"unknown_cards", ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL,
         {-1, static_cast<std::int64_t>(kCardCount)}, {"B", ""}},
        {"pool_card_tokens", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
         {static_cast<std::int64_t>(kCardCount), static_cast<std::int64_t>(kEatEntityWidth)},
         {"", ""}},
    };
}

std::vector<TensorSpec> fed_input_specs() {
    std::vector<TensorSpec> specs = eat_input_specs();
    std::erase_if(specs, [](const TensorSpec& spec) { return spec.name == kEatPoolTableInput; });
    return specs;
}

std::vector<TensorSpec> output_specs() {
    return {
        {"policy_logits", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, -1}, {"B", "K"}},
        {"wdl_logits", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, 3}, {"B", ""}},
    };
}

std::string dtype_name(const ONNXTensorElementDataType type) {
    switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
        return "float32";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
        return "bool";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
        return "int64";
    default:
        throw std::logic_error("ONNX interface declares an undescribed element type");
    }
}

std::vector<TensorInterfaceSpec> describe(
    const std::vector<TensorSpec>& specs) {
    std::vector<TensorInterfaceSpec> described;
    described.reserve(specs.size());
    for (const TensorSpec& spec : specs) {
        described.push_back(
            {spec.name, dtype_name(spec.type), spec.dimensions, spec.symbols});
    }
    return described;
}

// The loaded ONNX Runtime and its environment live until the process exits. OrtEnv is a
// process-wide instance that owns the default logger, and destroying it shuts down the shared
// execution-provider libraries. On Linux ONNX Runtime never unloads the CUDA provider, which
// binds at load to the runtime that loaded it first. The onnxruntime Python package embeds a
// second runtime that loads the same provider file, so releasing this environment would leave
// later Python CUDA sessions logging through a runtime without a default logger.
struct Runtime {
    void* library{};
    const OrtApi* api{};
    OrtEnv* environment{};
    std::string path;
    std::string version;
};

Runtime load_runtime(const char* library_path) {
    void* library = dlopen(library_path, RTLD_NOW | RTLD_LOCAL);
    if (!library) {
        throw std::runtime_error("failed to load ONNX Runtime: " + std::string(dlerror()));
    }
    try {
        using GetApiBase = const OrtApiBase* (ORT_API_CALL*)();
        dlerror();
        auto get_api_base = reinterpret_cast<GetApiBase>(dlsym(library, "OrtGetApiBase"));
        if (const char* error = dlerror(); error != nullptr) {
            throw std::runtime_error(
                "ONNX Runtime does not export OrtGetApiBase: " + std::string(error));
        }
        Runtime runtime{library, get_api_base()->GetApi(ORT_API_VERSION), nullptr, {}, {}};
        Dl_info library_info{};
        if (!dladdr(reinterpret_cast<void*>(get_api_base), &library_info)
            || !library_info.dli_fname) {
            throw std::runtime_error("cannot identify loaded ONNX Runtime library");
        }
        runtime.path = std::filesystem::canonical(library_info.dli_fname).string();
        runtime.version = get_api_base()->GetVersionString();
        if (!runtime.api) {
            throw std::runtime_error("ONNX Runtime is older than the required 1.22 C API");
        }
        if (OrtStatus* status = runtime.api->CreateEnv(
                ORT_LOGGING_LEVEL_WARNING, "cppsml", &runtime.environment)) {
            const std::string message = runtime.api->GetErrorMessage(status);
            runtime.api->ReleaseStatus(status);
            throw std::runtime_error("ONNX Runtime: " + message);
        }
        return runtime;
    } catch (...) {
        dlclose(library);
        throw;
    }
}

const Runtime& runtime(const std::string& library_path) {
    // Resolve file paths before asking the loader: glibc also caches literal dlopen
    // names, so the same relative spelling can otherwise survive a chdir.
    std::filesystem::path resolved;
    const char* path = library_path.c_str();
    if (library_path.find('/') != std::string::npos) {
        std::error_code error;
        resolved = std::filesystem::canonical(library_path, error);
        if (error) {
            throw std::runtime_error("failed to resolve ONNX Runtime: " + error.message());
        }
        path = resolved.c_str();
    }
    static const Runtime loaded = load_runtime(path);
    // Compare loaded objects without loading another ORT core; aliases are valid.
    dlerror();
    void* requested = dlopen(path, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
    if (!requested) {
        const char* error = dlerror();
        throw std::runtime_error(
            "failed to reuse ONNX Runtime: " + std::string(error ? error : "library is not loaded"));
    }
    const bool same_runtime = requested == loaded.library;
    dlclose(requested);
    if (!same_runtime) {
        throw std::runtime_error("one process must use one native ONNX Runtime library");
    }
    return loaded;
}

class RuntimeSession {
public:
    RuntimeSession(
        const std::string& graph_path,
        const std::string& runtime_library_path,
        const EatPoolCardTokens& pool)
        : graph_path_(graph_path), pool_(pool) {
        if (graph_path.empty() || runtime_library_path.empty()) {
            throw std::invalid_argument("ONNX graph and runtime library paths are required");
        }
        loaded_ = &runtime(runtime_library_path);
        api_ = loaded_->api;
        execution_ = internal::resolve_onnx_execution(api_);
        uses_cuda_ = execution_.provider != internal::OnnxProvider::Cpu;
        if (!uses_tensorrt()) create_session(0);
    }

    ~RuntimeSession() { release(); }
    RuntimeSession(const RuntimeSession&) = delete;
    RuntimeSession& operator=(const RuntimeSession&) = delete;

    // Packs `rows` on `loop` and runs them. A GPU session has one caller and packs into
    // its own pinned buffers; a CPU session serves concurrent callers, each reusing its
    // thread's pageable buffers. Buffers only grow, so steady-state calls neither
    // allocate nor fault in fresh pages.
    EvaluationBatch evaluate_rows(
        const std::span<const EatFeatureRow* const> rows, const RowLoop& loop) const {
        if (uses_tensorrt()) {
            // Replacing a profile session replaces its pinned workspace, so select the
            // session before packing into that workspace.
            std::size_t width = 0;
            for (const EatFeatureRow* row : rows) {
                width = std::max(width, row->candidate_action_tokens.size());
            }
            const std::lock_guard<std::mutex> run(run_mutex_);
            select_tensorrt_profile(width);
        }
        if (!workspace_) {
            thread_local EatTensorBatch batch;
            pack_eat_features(rows, loop, batch);
            return evaluate(batch);
        }
        const std::lock_guard<std::mutex> lock(workspace_mutex_);
        try {
            pack_eat_features(rows, loop, *workspace_);
            return evaluate(*workspace_);
        } catch (...) {
            // A new TensorRT session must not keep its first-use cache fence without a Run.
            const std::lock_guard<std::mutex> run(run_mutex_);
            if (cache_lock_) release();
            throw;
        }
    }

    // `batch` rows are already validated: by packing, or by the supplied-tensor caller.
    EvaluationBatch evaluate(const EatTensorBatch& batch) const {
        batch.validate_shape();
        const std::size_t k = batch.candidate_width;
        if (batch.batch_size > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())
            || k > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
            throw std::invalid_argument("EAT ONNX dimensions exceed int64");
        }
        EvaluationBatch result;
        result.batch_size = batch.batch_size;
        result.candidate_width = k;
        result.policy_logits.resize(checked_product({batch.batch_size, k}, "policy_logits"));
        result.wdl_logits.resize(batch.batch_size);
        // GPU sessions have one Run at a time; this also protects profile selection and
        // the first TensorRT Run under its interprocess cache fence.
        std::unique_lock<std::mutex> cuda_run(run_mutex_, std::defer_lock);
        if (uses_cuda_) cuda_run.lock();
        if (uses_tensorrt()) select_tensorrt_profile(k);
        const std::size_t cap = uses_tensorrt()
            ? internal::tensorrt_profile_rows(profile_width_) : batch.batch_size;
        for (std::size_t offset = 0; offset < batch.batch_size;) {
            const std::size_t count = std::min(cap, batch.batch_size - offset);
            const std::int64_t b = static_cast<std::int64_t>(count);
            const std::int64_t shape_k = static_cast<std::int64_t>(k);
            std::vector<OrtValue*> inputs;
            std::array<OrtValue*, 2> outputs{};
            try {
                const std::array<std::vector<std::int64_t>, kEatInputNames.size()> shapes{
                    std::vector<std::int64_t>{
                        b, static_cast<std::int64_t>(kEatEntityCount),
                        static_cast<std::int64_t>(kEatEntityWidth)},
                    std::vector<std::int64_t>{
                        b, static_cast<std::int64_t>(kEatEntityCount)},
                    std::vector<std::int64_t>{
                        b, shape_k, static_cast<std::int64_t>(kEatCandidateWidth)},
                    std::vector<std::int64_t>{
                        b, shape_k, static_cast<std::int64_t>(kEatReferenceWidth)},
                    std::vector<std::int64_t>{b, shape_k},
                    std::vector<std::int64_t>{
                        b, static_cast<std::int64_t>(kEatDecisionContextWidth)},
                    std::vector<std::int64_t>{
                        b, shape_k, static_cast<std::int64_t>(kVisibleNobleCount)},
                    std::vector<std::int64_t>{b, static_cast<std::int64_t>(kCardCount)},
                };
                inputs.reserve(kEatInputNames.size());
                add_tensor(
                    inputs, batch.entity_tokens, offset * kEatEntityCount * kEatEntityWidth,
                    count * kEatEntityCount * kEatEntityWidth, shapes[0],
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
                add_tensor(
                    inputs, batch.entity_masks, offset * kEatEntityCount,
                    count * kEatEntityCount, shapes[1], ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL);
                add_tensor(
                    inputs, batch.candidate_action_tokens, offset * k * kEatCandidateWidth,
                    count * k * kEatCandidateWidth, shapes[2],
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
                add_tensor(
                    inputs, batch.entity_reference_indices, offset * k * kEatReferenceWidth,
                    count * k * kEatReferenceWidth, shapes[3],
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
                add_tensor(
                    inputs, batch.action_masks, offset * k, count * k, shapes[4],
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL);
                add_tensor(
                    inputs, batch.decision_context, offset * kEatDecisionContextWidth,
                    count * kEatDecisionContextWidth, shapes[5],
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
                add_tensor(
                    inputs, batch.eligible_nobles, offset * k * kVisibleNobleCount,
                    count * k * kVisibleNobleCount, shapes[6],
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL);
                add_tensor(
                    inputs, batch.unknown_cards, offset * kCardCount, count * kCardCount,
                    shapes[7], ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL);
                const std::vector<const OrtValue*> input_views(inputs.begin(), inputs.end());
                check(api_->Run(
                    session_, nullptr, kEatInputNames.data(),
                    input_views.data(), input_views.size(),
                    kOutputNames.data(), outputs.size(), outputs.data()));
                const float* policy = checked_output(
                    outputs[0], {b, shape_k}, "policy_logits");
                const float* wdl = checked_output(outputs[1], {b, 3}, "wdl_logits");
                std::copy_n(policy, count * k, result.policy_logits.data() + offset * k);
                for (std::size_t row = 0; row < count; ++row) {
                    std::copy_n(wdl + row * 3, 3, result.wdl_logits[offset + row].begin());
                }
                if (cache_lock_) {
                    cache_lock_->complete();
                    cache_lock_.reset();
                }
                release_values(outputs);
                release_values(inputs);
            } catch (...) {
                release_values(outputs);
                release_values(inputs);
                if (cache_lock_) {
                    // A failed first Run is not retried and must not retain the cache fence.
                    release();
                }
                throw;
            }
            offset += count;
            ++result.inference_calls;
        }
        return result;
    }

    bool uses_cuda() const noexcept { return uses_cuda_; }
    bool uses_dense_cuda() const noexcept { return dense_cuda_; }

private:
    std::string graph_path_;
    EatPoolCardTokens pool_;
    const Runtime* loaded_{};
    internal::OnnxExecution execution_;
    const OrtApi* api_{};
    mutable OrtSession* session_{};
    mutable OrtMemoryInfo* memory_info_{};
    mutable OrtMemoryInfo* pinned_info_{};
    mutable OrtAllocator* pinned_allocator_{};
    mutable std::size_t profile_width_{};
    bool uses_cuda_{};
    mutable bool dense_cuda_{};
    mutable std::mutex run_mutex_;
    mutable std::mutex workspace_mutex_;
    mutable std::unique_ptr<EatTensorBatch> workspace_;
    mutable std::unique_ptr<internal::TensorRtCacheLock> cache_lock_;

    bool uses_tensorrt() const noexcept {
        return execution_.provider == internal::OnnxProvider::TensorRt;
    }

    // Requires run_mutex_. A wider K gets a separately keyed, wider-profile session.
    void select_tensorrt_profile(const std::size_t candidate_width) const {
        const std::size_t width = internal::tensorrt_profile_width(candidate_width);
        if (!session_ || width > profile_width_) create_session(width);
    }

    void check(OrtStatus* status) const {
        if (!status) return;
        const std::string message = api_->GetErrorMessage(status);
        api_->ReleaseStatus(status);
        throw std::runtime_error("ONNX Runtime: " + message);
    }

    void create_session(const std::size_t width) const {
        // TensorRT needs its first real Run under the same lock as CreateSession:
        // ORT builds dynamic-shape engines on either side of that boundary.
        release();
        try {
            std::vector<char> graph_bytes = bind_eat_pool_table(read_graph_bytes(graph_path_), pool_);
            bool context_session = false;
            if (uses_tensorrt()) {
                cache_lock_ = std::make_unique<internal::TensorRtCacheLock>(
                    graph_bytes, loaded_->path, loaded_->version,
                    execution_.configuration, width);
                // A sealed key was built and validated from these graph bytes; its
                // EPContext model loads the engine without ORT re-parsing the graph.
                context_session = cache_lock_->completed();
                if (context_session) {
                    graph_bytes = read_graph_bytes(cache_lock_->context_model().string());
                }
            }
            {
                // Lock order: session run_mutex_ -> per-key cache fence -> process-wide
                // initialization mutex. Release the global mutex before the first Run;
                // the per-key fence alone remains held until its cache is sealed.
                std::unique_lock<std::mutex> trt_init(
                    trt_session_initialization_mutex, std::defer_lock);
                if (uses_tensorrt()) trt_init.lock();
                OrtSessionOptions* options = nullptr;
                check(api_->CreateSessionOptions(&options));
                try {
                    check(api_->SetSessionGraphOptimizationLevel(options, ORT_ENABLE_ALL));
                    if (uses_tensorrt()) {
                        check(api_->AddSessionConfigEntry(
                            options, "session.disable_cpu_ep_fallback", "1"));
                    }
                    configure_execution_provider(options, width, !context_session);
                    // Workers own GPU sessions; an ORT per-session thread pool competes with them.
                    check(api_->SetIntraOpNumThreads(options, 1));
                    check(api_->CreateSessionFromArray(
                        loaded_->environment, graph_bytes.data(), graph_bytes.size(),
                        options, &session_));
                    api_->ReleaseSessionOptions(options);
                } catch (...) {
                    api_->ReleaseSessionOptions(options);
                    throw;
                }
            }
            check(api_->CreateCpuMemoryInfo(
                OrtArenaAllocator, OrtMemTypeDefault, &memory_info_));
            if (uses_cuda_) {
                check(api_->CreateMemoryInfo(
                    "CudaPinned", OrtDeviceAllocator, 0, OrtMemTypeCPUOutput, &pinned_info_));
                check(api_->CreateAllocator(session_, pinned_info_, &pinned_allocator_));
                workspace_ = std::make_unique<EatTensorBatch>(api_, pinned_allocator_);
            }
            validate_interface(!context_session);
            validate_eat_metadata();
            profile_width_ = width;
        } catch (...) {
            release();
            throw;
        }
    }

    static std::pair<std::vector<const char*>, std::vector<const char*>>
    option_views(const internal::ProviderOptions& values) {
        std::vector<const char*> keys;
        std::vector<const char*> contents;
        keys.reserve(values.size());
        contents.reserve(values.size());
        for (const auto& [key, value] : values) {
            keys.push_back(key.c_str());
            contents.push_back(value.c_str());
        }
        return {std::move(keys), std::move(contents)};
    }

    void configure_execution_provider(
        OrtSessionOptions* options, const std::size_t width, const bool build) const {
        if (uses_tensorrt()) {
            OrtTensorRTProviderOptionsV2* trt_options = nullptr;
            check(api_->CreateTensorRTProviderOptions(&trt_options));
            try {
                const internal::ProviderOptions settings = build
                    ? internal::tensorrt_build_options(
                          cache_lock_->directory(), width, cache_lock_->context_model())
                    : internal::tensorrt_provider_options(cache_lock_->directory(), width);
                const auto [keys, values] = option_views(settings);
                check(api_->UpdateTensorRTProviderOptions(
                    trt_options, keys.data(), values.data(), keys.size()));
                check(api_->SessionOptionsAppendExecutionProvider_TensorRT_V2(
                    options, trt_options));
                api_->ReleaseTensorRTProviderOptions(trt_options);
            } catch (...) {
                api_->ReleaseTensorRTProviderOptions(trt_options);
                throw;
            }
            // A partial TensorRT partition must fail session creation, not fall through
            // to CUDA and generate unprofiled intermediate TensorRT subgraphs.
            return;
        }
        if (!uses_cuda_) return;
        OrtCUDAProviderOptionsV2* cuda_options = nullptr;
        check(api_->CreateCUDAProviderOptions(&cuda_options));
        try {
            const internal::ProviderOptions settings = internal::cuda_provider_options();
            const auto [keys, values] = option_views(settings);
            check(api_->UpdateCUDAProviderOptions(
                cuda_options, keys.data(), values.data(), keys.size()));
            check(api_->SessionOptionsAppendExecutionProvider_CUDA_V2(
                options, cuda_options));
            api_->ReleaseCUDAProviderOptions(cuda_options);
        } catch (...) {
            api_->ReleaseCUDAProviderOptions(cuda_options);
            throw;
        }
    }

    void release() const noexcept {
        workspace_.reset();
        if (pinned_allocator_) api_->ReleaseAllocator(pinned_allocator_);
        if (pinned_info_) api_->ReleaseMemoryInfo(pinned_info_);
        if (memory_info_) api_->ReleaseMemoryInfo(memory_info_);
        if (session_) api_->ReleaseSession(session_);
        pinned_allocator_ = nullptr;
        pinned_info_ = nullptr;
        memory_info_ = nullptr;
        session_ = nullptr;
        cache_lock_.reset();
    }

    // A graph must match the ordered interface. A sealed EPContext model keeps the
    // graph's names, types and symbols but not its output order; Runs bind by name.
    void validate_interface(const bool ordered) const {
        std::size_t input_count = 0;
        std::size_t output_count = 0;
        check(api_->SessionGetInputCount(session_, &input_count));
        check(api_->SessionGetOutputCount(session_, &output_count));
        const auto inputs = fed_input_specs();
        const auto outputs = output_specs();
        if (input_count != inputs.size() || output_count != outputs.size()) {
            throw std::invalid_argument("ONNX graph has an incompatible interface size");
        }
        OrtAllocator* allocator = nullptr;
        check(api_->GetAllocatorWithDefaultOptions(&allocator));
        for (std::size_t index = 0; index < inputs.size(); ++index) {
            validate_value(
                ordered ? index : value_index(inputs[index].name, true, input_count, allocator),
                inputs[index], true, allocator);
        }
        for (std::size_t index = 0; index < outputs.size(); ++index) {
            validate_value(
                ordered ? index : value_index(outputs[index].name, false, output_count, allocator),
                outputs[index], false, allocator);
        }
    }

    std::size_t value_index(
        const std::string& name,
        const bool input,
        const std::size_t count,
        OrtAllocator* allocator) const {
        for (std::size_t index = 0; index < count; ++index) {
            char* raw_name = nullptr;
            check(input
                ? api_->SessionGetInputName(session_, index, allocator, &raw_name)
                : api_->SessionGetOutputName(session_, index, allocator, &raw_name));
            const bool found = raw_name && name == raw_name;
            if (raw_name) allocator->Free(allocator, raw_name);
            if (found) return index;
        }
        throw std::invalid_argument("ONNX graph tensor names are incompatible");
    }

    void validate_eat_metadata() const {
        OrtModelMetadata* metadata = nullptr;
        OrtAllocator* allocator = nullptr;
        check(api_->SessionGetModelMetadata(session_, &metadata));
        try {
            check(api_->GetAllocatorWithDefaultOptions(&allocator));
            const std::array<std::pair<const char*, std::string_view>, 5> expected{{
                {"sml.interface_contract", kEatOnnxInterfaceContract},
                {"sml.feature_contract", kEatFeatureContract},
                {"sml.model_contract", kEatModelContract},
                {"sml.wdl_class_order", "loss,draw,win"},
                {"sml.row_layout", "packed"},
            }};
            for (const auto& [key, wanted] : expected) {
                char* value = nullptr;
                check(api_->ModelMetadataLookupCustomMetadataMap(
                    metadata, allocator, key, &value));
                const bool dense = std::string_view(key) == "sml.row_layout" && value
                    && std::string_view(value) == "dense";
                if (!value || (std::string_view(value) != wanted && !dense)) {
                    if (value) allocator->Free(allocator, value);
                    throw std::invalid_argument(
                        "EAT ONNX graph metadata is incompatible");
                }
                // CUDA creates its single session in the constructor. Never mutate
                // the scheduler's answer during lazy TensorRT profile replacement.
                if (dense && execution_.provider == internal::OnnxProvider::Cuda) dense_cuda_ = true;
                allocator->Free(allocator, value);
            }
            // A prepared CUDA graph still has FP32 I/O. Inspect its arithmetic
            // declaration: neither auto-CUDA nor a strict provider may execute it.
            char* precision = nullptr;
            check(api_->ModelMetadataLookupCustomMetadataMap(
                metadata, allocator, "sml.cuda_precision", &precision));
            if (precision) {
                const bool allowed = execution_.permits_cuda_fp16
                    && std::string_view(precision) == "mixed-fp16";
                allocator->Free(allocator, precision);
                if (!allowed) throw std::invalid_argument(
                    "mixed-FP16 EAT graph requires SML_ONNX_PROVIDER=cuda-fp16");
            }
            const std::array<const char*, 2> required{
                "sml.model_config",
                "sml.source_checkpoint_sha256",
            };
            for (const char* key : required) {
                char* value = nullptr;
                check(api_->ModelMetadataLookupCustomMetadataMap(
                    metadata, allocator, key, &value));
                if (!value || std::string_view(value).empty()) {
                    if (value) allocator->Free(allocator, value);
                    throw std::invalid_argument(
                        "EAT ONNX graph metadata is incomplete");
                }
                allocator->Free(allocator, value);
            }
            api_->ReleaseModelMetadata(metadata);
        } catch (...) {
            api_->ReleaseModelMetadata(metadata);
            throw;
        }
    }

    void validate_value(
        const std::size_t index,
        const TensorSpec& expected,
        const bool input,
        OrtAllocator* allocator) const {
        char* raw_name = nullptr;
        OrtTypeInfo* type_info = nullptr;
        try {
            check(input
                ? api_->SessionGetInputName(session_, index, allocator, &raw_name)
                : api_->SessionGetOutputName(session_, index, allocator, &raw_name));
            if (!raw_name || std::string(raw_name) != expected.name) {
                throw std::invalid_argument("ONNX graph tensor names are incompatible");
            }
            allocator->Free(allocator, raw_name);
            raw_name = nullptr;
            check(input
                ? api_->SessionGetInputTypeInfo(session_, index, &type_info)
                : api_->SessionGetOutputTypeInfo(session_, index, &type_info));
            const OrtTensorTypeAndShapeInfo* tensor_info = nullptr;
            check(api_->CastTypeInfoToTensorInfo(type_info, &tensor_info));
            if (!tensor_info) {
                throw std::invalid_argument("ONNX graph contains a non-tensor value");
            }
            ONNXTensorElementDataType type{};
            std::size_t rank = 0;
            check(api_->GetTensorElementType(tensor_info, &type));
            check(api_->GetDimensionsCount(tensor_info, &rank));
            std::vector<std::int64_t> dimensions(rank);
            std::vector<const char*> symbols(rank);
            check(api_->GetDimensions(tensor_info, dimensions.data(), rank));
            check(api_->GetSymbolicDimensions(tensor_info, symbols.data(), rank));
            if (type != expected.type || dimensions != expected.dimensions
                || rank != expected.symbols.size()) {
                throw std::invalid_argument("ONNX graph tensor types or shapes are incompatible");
            }
            for (std::size_t axis = 0; axis < rank; ++axis) {
                const std::string symbol = symbols[axis] ? symbols[axis] : "";
                if (symbol != expected.symbols[axis]) {
                    throw std::invalid_argument(
                        "ONNX graph symbolic dimensions are incompatible");
                }
            }
            api_->ReleaseTypeInfo(type_info);
        } catch (...) {
            if (raw_name) allocator->Free(allocator, raw_name);
            if (type_info) api_->ReleaseTypeInfo(type_info);
            throw;
        }
    }

    template <typename T>
    void add_tensor(
        std::vector<OrtValue*>& tensors,
        const HostVector<T>& values,
        const std::size_t offset,
        const std::size_t count,
        const std::vector<std::int64_t>& shape,
        const ONNXTensorElementDataType type) const {
        OrtValue* value = nullptr;
        check(api_->CreateTensorWithDataAsOrtValue(
            values.get_allocator().pinned() ? pinned_info_ : memory_info_,
            const_cast<T*>(values.data() + offset), count * sizeof(T),
            shape.data(), shape.size(), type, &value));
        int is_tensor = 0;
        check(api_->IsTensor(value, &is_tensor));
        if (!is_tensor) {
            api_->ReleaseValue(value);
            throw std::runtime_error("ONNX Runtime did not create a tensor input");
        }
        tensors.push_back(value);
    }

    const float* checked_output(
        OrtValue* value,
        const std::vector<std::int64_t>& expected_shape,
        const char* name) const {
        if (!value) throw std::runtime_error(std::string(name) + " is missing");
        OrtTensorTypeAndShapeInfo* info = nullptr;
        check(api_->GetTensorTypeAndShape(value, &info));
        try {
            ONNXTensorElementDataType type{};
            std::size_t rank = 0;
            check(api_->GetTensorElementType(info, &type));
            check(api_->GetDimensionsCount(info, &rank));
            std::vector<std::int64_t> shape(rank);
            check(api_->GetDimensions(info, shape.data(), rank));
            if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
                || shape != expected_shape) {
                throw std::runtime_error(std::string(name) + " has an invalid shape or type");
            }
            void* data = nullptr;
            check(api_->GetTensorMutableData(value, &data));
            const std::size_t count = checked_product(
                {static_cast<std::size_t>(shape[0]),
                 static_cast<std::size_t>(shape[1])}, name);
            const float* floats = static_cast<const float*>(data);
            if (std::any_of(floats, floats + count, [](const float item) {
                    return !std::isfinite(item);
                })) {
                throw std::runtime_error(std::string(name) + " contains non-finite values");
            }
            api_->ReleaseTensorTypeAndShapeInfo(info);
            return floats;  // Valid until ReleaseValue(outputs[...]).
        } catch (...) {
            api_->ReleaseTensorTypeAndShapeInfo(info);
            throw;
        }
    }

    template <typename Values>
    void release_values(Values& values) const noexcept {
        if (!api_) return;
        for (OrtValue*& value : values) {
            if (value) api_->ReleaseValue(value);
            value = nullptr;
        }
    }
};

template <typename T>
HostVector<T> copy_pointer(
    const T* values,
    const std::size_t count,
    const char* field) {
    if (!values && count != 0) {
        throw std::invalid_argument(std::string(field) + " pointer is null");
    }
    if (count == 0) return {};
    return HostVector<T>(values, values + count);
}

EatPoolCardTokens pool_table(const float* values) {
    if (!values) throw std::invalid_argument("pool_card_tokens pointer is null");
    EatPoolCardTokens pool{};
    for (std::size_t card = 0; card < kCardCount; ++card) {
        std::copy_n(values + card * kEatEntityWidth, kEatEntityWidth, pool[card].begin());
    }
    return pool;
}

}  // namespace

class EatOnnxEvaluator::Impl {
public:
    Impl(
        const std::string& graph_path,
        const std::string& runtime_library_path,
        const EatPoolCardTokens& pool_card_tokens)
        : session_(graph_path, runtime_library_path, pool_card_tokens) {}

    EvaluationBatch evaluate(
        const std::span<const EatFeatureRow* const> rows, const RowLoop& loop) const {
        return session_.evaluate_rows(rows, loop);
    }

    bool uses_cuda() const noexcept { return session_.uses_cuda(); }
    bool uses_dense_cuda() const noexcept { return session_.uses_dense_cuda(); }

private:
    RuntimeSession session_;
};

EatOnnxEvaluator::EatOnnxEvaluator(
    const std::string& graph_path,
    const std::string& runtime_library_path,
    const EatPoolCardTokens& pool_card_tokens)
    : impl_(std::make_unique<Impl>(graph_path, runtime_library_path, pool_card_tokens)) {}

EatOnnxEvaluator::~EatOnnxEvaluator() = default;
EatOnnxEvaluator::EatOnnxEvaluator(EatOnnxEvaluator&&) noexcept = default;
EatOnnxEvaluator& EatOnnxEvaluator::operator=(EatOnnxEvaluator&&) noexcept = default;

EvaluationBatch EatOnnxEvaluator::evaluate(
    const std::span<const EatFeatureRow* const> rows, const RowLoop& loop) const {
    if (!impl_) throw std::logic_error("EAT ONNX evaluator was moved from");
    return impl_->evaluate(rows, loop);
}

bool EatOnnxEvaluator::uses_cuda() const {
    if (!impl_) throw std::logic_error("EAT ONNX evaluator was moved from");
    return impl_->uses_cuda();
}

bool EatOnnxEvaluator::uses_dense_cuda() const {
    if (!impl_) throw std::logic_error("EAT ONNX evaluator was moved from");
    return impl_->uses_dense_cuda();
}

OnnxExecutionInfo onnx_execution_info(const std::string& runtime_library_path) {
    if (runtime_library_path.empty()) {
        throw std::invalid_argument("ONNX Runtime library path is required");
    }
    const internal::OnnxExecution selected =
        internal::resolve_onnx_execution(runtime(runtime_library_path).api);
    OnnxExecutionInfo result{selected.resolved_provider, selected.configuration, {}};
    if (selected.provider == internal::OnnxProvider::Cuda) {
        result.provider_chain.push_back({
            "CUDAExecutionProvider", internal::cuda_provider_options()});
    }
    if (selected.provider != internal::OnnxProvider::TensorRt) {
        result.provider_chain.push_back({"CPUExecutionProvider", {}});
    }
    return result;
}

std::vector<TensorInterfaceSpec> eat_onnx_input_specs() {
    return describe(eat_input_specs());
}

std::vector<TensorInterfaceSpec> onnx_output_specs() {
    return describe(output_specs());
}

void evaluate_eat_onnx_tensors(
    const std::string& graph_path,
    const std::string& runtime_library_path,
    const std::size_t batch_size,
    const std::size_t candidate_width,
    const float* entity_tokens,
    const std::uint8_t* entity_masks,
    const float* candidate_action_tokens,
    const std::int64_t* entity_reference_indices,
    const std::uint8_t* action_masks,
    const float* decision_context,
    const std::uint8_t* eligible_nobles,
    const std::uint8_t* unknown_cards,
    const float* pool_card_tokens,
    float* policy_logits,
    float* wdl_logits,
    float* wdl_values) {
    EatTensorBatch batch;
    batch.batch_size = batch_size;
    batch.candidate_width = candidate_width;
    batch.entity_tokens = copy_pointer(
        entity_tokens,
        checked_product(
            {batch_size, kEatEntityCount, kEatEntityWidth}, "entity_tokens"),
        "entity_tokens");
    batch.entity_masks = copy_pointer(
        entity_masks,
        checked_product({batch_size, kEatEntityCount}, "entity_masks"),
        "entity_masks");
    batch.candidate_action_tokens = copy_pointer(
        candidate_action_tokens,
        checked_product(
            {batch_size, candidate_width, kEatCandidateWidth},
            "candidate_action_tokens"),
        "candidate_action_tokens");
    batch.entity_reference_indices = copy_pointer(
        entity_reference_indices,
        checked_product(
            {batch_size, candidate_width, kEatReferenceWidth},
            "entity_reference_indices"),
        "entity_reference_indices");
    batch.action_masks = copy_pointer(
        action_masks,
        checked_product({batch_size, candidate_width}, "action_masks"),
        "action_masks");
    batch.decision_context = copy_pointer(
        decision_context,
        checked_product({batch_size, kEatDecisionContextWidth}, "decision_context"),
        "decision_context");
    batch.eligible_nobles = copy_pointer(
        eligible_nobles,
        checked_product({batch_size, candidate_width, kVisibleNobleCount}, "eligible_nobles"),
        "eligible_nobles");
    batch.unknown_cards = copy_pointer(
        unknown_cards, checked_product({batch_size, kCardCount}, "unknown_cards"),
        "unknown_cards");
    const EatPoolCardTokens pool = pool_table(pool_card_tokens);
    // Reject malformed tensors before paying for an ONNX Runtime session; the
    // session revalidates the batch it is handed.
    batch.validate();
    RuntimeSession session(graph_path, runtime_library_path, pool);
    EvaluationBatch result = session.evaluate(batch);
    if (result.policy_logits.size() != batch_size * candidate_width
        || result.wdl_logits.size() != batch_size) {
        throw std::logic_error("ONNX Runtime returned an unexpected output size");
    }
    std::copy(result.policy_logits.begin(), result.policy_logits.end(), policy_logits);
    for (std::size_t row = 0; row < batch_size; ++row) {
        std::copy(result.wdl_logits[row].begin(), result.wdl_logits[row].end(),
                  wdl_logits + 3 * row);
        wdl_values[row] = wdl_scalar(result.wdl_logits[row]);
    }
}

}  // namespace cppsml
