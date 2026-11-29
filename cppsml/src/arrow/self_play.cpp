#include "cppsml/arrow/self_play.hpp"
#include "cppsml/arrow/states.hpp"
#include "cppsml/episode/start.hpp"

#include "schema_internal.hpp"
#include "self_play_internal.hpp"
#include "nanoarrow/nanoarrow.h"

#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace cppsml::arrow {
namespace {

// One self-play run played on a background thread into two source-ordered Arrow streams.
// Each episode's decisions become one compact array the moment it finishes, so its
// records never outlive it; the decision stream hands those arrays out in source order
// as soon as every earlier episode has finished and releases them to its consumer. The
// episode stream yields one array once the run has finished, so a consumer reads the
// decision stream first.
class SelfPlayStream final : public SelfPlayEpisodeSink {
public:
    SelfPlayStream(
        Catalog catalog,
        const std::uint32_t max_game_plies,
        const ActorSource& generator,
        const std::string& runtime_library_path,
        const SearchConfig& search_config,
        const std::optional<PlayoutCap>& playout_cap,
        const std::uint64_t execution_root,
        std::vector<EpisodeStart> starts,
        const std::uint16_t concurrent_games,
        const std::uint16_t parallel_workers)
        : catalog_(std::move(catalog)),
          run_(catalog_,
               max_game_plies,
               generator,
               runtime_library_path,
               search_config,
               playout_cap,
               execution_root,
               std::move(starts),
               concurrent_games,
               parallel_workers),
          decisions_(run_.episode_count()),
          episodes_(run_.episode_count()) {
        for (ArrowArray& array : decisions_) array.release = nullptr;
    }

    SelfPlayStream(const SelfPlayStream&) = delete;
    SelfPlayStream& operator=(const SelfPlayStream&) = delete;

    ~SelfPlayStream() override {
        stop_.store(true, std::memory_order_relaxed);
        if (thread_.joinable()) thread_.join();
        for (ArrowArray& array : decisions_) {
            if (array.release) array.release(&array);
        }
    }

    void start() {
        thread_ = std::thread([this] { generate(); });
    }

    void finish(
        const std::size_t job,
        SelfPlayEpisodeRecord episode,
        std::vector<SelfPlayDecisionRecord> decisions) override {
        ArrowArray array{};
        array.release = nullptr;
        try {
            if (!decisions.empty()) build_self_play_decision_array(decisions, &array);
        } catch (...) {
            stop_.store(true, std::memory_order_relaxed);
            throw;
        }
        decisions = {};
        {
            const std::lock_guard lock(mutex_);
            ArrowArrayMove(&array, &decisions_[job]);
            episodes_[job] = std::move(episode);
        }
        ready_.notify_all();
    }

    // The next nonempty episode's decisions in source order, or the end of the stream.
    int next_decisions(ArrowArray* out, std::string& error) {
        std::unique_lock lock(mutex_);
        while (true) {
            while (next_job_ < episodes_.size() && episodes_[next_job_]) {
                ArrowArray& array = decisions_[next_job_++];
                if (array.release) {
                    ArrowArrayMove(&array, out);
                    return 0;
                }
            }
            if (next_job_ == episodes_.size()) {
                out->release = nullptr;
                return 0;
            }
            if (finished_) return fail(error);
            ready_.wait(lock);
        }
    }

    // Every episode in source order as one array, once the run has finished.
    int next_episodes(ArrowArray* out, std::string& error) {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [this] { return finished_; });
        if (!failure_.empty()) return fail(error);
        if (episodes_emitted_) {
            out->release = nullptr;
            return 0;
        }
        std::vector<SelfPlayEpisodeRecord> episodes;
        episodes.reserve(episodes_.size());
        for (const std::optional<SelfPlayEpisodeRecord>& episode : episodes_) {
            episodes.push_back(*episode);
        }
        lock.unlock();
        try {
            build_self_play_episode_array(episodes, out);
        } catch (const std::exception& exception) {
            error = exception.what();
            return EIO;
        }
        episodes_emitted_ = true;
        return 0;
    }

private:
    void generate() noexcept {
        std::string failure;
        try {
            run_.run(*this, stop_);
        } catch (const std::exception& exception) {
            failure = exception.what();
        } catch (...) {
            failure = "self-play generation failed";
        }
        {
            const std::lock_guard lock(mutex_);
            for (const std::optional<SelfPlayEpisodeRecord>& episode : episodes_) {
                if (failure.empty() && !episode) failure = "self-play stopped before every episode";
            }
            failure_ = std::move(failure);
            finished_ = true;
        }
        ready_.notify_all();
    }

    int fail(std::string& error) const {
        error = failure_;
        return EIO;
    }

    Catalog catalog_;
    SelfPlayRun run_;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::vector<ArrowArray> decisions_;
    // Set once an episode finishes; its decisions are then final.
    std::vector<std::optional<SelfPlayEpisodeRecord>> episodes_;
    std::size_t next_job_{};
    bool finished_{};
    bool episodes_emitted_{};
    std::string failure_;
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

struct StreamHandle {
    std::shared_ptr<SelfPlayStream> state;
    bool decisions{};
    std::string error;
};

StreamHandle& handle_of(ArrowArrayStream* stream) {
    return *static_cast<StreamHandle*>(stream->private_data);
}

int get_schema(ArrowArrayStream* stream, ArrowSchema* out) {
    StreamHandle& handle = handle_of(stream);
    ArrowSchemaInit(out);
    try {
        if (handle.decisions) {
            arrow_internal::configure_self_play_decision_schema(out);
        } else {
            arrow_internal::configure_self_play_episode_schema(out);
        }
    } catch (const std::exception& exception) {
        if (out->release) out->release(out);
        handle.error = exception.what();
        return EINVAL;
    }
    return 0;
}

int get_next(ArrowArrayStream* stream, ArrowArray* out) {
    StreamHandle& handle = handle_of(stream);
    return handle.decisions ? handle.state->next_decisions(out, handle.error)
                            : handle.state->next_episodes(out, handle.error);
}

const char* get_last_error(ArrowArrayStream* stream) {
    const std::string& error = handle_of(stream).error;
    return error.empty() ? nullptr : error.c_str();
}

void release(ArrowArrayStream* stream) {
    delete static_cast<StreamHandle*>(stream->private_data);
    stream->release = nullptr;
}

void* make_stream(std::shared_ptr<SelfPlayStream> state, const bool decisions) {
    auto handle = std::make_unique<StreamHandle>();
    handle->state = std::move(state);
    handle->decisions = decisions;
    auto* stream = new ArrowArrayStream{};
    stream->get_schema = get_schema;
    stream->get_next = get_next;
    stream->get_last_error = get_last_error;
    stream->release = release;
    stream->private_data = handle.release();
    return stream;
}

}  // namespace

ArrowStreamPair generate_self_play_arrow(
    const std::string& catalog_path,
    const std::uint32_t max_game_plies,
    const ActorSource& generator,
    const std::string& runtime_library_path,
    const SearchConfig& search_config,
    const std::optional<PlayoutCap>& playout_cap,
    const std::uint64_t execution_root,
    const std::uint64_t group_count,
    void* selected_state_stream,
    const std::uint64_t state_count,
    const std::uint16_t concurrent_games,
    const std::uint16_t parallel_workers) {
    Catalog catalog = Catalog::load(catalog_path);
    std::vector<EpisodeStart> starts = selected_state_stream
        ? decode_selected_start_states(
              selected_state_stream,
              selected_start_coordinates(
                  execution_root, "group-start", 0, group_count, state_count))
        : self_play_initial_setup_starts(catalog, max_game_plies, execution_root, group_count);
    auto state = std::make_shared<SelfPlayStream>(
        std::move(catalog),
        max_game_plies,
        generator,
        runtime_library_path,
        search_config,
        playout_cap,
        execution_root,
        std::move(starts),
        concurrent_games,
        parallel_workers);
    ArrowStreamPair output;
    output.decisions = make_stream(state, true);
    try {
        output.episodes = make_stream(state, false);
    } catch (...) {
        release_arrow_stream(output.decisions);
        throw;
    }
    state->start();
    return output;
}

}  // namespace cppsml::arrow
