#pragma once

#include "cppsml/actor/actor.hpp"
#include "cppsml/play/turn.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace cppsml {

// The driver over an opened actor's own evaluator, searching without returning to its caller
// until stopped or its limit is due.
class TurnSearchPlayer {
public:
    TurnSearchPlayer(
        const std::string& catalog_path,
        std::uint32_t max_game_plies,
        std::uint8_t seat,
        const ActorSource& actor,
        const std::string& runtime_library_path,
        const SearchConfig& search,
        const std::optional<SearchBeliefConfig>& belief,
        std::uint32_t leaf_batch);
    ~TurnSearchPlayer();

    // `stop` is read before every round, like `limit`.
    TurnSearchReport search(
        const TurnSearchRoot& root,
        const SearchStop& stop,
        std::uint32_t root_visit_limit,
        SearchLimit* limit = nullptr);

    // Builds the model session (TensorRT can take seconds) before any clock runs.
    void warm(const TurnSearchRoot& root);
    const Catalog& catalog() const noexcept { return driver_->catalog(); }

private:
    std::shared_ptr<SearchEvaluator> evaluator_;
    std::unique_ptr<TurnSearchDriver> driver_;
};

}  // namespace cppsml
