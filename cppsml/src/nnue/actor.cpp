#include "cppsml/nnue/actor.hpp"

#include <stdexcept>
#include <utility>

namespace cppsml {

NnueActorEvaluator::NnueActorEvaluator(NnueNetwork value, NnuePolicyNetwork policy, std::string identity)
    : value_(std::move(value)), policy_(std::move(policy)), identity_(std::move(identity)) {
    if (!(value_.layout() == policy_.layout().state())) {
        throw std::invalid_argument("the NNUE value and policy networks index different row layouts");
    }
    if (value_.catalog().payload_sha256() != policy_.catalog().payload_sha256()) {
        throw std::invalid_argument("the NNUE value and policy networks index different catalogs");
    }
}

std::vector<SearchEvaluation> NnueActorEvaluator::evaluate(const std::span<const SearchEvaluationInput> inputs) {
    std::vector<SearchEvaluation> out(inputs.size());
    NnueFrames frames;
    for (std::size_t index = 0; index < inputs.size(); ++index) {
        const SearchEvaluationInput& input = inputs[index];
        const PlayerView& view = input.view;
        extract_nnue_rows(view, value_.catalog(), value_.layout(), frames);
        if (input.need != EvaluationNeed::Policy) {
            const std::array<float, kMaxPlayers> shares = value_.win_shares(view, frames);
            const float seats = static_cast<float>(view.state().player_count);
            for (std::uint8_t seat = 0; seat < view.state().player_count; ++seat) {
                out[index].utility[seat] = (seats * shares[seat] - 1.0F) / (seats - 1.0F);
            }
        }
        // A utility-only input defers its logits: they cost several times the utilities,
        // and search never reads the priors of most decisions it expands.
        if (input.need != EvaluationNeed::Utility) {
            policy_.logits(view, input.choices, frames.frames[0], out[index].policy_logits);
        }
    }
    return out;
}

}  // namespace cppsml
