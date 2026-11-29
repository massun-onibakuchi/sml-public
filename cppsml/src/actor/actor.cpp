#include "cppsml/actor/actor.hpp"

#include "cppsml/inference/search_evaluator.hpp"
#include "cppsml/nnue/actor.hpp"

#include <type_traits>
#include <utility>

namespace cppsml {

PolicyLaw actor_policy_law(const ActorSource& actor) {
    if (const auto* eat = std::get_if<EatOnnxActorFiles>(&actor.files)) return eat->law;
    return PolicyLaw::Leaf;
}

bool actor_uses_onnx_runtime(const ActorSource& actor) {
    return std::holds_alternative<EatOnnxActorFiles>(actor.files);
}

OpenedActor open_actor(const ActorSource& actor, const Catalog& catalog, const ActorRuntime& runtime) {
    return std::visit(
        [&](const auto& files) -> OpenedActor {
            using Files = std::decay_t<decltype(files)>;
            if constexpr (std::is_same_v<Files, EatOnnxActorFiles>) {
                auto evaluator = std::make_shared<EatOnnxSearchEvaluator>(
                    files.graph_path, runtime.onnx_runtime_library, actor.identity, files.law,
                    catalog, runtime.cuda_feature_threads);
                const bool exclusive = evaluator->uses_cuda();
                return {std::move(evaluator), exclusive};
            } else {
                return {
                    std::make_shared<NnueActorEvaluator>(
                        NnueNetwork::load(files.value_path, catalog),
                        NnuePolicyNetwork::load(files.policy_path, catalog), actor.identity),
                    false};
            }
        },
        actor.files);
}

}  // namespace cppsml
