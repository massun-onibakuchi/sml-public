#pragma once

#include "splendor/json.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/policy/action_law.hpp"
#include "cppsml/common/evaluator.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <variant>

// Published actors behind the search evaluator interface
// (docs/specs/experiment-system.md#actors).
namespace cppsml {

// Policy scores read under `law`.
struct EatOnnxActorFiles {
    std::string graph_path;
    PolicyLaw law{};
    bool operator==(const EatOnnxActorFiles&) const = default;
};

// docs/specs/nnue.md#actor
struct NnueActorFiles {
    std::string value_path;
    std::string policy_path;
    bool operator==(const NnueActorFiles&) const = default;
};

// `identity` is the payload digest every evaluation memo keys on.
struct ActorSource {
    std::variant<EatOnnxActorFiles, NnueActorFiles> files;
    std::string identity;
    bool operator==(const ActorSource&) const = default;
};

// `{family: "eat", graph, law, identity}` or `{family: "nnue", value, policy, identity}`.
ActorSource parse_actor_source(const splendor::Json& raw);

// NNUE logits are a leaf law.
PolicyLaw actor_policy_law(const ActorSource& actor);

// Thread counts include the caller; a shared CPU evaluator keeps one to avoid oversubscription.
struct ActorRuntime {
    std::string onnx_runtime_library;
    std::size_t cuda_feature_threads = 1;
    std::size_t cpu_inference_threads = 1;
};

// `exclusive` (EAT on CUDA) serializes calls: each worker opens its own. Otherwise thread-safe
// and shared.
struct OpenedActor {
    std::shared_ptr<SearchEvaluator> evaluator;
    bool exclusive{};
};

// Throws when files do not load or bind another catalog or row layout.
OpenedActor open_actor(const ActorSource& actor, const Catalog& catalog, const ActorRuntime& runtime);

}  // namespace cppsml
