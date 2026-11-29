#pragma once

#include "splendor/json.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/policy/action_law.hpp"
#include "cppsml/common/evaluator.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <variant>

// Published policy-value actors as native drivers open them (docs/specs/experiment-system.md
// #actors): each model family's files behind the search evaluator interface, so arenas,
// self-play, fixed-state targets and boards compose an actor without naming its family.
namespace cppsml {

// An EAT actor: its ONNX graph, whose policy scores are read under `law`, on ONNX Runtime.
struct EatOnnxActorFiles {
    std::string graph_path;
    PolicyLaw law{};
    bool operator==(const EatOnnxActorFiles&) const = default;
};

// An NNUE actor: its integer value and policy weights (docs/specs/nnue.md#actor).
struct NnueActorFiles {
    std::string value_path;
    std::string policy_path;
    bool operator==(const NnueActorFiles&) const = default;
};

// One published actor: its family's files and the identity its evaluations carry, the
// artifact's payload digest, which every evaluation memo keys on.
struct ActorSource {
    std::variant<EatOnnxActorFiles, NnueActorFiles> files;
    std::string identity;
    bool operator==(const ActorSource&) const = default;
};

// An actor's native description, as its published artifact writes it: `{family: "eat",
// graph, law, identity}` or `{family: "nnue", value, policy, identity}`.
ActorSource parse_actor_source(const splendor::Json& raw);

// The policy law of an actor's logits: an EAT graph's own; NNUE logits are a leaf law.
PolicyLaw actor_policy_law(const ActorSource& actor);

// Whether opening `actor` needs ONNX Runtime.
bool actor_uses_onnx_runtime(const ActorSource& actor);

// What opening an actor may need: ONNX Runtime's library (EAT actors) and, on CUDA, the
// threads an evaluation may use for its features, the caller included.
struct ActorRuntime {
    std::string onnx_runtime_library;
    std::size_t cuda_feature_threads = 1;
};

// An opened actor. An `exclusive` evaluator (an EAT graph on CUDA) serializes its calls on
// an accelerator: each driver worker that plays the actor opens its own and spreads its CPU
// phase over its share of the hardware threads. Any other evaluator is safe to call from
// any number of threads at once and is shared by every worker.
struct OpenedActor {
    std::shared_ptr<SearchEvaluator> evaluator;
    bool exclusive{};
};

// Opens `actor`'s evaluator for `catalog`. Throws when its files do not load, or bind
// another catalog or row layout.
OpenedActor open_actor(const ActorSource& actor, const Catalog& catalog, const ActorRuntime& runtime);

}  // namespace cppsml
