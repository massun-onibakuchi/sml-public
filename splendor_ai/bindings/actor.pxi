cdef extern from "cppsml/actor/actor.hpp" namespace "cppsml":
    cppclass ActorSource:
        ActorSource() except +


cdef extern from *:
    """
    #include "cppsml/actor/actor.hpp"
    // `std::variant` has no Cython spelling; each family's source is built in one step.
    static cppsml::ActorSource sml_eat_actor(
        const std::string& graph_path, const std::string& law, const std::string& identity) {
        return {cppsml::EatOnnxActorFiles{graph_path, cppsml::policy_law_named(law)}, identity};
    }
    static cppsml::ActorSource sml_nnue_actor(
        const std::string& value_path, const std::string& policy_path,
        const std::string& identity) {
        return {cppsml::NnueActorFiles{value_path, policy_path}, identity};
    }
    """
    ActorSource sml_eat_actor(const string&, const string&, const string&) except +
    ActorSource sml_nnue_actor(const string&, const string&, const string&) except +


cdef ActorSource _actor_source(dict actor) except *:
    """The native source of a published actor's `native` description: its family's files
    and its payload digest as the evaluator identity."""
    identity = actor["identity"].encode("utf-8")
    if actor["family"] == "eat":
        return sml_eat_actor(
            actor["graph"].encode("utf-8"), actor["law"].encode("utf-8"), identity)
    if actor["family"] == "nnue":
        return sml_nnue_actor(
            actor["value"].encode("utf-8"), actor["policy"].encode("utf-8"), identity)
    raise ValueError("unsupported actor family")
