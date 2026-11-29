cdef extern from "cppsml/actor/actor.hpp" namespace "cppsml":
    cppclass ActorSource:
        ActorSource() except +


cdef extern from *:
    """
    #include "cppsml/actor/actor.hpp"
    static cppsml::ActorSource sml_actor_source(const std::string& text) {
        return cppsml::parse_actor_source(splendor::Json::parse(text));
    }
    """
    ActorSource sml_actor_source(const string&) except +


cdef ActorSource _actor_source(dict actor) except *:
    """The native source of a published actor's `native` description
    (`cppsml::parse_actor_source`)."""
    return sml_actor_source(_json_text(actor))
