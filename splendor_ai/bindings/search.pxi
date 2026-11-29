cdef extern from "cppsml/search/search.hpp" namespace "cppsml":
    cppclass SearchProofConfig:
        pass
    cppclass SearchConfig:
        SearchConfig()


cdef extern from *:
    """
    #include "cppsml/search/search.hpp"
    #include "splendor/json.hpp"
    #include <stdexcept>
    // Configurations cross from Python as JSON text; the native parser is their one reader
    // and the canonical writer their one resolved form.
    static cppsml::SearchConfig sml_search_config(const std::string& text) {
        return cppsml::parse_search_config(splendor::Json::parse(text));
    }
    static std::optional<cppsml::SearchProofConfig> sml_proof_config(const std::string& text) {
        return cppsml::parse_proof_config(splendor::Json::parse(text));
    }
    static void sml_require_valid(const cppsml::ValidationResult& result) {
        if (!result.valid) throw std::invalid_argument(result.message);
    }
    static std::string sml_resolve_search(const std::string& text) {
        const cppsml::SearchConfig config = sml_search_config(text);
        sml_require_valid(cppsml::validate_search_config(config));
        return cppsml::search_config_json(config).dump();
    }
    // The shape only: its owner (the search or the raw arena player) validates its values.
    static std::string sml_resolve_proof(const std::string& text) {
        return cppsml::proof_config_json(sml_proof_config(text)).dump();
    }
    """
    SearchConfig sml_search_config(const string&) except +
    optional[SearchProofConfig] sml_proof_config(const string&) except +
    string sml_resolve_search(const string&) except +
    string sml_resolve_proof(const string&) except +


cdef SearchConfig _search_config(object search) except *:
    return sml_search_config(_json_text(search))


def _resolve_search(object raw):
    """The canonical resolved form of a search configuration (`parse_search_config`),
    checked by the native validator."""
    return _json.loads(sml_resolve_search(_json_text(raw)))


def _resolve_proof(object raw):
    """Null, or the canonical endgame-proof object; its owner's validator checks it."""
    return _json.loads(sml_resolve_proof(_json_text(raw)))
