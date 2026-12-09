cdef extern from "cppsml/search/search.hpp" namespace "cppsml":
    cppclass SearchProofConfig:
        pass
    cppclass SearchConfig:
        SearchConfig()
    cppclass SearchBeliefConfig:
        double temperature
        double floor
        uint8_t max_concealed


cdef extern from *:
    """
    #include "cppsml/search/search.hpp"
    #include "splendor/json.hpp"
    #include <stdexcept>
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
    static std::optional<cppsml::SearchBeliefConfig> sml_search_belief(const std::string& text) {
        return cppsml::parse_search_belief(splendor::Json::parse(text));
    }
    static std::string sml_resolve_belief(const std::string& text) {
        return cppsml::search_belief_json(sml_search_belief(text)).dump();
    }
    static std::string sml_resolve_proof(const std::string& text) {
        return cppsml::proof_config_json(sml_proof_config(text)).dump();
    }
    """
    SearchConfig sml_search_config(const string&) except +
    optional[SearchProofConfig] sml_proof_config(const string&) except +
    string sml_resolve_search(const string&) except +
    string sml_resolve_proof(const string&) except +
    optional[SearchBeliefConfig] sml_search_belief(const string&) except +
    string sml_resolve_belief(const string&) except +


cdef SearchConfig _search_config(object search) except *:
    return sml_search_config(_json_text(search))


cdef optional[SearchBeliefConfig] _search_belief(object belief) except *:
    """Null or a valid `{temperature, floor}` belief."""
    return sml_search_belief(_json_text(belief))


def _resolve_search(object raw):
    return _json.loads(sml_resolve_search(_json_text(raw)))


def _resolve_belief(object belief):
    """Null or the canonical belief object."""
    return _json.loads(sml_resolve_belief(_json_text(belief)))


def _resolve_proof(object raw):
    """Null or the canonical endgame-proof object; its owner validates it."""
    return _json.loads(sml_resolve_proof(_json_text(raw)))
