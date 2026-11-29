cdef extern from "cppsml/rule/rule_policy.hpp" namespace "cppsml":
    cppclass TeacherConfig:
        pass
    # `std::variant` of the rule policies' configurations.
    cppclass RulePolicy:
        RulePolicy() except +


cdef extern from *:
    """
    #include "cppsml/common/contracts.hpp"
    #include "cppsml/rule/rule_policy.hpp"
    #include <stdexcept>
    static cppsml::RulePolicy sml_rule_policy(const std::string& text) {
        return cppsml::parse_rule_policy(splendor::Json::parse(text));
    }
    static cppsml::TeacherConfig sml_teacher_config(const std::string& text) {
        const cppsml::RulePolicy policy = sml_rule_policy(text);
        const auto* teacher = std::get_if<cppsml::TeacherConfig>(&policy);
        if (!teacher) throw std::invalid_argument("unsupported teacher contract");
        return *teacher;
    }
    // The canonical resolved form of a rule policy, checked by its native validator;
    // `teacher` admits only the teacher, the one rule policy that supplies targets.
    static std::string sml_resolve_rule_policy(const std::string& text, bool teacher) {
        const cppsml::RulePolicy policy = sml_rule_policy(text);
        if (teacher && !std::holds_alternative<cppsml::TeacherConfig>(policy)) {
            throw std::invalid_argument("unsupported teacher contract");
        }
        const cppsml::ValidationResult result = cppsml::validate_rule_policy(policy);
        if (!result.valid) throw std::invalid_argument(result.message);
        return cppsml::rule_policy_json(policy).dump();
    }
    """
    RulePolicy sml_rule_policy(const string&) except +
    TeacherConfig sml_teacher_config(const string&) except +
    string sml_resolve_rule_policy(const string&, bint) except +


cdef RulePolicy _rule_policy(object raw) except *:
    return sml_rule_policy(_json_text(raw))


def _resolve_rule_policy(object raw, bint teacher=False):
    """The canonical resolved form of a rule policy (`cppsml::parse_rule_policy`), checked
    natively; `teacher` admits only the teacher."""
    return _json.loads(sml_resolve_rule_policy(_json_text(raw), teacher))
