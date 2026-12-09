#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace cppsml::bindings {

struct NamedIndex {
    std::string name;
    std::size_t value;
};

// Entity rows `[first, end)` that reference `column` may name.
struct EatReferenceRangeSpec {
    std::size_t column;
    std::size_t first;
    std::size_t end;
    std::string kind;
};

// Python reads every layout number from here.
std::vector<NamedIndex> eat_layout();
std::vector<NamedIndex> eat_entity_columns();
std::vector<std::string> eat_entity_kinds();
std::vector<std::string> eat_card_zones();
std::vector<EatReferenceRangeSpec> eat_reference_ranges();
// Row-major `[card_count, entity_width]`.
void write_eat_pool_card_tokens(const std::string& catalog_path, float* out);

}  // namespace cppsml::bindings
