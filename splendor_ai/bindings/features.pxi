cdef extern from "cppsml/bindings/core.hpp" namespace "cppsml::bindings":
    cppclass NamedIndex:
        string name
        size_t value
    cppclass EatReferenceRangeSpec:
        size_t column
        size_t first
        size_t end
        string kind
    vector[NamedIndex] native_eat_layout "cppsml::bindings::eat_layout" () except +
    vector[NamedIndex] native_eat_entity_columns "cppsml::bindings::eat_entity_columns" () except +
    vector[string] native_eat_entity_kinds "cppsml::bindings::eat_entity_kinds" () except +
    vector[string] native_eat_card_zones "cppsml::bindings::eat_card_zones" () except +
    vector[EatReferenceRangeSpec] native_eat_reference_ranges "cppsml::bindings::eat_reference_ranges" () except +
    vector[float] native_eat_pool_card_tokens "cppsml::bindings::eat_pool_card_tokens" (const string&) except +


cdef extern from "cppsml/arrow/features.hpp" namespace "cppsml::arrow":
    void* extract_eat_feature_arrow(
        void* decision_stream,
        const string& catalog_path,
        uint32_t max_game_plies,
    ) except +


cdef _named_indices(const vector[NamedIndex]& indices):
    cdef size_t index
    cdef list rows = []
    for index in range(indices.size()):
        rows.append((indices[index].name.decode("ascii"), indices[index].value))
    return tuple(rows)


cdef _reference_ranges(const vector[EatReferenceRangeSpec]& ranges):
    cdef size_t index
    cdef list rows = []
    for index in range(ranges.size()):
        rows.append((
            ranges[index].column,
            ranges[index].first,
            ranges[index].end,
            ranges[index].kind.decode("ascii"),
        ))
    return tuple(rows)


EAT_LAYOUT = _named_indices(native_eat_layout())
EAT_ENTITY_COLUMNS = _named_indices(native_eat_entity_columns())
EAT_ENTITY_KINDS = _names(native_eat_entity_kinds())
EAT_CARD_ZONES = _names(native_eat_card_zones())
EAT_REFERENCE_RANGES = _reference_ranges(native_eat_reference_ranges())


def _eat_pool_card_tokens(str catalog_path):
    """The extractor's pool table of the catalog: `[card_count, entity_width]` float32."""
    import numpy as np
    cdef vector[float] flat = native_eat_pool_card_tokens(catalog_path.encode("utf-8"))
    layout = dict(EAT_LAYOUT)
    return _row_array(flat.data(), flat.size(), np.float32,
                      (layout["card_count"], layout["entity_width"]))


def _extract_eat_features_arrow(str catalog_path, uint32_t max_game_plies, decision_reader):
    cdef bytes path_bytes = catalog_path.encode("utf-8")
    cdef string native_path = path_bytes
    input_capsule = decision_reader.__arrow_c_stream__()
    cdef void* input_stream = _stream_pointer(input_capsule, "decision_reader")
    cdef void* output = extract_eat_feature_arrow(input_stream, native_path, max_game_plies)
    return _export_stream(output)
