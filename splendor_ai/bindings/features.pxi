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
    void write_eat_pool_card_tokens(const string&, float*) except + nogil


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
cdef dict _EAT_LAYOUT = dict(EAT_LAYOUT)
EAT_ENTITY_COLUMNS = _named_indices(native_eat_entity_columns())
EAT_ENTITY_KINDS = _names(native_eat_entity_kinds())
EAT_CARD_ZONES = _names(native_eat_card_zones())
EAT_REFERENCE_RANGES = _reference_ranges(native_eat_reference_ranges())

cdef dict _POOL_CARD_TOKENS_CACHE = {}


def _eat_pool_card_tokens(str catalog_path):
    """`[card_count, entity_width]` float32."""
    stat = _os.stat(catalog_path)
    key = (catalog_path, stat.st_mtime_ns, stat.st_size)
    cached = _POOL_CARD_TOKENS_CACHE.get(key)
    if cached is not None:
        return cached.copy()
    cdef string native_path = catalog_path.encode("utf-8")
    out = np.empty((_EAT_LAYOUT["card_count"], _EAT_LAYOUT["entity_width"]), dtype=np.float32)
    cdef float[:, ::1] out_view = out
    with nogil:
        write_eat_pool_card_tokens(native_path, &out_view[0, 0])
    if len(_POOL_CARD_TOKENS_CACHE) >= 8:
        _POOL_CARD_TOKENS_CACHE.clear()
    _POOL_CARD_TOKENS_CACHE[key] = out.copy()
    return out


def _extract_eat_features_arrow(str catalog_path, uint32_t max_game_plies, decision_reader):
    cdef bytes path_bytes = catalog_path.encode("utf-8")
    cdef string native_path = path_bytes
    input_capsule = decision_reader.__arrow_c_stream__()
    cdef void* input_stream = _stream_pointer(input_capsule, "decision_reader")
    cdef void* output = extract_eat_feature_arrow(input_stream, native_path, max_game_plies)
    return _export_stream(output)
