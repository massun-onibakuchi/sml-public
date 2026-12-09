cdef extern from "cppsml/policy/action_law.hpp" namespace "cppsml":
    cppclass StageReference:
        optional[double] null_share


cdef StageReference _stage_reference_of(null_share):
    """Uniform per stage; a non-None `null_share` is the null's share of the take family."""
    cdef StageReference reference
    if null_share is not None:
        reference.null_share = <double>null_share
    return reference


cdef extern from "cppsml/bindings/arena.hpp" namespace "cppsml::bindings":
    void write_stage_reference(
        size_t, const int64_t*, const uint8_t*, const uint16_t*, const uint8_t*,
        const StageReference&, float*,
    ) except + nogil


def _stage_reference(candidate_offsets, tree_family, tree_intent, null_take, null_share):
    """Float32 `[candidates, 3]` stage-reference log masses (family, intent in family,
    parameter in intent); `null_share` None makes the null an ordinary gain."""
    offsets = np.ascontiguousarray(candidate_offsets, dtype=np.int64)
    family = np.ascontiguousarray(tree_family, dtype=np.uint8)
    intent = np.ascontiguousarray(tree_intent, dtype=np.uint16)
    null = np.ascontiguousarray(null_take)
    if null.dtype == np.bool_:
        null = null.view(np.uint8)
    null = np.ascontiguousarray(null, dtype=np.uint8)
    decisions = len(offsets) - 1
    if decisions < 0 or offsets[-1] != len(family) or len(intent) != len(family) \
            or len(null) != len(family):
        raise ValueError("the tree columns are not aligned to the candidate offsets")
    out = np.empty((len(family), 3), dtype=np.float32)
    cdef StageReference reference = _stage_reference_of(null_share)
    cdef size_t count = decisions
    cdef const int64_t* offset_data = <const int64_t*>_data(offsets)
    cdef const uint8_t* family_data = <const uint8_t*>_data(family)
    cdef const uint16_t* intent_data = <const uint16_t*>_data(intent)
    cdef const uint8_t* null_data = <const uint8_t*>_data(null)
    cdef float* out_data = <float*>_data(out)
    with nogil:
        write_stage_reference(
            count, offset_data, family_data, intent_data, null_data, reference, out_data)
    return out
