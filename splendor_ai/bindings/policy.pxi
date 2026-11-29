cdef extern from "cppsml/policy/action_law.hpp" namespace "cppsml":
    cppclass StageReference:
        optional[double] null_share


cdef StageReference _stage_reference_of(null_share):
    """The declared stage reference: uniform per stage, the null holding `null_share` of
    the take family when it is not None (validated natively where it is used)."""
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
    """Every recorded decision's stage reference (`write_stage_reference`) under the
    declared reference with `null_share` (None: the null is an ordinary gain): float32
    `[candidates, 3]` log masses of each candidate's family, intent within its family and
    parameter within its intent, written natively from the row columns."""
    import numpy as np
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
