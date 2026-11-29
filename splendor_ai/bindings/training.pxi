from libcpp.algorithm cimport upper_bound

cdef extern from "cppsml/training/sampling.hpp" namespace "cppsml":
    void training_permutation(
        uint64_t sample_order_seed,
        uint64_t epoch_index,
        uint64_t* rows,
        size_t row_count,
    ) except + nogil
    void native_select_retained_rows "cppsml::select_retained_rows" (
        uint64_t seed,
        optional[uint64_t] group_quota,
        optional[uint64_t] row_budget,
        const uint64_t* start_coordinate,
        const uint8_t* orientation,
        const uint32_t* decision_ordinal,
        size_t row_count,
        uint8_t* retain,
    ) except + nogil
    void native_assign_split_groups "cppsml::assign_split_groups" (
        const string& prefix,
        const string& suffix,
        uint32_t train_weight,
        uint32_t validation_weight,
        uint32_t test_weight,
        const uint64_t* start_coordinate,
        size_t count,
        uint8_t* codes,
    ) except + nogil

cdef extern from "cppsml/training/policy_targets.hpp" namespace "cppsml":
    void native_clean_support_fallback "cppsml::clean_support_fallback" (
        const uint64_t* root_visit_totals,
        const uint64_t* noise_visit_totals,
        size_t row_count,
        uint8_t* fallback,
    ) except + nogil
    void native_noise_cleaned_policy_targets "cppsml::noise_cleaned_policy_targets" (
        const float* stored,
        const uint64_t* offsets,
        size_t row_count,
        const uint64_t* visit_counts,
        const uint64_t* noise_visit_counts,
        float* targets,
    ) except + nogil
    void native_reference_softened_policy_targets "cppsml::reference_softened_policy_targets" (
        const float* stored,
        const uint64_t* offsets,
        size_t row_count,
        const uint64_t* visit_counts,
        const uint64_t* noise_visit_counts,
        const uint8_t* eligible,
        const double* reference_entropy,
        double entropy_ratio,
        float* targets,
        double* mix,
    ) except + nogil


def _training_row_permutation(uint64_t sample_order_seed, uint64_t epoch_index, size_t row_count):
    """One epoch's native training row order of `[0, row_count)` as one int64 array."""
    import numpy as np
    rows = np.empty(row_count, dtype=np.int64)
    cdef uint64_t* data = <uint64_t*>_data(rows)
    with nogil:
        training_permutation(sample_order_seed, epoch_index, data, row_count)
    return rows


def _select_retained_rows(
    uint64_t seed,
    group_quota,
    row_budget,
    const uint64_t[::1] start_coordinate,
    const uint8_t[::1] orientation,
    const uint32_t[::1] decision_ordinal,
):
    import numpy as np
    cdef Py_ssize_t count = start_coordinate.shape[0]
    if orientation.shape[0] != count or decision_ordinal.shape[0] != count:
        raise ValueError("sampling row identity arrays have mismatched lengths")
    cdef optional[uint64_t] quota
    cdef optional[uint64_t] budget
    if group_quota is not None:
        quota = <uint64_t>group_quota
    if row_budget is not None:
        budget = <uint64_t>row_budget
    output = np.empty(count, dtype=np.uint8)
    cdef uint8_t[::1] retain = output
    cdef const uint64_t* starts = NULL
    cdef const uint8_t* seats = NULL
    cdef const uint32_t* ordinals = NULL
    cdef uint8_t* mask = NULL
    if count:
        starts, seats, ordinals = &start_coordinate[0], &orientation[0], &decision_ordinal[0]
        mask = &retain[0]
    with nogil:
        native_select_retained_rows(seed, quota, budget, starts, seats, ordinals, count, mask)
    return output.view(np.bool_)


def _assign_split_groups(
    bytes prefix, bytes suffix, uint32_t train_weight, uint32_t validation_weight,
    uint32_t test_weight, const uint64_t[::1] start_coordinate,
):
    """sml-group-split-v2 codes of contiguous uint64 start coordinates."""
    import numpy as np
    cdef Py_ssize_t count = start_coordinate.shape[0]
    output = np.empty(count, dtype=np.uint8)
    if not count:
        return output
    cdef uint8_t[::1] codes = output
    cdef string native_prefix = prefix
    cdef string native_suffix = suffix
    with nogil:
        native_assign_split_groups(
            native_prefix, native_suffix, train_weight, validation_weight, test_weight,
            &start_coordinate[0], count, &codes[0])
    return output


def _clean_support_fallback(
    const uint64_t[::1] root_visit_totals, const uint64_t[::1] noise_visit_totals
):
    """Rows whose effective counts fall back to raw visits under PUCT clean support."""
    import numpy as np
    cdef Py_ssize_t count = root_visit_totals.shape[0]
    if noise_visit_totals.shape[0] != count:
        raise ValueError("visit total arrays have mismatched lengths")
    output = np.empty(count, dtype=np.uint8)
    cdef uint8_t[::1] fallback = output
    if count:
        with nogil:
            native_clean_support_fallback(
                &root_visit_totals[0], &noise_visit_totals[0], count, &fallback[0])
    return output.view(np.bool_)


cdef Py_ssize_t _ragged_policy_rows(
    const float[::1] stored,
    const uint64_t[::1] offsets,
    const uint64_t[::1] visit_counts,
    const uint64_t[::1] noise_visit_counts,
) except -1:
    cdef Py_ssize_t rows = offsets.shape[0] - 1
    if rows < 0 or offsets[0] != 0:
        raise ValueError("policy target offsets must start at zero")
    cdef uint64_t candidates = offsets[rows]
    if (
        <uint64_t>stored.shape[0] != candidates
        or <uint64_t>visit_counts.shape[0] != candidates
        or <uint64_t>noise_visit_counts.shape[0] != candidates
    ):
        raise ValueError("policy target columns do not span the offsets")
    cdef Py_ssize_t row
    for row in range(rows):
        if offsets[row + 1] <= offsets[row]:
            raise ValueError("policy target rows need increasing offsets")
    return rows


def _noise_cleaned_policy_targets(
    const float[::1] stored,
    const uint64_t[::1] offsets,
    const uint64_t[::1] visit_counts,
    const uint64_t[::1] noise_visit_counts,
):
    """Candidate-aligned float32 targets under `sml-noise-cleaned-policy-target-v1`."""
    import numpy as np
    cdef Py_ssize_t rows = _ragged_policy_rows(stored, offsets, visit_counts, noise_visit_counts)
    output = np.empty(stored.shape[0], dtype=np.float32)
    cdef float[::1] targets = output
    if rows and stored.shape[0]:
        with nogil:
            native_noise_cleaned_policy_targets(
                &stored[0], &offsets[0], rows, &visit_counts[0], &noise_visit_counts[0],
                &targets[0])
    return output


def _reference_softened_policy_targets(
    const float[::1] stored,
    const uint64_t[::1] offsets,
    const uint64_t[::1] visit_counts,
    const uint64_t[::1] noise_visit_counts,
    const uint8_t[::1] eligible,
    const double[::1] reference_entropy,
    double entropy_ratio,
):
    """Candidate-aligned float32 targets under `sml-reference-softened-policy-target-v1`
    and each row's uniform mixing weight (NaN where the row keeps its stored target)."""
    import numpy as np
    cdef Py_ssize_t rows = _ragged_policy_rows(stored, offsets, visit_counts, noise_visit_counts)
    if eligible.shape[0] != rows or reference_entropy.shape[0] != rows:
        raise ValueError("softening row arrays do not match the offsets")
    targets_out = np.empty(stored.shape[0], dtype=np.float32)
    mix_out = np.empty(rows, dtype=np.float64)
    cdef float[::1] targets = targets_out
    cdef double[::1] mix = mix_out
    if rows and stored.shape[0]:
        with nogil:
            native_reference_softened_policy_targets(
                &stored[0], &offsets[0], rows, &visit_counts[0], &noise_visit_counts[0],
                &eligible[0], &reference_entropy[0], entropy_ratio, &targets[0], &mix[0])
    return targets_out, mix_out


def _ragged_candidate_indices(
    const int64_t[::1] begins, const int64_t[::1] counts, int64_t width
):
    """Build flat-column and padded-grid indices directly in owned NumPy buffers."""
    import numpy as np
    cdef Py_ssize_t row, column, position = 0
    if begins.shape[0] != counts.shape[0]:
        raise ValueError("candidate begins and counts must align")
    # NumPy owns allocation/size checks; keep bounds checks on native writes too.
    if np.any(np.asarray(counts) < 0):
        raise ValueError("candidate counts must be nonnegative")
    gather = np.empty(np.asarray(counts).sum(dtype=np.int64), dtype=np.int64)
    pad = np.empty_like(gather)
    cdef int64_t[::1] gather_view = gather
    cdef int64_t[::1] pad_view = pad
    cdef int64_t begin, base, count
    with nogil:
        for row in range(counts.shape[0]):
            begin = begins[row]
            base = row * width
            count = counts[row]
            for column in range(count):
                gather_view[position] = begin + column
                pad_view[position] = base + column
                position += 1
    return gather, pad


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline Py_ssize_t _segment_of(const int64_t[::1] bases, int64_t position) noexcept nogil:
    """The last part whose first row is at most `position`: with `position` below the
    total, that part holds it even when empty parts share its base."""
    cdef Py_ssize_t part = 0
    while part + 2 < bases.shape[0] and bases[part + 1] <= position:
        part += 1
    return part


@cython.boundscheck(False)
@cython.wraparound(False)
def _segmented_take(
    const uint64_t[::1] addresses,
    const int64_t[::1] bases,
    size_t row_bytes,
    const int64_t[::1] positions,
    out,
):
    """Copy row `positions[i]` of the parts concatenated in order into row `i` of `out`.

    Part `s` is C-contiguous at address `addresses[s]` and holds rows
    `bases[s]:bases[s + 1]` of `row_bytes` each; `out` is C-contiguous with
    `len(positions)` such rows. One pass, no index temporaries.
    """
    cdef uint8_t[::1] target = out.reshape(-1).view("uint8")
    cdef Py_ssize_t count = positions.shape[0], row, part
    cdef int64_t position
    cdef int64_t total = bases[bases.shape[0] - 1]
    cdef bint invalid = False
    if addresses.shape[0] + 1 != bases.shape[0]:
        raise ValueError("segment addresses and bases must align")
    if <size_t>target.shape[0] != <size_t>count * row_bytes:
        raise ValueError("segmented gather output has the wrong size")
    with nogil:
        for row in range(count):
            position = positions[row]
            if position < 0 or position >= total:
                invalid = True
                break
            part = _segment_of(bases, position)
            memcpy(
                &target[0] + row * row_bytes,
                <const uint8_t*><size_t>addresses[part] + (position - bases[part]) * row_bytes,
                row_bytes,
            )
    if invalid:
        raise IndexError("segmented row position is out of range")


ctypedef fused token_scalar:
    float
    uint8_t


@cython.boundscheck(False)
@cython.wraparound(False)
def _gather_token_rows(
    const int64_t[::1] starts,
    const uint64_t[:, ::1] pages,
    const int64_t[::1] positions,
    token_scalar[:, ::1] out,
):
    """Decode directly into packed rows, preserving float32 or uint8 storage. Codes of neighboring positions usually
    share a page (one decision's entities or choices); locate that page only once."""
    cdef Py_ssize_t n = pages.shape[0], page = 0, row
    cdef int64_t position
    cdef uint16_t code
    cdef size_t width = out.shape[1]
    if starts.shape[0] != n + 1 or pages.shape[1] != 3 or out.shape[0] != positions.shape[0]:
        raise ValueError("invalid token page directory or gather shape")
    with nogil:
        for row in range(positions.shape[0]):
            position = positions[row]
            if position < 0 or position >= starts[n]:
                with gil:
                    raise IndexError("token row outside cache")
            if position < starts[page] or position >= starts[page + 1]:
                page = upper_bound(&starts[0], &starts[0] + n, position) - &starts[0] - 1
            code = (<const uint16_t*><size_t>pages[page, 0])[position - starts[page]]
            if code >= pages[page, 2]:
                with gil:
                    raise ValueError("token code outside page dictionary")
            memcpy(&out[row, 0], <const token_scalar*><size_t>pages[page, 1] + code * width,
                   width * sizeof(token_scalar))


@cython.boundscheck(False)
@cython.wraparound(False)
def _segmented_spans(
    const uint64_t[::1] addresses,
    const int64_t[::1] bases,
    size_t item_bytes,
    const int64_t[::1] starts,
    const int64_t[::1] lengths,
    out,
):
    """Copy items `starts[i]:starts[i] + lengths[i]` of the parts concatenated in order,
    span after span, into `out`: part `s` holds items `bases[s]:bases[s + 1]` of
    `item_bytes` each at address `addresses[s]`, and no span crosses a part. One `memcpy`
    per span, no index temporaries."""
    cdef uint8_t[::1] target = out.reshape(-1).view("uint8")
    cdef Py_ssize_t count = starts.shape[0], span, part
    cdef int64_t start, length
    cdef size_t written = 0
    cdef bint invalid = False
    if addresses.shape[0] + 1 != bases.shape[0]:
        raise ValueError("segment addresses and bases must align")
    if lengths.shape[0] != count:
        raise ValueError("span starts and lengths must align")
    with nogil:
        for span in range(count):
            start = starts[span]
            length = lengths[span]
            if length == 0:
                continue
            part = _segment_of(bases, start)
            if (start < 0 or length < 0 or start + length > bases[part + 1]
                    or written + <size_t>length * item_bytes > <size_t>target.shape[0]):
                invalid = True
                break
            memcpy(
                &target[0] + written,
                <const uint8_t*><size_t>addresses[part] + (start - bases[part]) * item_bytes,
                length * item_bytes,
            )
            written += length * item_bytes
    if invalid:
        raise IndexError("segmented span is out of range")
    if written != <size_t>target.shape[0]:
        raise ValueError("segmented spans do not fill their output")


@cython.boundscheck(False)
@cython.wraparound(False)
def _segmented_offsets(
    const uint64_t[::1] addresses,
    const int64_t[::1] row_bases,
    const uint64_t[::1] candidate_bases,
    const int64_t[::1] positions,
):
    """Candidate offsets at `positions` of the parts' offset arrays concatenated as if
    their candidate arrays were: part `s` (uint64 offsets of `row_bases[s + 1] -
    row_bases[s]` rows, address `addresses[s]`) shifted by `candidate_bases[s]`. The end
    offset of the last row, `positions == row_bases[-1]`, is valid."""
    import numpy as np
    cdef Py_ssize_t count = positions.shape[0], row, part
    cdef int64_t position
    cdef int64_t total = row_bases[row_bases.shape[0] - 1]
    cdef bint invalid = False
    output = np.empty(count, dtype=np.uint64)
    cdef uint64_t[::1] values = output
    if addresses.shape[0] + 1 != row_bases.shape[0] or candidate_bases.shape[0] != addresses.shape[0]:
        raise ValueError("segment addresses and bases must align")
    with nogil:
        for row in range(count):
            position = positions[row]
            if position < 0 or position > total:
                invalid = True
                break
            part = _segment_of(row_bases, position)
            values[row] = (<const uint64_t*><size_t>addresses[part])[
                position - row_bases[part]] + candidate_bases[part]
    if invalid:
        raise IndexError("segmented offset position is out of range")
    return output
