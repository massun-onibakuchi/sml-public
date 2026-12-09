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
    # Declared without `const` on the templated columns: Cython deduces `const T` from const
    # memoryviews, a specialization the library does not instantiate.
    void regularised_policy_targets[V, Q, P, R](
        const int64_t* offsets, size_t rows, V* visits, Q* q, P* prior,
        R* value, const uint8_t* rewrite, const float* stored, float* targets,
    ) except + nogil
    void policy_surprise_kl[T, P](
        const int64_t* offsets, size_t rows,
        T* target, P* prior, double* surprise,
    ) except + nogil
    void native_trajectory_value_targets "cppsml::trajectory_value_targets" (
        const int64_t* game,
        const uint8_t* seat,
        const uint8_t* phase,
        const uint8_t* resolved,
        const float* score,
        const float* root,
        size_t rows,
        double td_lambda,
        const uint32_t* horizons,
        size_t horizon_count,
        float* td_out,
        float* future_out,
    ) except + nogil
    void native_ppo_lambda_returns "cppsml::ppo_lambda_returns" (
        const int64_t* game,
        const int64_t* seat,
        const int64_t* turn,
        const double* estimates,
        const double* terminal,
        const double* lam,
        size_t rows,
        size_t width,
        double* out,
    ) except + nogil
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
    """One epoch's row order of `[0, row_count)`, int64."""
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
    return rows


def _noise_cleaned_policy_targets(
    const float[::1] stored,
    const uint64_t[::1] offsets,
    const uint64_t[::1] visit_counts,
    const uint64_t[::1] noise_visit_counts,
):
    """Candidate-aligned float32 targets under `sml-noise-cleaned-policy-target-v1`."""
    cdef Py_ssize_t rows = _ragged_policy_rows(stored, offsets, visit_counts, noise_visit_counts)
    output = np.empty(stored.shape[0], dtype=np.float32)
    cdef float[::1] targets = output
    cdef const float* stored_ptr = &stored[0] if stored.shape[0] else NULL
    cdef const uint64_t* visit_ptr = &visit_counts[0] if visit_counts.shape[0] else NULL
    cdef const uint64_t* noise_ptr = &noise_visit_counts[0] if noise_visit_counts.shape[0] else NULL
    cdef float* target_ptr = &targets[0] if targets.shape[0] else NULL
    if rows:
        with nogil:
            native_noise_cleaned_policy_targets(
                stored_ptr, &offsets[0], rows, visit_ptr, noise_ptr, target_ptr)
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
    cdef Py_ssize_t rows = _ragged_policy_rows(stored, offsets, visit_counts, noise_visit_counts)
    if eligible.shape[0] != rows or reference_entropy.shape[0] != rows:
        raise ValueError("softening row arrays do not match the offsets")
    targets_out = np.empty(stored.shape[0], dtype=np.float32)
    mix_out = np.empty(rows, dtype=np.float64)
    cdef float[::1] targets = targets_out
    cdef double[::1] mix = mix_out
    cdef const float* stored_ptr = &stored[0] if stored.shape[0] else NULL
    cdef const uint64_t* visit_ptr = &visit_counts[0] if visit_counts.shape[0] else NULL
    cdef const uint64_t* noise_ptr = &noise_visit_counts[0] if noise_visit_counts.shape[0] else NULL
    cdef float* target_ptr = &targets[0] if targets.shape[0] else NULL
    if rows:
        with nogil:
            native_reference_softened_policy_targets(
                stored_ptr, &offsets[0], rows, visit_ptr, noise_ptr,
                &eligible[0], &reference_entropy[0], entropy_ratio, target_ptr, &mix[0])
    return targets_out, mix_out


ctypedef fused visit_count:
    uint16_t
    uint64_t

ctypedef fused action_value:
    float
    double

ctypedef fused prior_probability:
    float
    double

ctypedef fused root_scalar:
    float
    double


def _regularise_policy(
    const int64_t[::1] offsets, const visit_count[::1] visits, const action_value[::1] q,
    const prior_probability[::1] prior, const root_scalar[::1] value, const uint8_t[::1] rewrite,
    const float[::1] stored,
):
    """Float32 targets: `rewrite` rows re-anchored, others `stored`; columns in their own dtypes."""
    cdef Py_ssize_t rows = value.shape[0], items = stored.shape[0]
    if (offsets.shape[0] != rows + 1 or offsets[0] != 0 or offsets[rows] != items
            or visits.shape[0] != items or q.shape[0] != items or prior.shape[0] != items
            or rewrite.shape[0] != rows):
        raise ValueError("regularised target columns do not span their offsets")
    output = np.empty(items, dtype=np.float32)
    cdef float[::1] targets = output
    if rows:
        with nogil:
            regularised_policy_targets(
                &offsets[0], rows,
                <visit_count*>&visits[0] if items else <visit_count*>NULL,
                <action_value*>&q[0] if items else <action_value*>NULL,
                <prior_probability*>&prior[0] if items else <prior_probability*>NULL,
                <root_scalar*>&value[0], &rewrite[0],
                &stored[0] if items else NULL,
                &targets[0] if items else NULL,
            )
    return output


def _policy_surprise(
    const int64_t[::1] offsets, const action_value[::1] target, const prior_probability[::1] prior,
):
    """Per-decision KL(target || prior) in nats, float64."""
    cdef Py_ssize_t rows = offsets.shape[0] - 1, items = target.shape[0]
    if rows < 0 or offsets[0] != 0 or offsets[rows] != items or prior.shape[0] != items:
        raise ValueError("policy surprise columns do not span their offsets")
    output = np.empty(rows, dtype=np.float64)
    cdef double[::1] surprise = output
    if rows:
        with nogil:
            policy_surprise_kl(
                &offsets[0], rows,
                <action_value*>&target[0] if items else <action_value*>NULL,
                <prior_probability*>&prior[0] if items else <prior_probability*>NULL,
                &surprise[0],
            )
    return output


def _trajectory_value_targets(
    const int64_t[::1] game,
    const uint8_t[::1] seat,
    const uint8_t[::1] phase,
    const uint8_t[::1] resolved,
    const float[::1] score,
    const float[::1] root,
    double td_lambda,
    const uint32_t[::1] horizons,
):
    """Same-seat TD_seat(lambda) `[D]` and future searched win-share `[D, H]` targets (float32)."""
    cdef Py_ssize_t rows = game.shape[0]
    cdef Py_ssize_t horizon_count = horizons.shape[0]
    if (seat.shape[0] != rows or phase.shape[0] != rows or resolved.shape[0] != rows
            or score.shape[0] != rows or root.shape[0] != rows):
        raise ValueError("trajectory value target columns have mismatched lengths")
    td_out = np.empty(rows, dtype=np.float32)
    future_out = np.empty((rows, horizon_count), dtype=np.float32)
    cdef float[::1] td_view = td_out
    cdef float[:, ::1] future_view = future_out
    cdef const uint32_t* horizon_ptr = &horizons[0] if horizon_count else NULL
    cdef float* future_ptr = &future_view[0, 0] if (rows and horizon_count) else NULL
    if rows:
        with nogil:
            native_trajectory_value_targets(
                &game[0], &seat[0], &phase[0], &resolved[0], &score[0], &root[0],
                rows, td_lambda, horizon_ptr, horizon_count, &td_view[0], future_ptr)
    return td_out, future_out


def _ppo_lambda_returns(game, seat, turn, estimates, terminal, lam):
    """Per-seat PPO lambda-returns on the own-turn clock (1D scalar or 2D WDL), float64."""
    cdef cnp.ndarray estimates_arr = np.ascontiguousarray(estimates, dtype=np.float64)
    cdef cnp.ndarray terminal_arr = np.ascontiguousarray(terminal, dtype=np.float64)
    shape = (<object>estimates_arr).shape
    if shape != (<object>terminal_arr).shape or estimates_arr.ndim not in (1, 2):
        raise ValueError("estimates and terminal must share a 1D or 2D shape")
    cdef size_t rows = estimates_arr.shape[0]
    cdef size_t width = 1 if estimates_arr.ndim == 1 else estimates_arr.shape[1]
    cdef const int64_t[::1] game_view = np.ascontiguousarray(game, dtype=np.int64)
    cdef const int64_t[::1] seat_view = np.ascontiguousarray(seat, dtype=np.int64)
    cdef const int64_t[::1] turn_view = np.ascontiguousarray(turn, dtype=np.int64)
    cdef const double[::1] lam_view = np.ascontiguousarray(lam, dtype=np.float64)
    if (
        <size_t>game_view.shape[0] != rows
        or <size_t>seat_view.shape[0] != rows
        or <size_t>turn_view.shape[0] != rows
        or <size_t>lam_view.shape[0] != rows
    ):
        raise ValueError("lambda return trajectory columns have mismatched lengths")
    cdef cnp.ndarray out = np.empty(shape, dtype=np.float64)
    cdef const double* estimates_ptr = <const double*>_data(estimates_arr)
    cdef const double* terminal_ptr = <const double*>_data(terminal_arr)
    cdef double* out_ptr = <double*>_data(out)
    if rows and width:
        with nogil:
            native_ppo_lambda_returns(
                &game_view[0], &seat_view[0], &turn_view[0],
                estimates_ptr, terminal_ptr, &lam_view[0],
                rows, width, out_ptr,
            )
    return out


@cython.boundscheck(False)
@cython.wraparound(False)
def _ragged_candidate_indices(
    const int64_t[::1] begins, const int64_t[::1] counts, int64_t width
):
    """Build flat-column and padded-grid indices directly in owned NumPy buffers."""
    cdef Py_ssize_t rows = counts.shape[0], row, column, position = 0
    if begins.shape[0] != rows:
        raise ValueError("candidate begins and counts must align")
    cdef int64_t total = 0, begin, base, count
    cdef bint negative = False
    with nogil:
        for row in range(rows):
            count = counts[row]
            if count < 0:
                negative = True
                break
            total += count
    if negative:
        raise ValueError("candidate counts must be nonnegative")
    gather = np.empty(total, dtype=np.int64)
    pad = np.empty(total, dtype=np.int64)
    cdef int64_t[::1] gather_view = gather
    cdef int64_t[::1] pad_view = pad
    with nogil:
        for row in range(rows):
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
def _masked_entity_indices(const uint8_t[:, ::1] masks, const int64_t[::1] indices):
    """Flat `[indices[r] * slots + s]` and pad `[r * slots + s]` indices of nonzero mask cells."""
    cdef Py_ssize_t batch = masks.shape[0], slots = masks.shape[1], r, s, pos = 0
    if indices.shape[0] != batch:
        raise ValueError("entity masks and row indices must align")
    cdef int64_t total = 0, flat_base, pad_base
    with nogil:
        for r in range(batch):
            for s in range(slots):
                if masks[r, s]:
                    total += 1
    flat = np.empty(total, dtype=np.int64)
    pad = np.empty(total, dtype=np.int64)
    cdef int64_t[::1] flat_view = flat
    cdef int64_t[::1] pad_view = pad
    with nogil:
        for r in range(batch):
            flat_base = indices[r] * slots
            pad_base = r * slots
            for s in range(slots):
                if masks[r, s]:
                    flat_view[pos] = flat_base + s
                    pad_view[pos] = pad_base + s
                    pos += 1
    return flat, pad


ctypedef fused token_scalar:
    float
    uint8_t


@cython.boundscheck(False)
@cython.wraparound(False)
def _pack_dense_entities(
    const token_scalar[:, :, ::1] entity_tokens,
    const uint8_t[:, ::1] entity_masks,
    const int64_t[::1] indices,
):
    """Fused masked entity gather from contiguous `[D, E, W]` tokens and `[D, E]` masks."""
    cdef Py_ssize_t rows = entity_tokens.shape[0], slots = entity_tokens.shape[1]
    cdef Py_ssize_t width = entity_tokens.shape[2], batch = indices.shape[0]
    if entity_masks.shape[0] != rows or entity_masks.shape[1] != slots:
        raise ValueError("entity tokens and masks must share [decisions, entities]")
    cdef Py_ssize_t r, s, pos = 0
    cdef int64_t idx, total = 0, pad_base
    cdef bint invalid = False
    with nogil:
        for r in range(batch):
            idx = indices[r]
            if idx < 0 or idx >= rows:
                invalid = True
                break
            for s in range(slots):
                if entity_masks[idx, s]:
                    total += 1
    if invalid:
        raise IndexError("entity row index is out of range")
    dtype = np.float32 if token_scalar is float else np.uint8
    tokens_out = np.empty((total, width), dtype=dtype)
    pad_out = np.empty(total, dtype=np.int64)
    cdef token_scalar[:, ::1] tokens_view = tokens_out
    cdef int64_t[::1] pad_view = pad_out
    cdef size_t row_bytes = <size_t>width * sizeof(token_scalar)
    with nogil:
        for r in range(batch):
            idx = indices[r]
            pad_base = r * slots
            for s in range(slots):
                if entity_masks[idx, s]:
                    memcpy(&tokens_view[pos, 0], &entity_tokens[idx, s, 0], row_bytes)
                    pad_view[pos] = pad_base + s
                    pos += 1
    return tokens_out, pad_out


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline Py_ssize_t _locate_segment(
    const int64_t* bases, Py_ssize_t parts, Py_ssize_t hint, int64_t position
) noexcept nogil:
    """Last part starting at or before `position`; O(1) when consecutive rows share a part,
    O(log parts) otherwise, handling empty parts identically."""
    if bases[hint] <= position < bases[hint + 1]:
        return hint
    if position == bases[parts]:
        return parts - 1
    return (upper_bound(bases, bases + parts, position) - bases) - 1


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
    cdef Py_ssize_t parts = addresses.shape[0], count = positions.shape[0], row, part = 0
    cdef int64_t position
    if parts == 0 or parts + 1 != bases.shape[0]:
        raise ValueError("segment addresses and bases must align")
    cdef int64_t total = bases[parts]
    cdef bint invalid = False
    if <size_t>target.shape[0] != <size_t>count * row_bytes:
        raise ValueError("segmented gather output has the wrong size")
    with nogil:
        for row in range(count):
            position = positions[row]
            if position < 0 or position >= total:
                invalid = True
                break
            part = _locate_segment(&bases[0], parts, part, position)
            memcpy(
                &target[0] + row * row_bytes,
                <const uint8_t*><size_t>addresses[part] + (position - bases[part]) * row_bytes,
                row_bytes,
            )
    if invalid:
        raise IndexError("segmented row position is out of range")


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
    cdef Py_ssize_t parts = addresses.shape[0], count = starts.shape[0], span, part = 0
    cdef int64_t start, length
    cdef size_t written = 0
    cdef bint invalid = False
    if parts == 0 or parts + 1 != bases.shape[0]:
        raise ValueError("segment addresses and bases must align")
    cdef int64_t total = bases[parts]
    if lengths.shape[0] != count:
        raise ValueError("span starts and lengths must align")
    with nogil:
        for span in range(count):
            start = starts[span]
            length = lengths[span]
            if length == 0:
                continue
            if start < 0 or start >= total or length < 0:
                invalid = True
                break
            part = _locate_segment(&bases[0], parts, part, start)
            if (start + length > bases[part + 1]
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
    cdef Py_ssize_t parts = addresses.shape[0], count = positions.shape[0], row, part = 0
    cdef int64_t position
    if parts == 0 or parts + 1 != row_bases.shape[0] or candidate_bases.shape[0] != parts:
        raise ValueError("segment addresses and bases must align")
    cdef int64_t total = row_bases[parts]
    cdef bint invalid = False
    output = np.empty(count, dtype=np.uint64)
    cdef uint64_t[::1] values = output
    with nogil:
        for row in range(count):
            position = positions[row]
            if position < 0 or position > total:
                invalid = True
                break
            part = _locate_segment(&row_bases[0], parts, part, position)
            values[row] = (<const uint64_t*><size_t>addresses[part])[
                position - row_bases[part]] + candidate_bases[part]
    if invalid:
        raise IndexError("segmented offset position is out of range")
    return output
