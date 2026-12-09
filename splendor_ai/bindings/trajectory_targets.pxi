from libc.stdint cimport int8_t, int16_t, int32_t

cdef extern from "splendor/contracts.hpp" namespace "splendor":
    const size_t kTokenColorCount
    const size_t kGemColorCount

cdef extern from "cppsml/arrow/trajectory_targets.hpp" namespace "cppsml::arrow":
    cppclass TrajectoryTargets:
        vector[int16_t] played
        vector[int8_t] opp_family, fate
        vector[float] opp_tokens
        vector[uint16_t] opp_market
        vector[int32_t] opp_row
        vector[int16_t] concealed
        vector[uint8_t] fate_plies, plies_left
        vector[int8_t] seat_future
        vector[float] opp_family_mass, opp_market_mass

cdef extern from *:
    """
    #include <span>
    #include <vector>
    static cppsml::arrow::TrajectoryTargets sml_trajectory_targets(
        void* stream, const std::string& catalog, std::uint32_t plies,
        const std::uint8_t* reasons, const std::uint64_t* seeds, std::size_t games,
        const float* policy, std::size_t count) {
        return cppsml::arrow::trajectory_targets_arrow(
            stream, catalog, plies, std::span<const std::uint8_t>(reasons, games),
            std::span<const std::uint64_t>(seeds, games), std::span<const float>(policy, count));
    }
    template <typename T>
    static void sml_release_vector(std::vector<T>& values) noexcept {
        std::vector<T>().swap(values);
    }
    """
    TrajectoryTargets sml_trajectory_targets(void*, const string&, uint32_t, const uint8_t*, const uint64_t*,
                                             size_t, const float*, size_t) except + nogil
    void sml_release_vector[T](vector[T]&) noexcept


cdef object _float16_from_vector(vector[float]& values, tuple shape):
    cdef size_t count = values.size()
    if count == 0:
        out = np.empty(shape, dtype=np.float16)
    else:
        out = np.asarray(<const float[:count]>values.data()).reshape(shape).astype(np.float16)
    sml_release_vector(values)
    return out


def _trajectory_targets(str catalog_path, uint32_t max_game_plies, reader, reasons, seeds, policy):
    """Auxiliary labels; `reasons` and `seeds` indexed by group * PLAYER_COUNT + orientation,
    `policy` flat per-candidate distributions in table order."""
    cdef const float[::1] law = np.ascontiguousarray(policy, np.float32)
    cdef const float* law_data = &law[0] if law.shape[0] else NULL
    cdef size_t law_count = law.shape[0]
    cdef const uint8_t[::1] terminal = np.ascontiguousarray(reasons, np.uint8)
    cdef const uint64_t[::1] episode_seeds = np.ascontiguousarray(seeds, np.uint64)
    if episode_seeds.shape[0] != terminal.shape[0]:
        raise ValueError("episode reasons and seeds must align")
    cdef size_t games = terminal.shape[0]
    cdef const uint8_t* terminal_data = &terminal[0] if games else NULL
    cdef const uint64_t* seed_data = &episode_seeds[0] if games else NULL
    cdef string path = catalog_path.encode("utf-8")
    capsule = reader.__arrow_c_stream__()
    cdef void* stream = _stream_pointer(capsule, "decision_reader")
    cdef TrajectoryTargets targets
    with nogil:
        targets = sml_trajectory_targets(
            stream, path, max_game_plies, terminal_data, seed_data, games, law_data, law_count)
    n = targets.played.size()
    layout = _EAT_LAYOUT
    entities = layout["tier_row_base"] - layout["market_row_base"]
    out = {}
    out["played"] = _row_array(targets.played.data(), n, np.int16)
    sml_release_vector(targets.played)
    out["opp_family"] = _row_array(targets.opp_family.data(), n, np.int8)
    sml_release_vector(targets.opp_family)
    out["opp_tokens"] = _float16_from_vector(targets.opp_tokens, (n, kTokenColorCount))
    out["opp_market"] = _row_array(targets.opp_market.data(), n, np.uint16)
    sml_release_vector(targets.opp_market)
    out["fate"] = _row_array(targets.fate.data(), targets.fate.size(), np.int8, (n, entities))
    sml_release_vector(targets.fate)
    out["opp_row"] = _row_array(targets.opp_row.data(), n, np.int32)
    sml_release_vector(targets.opp_row)
    out["opp_family_mass"] = _float16_from_vector(
        targets.opp_family_mass, (n, targets.opp_family_mass.size() // max(n, 1))
    )
    out["opp_market_mass"] = _float16_from_vector(
        targets.opp_market_mass, (n, targets.opp_market_mass.size() // max(n, 1))
    )
    out["fate_plies"] = _row_array(targets.fate_plies.data(), targets.fate_plies.size(), np.uint8, (n, entities))
    sml_release_vector(targets.fate_plies)
    out["concealed"] = _row_array(targets.concealed.data(), targets.concealed.size(), np.int16,
                                  (n, (PLAYER_COUNT - 1) * layout["reserve_slots_per_player"]))
    sml_release_vector(targets.concealed)
    out["seat_future"] = _row_array(targets.seat_future.data(), targets.seat_future.size(), np.int8,
                                    (n, PLAYER_COUNT, 2, 1 + kGemColorCount))
    sml_release_vector(targets.seat_future)
    out["plies_left"] = _row_array(targets.plies_left.data(), n, np.uint8)
    sml_release_vector(targets.plies_left)
    return out
