# distutils: language = c++
"""One native module; capability includes share typed Cython helpers, not Python adapters."""

import json as _json
import os as _os
from collections.abc import Mapping as _Mapping

import numpy as np
cimport cython
cimport numpy as cnp
from libc.stddef cimport size_t
from libc.stdint cimport int64_t, uint8_t, uint16_t, uint32_t, uint64_t
from libc.string cimport memcpy
from libcpp.optional cimport optional
from libcpp.string cimport string
from libcpp.vector cimport vector
from splendor_game.engine cimport ValidationResult

cnp.import_array()


cdef extern from "<string_view>" namespace "std":
    cppclass string_view:
        const char* data() noexcept
        size_t size() noexcept


cdef inline str _ascii(string_view view):
    return view.data()[:view.size()].decode("ascii")


cdef extern from "cppsml/common/contracts.hpp" namespace "cppsml":
    const uint16_t kTargetPrestige
    const string_view kGameContract
    const string_view kCatalogContract
    const string_view kCatalogPayloadSha256
    const string_view kEatFeatureContract
    const string_view kStagedActionContract
    const string_view kEatModelContract
    const string_view kEatOnnxInterfaceContract
    const string_view kSeedContract
    const string_view kPuctContract
    const string_view kGumbelContract
    const string_view kRawPolicyContract
    const string_view kSearchPolicyContract
    const string_view kRandomPolicyContract
    const string_view kTeacherPolicyContract
    const string_view kPointRushPolicyContract
    const string_view kReserveAnchorPolicyContract
    const string_view kOpponentDenialPolicyContract


cdef extern from "cppsml/common/game.hpp" namespace "cppsml":
    const uint8_t kPlayerCount


cdef extern from *:
    """
    #include "splendor/seed.hpp"
    static std::uint64_t sml_derive64(
        std::uint64_t root, const char* domain, std::size_t domain_len,
        const std::uint64_t* coordinates, std::size_t count) {
        return splendor::derive64(
            root,
            std::string_view(domain, domain_len),
            std::span<const std::uint64_t>(coordinates, count));
    }
    """
    uint64_t sml_derive64(
        uint64_t, const char*, size_t, const uint64_t*, size_t,
    ) except + nogil


cdef extern from "cppsml/common/start.hpp" namespace "cppsml":
    void write_start_coordinates(
        uint64_t root,
        const string& domain,
        uint64_t begin,
        size_t count,
        optional[uint64_t] state_count,
        uint64_t* output,
    ) except + nogil


GAME_CONTRACT = _ascii(kGameContract)
CATALOG_CONTRACT = _ascii(kCatalogContract)
EAT_FEATURE_CONTRACT = _ascii(kEatFeatureContract)
STAGED_ACTION_CONTRACT = _ascii(kStagedActionContract)
EAT_MODEL_CONTRACT = _ascii(kEatModelContract)
EAT_ONNX_INTERFACE_CONTRACT = _ascii(kEatOnnxInterfaceContract)
SEED_CONTRACT = _ascii(kSeedContract)
PUCT_CONTRACT = _ascii(kPuctContract)
GUMBEL_CONTRACT = _ascii(kGumbelContract)
TARGET_PRESTIGE = kTargetPrestige
# Seats per game; one arena entrant each.
PLAYER_COUNT = kPlayerCount
CATALOG_SHA256 = _ascii(kCatalogPayloadSha256)
RAW_POLICY_CONTRACT = _ascii(kRawPolicyContract)
SEARCH_POLICY_CONTRACT = _ascii(kSearchPolicyContract)
RANDOM_POLICY_CONTRACT = _ascii(kRandomPolicyContract)
TEACHER_POLICY_CONTRACT = _ascii(kTeacherPolicyContract)
POINT_RUSH_POLICY_CONTRACT = _ascii(kPointRushPolicyContract)
RESERVE_ANCHOR_POLICY_CONTRACT = _ascii(kReserveAnchorPolicyContract)
OPPONENT_DENIAL_POLICY_CONTRACT = _ascii(kOpponentDenialPolicyContract)


cdef void _require_valid(ValidationResult result) except *:
    if not result.valid:
        raise ValueError(result.message.decode("utf-8"))


def _json_value(value):
    if isinstance(value, _Mapping):
        return dict(value)
    raise TypeError


cdef string _json_text(object value) except *:
    """Configurations cross as resolved JSON text; non-JSON values raise `ValueError`."""
    try:
        text = _json.dumps(value, allow_nan=False, separators=(",", ":"), default=_json_value)
    except (TypeError, ValueError) as error:
        raise ValueError("configuration is not a JSON value") from error
    return text.encode("utf-8")


cdef _names(const vector[string]& names):
    cdef size_t index
    cdef list rows = []
    for index in range(names.size()):
        rows.append(names[index].decode("ascii"))
    return tuple(rows)


cdef object _row_array(const void* data, size_t count, object dtype, tuple shape=None):
    """A writable NumPy copy."""
    cdef cnp.ndarray array = np.empty((count,) if shape is None else shape, dtype=dtype)
    if <size_t>cnp.PyArray_SIZE(array) != count:
        raise ValueError("native feature vector does not match its row shape")
    if count:
        memcpy(cnp.PyArray_DATA(array), data, cnp.PyArray_NBYTES(array))
    return array


cdef inline void* _data(cnp.ndarray array) noexcept:
    return cnp.PyArray_DATA(array)


def derive64(root, str domain, coordinates=()):
    cdef uint64_t stack_coords[8]
    cdef vector[uint64_t] heap_coords
    cdef object coordinate
    cdef bytes domain_bytes = domain.encode("utf-8")
    cdef const char* domain_ptr = domain_bytes
    cdef size_t domain_len = len(domain_bytes)
    cdef size_t count = 0
    if not 0 <= root <= 0xffffffffffffffff:
        raise ValueError("root must be a uint64")
    for coordinate in coordinates:
        if not 0 <= coordinate <= 0xffffffffffffffff:
            raise ValueError("coordinates must contain uint64 values")
        if count < 8:
            stack_coords[count] = <uint64_t>coordinate
        else:
            if count == 8:
                heap_coords.assign(stack_coords, stack_coords + 8)
            heap_coords.push_back(<uint64_t>coordinate)
        count += 1
    cdef const uint64_t* coord_ptr = &stack_coords[0] if count <= 8 else heap_coords.data()
    return sml_derive64(<uint64_t>root, domain_ptr, domain_len, coord_ptr, count)


def _start_coordinates(root, str domain, uint64_t begin, count, state_count=None):
    """Ordered start addresses as an owned uint64 array."""
    cdef string native_domain = domain.encode("utf-8")
    cdef optional[uint64_t] population
    if not 0 <= root <= 0xffffffffffffffff:
        raise ValueError("root must be a uint64")
    if count <= 0:
        raise ValueError("start coordinate count must be positive")
    if state_count is not None:
        population = <uint64_t>state_count
    output = np.empty(count, dtype=np.uint64)
    cdef uint64_t[::1] coordinates = output
    cdef uint64_t native_root = root
    cdef size_t native_count = coordinates.shape[0]
    with nogil:
        write_start_coordinates(
            native_root, native_domain, begin, native_count, population, &coordinates[0])
    return output


include "arrow.pxi"
include "features.pxi"
include "nnue.pxi"
include "inference.pxi"
include "actor.pxi"
include "rule.pxi"
include "search.pxi"
include "clock.pxi"
include "policy.pxi"
include "states.pxi"
include "trajectory_targets.pxi"
include "episodes.pxi"
include "arena.pxi"
include "training.pxi"
include "turn.pxi"
