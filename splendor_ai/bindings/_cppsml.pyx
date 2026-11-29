# distutils: language = c++
"""One native module; capability includes share typed Cython helpers, not Python adapters."""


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


cdef extern from "cppsml/common/contracts.hpp" namespace "cppsml":
    const uint16_t kTargetPrestige


cdef extern from "cppsml/common/game.hpp" namespace "cppsml":
    const uint8_t kPlayerCount


cdef extern from "cppsml/bindings/core.hpp" namespace "cppsml::bindings":
    uint64_t derive_seed(
        uint64_t root,
        const string& domain,
        const vector[uint64_t]& coordinates,
    ) except +
    string native_game_contract "cppsml::bindings::game_contract" () except +
    string native_catalog_contract "cppsml::bindings::catalog_contract" () except +
    string native_eat_feature_contract "cppsml::bindings::eat_feature_contract" () except +
    string native_staged_action_contract "cppsml::bindings::staged_action_contract" () except +
    string native_eat_model_contract "cppsml::bindings::eat_model_contract" () except +
    string native_eat_onnx_interface_contract "cppsml::bindings::eat_onnx_interface_contract" () except +
    string native_seed_contract "cppsml::bindings::seed_contract" () except +
    string native_puct_contract "cppsml::bindings::puct_contract" () except +
    string native_gumbel_contract "cppsml::bindings::gumbel_contract" () except +
    string native_raw_policy_contract "cppsml::bindings::raw_policy_contract" () except +
    string native_search_policy_contract "cppsml::bindings::search_policy_contract" () except +
    string native_random_policy_contract "cppsml::bindings::random_policy_contract" () except +
    string native_teacher_policy_contract "cppsml::bindings::teacher_policy_contract" () except +
    string native_point_rush_policy_contract "cppsml::bindings::point_rush_policy_contract" () except +
    string native_reserve_anchor_policy_contract "cppsml::bindings::reserve_anchor_policy_contract" () except +
    string native_opponent_denial_policy_contract "cppsml::bindings::opponent_denial_policy_contract" () except +
    string native_catalog_sha256 "cppsml::bindings::catalog_sha256" () except +


cdef extern from "cppsml/episode/start.hpp" namespace "cppsml":
    void write_start_coordinates(
        uint64_t root,
        const string& domain,
        uint64_t begin,
        size_t count,
        optional[uint64_t] state_count,
        uint64_t* output,
    ) except + nogil


GAME_CONTRACT = native_game_contract().decode("ascii")
CATALOG_CONTRACT = native_catalog_contract().decode("ascii")
EAT_FEATURE_CONTRACT = native_eat_feature_contract().decode("ascii")
STAGED_ACTION_CONTRACT = native_staged_action_contract().decode("ascii")
EAT_MODEL_CONTRACT = native_eat_model_contract().decode("ascii")
EAT_ONNX_INTERFACE_CONTRACT = native_eat_onnx_interface_contract().decode("ascii")
SEED_CONTRACT = native_seed_contract().decode("ascii")
PUCT_CONTRACT = native_puct_contract().decode("ascii")
GUMBEL_CONTRACT = native_gumbel_contract().decode("ascii")
TARGET_PRESTIGE = kTargetPrestige
# The seats of every native game: an arena matchup seats one entrant per seat.
PLAYER_COUNT = kPlayerCount
CATALOG_SHA256 = native_catalog_sha256().decode("ascii")
RAW_POLICY_CONTRACT = native_raw_policy_contract().decode("ascii")
SEARCH_POLICY_CONTRACT = native_search_policy_contract().decode("ascii")
RANDOM_POLICY_CONTRACT = native_random_policy_contract().decode("ascii")
TEACHER_POLICY_CONTRACT = native_teacher_policy_contract().decode("ascii")
POINT_RUSH_POLICY_CONTRACT = native_point_rush_policy_contract().decode("ascii")
RESERVE_ANCHOR_POLICY_CONTRACT = native_reserve_anchor_policy_contract().decode("ascii")
OPPONENT_DENIAL_POLICY_CONTRACT = native_opponent_denial_policy_contract().decode("ascii")


cdef void _require_valid(ValidationResult result) except *:
    if not result.valid:
        raise ValueError(result.message.decode("utf-8"))


import json as _json
from collections.abc import Mapping as _Mapping


def _json_value(value):
    if isinstance(value, _Mapping):
        return dict(value)
    raise TypeError


cdef string _json_text(object value) except *:
    """`value` as the JSON text native parsers read: configurations cross the boundary in
    their resolved JSON form, never field by field. Any mapping is an object; a value JSON
    cannot hold is a contract violation (`ValueError`), as a native parse error is."""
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
    """A writable NumPy copy of one native vector; never a Python scalar sequence."""
    import numpy as np
    cdef cnp.ndarray array = np.empty((count,) if shape is None else shape, dtype=dtype)
    if <size_t>cnp.PyArray_SIZE(array) != count:
        raise ValueError("native feature vector does not match its row shape")
    if count:
        memcpy(cnp.PyArray_DATA(array), data, cnp.PyArray_NBYTES(array))
    return array


cdef inline void* _data(cnp.ndarray array) noexcept:
    return cnp.PyArray_DATA(array)


def derive64(root, str domain, coordinates=()):
    cdef vector[uint64_t] native_coordinates
    cdef object coordinate
    cdef bytes domain_bytes = domain.encode("utf-8")
    cdef string native_domain = domain_bytes
    if not 0 <= root <= 0xffffffffffffffff:
        raise ValueError("root must be a uint64")
    for coordinate in coordinates:
        if not 0 <= coordinate <= 0xffffffffffffffff:
            raise ValueError("coordinates must contain uint64 values")
        native_coordinates.push_back(<uint64_t>coordinate)
    return derive_seed(<uint64_t>root, native_domain, native_coordinates)


def _start_coordinates(root, str domain, uint64_t begin, count, state_count=None):
    """Ordered initial-setup or supplied-state addresses as an owned uint64 array."""
    import numpy as np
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
include "episodes.pxi"
include "arena.pxi"
include "training.pxi"
include "turn.pxi"
