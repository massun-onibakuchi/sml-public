cmake_minimum_required(VERSION 3.20)
project(cppsml LANGUAGES C CXX)

option(CPPSML_BUILD_TESTS "Build tests, diagnostics and benchmarks" ON)
option(CPPSML_USE_INSTALLED_GAME
  "Link an installed SplendorGame package instead of building extern/splendor-game" OFF)

# The game engine is the independent `splendor-game` repository (`extern/splendor-game`),
# built with this repository's seed namespace: every seed it published derives under it
# (common/contracts.hpp checks the engine's). The Python extension links the shared library
# its installed `splendor_game` package carries, so one game core is loaded per process.
if(CPPSML_USE_INSTALLED_GAME)
  find_package(SplendorGame CONFIG REQUIRED)
else()
  set(SPLENDOR_GAME_SEED_NAMESPACE "sml-native-seed-derivation-v1" CACHE STRING "" FORCE)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../extern/splendor-game" splendor-game EXCLUDE_FROM_ALL)
endif()
# The standard cards under this repository's catalog name (kCatalogContract).
set(CPPSML_CATALOG "${CMAKE_CURRENT_SOURCE_DIR}/data/sml-standard-catalog-v1/catalog.json")

find_package(Threads REQUIRED)
add_library(cppsml_nanoarrow STATIC third_party/nanoarrow/nanoarrow.c)
target_include_directories(cppsml_nanoarrow SYSTEM PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
target_compile_features(cppsml_nanoarrow PRIVATE c_std_11)

# Shared game-level helpers every AI module may use: addressed categorical sampling, exact
# turn outcomes, public-state projection and index partitions.
add_library(cppsml_common STATIC src/common/categorical.cpp src/common/turn_outcome.cpp)
target_link_libraries(cppsml_common PUBLIC splendor::game)

# The action tree's policy laws and declared stage reference.
add_library(cppsml_policy STATIC src/policy/action_law.cpp)
target_link_libraries(cppsml_policy PUBLIC cppsml_common)

# The model-free rule policies: engine and common helpers only, never search, features,
# models or training (docs/specs/rule-policy.md).
add_library(cppsml_rules STATIC
  src/rule/rule_internal.cpp src/rule/rule_policy.cpp src/rule/rule_config.cpp src/rule/teacher.cpp
  src/rule/point_rush.cpp src/rule/reserve_anchor.cpp src/rule/opponent_denial.cpp)
target_link_libraries(cppsml_rules PUBLIC cppsml_common)

# DF-PN has no MCTS, evaluator or model dependency. Embed its objects in the search
# archive for native consumers; proof-only tools can link the solver directly.
add_library(cppsml_dfpn OBJECT
  src/dfpn/proof.cpp src/dfpn/bounds.cpp src/dfpn/certificate.cpp src/dfpn/check.cpp
  src/dfpn/game.cpp src/dfpn/closing.cpp src/dfpn/solver.cpp)
target_link_libraries(cppsml_dfpn PUBLIC cppsml_common)

add_library(cppsml_search STATIC
  src/search/search.cpp src/search/config.cpp src/search/worker.cpp src/search/tree.cpp src/search/round.cpp
  src/search/root.cpp src/search/proof.cpp src/search/policy.cpp src/search/memo.cpp
  src/search/expand.cpp src/search/belief.cpp src/search/turn_timer.cpp)
target_link_libraries(cppsml_search PUBLIC cppsml_common Threads::Threads PRIVATE cppsml_dfpn)

# The EAT model family: semantic features, graph binding, and the batch tensors and
# search evaluations every EAT runtime shares.
add_library(cppsml_eat STATIC src/eat/features.cpp src/eat/graph.cpp src/eat/evaluation.cpp)
target_link_libraries(cppsml_eat PUBLIC cppsml_common cppsml_policy)

# The NNUE family: sparse rows, integer networks and the actor evaluator.
add_library(cppsml_nnue STATIC
  src/nnue/rows.cpp src/nnue/choice_rows.cpp src/nnue/arithmetic.cpp
  src/nnue/network.cpp src/nnue/policy.cpp src/nnue/actor.cpp)
target_link_libraries(cppsml_nnue PUBLIC cppsml_common)

# Native ONNX Runtime inference of EAT actors.
add_library(cppsml_onnx STATIC
  src/inference/onnx.cpp src/inference/onnx_provider_internal.cpp
  src/inference/onnx_search_evaluator.cpp)
target_link_libraries(cppsml_onnx PUBLIC cppsml_eat PRIVATE ${CMAKE_DL_LIBS} Threads::Threads)

# Published actors of every model family behind the search evaluator interface.
add_library(cppsml_actor STATIC src/actor/actor.cpp)
target_link_libraries(cppsml_actor PUBLIC cppsml_onnx cppsml_nnue)

# Board play. The browser supplies inference, so play opens no actor; `cppsml_play_actor`
# adds the native player of a published actor.
add_library(cppsml_play STATIC src/play/turn.cpp)
target_link_libraries(cppsml_play PUBLIC cppsml_eat cppsml_search splendor::play)
add_library(cppsml_play_actor STATIC src/play/turn_player.cpp)
target_link_libraries(cppsml_play_actor PUBLIC cppsml_play cppsml_actor)

# Episode drivers: starts, supervised and self-play generation, fixed-state targets and
# state sampling.
add_library(cppsml_episode STATIC
  src/episode/start.cpp src/episode/self_play.cpp src/episode/state_sampler.cpp
  src/episode/supervised.cpp src/episode/fixed_state.cpp)
target_link_libraries(cppsml_episode PUBLIC cppsml_rules cppsml_actor cppsml_search)

add_library(cppsml_arena STATIC
  src/arena/arena.cpp src/arena/player.cpp src/arena/scheduler.cpp src/arena/trajectory.cpp)
target_link_libraries(cppsml_arena PUBLIC cppsml_episode cppsml_actor)

# Training-row selection and policy targets over borrowed columns.
add_library(cppsml_training STATIC src/training/policy_targets.cpp src/training/sampling.cpp)
target_link_libraries(cppsml_training PUBLIC cppsml_search)

# Arrow C stream adapters of the episode producers, start states and feature extractors.
add_library(cppsml_arrow STATIC
  src/arrow/decisions.cpp src/arrow/features.cpp src/arrow/nnue.cpp
  src/arrow/schema.cpp src/arrow/self_play.cpp src/arrow/state_codec.cpp
  src/arrow/states.cpp src/arrow/stream.cpp src/arrow/supervised.cpp)
target_link_libraries(cppsml_arrow PUBLIC cppsml_episode cppsml_nnue PRIVATE cppsml_nanoarrow)

# The typed-buffer surfaces the Cython extension calls beside the Arrow adapters.
add_library(cppsml_bindings STATIC src/bindings/core.cpp src/bindings/arena.cpp)
target_link_libraries(cppsml_bindings PUBLIC
  cppsml_arena cppsml_arrow cppsml_training cppsml_play_actor)

set(CPPSML_LIBRARIES
  cppsml_common cppsml_policy cppsml_rules cppsml_dfpn cppsml_search cppsml_eat cppsml_nnue
  cppsml_onnx cppsml_actor cppsml_play cppsml_play_actor cppsml_episode cppsml_arena
  cppsml_training cppsml_arrow cppsml_bindings)
foreach(target ${CPPSML_LIBRARIES})
  target_compile_features(${target} PUBLIC cxx_std_20)
  target_include_directories(${target} PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
  target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
endforeach()
# Policy targets reproduce NumPy float64 arithmetic: no fused multiply-adds.
set_source_files_properties(src/training/policy_targets.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)

# Packaging supplies the Cython translation unit; standalone builds need no Python.
if(CPPSML_PYTHON_SOURCE)
  find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
  Python3_add_library(_cppsml MODULE WITH_SOABI "${CPPSML_PYTHON_SOURCE}")
  target_link_libraries(_cppsml PRIVATE cppsml_bindings)
  target_include_directories(_cppsml PRIVATE "${CPPSML_NUMPY_INCLUDE}")
  target_compile_definitions(_cppsml PRIVATE
    NPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION NPY_TARGET_VERSION=NPY_1_23_API_VERSION)
  # Wheels must not retain the isolated build environment's game-library path.
  if(APPLE)
    set(loader_path "@loader_path")
  else()
    set(loader_path "$ORIGIN")
  endif()
  set_target_properties(_cppsml PROPERTIES BUILD_WITH_INSTALL_RPATH ON
    INSTALL_RPATH "${loader_path}/../../splendor_game/_core/lib")
endif()

# A wheel build already has the full native stack. Allow an explicit inference
# benchmark build there without fetching the test suite or building it for wheels.
add_executable(cppsml_inference_benchmark benchmarks/inference_benchmark.cpp)
target_link_libraries(cppsml_inference_benchmark PRIVATE cppsml_episode)
target_compile_definitions(cppsml_inference_benchmark PRIVATE CPPSML_CATALOG="${CPPSML_CATALOG}")
target_compile_options(cppsml_inference_benchmark PRIVATE -Wall -Wextra -Wpedantic)
if(NOT CPPSML_BUILD_TESTS)
  set_target_properties(cppsml_inference_benchmark PROPERTIES EXCLUDE_FROM_ALL ON)
  return()
endif()

enable_testing()

include(FetchContent)
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()
set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz
  URL_HASH SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c)
FetchContent_MakeAvailable(googletest)

# Tests, diagnostics and benchmarks see the private sources and the standard catalog.
function(cppsml_executable name libraries)
  add_executable(${name} ${ARGN})
  target_link_libraries(${name} PRIVATE ${libraries})
  target_include_directories(${name} PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
  target_compile_definitions(${name} PRIVATE CPPSML_CATALOG="${CPPSML_CATALOG}")
  target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic)
endfunction()

cppsml_executable(cppsml_tests cppsml_bindings
  tests/action_law_test.cpp
  tests/arena_test.cpp
  tests/arrow_features_test.cpp
  tests/config_json_test.cpp
  tests/eat_features_test.cpp
  tests/nnue_test.cpp
  tests/onnx_test.cpp
  tests/proof_test.cpp
  tests/rule_policy_test.cpp
  tests/search_test.cpp
  tests/state_sampler_test.cpp
  tests/supervised_test.cpp
  tests/teacher_test.cpp
  tests/turn_timer_test.cpp
  tests/view_features_test.cpp)
target_link_libraries(cppsml_tests PRIVATE GTest::gtest_main)
include(GoogleTest)
gtest_discover_tests(cppsml_tests)

# Diagnostics and benchmarks build with the default target, so a rebuild never leaves a
# stale binary linked against the previous library beside fresh ones.
cppsml_executable(cppsml_rule_policy_diagnostics cppsml_episode tools/rule_policy_diagnostics.cpp)
cppsml_executable(cppsml_proof_strength cppsml_arena tools/proof_strength.cpp)
cppsml_executable(cppsml_search_benchmark "cppsml_eat;cppsml_search" benchmarks/search_benchmark.cpp)
cppsml_executable(cppsml_nnue_benchmark "cppsml_search;cppsml_nnue" benchmarks/nnue_benchmark.cpp)
cppsml_executable(cppsml_proof_benchmark cppsml_dfpn benchmarks/proof_benchmark.cpp)
cppsml_executable(cppsml_proof_corpus cppsml_dfpn benchmarks/proof_corpus.cpp)
