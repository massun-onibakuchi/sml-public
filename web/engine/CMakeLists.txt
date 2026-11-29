# Browser engine: the native game engine and cppsml play library compiled to WebAssembly.
#   emcmake cmake -S web/engine -B build/web-engine -DCMAKE_BUILD_TYPE=Release
#   cmake --build build/web-engine -j
cmake_minimum_required(VERSION 3.20)
project(sml_web_engine LANGUAGES C CXX)

if(NOT EMSCRIPTEN)
  message(FATAL_ERROR "configure with emcmake: the browser engine targets WebAssembly")
endif()

set(CPPSML_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../cppsml")
set(CPPSML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
# C++ exceptions are the library's error channel; native wasm exceptions keep them cheap.
add_compile_options(-fwasm-exceptions)
add_subdirectory("${CPPSML_ROOT}" cppsml EXCLUDE_FROM_ALL)

add_executable(sml_engine bindings.cpp search_heap.cpp)
set_target_properties(sml_engine PROPERTIES OUTPUT_NAME "sml-engine" SUFFIX ".mjs")
target_link_libraries(sml_engine PRIVATE cppsml_play cppsml_nnue splendor::play embind)
target_compile_options(cppsml_nnue PRIVATE -msimd128)
target_compile_features(sml_engine PRIVATE cxx_std_20)
target_compile_options(sml_engine PRIVATE -Wall -Wextra -Wpedantic)
target_link_options(sml_engine PRIVATE
  -fwasm-exceptions
  -sMODULARIZE=1
  -sEXPORT_ES6=1
  -sEXPORT_NAME=createEngine
  -sENVIRONMENT=web,worker,node
  -sALLOW_MEMORY_GROWTH=1
  -sMAXIMUM_MEMORY=1GB
  # HEAP8 reports the module's memory, which the retained search tree dominates.
  -sEXPORTED_RUNTIME_METHODS=getExceptionMessage,HEAP8,FS
  # No eval or new Function: the site's CSP allows WebAssembly compilation only.
  -sDYNAMIC_EXECUTION=0
  "--embed-file=${CPPSML_ROOT}/data/sml-standard-catalog-v1/catalog.json@/catalog.json")

# Check array/nothrow dispatch and escaped allocations against this SDK's libc++.
enable_testing()
add_executable(sml_heap_ownership tests/search_heap.cpp search_heap.cpp)
set_target_properties(sml_heap_ownership PROPERTIES SUFFIX ".cjs")
target_compile_features(sml_heap_ownership PRIVATE cxx_std_20)
target_link_options(sml_heap_ownership PRIVATE -fwasm-exceptions)
add_test(NAME web_search_heap_ownership COMMAND sml_heap_ownership)
