#!/bin/sh
# Needs an activated Emscripten SDK.
set -eu
cd "$(dirname "$0")/.."
emcmake cmake -S engine -B build/engine -DCMAKE_BUILD_TYPE=Release
cmake --build build/engine --parallel "${ENGINE_JOBS:-4}"
