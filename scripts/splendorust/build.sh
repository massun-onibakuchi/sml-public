#!/usr/bin/env bash
# Opt-in build; no Rust dependency in sml's normal builds. Fetch only the pinned
# crates and published strength model, not upstream's multi-GB research archive.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
build="$src/../../build/splendorust"
mkdir -p "$build"
cd "$build"
rev=1828507b8d2f0e02bc03d102b9c6d29a54fa8d57
models=(web/public/webgpu{,-batch8}.json)
if ! git -C upstream rev-parse -q --verify "$rev^{commit}" >/dev/null 2>&1; then
  if [[ ! -d upstream/.git ]]; then
    git init -q upstream
    git -C upstream remote add origin https://github.com/paytonjjones/splendorust.git
  fi
  git -C upstream fetch --depth=1 --filter=blob:none origin "$rev"
fi
paths=('/Cargo.toml' '/LICENSE' '/crates/')
for metadata in "${models[@]}"; do
  weight=$(git -C upstream show "$rev:$metadata" | awk -F'"' '/"sha256":/{print $4}')
  [[ $weight =~ ^[0-9a-f]{64}$ ]]
  paths+=("/$metadata" "/web/public/models/$weight.onnx")
done
git -C upstream sparse-checkout set --no-cone "${paths[@]}"
git -C upstream checkout -q --detach "$rev"
cp "$src"/{Cargo.toml,Cargo.lock,build.rs,match.rs,network.rs,player.hpp} .
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-2}
cargo +1.98.1 build --jobs "$CMAKE_BUILD_PARALLEL_LEVEL" --release --locked
cmake -S "$src" -B native -DCMAKE_BUILD_TYPE=Release -DRUST_TARGET="$PWD/target"
cmake --build native --target match
