# Splendor ML

Splendor AI with staged legal decisions, action-list policy scoring, search,
self-play, replay, training, and evaluation against baselines.
The separate browser build in [`web/`](web/) runs the engine and inference
on-device, including on Android and iOS.

To run recurring EAT studies and the weekly agent-environment review from a bounded
Herdr session, see the [research cycle operator guide](scripts/research_cycle/README.md).

## Build and test

```bash
git submodule update --init
```

Reduce the job counts on smaller or shared machines; keep `--parallel` bounded.

### C++ (CMake and Ninja)

```bash
cmake -S cppsml -B build/cppsml-check -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/cppsml-check --target cppsml_tests --parallel 12
ctest --test-dir build/cppsml-check --parallel 4 --output-on-failure
```

Omit `--target cppsml_tests` to build the native tools too.

### Python tests

```bash
CMAKE_BUILD_PARALLEL_LEVEL=12 uv sync --locked --group dev --group native \
  --extra export --extra onnxruntime --no-build-isolation-package splendor-ai
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  uv run --no-sync python -m pytest -n 4 --dist=worksteal
```

Rerun the same `uv sync` after native edits to reuse unchanged CMake objects.
On a shared GPU, run `uv run --no-sync python -m pytest` without parallel workers.

## C++ lint

On macOS, add `--extra-arg=-isysroot --extra-arg="$(xcrun --show-sdk-path)"`.

```bash
cmake -S cppsml -B build/cppsml-lint -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
uvx --from clang-tidy clang-tidy --config-file=cppsml/.clang-tidy -p build/cppsml-lint --quiet <file>
```

## Native ONNX tools

Point `cppsml_proof_strength` and `cppsml_inference_benchmark` at the installed ONNX Runtime wheel's library:

```bash
export CPPSML_ORT_LIB="$(uv run --no-sync python -c 'import onnxruntime as o, pathlib as p; print(*[l for l in (p.Path(o.__file__).parent / "capi").glob("libonnxruntime*") if "providers" not in l.name])')"
```

## Remote compute CLIs

Run the pinned CLIs without changing the project environment:

```bash
uv run --isolated --locked --only-group colab --python 3.12 colab version
scripts/kaggle/kaggle --version
```
