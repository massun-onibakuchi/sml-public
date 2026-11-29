# Splendor ML

Splendor AI using staged legal decisions, local action-list policy scoring, search, self-play, replay, training, evaluation, and baseline integration points.

Browser play, including Android/iOS layouts, has an independent
build under `web/`. The native engine and model inference run on the player's device.

## Quick start

Run the pinned [Google Colab CLI](https://github.com/googlecolab/google-colab-cli):

```bash
uv run --isolated --locked --only-group colab --python 3.12 colab version
```

Run the pinned [Kaggle CLI](https://github.com/Kaggle/kaggle-cli) without syncing or
replacing the checkout's development environment:

```bash
uv run --isolated --locked --only-group kaggle --python 3.12 kaggle --version
```

```bash
export CMAKE_BUILD_PARALLEL_LEVEL=4   # build jobs: native builds by cmake and by uv sync
git submodule update --init
uv sync --locked --group dev --group native --extra export --extra onnxruntime

cmake -S cppsml -B build/cppsml -DCMAKE_BUILD_TYPE=Release
cmake --build build/cppsml

ctest --test-dir build/cppsml --output-on-failure
```

`uv sync` builds with every core when `CMAKE_BUILD_PARALLEL_LEVEL` is unset; a bare
`cmake --build -j` ignores it and lets make spawn without limit.

To run the CI clang-tidy policy locally on a changed C++ source (on macOS, add
`--extra-arg=-isysroot --extra-arg="$(xcrun --show-sdk-path)"`):

```bash
cmake -S cppsml -B build/cppsml-lint -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
uvx --from clang-tidy clang-tidy --config-file=cppsml/.clang-tidy -p build/cppsml-lint --quiet <file>
```

Native ONNX tools (`cppsml_proof_strength`, `cppsml_inference_benchmark`) load the
ONNX Runtime library of the synced `onnxruntime` wheel:

```bash
export CPPSML_ORT_LIB="$(uv run --no-sync python -c 'import onnxruntime as o, pathlib as p; print(*[l for l in (p.Path(o.__file__).parent / "capi").glob("libonnxruntime*") if "providers" not in l.name])')"
```
