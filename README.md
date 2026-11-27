# Splendor ML

Splendor AI using staged legal decisions, local action-list policy scoring, search, self-play, replay, training, evaluation, and baseline integration points.

Browser play, including Android/iOS layouts, has an independent
build under `web/`. The native engine and model inference run on the player's device.

## Quick start

Install the pinned [Google Colab CLI](https://github.com/googlecolab/google-colab-cli)
for GPU-backed training and search (requires Python >= 3.12):

```bash
uv run --locked --group colab colab version
```

The official [Kaggle CLI](https://github.com/Kaggle/kaggle-cli) is pinned in a
project dependency group (requires Python >= 3.11):

```bash
uv run --locked --group kaggle kaggle --version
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

Native ONNX tools (`cppsml_proof_strength`, `cppsml_inference_benchmark`) load the
ONNX Runtime library of the synced `onnxruntime` wheel:

```bash
export CPPSML_ORT_LIB="$(uv run --no-sync python -c 'import onnxruntime as o, pathlib as p; print(*[l for l in (p.Path(o.__file__).parent / "capi").glob("libonnxruntime*") if "providers" not in l.name])')"
```
