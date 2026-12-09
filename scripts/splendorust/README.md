# SplendoRust matches

Play a published sml actor against the [SplendoRust strength champion](https://github.com/paytonjjones/splendorust/blob/1828507b8d2f0e02bc03d102b9c6d29a54fa8d57/web/public/champion.json), pinned at revision `1828507b8d2f0e02bc03d102b9c6d29a54fa8d57`.

- Build entrypoint: `scripts/splendorust/build.sh` → `build/splendorust/native/match`
- CLI entrypoint: `uv run --no-sync python scripts/splendorust/play.py`
- Input: a published actor directory containing `manifest.json` and its weights
- Output: a new JSONL file, one row per game

## Build and run

After [repository setup](../../README.md#quick-start), install a C++20 compiler, CMake, Git, [rustup](https://rustup.rs), and ONNX Runtime (required even for an sml NNUE actor). From the repository root:

```sh
rustup toolchain install 1.98.1 --profile minimal
scripts/splendorust/build.sh
uv run --no-sync python scripts/splendorust/play.py --help
```

Run both modes on the same setups:

```sh
ACTOR=/path/to/published/actor
export SML_ONNX_PROVIDER=cuda NVIDIA_TF32_OVERRIDE=0  # use cpu on a CPU host
for mode in greedy search; do
  uv run --no-sync python scripts/splendorust/play.py \
    --actor "$ACTOR" --mode "$mode" --first-seed 2026112800 \
    --pairs 32 --turn-ms 100 --output "$mode.jsonl"
done
```

Set `CPPSML_ORT_LIB` to override the ONNX Runtime library path. On GPU, make the CUDA libraries visible to the native executable (e.g. via `LD_LIBRARY_PATH`). For `SML_ONNX_PROVIDER=tensorrt`, also install the repository's TensorRT extra and expose its libraries; SplendoRust still uses CUDA.

## Usage

- `--mode search` (default) uses PUCT; `--mode greedy` uses the models' policies without search. `--pairs N` plays each of N consecutive setup seeds in both seats. The output file must not exist.
- `--turn-ms` is the hard limit for a complete turn; exceeding it forfeits the game. `--sml-reserve-ms` and `--sr-reserve-ms` shorten the respective search windows without changing that limit. `--max-plies` defaults to 124 and cannot exceed it.
- `--sr-iterations N` sets SplendoRust's per-decision simulation ceiling (default 6,400). `--sml-budget N` selects fixed-budget sml PUCT without tree reuse instead of searching to the clock. For a fixed-budget matchup, set both and allow enough turn time for the budgets to finish.
- `--leaf-batch` sets the sml search batch size; `--sr-batch {1,2,8}` sets SplendoRust's. `--sml-tactics` enables the versus endgame proofs and CLEANUP allocation in search mode.
- `--sml-threads` sets ONNX Runtime intra-op threads on CPU or feature extraction threads on CUDA. `--sr-threads` sets SplendoRust's ONNX Runtime intra-op threads.

## Result metadata

Each row records `seed`, `sml_seat`, actor and graph identities, resolved providers, match settings, and `turns` (timings, simulation counts, and referee actions). Read `winner_mask` for the result: `1` means seat 0 won, `2` means seat 1 won, and `0` or `3` scores as a draw. `score` is board prestige in seat order, not the timeout adjudication; use `reason` to distinguish `target`, `timeout`, `blocked`, and `cap`.

```sh
jq -s 'map(if .winner_mask == 0 or .winner_mask == 3 then "draw"
  elif .winner_mask == (.sml_seat + 1) then "win" else "loss" end)
  | group_by(.) | map({(.[0]): length}) | add' search.jsonl
```
