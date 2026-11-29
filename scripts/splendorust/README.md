# Play a trained actor against SplendoRust

This opt-in two-player match runs the [published SplendoRust strength champion](https://github.com/paytonjjones/splendorust/blob/1828507b8d2f0e02bc03d102b9c6d29a54fa8d57/web/public/champion.json), not its `strong` heuristic. SplendoRust deals and referees. Its Rust player and sml's native player receive only their own observations. The training engine, search implementation and ordinary builds do not depend on Rust.

## Run

Start with the [repository setup](../../README.md#quick-start), a C++20 compiler, CMake, Git and [rustup](https://rustup.rs). Use a CPU ORT wheel on a CPU host, or a CUDA-enabled ORT installation on a GPU host. Even an sml NNUE match needs ORT for the opponent. From the repository root:

```sh
rustup toolchain install 1.98.1 --profile minimal
scripts/splendorust/build.sh

# Directory containing the trained actor's manifest.json and weights.
# The result report gives the archive location for SW-s1.
ACTOR=/path/to/actors/SW-s1
export SML_ONNX_PROVIDER=cuda NVIDIA_TF32_OVERRIDE=0  # or SML_ONNX_PROVIDER=cpu
for mode in greedy search; do
  uv run --no-sync python scripts/splendorust/play.py --actor "$ACTOR" --mode "$mode" \
    --first-seed 2026112800 --pairs 32 --turn-ms 100 --output "$mode.jsonl"
done

# Longer searched play, with each side's GPU batch selected independently.
SML_ONNX_PROVIDER=tensorrt uv run --no-sync python scripts/splendorust/play.py \
  --actor "$ACTOR" --sr-batch 8 --leaf-batch 16 --sml-tactics --turn-ms 2000 \
  --first-seed 2026112900 --pairs 32 --output b8.jsonl
```

`build.sh` sparsely fetches the pinned upstream revision and its fixed B1 and B8 graphs into `build/splendorust/`; it does not download the research archive or vendor weights. For CUDA, **the native executable** must be able to load the provider's shared libraries. If using pip-installed CUDA libraries outside system loader paths, include the matching `nvidia/{cublas,cuda_runtime,cufft,cudnn}/lib` directories in `LD_LIBRARY_PATH`. `CPPSML_ORT_LIB` can select the ORT shared library explicitly. SplendoRust uses CUDA if sml's ORT provider resolves to CUDA or TensorRT. For sml TensorRT, also install the repository’s TensorRT extra and expose its shared libraries. No silent retry on CPU.

Each seed plays twice, with sml in each seat, in a fresh process (no tree, evaluation cache or history from the previous game). `--pairs 1` plays one pair. Outputs are **new** files; completed games survive interruption. A translation or inference failure stops the run; it is not scored as a loss or replaced with a heuristic move.

## What the two modes measure

- **`search`:** noise-free sml PUCT (c=0.75, FPU reduction 0, tree reuse, one model simulation per root simulation while concealing a card, by default no proof or special cleanup allocation; `--sml-tactics` enables both using the budgets in `ui/versus.json`). SplendoRust uses its own `flywheel-best` canonical PUCT and champion settings, with at most 6,400 simulations. The two searches share no state. `--leaf-batch` controls sml. `--sr-batch 8` selects both the published B8 graph and upstream eight-simulation waves, including its upstream behavior of disabling chance-universe branching. Partial waves are zero-padded, not eight copies of one leaf. The default is one on both sides.
- **`greedy`:** no search or proofs. sml selects the first maximum legal leaf logit under its actor's policy law. SplendoRust selects the highest legal MAIN logit under its own encoder and action map (first maximum); its model has no payment, return or noble logits, so those stages retain its ordinary non-search decoder. This is not SplendoRust's unrelated agent named `greedy`.
- **Clock:** both have the same wall-clock allowance per *complete turn*, not per phase or simulation. Both sessions are warmed before the clock. Both searches reserve the smaller of 20% and 100 ms for the final in-flight evaluation, remaining stages and referee validation (e.g. search to 1,900 ms on a 2,000 ms clock). A player may finish earlier. A turn crossing 100% loses, even on a winning move. Greedy players can return early. No pondering, carryover or simulated time.
- **Rules/translation:** map cards and nobles by catalog contents, not numeric identity. Purchases commit to sml's chosen payment; a net take expands to an official gross take and the corresponding return. Reservation cleanup sees the actual refill/private draw. A legal-set mismatch fails rather than substituting a move. Opponent blind reserves retain tier, not identity. SplendoRust compacts its reserve slots after a buy, so sml can miss a tree-reuse opportunity; legal effects do not change. A blocked game or turn cap scores half for each side; cap ≤124 keeps the external encoder in domain.

## Read the result

One JSON object per game: `seed`, `sml_seat`, both scores (seat order), `reason`, `winner_mask` (bit 0 = seat 0, bit 1 = seat 1, 3 = shared win, 0 = no winner), and an ordered `turns` trace. Each turn records elapsed ms, root simulations (not a common unit of work), whether a purchase was available and the actual referee actions. The scores on timeout are the board after the last applied action, **not** the winner adjudication. The mode, actor identity, graph, providers and budgets travel with each row. `sr_calls_by_rows[n]` counts SplendoRust inference calls with `n` real rows, excluding warmup.

```sh
jq -s 'map(if .winner_mask==0 or .winner_mask==3 then "draw"
  elif .winner_mask==(if .sml_seat==0 then 1 else 2 end) then "win" else "loss" end)
  | group_by(.) | map({(.[0]): length}) | add' greedy.jsonl
```

Analyze uncertainty by setup pair, not as independent seats. Changing both players’ search settings together measures a different matchup; it does not isolate either player’s gain from search.
