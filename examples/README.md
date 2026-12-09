# Try the native start-state sampler

After the [repository setup](../README.md#quick-start), run from the repository root.
No model, checkpoint, GPU, or remote artifact is needed.

```sh
uv run --no-sync sml sample-start-states \
  --request examples/sample-start-states.yaml \
  --output work/sample-start-states --parallel-workers 2
```

The command publishes a reusable start-state set under `work/sample-start-states/states/`
and its sampling provenance in `work/sample-start-states/provenance.parquet`. Use a new
output directory on the next run. Downstream requests select `supplied_states` by artifact
reference and pass the `states/` directory with `--start-states` on commands that accept it.
See the [start-state contract](../docs/specs/experiment-system.md#start-sources-and-public-states).

This small request demonstrates the workflow, not a representative position distribution.
Keep real study requests with their study or in its recorded source revision, not here.
For training, arenas and tuning, use `sml <command> --help` and the
[contract map](../docs/specs/spec.md); there is no shared training or strength recipe.
