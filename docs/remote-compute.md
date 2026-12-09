# Remote compute

## Choose a host

Use the first host below that fits the workload and budget. Compare time and cost per
**completed unit**, including setup and output recovery. Searched workloads need host CPU
and RAM as well as GPU capacity; two GPUs on one host share those resources. Use the
shared Mac for development, not timing comparisons.

| Host | Use |
| --- | --- |
| [Colab L4](#colab) | Default for collection, searched arenas and training. |
| [Kaggle T4](#kaggle) | Independent GPU jobs within quota. Pin one process to each T4 with `CUDA_VISIBLE_DEVICES`. |
| [Kaggle CPU](#kaggle) | Smoke runs, raw-policy arenas and analysis. |
| [Runpod GPU](#runpod) | First paid GPU fallback. |
| [Vast.ai GPU](#vastai) | Paid GPU fallback if Runpod cannot meet the workload or budget. |
| [GCE Spot CPU](#gce-spot) | CPU fallback for long runs that do not need a GPU. |

Check current price, quota and availability. Benchmark a complete unit before scaling out
on paid compute. Run fits concurrently only if the combined working set of their shuffled
memory-mapped stores fits in host RAM.

## Launch, recover and release

Use the [pinned Colab and Kaggle CLI commands](../README.md#quick-start). For Python A/Bs,
run each revision in a separate process with its own built extension and `PYTHONPATH`.

### Colab

Use the [campaign example](../scripts/colab/campaign.py) to stage source and inputs, launch
and fetch outputs. `stage-dir` refuses existing object keys; use a fresh key when
publishing inputs, or reference the existing key in a plan without restaging.
Use `campaign.py plan --cpu` (optionally `--high-mem`) for CPU-only units; those
sessions still count against the host-wide allocation limit. `SML_COLAB_MAX_ALLOCATIONS`
(default 2) is a local cap, not an account-tier GPU concurrency guarantee (an account may
permit only one L4 at a time); `runner.py run` waits on server session-limit refusals up to
`--wait-seconds`. Stage and fetch GCS archives through `scripts/colab/transport.py` rather
than raw `gsutil` or `gcloud storage cp` so object presence and SHA-256 digests are verified
after transfer. Keep the GCS signing key on
the controller; the VM uses signed URLs. Include bootstrap and upload in the campaign deadline.

After interruption, rerun the **same plan** to resume. To abandon a held allocation, use
`runner.py reconcile CAMPAIGN_ID` and confirm its absence with `colab sessions`. See the
[remote campaign contract](specs/experiment-system.md#remote-campaign-execution).

To queue follow-up work on a held VM, append units with `campaign.py plan --extend` to the
plan its controller is driving; each unit may set its own `hours`. Units appended after the
controller has finished its last unit need a new allocation.

If Colab cannot assign a GPU, check `colab sessions` and the runner log. If session
creation failed before any unit started and left an unresolved ledger, run
`runner.py reconcile CAMPAIGN_ID` before retrying the same plan. Reconciliation stops
any allocation it finds for that campaign; do not use it to resume a held unit.
For a sustained capacity outage, choose another host.

### Kaggle

Check remaining weekly GPU quota with `scripts/kaggle/kaggle quota` before staging a GPU
run; exhausted quota leaves kernels `QUEUED` without logs. Stage with
[`prepare.py`](../scripts/kaggle/prepare.py) (`--help` for options). Attach datasets
and saved outputs already on Kaggle rather than rebundling them. For native-only A/Bs, use
`--native-entry` and link the driver against CMake targets from each staged tree.

Wait for `datasets status` to report `ready` before pushing the kernel. Every `kernels push`
starts a run. Write results under `SML_OUTPUT` and finish before the session limit so Kaggle
can save them. Collect self-play in bounded chunks with distinct execution roots.

Download and verify the saved output. See the [Python entry recipe](../scripts/kaggle/python_entry.py)
for bundling study scripts and resuming from a saved run. Use Kaggle's session controls to
cancel; `kernels delete` deletes notebook content, not just the run.

### Paid GPU host setup

Choose direct SSH, CUDA 12 compatibility and enough temporary disk for builds, inputs and
outputs. Set a startup deadline and release the rental if it misses it; a hook reminder is
not a deadline or spending limit.

Verify the GPU with `nvidia-smi`. Stage the repo **including the game submodule** and the
study inputs under `/workspace`. Keep local credentials off the host. With `uv` installed,
run from the repo root:

```bash
uv sync --locked --python 3.12 --group native --extra export --extra cuda12 --extra tensorrt
export NVIDIA_TF32_OVERRIDE=0
```

Set `SML_ONNX_PROVIDER` for the workload. Run long jobs detached and publish completed units
as they finish. Verify required outputs and logs off-host before deleting a rental you own;
stopping can leave billable storage.

### Runpod

Use `runpodctl gpu list` to pick the cheapest available [approved GPU](../.agents/hooks/runpod-command-guard.py)
that fits the job. If none fits, choose another host. Launch a single Secure Cloud Pod with
an explicit image, a literal GPU ID and a unique `POD_NAME`:

```bash
runpodctl pod create --name "$POD_NAME" --gpu-id "NVIDIA RTX 2000 Ada Generation" \
  --cloud-type SECURE --image runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404 \
  --container-disk-in-gb 60 --ports 22/tcp
```

Save the returned `POD_ID`. If creation is inconclusive, check
`runpodctl pod list --all --name "$POD_NAME"` before retrying. Get the direct connection
with `runpodctl pod get "$POD_ID"` (`ssh.ip` and `ssh.port`), then follow
[GPU host setup](#paid-gpu-host-setup).
If the Pod is still initializing, troubleshoot startup before changing SSH keys.

Release with `runpodctl pod delete "$POD_ID"` and verify the ID is absent from
`runpodctl pod list --all`.

### Vast.ai

Use `uvx vastai@1.12.0` for `vastai`. Search verified offers for sufficient host CPU and RAM
and direct SSH. Create a labelled instance with `vastai/base-image:@vastai-automatic-tag`.
Read `new_contract` from the response: the CLI can exit zero on an API error. Connect using
`vastai ssh-url ID` and follow [GPU host setup](#paid-gpu-host-setup).

Release with `vastai destroy instance ID` and verify the ID is absent from
`vastai show instances`.

### GCE Spot

Use a controller with a bucket-scoped service account and a maximum VM lifetime ending
in `DELETE`. Publish each completed unit so a replacement can skip it after preemption.
Verify that the VM and any temporary disks are gone after release.

## Workload defaults

Start with the workload's default workers, concurrent games and leaf batch. When tuning,
measure complete units under the intended host load and check peak RAM and VRAM.

For canonical candidate-pool EAT on Kaggle T4, start with **packed mixed** for
batched collection (128 concurrent games) and **dense mixed** for single-game
PUCT at leaf batch 16. Set `SML_ONNX_PROVIDER=cuda-fp16` both when exporting and
when opening the actor. Use `sml export-onnx --row-layout packed` for the former
workload or `--row-layout dense` for the latter. Existing actors are not converted on load.
On the trained L6-P actor, leaf batch 1 showed no measurable speedup. Do not
increase the leaf batch just to match the benchmark; it changes the search.

On L4 start with packed CUDA EP for batched actors and GPU PPO rollouts. Compare
the qualified mixed export on the actual actor and batch before adopting T4 settings.
For single-game latency include CPU with a strict actor: dispatch can dominate at
batch one. TensorRT is a candidate for a **fixed** actor only when the whole graph passes
the [provider parity gates](specs/model-training.md#u-verification-weights-and-graph-interface)
at boundary shapes and enough calls amortize the engine build. Check the raw policy
logit at `K=1`: a one-choice softmax always returns one and hides engine errors.
Narrower TensorRT profiles built on T4 for RX-class workloads but failed that gate.

### Timed arenas

Warm the evaluator before wall-clock checks and record the host and worker count. To
compare allocations independently of host load, use the
[simulated clock](specs/experiment-system.md#time-controlled-arenas) with a fixed profile,
leaf batch and backend.
