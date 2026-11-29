"""Runpod monitor: arms on the Runpod CLI; probes `runpodctl pod list --all`.

Stopped Pods can still bill for storage, so include them. Lifecycle: `resource_monitor`.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from resource_monitor import PROBE_FAILED, Observation, ProviderCli, ResourceMonitor
from shell_invocations import invocations

CLI = ProviderCli(("runpodctl",), timeout_seconds=8)
LIST_ARGS = ("pod", "list", "--all", "--output", "json")
LIST_COMMAND = f"{CLI.display} {' '.join(LIST_ARGS)}"

MONITOR_PROMPT = f"""Finalize Runpod Pods before ending this turn.

{{report}}

1. Re-list with `{LIST_COMMAND}` and inspect a Pod with `{CLI.display} pod get <id>`
   when needed. Inspection must not start, stop, or recreate a Pod.
2. A Pod is yours only if this conversation shows that you created, resumed, or worked on it,
   or supervised its pipeline. Keep it if still needed for work or the user said to keep or
   not interrupt it. Otherwise, store and verify required outputs, checkpoints, and logs
   off the Pod before deleting it. A stopped Pod can still bill for storage.
3. Report other Pods and leave them alone. Account ownership alone is not evidence that a
   Pod is yours. If inspection or authentication fails, stop or delete nothing.
4. Delete only an explicit ID with `{CLI.display} pod delete <id>`, then re-list and confirm
   that ID is gone.
5. Report every observed Pod, the action taken, and its evidence.

Do this now rather than recommending it for later."""


def is_runpod_activity(command: str) -> bool:
    return any(Path(tokens[0]).name == "runpodctl" for tokens in invocations(command))


def pod_probe() -> Observation | None:
    listing = CLI.call(*LIST_ARGS)
    if isinstance(listing, Observation):
        return listing
    try:
        pods = json.loads(listing.stdout)
    except json.JSONDecodeError:
        pods = None
    if not isinstance(pods, list) or not all(
        isinstance(pod, dict) and isinstance(pod.get("id"), str) and pod["id"].strip()
        for pod in pods
    ):
        return Observation(f"`{LIST_COMMAND}` did not return a valid Pod listing.", frozenset({PROBE_FAILED}))
    if not pods:
        return None
    fields = ("id", "name", "desiredStatus", "runtimeStatus", "gpuId", "gpuCount", "volumeInGb", "costPerHr", "createdAt")
    rows = [json.dumps({key: pod[key] for key in fields if key in pod}) for pod in pods]
    report = "Runpod Pods on this account:\n" + "\n".join(f"- {row}" for row in rows)
    return Observation(report, frozenset(pod["id"] for pod in pods))


MONITOR = ResourceMonitor(
    state_dir=Path(tempfile.gettempdir()) / "sml-runpod-pod-monitor",
    is_activity=is_runpod_activity,
    probe=pod_probe,
    prompt=MONITOR_PROMPT,
)

if __name__ == "__main__":
    MONITOR.main()
