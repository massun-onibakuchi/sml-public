"""Vast.ai instance monitor: arms on the Vast.ai CLI; probes `vastai show instances`.

Every listed instance bills (storage from creation, GPU while running), so any instance is
live; an authoritative empty listing stays silent. Lifecycle and adapters: `resource_monitor`.
"""

from __future__ import annotations

import json
import re
import shlex
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from resource_monitor import PROBE_FAILED, Observation, ProviderCli, ResourceMonitor
from shell_invocations import invocations

CLI = ProviderCli.tool("vastai@1.12.0", timeout_seconds=20)
LIST_ARGS = ("show", "instances", "--raw")

MONITOR_PROMPT = f"""Finalize Vast.ai instances before ending this turn.

{{report}}

1. Re-list with `{CLI.display} show instances --raw`; inspect one with
   `{CLI.display} show instance <id> --raw` or `{CLI.display} logs <id> --tail 50`.
   Inspection must not start, stop, reboot, or recreate an instance.
2. An instance is yours only if this conversation shows that you created, resumed, or worked
   on it, or supervised its pipeline. Keep it if work still needs it or the user said to keep
   or not interrupt it. Otherwise, first store its required outputs, checkpoints, and logs
   durably (local artifacts or GCS) and verify the copy, then destroy it with
   `{CLI.display} destroy instance <id> -y`. Stopping is not enough: a stopped instance
   still bills for its disk.
3. Every other instance is not yours; do not stop or destroy it on your own. Report it and
   leave it as is. Account ownership alone is not evidence that it belongs to you.
4. Destroy only an explicit id. If inspection or authentication fails, destroy nothing.
5. Report every listed instance, the action taken, and its evidence.

Do this now rather than recommending it for later."""


def is_vast_activity(command: str) -> bool:
    """Return whether a shell command invokes the Vast.ai CLI."""
    return any(Path(tokens[0]).name == "vastai" for tokens in invocations(command))


def _describe(instance: dict[str, Any]) -> str:
    started = instance.get("start_date")
    if isinstance(started, (int, float)):
        started = datetime.fromtimestamp(started, timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    price = instance.get("dph_total")
    fields = {
        "label": instance.get("label"),
        "status": instance.get("actual_status"),
        "intended": instance.get("intended_status"),
        "gpu": f"{instance.get('num_gpus', '?')}x {instance.get('gpu_name', '?')}",
        "price": f"${price:.3f}/h" if isinstance(price, (int, float)) else None,
        "ssh": f"{instance.get('ssh_host')}:{instance.get('ssh_port')}" if instance.get("ssh_host") else None,
        "started": started,
        "message": " ".join(str(instance.get("status_msg") or "").split())[:160] or None,
    }
    return f"- {instance['id']}  " + "  ".join(f"{key}={value}" for key, value in fields.items() if value)


def instance_probe() -> Observation | None:
    """Return every account instance (or why listing failed); None when there are none."""
    listing = CLI.call(*LIST_ARGS)
    if isinstance(listing, Observation):
        return listing
    # Rows also carry the instance environment; report selected fields only.
    start = next((m.start() for m in re.finditer(r"^\[", listing.stdout, re.MULTILINE)), None)
    try:
        instances = json.JSONDecoder().raw_decode(listing.stdout[start:])[0] if start is not None else None
    except json.JSONDecodeError:
        instances = None
    if not isinstance(instances, list) or not all(isinstance(row, dict) and "id" in row for row in instances):
        # The CLI exits 0 even when the API refuses it (e.g. not logged in), with the error on stderr.
        command = shlex.join((*CLI.argv, *LIST_ARGS))
        detail = (listing.stdout.strip() or listing.stderr.strip())[-2000:]
        report = f"`{command}` printed an unrecognized listing:\n{detail}"
        return Observation(report, frozenset({PROBE_FAILED}))
    if not instances:
        return None
    report = "Vast.ai instances on this account:\n" + "\n".join(_describe(row) for row in instances)
    return Observation(report, frozenset(str(row["id"]) for row in instances))


MONITOR = ResourceMonitor(
    state_dir=Path(tempfile.gettempdir()) / "sml-vast-instance-monitor",
    is_activity=is_vast_activity,
    probe=instance_probe,
    prompt=MONITOR_PROMPT,
)

if __name__ == "__main__":
    MONITOR.main()
