"""Kaggle run monitor: arms on the Kaggle CLI; probes recent account runs' status.

Agents start Kaggle compute only through `kaggle kernels push` (saved batch runs), so the probe
checks every account kernel whose latest run started inside `RUN_WINDOW`; all finished stays
silent. Lifecycle and adapters: `resource_monitor`.
"""

from __future__ import annotations

import json
import re
import shlex
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

from resource_monitor import PROBE_FAILED, Observation, ProviderCli, ResourceMonitor
from shell_invocations import invocations

CLI = ProviderCli(
    ("uv", "run", "--isolated", "--frozen", "--only-group", "kaggle", "--python", "3.12", "kaggle"),
    timeout_seconds=20,
)
# Kaggle ends a run after at most 12 hours; the margin covers queueing.
RUN_WINDOW = timedelta(hours=24)
LIST_PAGE_SIZE = 50
LIST_ARGS = (
    "kernels", "list", "--mine", "--sort-by", "dateRun",
    "--page-size", str(LIST_PAGE_SIZE), "--format", "json",
)
FINISHED = frozenset({"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"})
_STATUS = re.compile(r'has status "(?:KernelWorkerStatus\.)?([A-Za-z_]+)"')

MONITOR_PROMPT = f"""Finalize Kaggle runs before ending this turn.

{{report}}

1. Re-check a run with `{CLI.display} kernels status <owner/kernel-slug>`. Inspection must
   not push, start, or restart a run.
2. A run is yours only if this conversation shows that you pushed, resumed, or supervised it.
   Keep it if work still needs it or the user said to keep or not interrupt it. Otherwise,
   stop it only after required outputs, checkpoints, and logs are durably stored and the saved
   copy is verified.
3. Every other run is not yours; do not stop it on your own. Report it and leave it running.
   Account ownership alone is not evidence that it belongs to you.
4. The Kaggle CLI has no run-cancel command, and `kaggle kernels delete` deletes notebook
   content; never use it as a stop. If you cannot stop an explicitly identified run of yours
   through Kaggle's own session controls, stop nothing and report the run to the user.
5. Report every listed run, the action taken, and its evidence.

Do this now rather than recommending it for later."""


def is_kaggle_activity(command: str) -> bool:
    """Return whether a shell command invokes the Kaggle CLI."""
    return any(Path(tokens[0]).name == "kaggle" for tokens in invocations(command))


def _recent_kernels(stdout: str, now: datetime) -> list[str] | None:
    """Return refs whose latest run started inside RUN_WINDOW; None when unparseable."""
    # The CLI prints its update warning on stdout ahead of the JSON array.
    start = next((m.start() for m in re.finditer(r"^\[", stdout, re.MULTILINE)), None)
    if start is None:
        return [] if "No kernels found" in stdout else None
    try:
        kernels, _ = json.JSONDecoder().raw_decode(stdout[start:])
    except json.JSONDecodeError:
        return None
    if not isinstance(kernels, list):
        return None

    refs = []
    for kernel in kernels:
        if not isinstance(kernel, dict) or not isinstance(kernel.get("ref"), str):
            return None
        try:
            # lastRunTime is naive UTC, set when a push starts the run.
            started = datetime.fromisoformat(str(kernel["lastRunTime"])).replace(tzinfo=timezone.utc)
        except (KeyError, ValueError):
            refs.append(kernel["ref"])  # Unknown start: inspect rather than assume finished.
            continue
        if now - started <= RUN_WINDOW:
            refs.append(kernel["ref"])
    return refs


def _unfinished(ref: str) -> str | None:
    """Return a report line for an unfinished or uninspectable run; None when finished."""
    result = CLI.call("kernels", "status", ref)
    if isinstance(result, Observation):
        return f"- {ref}: status unavailable. {result.report}"
    match = _STATUS.search(result.stdout)
    if match is None:
        return f"- {ref}: unrecognized status output:\n{result.stdout.strip()}"
    status = match.group(1).upper()
    return None if status in FINISHED else f"- {ref}: {status}"


def run_probe(now: datetime | None = None) -> Observation | None:
    """Return unfinished recent runs (or the probe failure); None when every recent run finished."""
    listing = CLI.call(*LIST_ARGS)
    if isinstance(listing, Observation):
        return listing
    refs = _recent_kernels(listing.stdout, now or datetime.now(timezone.utc))
    if refs is None:
        command = shlex.join((*CLI.argv, *LIST_ARGS))
        report = f"`{command}` printed an unrecognized listing:\n{listing.stdout.strip()}"
        return Observation(report, frozenset({PROBE_FAILED}))

    with ThreadPoolExecutor(max_workers=8) as pool:
        unfinished = [(ref, line) for ref, line in zip(refs, pool.map(_unfinished, refs)) if line]
    if not unfinished:
        return None
    report = "Kaggle runs on this account that have not finished:\n" + "\n".join(line for _, line in unfinished)
    return Observation(report, frozenset(ref for ref, _ in unfinished))


MONITOR = ResourceMonitor(
    state_dir=Path(tempfile.gettempdir()) / "sml-kaggle-session-monitor",
    is_activity=is_kaggle_activity,
    probe=run_probe,
    prompt=MONITOR_PROMPT,
)

if __name__ == "__main__":
    MONITOR.main()
