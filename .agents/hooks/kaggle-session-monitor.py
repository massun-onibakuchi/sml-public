"""Inspect recent account kernels after CLI activity; a failed listing is not evidence of
completion."""

from __future__ import annotations

import json
import re
import shlex
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

from resource_monitor import PROBE_FAILED, REPO, Observation, ProviderCli, ResourceMonitor
from shell_invocations import invocations

# Bare CLI authentication fails under OpenSSL 3.5+.
CLI = ProviderCli((str(REPO / "scripts/kaggle/kaggle"),), timeout_seconds=20)
# Window allows for queueing beyond Kaggle’s 12-hour run limit.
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
4. Stop a run with `{CLI.display} kernels cancel <owner/kernel-slug> [--version N]`.
   `kaggle kernels delete` deletes notebook content; never use it as a stop. If the cancel
   fails, stop nothing else and report the run to the user.
5. Report every listed run, the action taken, and its evidence.

Do this now rather than recommending it for later."""


def is_kaggle_activity(command: str) -> bool:
    return any(Path(tokens[0]).name == "kaggle" for tokens in invocations(command))


def _recent_kernels(stdout: str, now: datetime) -> list[str] | None:
    """Latest-run refs within RUN_WINDOW; None on parse failure."""
    # Update warnings precede JSON on stdout.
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
            # lastRunTime is naive UTC at push start.
            started = datetime.fromisoformat(str(kernel["lastRunTime"])).replace(tzinfo=timezone.utc)
        except (KeyError, ValueError):
            refs.append(kernel["ref"])  # Unknown start: inspect rather than assume finished.
            continue
        if now - started <= RUN_WINDOW:
            refs.append(kernel["ref"])
    return refs


def _unfinished(ref: str) -> str | None:
    result = CLI.call("kernels", "status", ref)
    if isinstance(result, Observation):
        return f"- {ref}: status unavailable. {result.report}"
    match = _STATUS.search(result.stdout)
    if match is None:
        return f"- {ref}: unrecognized status output:\n{result.stdout.strip()}"
    status = match.group(1).upper()
    return None if status in FINISHED else f"- {ref}: {status}"


def run_probe(now: datetime | None = None) -> Observation | None:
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
