"""Shared GCE instance monitor hook for coding-agent adapters.

A session arms the monitor by running a `gcloud ... compute` command. While armed, each stop
lists the project's instances: none disarms silently; a set not yet reported asks the agent to
finalize the instances it owns. Codex feeds hook payloads on stdin; OMP and Pi pass a
payload file whose stop payload also carries the turn's shell commands.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

LIST_TIMEOUT_SECONDS = 20
GCE_COMMAND = re.compile(
    r"(?:^|[\n;&|()])\s*(?:rtk\s+)?(?:\S*/)?gcloud\s[^\n;&|]*\bcompute\b"
)
STATE_DIR = Path(tempfile.gettempdir()) / "sml-gce-instance-monitor"
PROBE_FAILED = "probe-failed"

FINALIZE_PROMPT = """GCE instances exist after this turn:

{instances}

Finalize them before ending this turn.

1. An instance is yours only if this conversation shows that you worked on, created, or resumed
   it, or supervised its pipeline.
   Keep yours while work still needs it or the user said to keep it.
2. For each of yours that is no longer needed, first store its required outputs, checkpoints,
   and logs durably (local artifacts or GCS) and verify the copy, then delete it with
   `gcloud compute instances delete <name> --zone <zone> --quiet`. Stopping is not enough:
   a TERMINATED instance still bills for its disks.
3. Every other instance is not yours; do not stop or delete it on your own. Report it and leave
   it as is.
4. If inspection or authentication fails, delete nothing.
5. Report every listed instance, the action taken, and its evidence.

Do this now rather than recommending it for later."""

PROBE_FAILED_PROMPT = """`gcloud compute instances list` failed after this session ran GCE commands:

{error}

GCE instances may still be running. Delete or stop nothing; report this failure to the user
together with any instance this session created."""


def list_instances() -> list[dict[str, Any]] | str:
    """Return the project's instances, or an error description when listing fails."""
    try:
        result = subprocess.run(
            ["gcloud", "compute", "instances", "list", "--format=json"],
            capture_output=True,
            check=False,
            stdin=subprocess.DEVNULL,
            text=True,
            timeout=LIST_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return str(error)
    if result.returncode != 0:
        return result.stderr.strip() or f"exit status {result.returncode}"
    try:
        instances = json.loads(result.stdout or "[]")
    except json.JSONDecodeError as error:
        return f"unparseable output: {error}"
    return instances if isinstance(instances, list) else "unexpected output shape"


def describe(instance: dict[str, Any]) -> str:
    # selfLink: .../projects/<project>/zones/<zone>/instances/<name>
    link = str(instance.get("selfLink", "")).split("/")
    project = link[link.index("projects") + 1] if "projects" in link else "?"
    zone = str(instance.get("zone", "?")).rsplit("/", 1)[-1]
    labels = ",".join(f"{k}={v}" for k, v in sorted(instance.get("labels", {}).items()))
    return (
        f"- {instance.get('name', '?')}  project={project}  zone={zone}  "
        f"status={instance.get('status', '?')}  created={instance.get('creationTimestamp', '?')}"
        + (f"  labels={labels}" if labels else "")
    )


def marker_path(payload: dict[str, Any]) -> Path | None:
    session_id = payload.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        return None
    return STATE_DIR / hashlib.sha256(session_id.encode()).hexdigest()


def record_activity(payload: dict[str, Any], commands: list[Any]) -> None:
    marker = marker_path(payload)
    if marker is None or marker.exists():
        return
    if any(isinstance(c, str) and GCE_COMMAND.search(c) for c in commands):
        STATE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
        marker.touch(mode=0o600)


def stop_prompt(payload: dict[str, Any]) -> str | None:
    """Return the finalization prompt, or None when nothing new needs attention."""
    commands = payload.get("commands")
    if isinstance(commands, list):
        record_activity(payload, commands)
    marker = marker_path(payload)
    if payload.get("stop_hook_active") is True or marker is None or not marker.exists():
        return None

    instances = list_instances()
    if isinstance(instances, list):
        if not instances:
            marker.unlink(missing_ok=True)
            return None
        lines = sorted(describe(instance) for instance in instances)
        fingerprint = hashlib.sha256("\n".join(lines).encode()).hexdigest()
        prompt = FINALIZE_PROMPT.format(instances="\n".join(lines))
    else:
        fingerprint = PROBE_FAILED
        prompt = PROBE_FAILED_PROMPT.format(error=instances[-2000:])

    # Report each distinct state once; an unchanged set was already handled or kept.
    if marker.read_text() == fingerprint:
        return None
    marker.write_text(fingerprint)
    return prompt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-activity", action="store_true")
    parser.add_argument("--payload-file", type=Path)
    parser.add_argument("--text", action="store_true", help="print the prompt as plain text")
    args = parser.parse_args()

    payload = json.loads(args.payload_file.read_text()) if args.payload_file else json.load(sys.stdin)
    if args.record_activity:
        tool_input = payload.get("tool_input")
        if payload.get("tool_name") == "Bash" and isinstance(tool_input, dict):
            record_activity(payload, [tool_input.get("command")])
        return

    prompt = stop_prompt(payload)
    if prompt is None:
        return
    if args.text:
        print(prompt)
    else:
        json.dump({"decision": "block", "reason": prompt}, sys.stdout)


if __name__ == "__main__":
    main()
