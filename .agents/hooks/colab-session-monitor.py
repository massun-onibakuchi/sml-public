"""Colab CLI or session-wrapper activity arms the `colab sessions` probe. An authoritative empty
listing stays silent."""

from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

from resource_monitor import PROBE_FAILED, Observation, ProviderCli, ResourceMonitor
from shell_invocations import invocations

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/colab"))
from session_listing import parse_session_listing

CLI = ProviderCli.group("colab", "colab", timeout_seconds=8)
_SESSION_SCRIPTS = ("scripts/colab/runner.py", "scripts/colab/session.py")
_PYTHON = re.compile(r"python(?:3(?:\.\d+)?)?\Z")

MONITOR_PROMPT = f"""Finalize Colab sessions before ending this turn.

{{report}}

1. Re-list with `{CLI.display} sessions`. Inspect named sessions with
   `{CLI.display} status -s <name>` and `{CLI.display} log -s <name> -n 20` when needed.
   Inspection must not restart a kernel.
2. A session is yours only if this conversation shows that you worked on, created, or resumed
   it, or supervised its pipeline. Keep it if work still needs it or the user said to keep or
   not interrupt it. Otherwise, stop it only after required outputs, checkpoints, and logs are
   durably stored.
3. Every other session is not yours; do not stop it on your own. Report it and leave it running.
4. Stop only an explicit name with `{CLI.display} stop -s <name>`. If inspection or
   authentication fails, stop nothing.
5. Report every observed session, the action taken, and its evidence.

Do this now rather than recommending it for later."""


def _is_session_script(path: str) -> bool:
    return any(path == script or path.endswith("/" + script) for script in _SESSION_SCRIPTS)


def is_colab_activity(command: str) -> bool:
    for tokens in invocations(command):
        executable = Path(tokens[0]).name
        if executable == "colab" or _is_session_script(tokens[0]):
            return True
        if _PYTHON.fullmatch(executable):
            script = next((token for token in tokens[1:] if not token.startswith("-")), None)
            if script is not None and _is_session_script(script):
                return True
    return False


def session_probe() -> Observation | None:
    """None means Colab reported no sessions, not probe failure."""
    result = CLI.call("sessions")
    if isinstance(result, Observation):
        return result
    records = parse_session_listing(result.stdout)
    listing = result.stdout.strip()
    if records is None:
        return Observation(f"`{CLI.display} sessions` returned unrecognized output:\n{listing}", frozenset({PROBE_FAILED}))
    if not records:
        return None
    keys = frozenset(record.endpoint for record in records)
    return Observation(f"`{CLI.display} sessions` lists:\n{listing}", keys)


MONITOR = ResourceMonitor(
    state_dir=Path(tempfile.gettempdir()) / "sml-colab-session-monitor",
    is_activity=is_colab_activity,
    probe=session_probe,
    prompt=MONITOR_PROMPT,
)

if __name__ == "__main__":
    MONITOR.main()
