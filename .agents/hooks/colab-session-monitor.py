"""Colab session monitor: arms on the Colab CLI or a session wrapper; probes `colab sessions`.

An authoritative empty listing stays silent. Lifecycle and adapters: `resource_monitor`.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

from resource_monitor import Observation, ProviderCli, ResourceMonitor
from shell_invocations import invocations

CLI = ProviderCli.group("colab", "colab", timeout_seconds=8)
NO_ACTIVE_SESSIONS = "[colab] No active sessions found on server."
# Repository wrappers that create or drive a paid assignment.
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
    """Return whether a shell command invokes the Colab CLI or a session wrapper."""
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
    """Return the server listing (or why it failed); None when Colab reports no sessions."""
    result = CLI.call("sessions")
    if isinstance(result, Observation):
        return result
    if NO_ACTIVE_SESSIONS in result.stdout:
        return None
    listing = result.stdout.strip()
    # Session rows read `[name] <assignment> | Hardware: …`; `[colab] …` rows are CLI notices.
    keys = frozenset(
        line.split(" | ", 1)[0]
        for line in (raw.strip() for raw in listing.splitlines())
        if line and not line.startswith("[colab]")
    )
    return Observation(f"`{CLI.display} sessions` lists:\n{listing}", keys or frozenset({listing}))


MONITOR = ResourceMonitor(
    state_dir=Path(tempfile.gettempdir()) / "sml-colab-session-monitor",
    is_activity=is_colab_activity,
    probe=session_probe,
    prompt=MONITOR_PROMPT,
)

if __name__ == "__main__":
    MONITOR.main()
