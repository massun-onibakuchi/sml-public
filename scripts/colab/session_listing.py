from __future__ import annotations

import re
from dataclasses import dataclass

_EMPTY = "[colab] No active sessions found on server."
_PRUNED = re.compile(r"\[colab\] Pruned \d+ stale local session\(s\)\.")
_UPDATE_NOTICE = re.compile(
    r"\A\s*\[colab\] A new version of Colab CLI is available: [\d.]+ \(current: [\d.]+\)\n"
    r"\[colab\] Run 'colab update' to update\.\n"
    r'\[colab\] To silence this check, set "enable_update_check": false in ~/\.config/colab-cli/settings\.json\n'
)
_ROW = re.compile(r"\[(?P<name>[^\]]+)\]\s+(?P<endpoint>\S+)\s*\|\s*(?P<rest>.+)")


@dataclass(frozen=True)
class SessionRecord:
    name: str
    endpoint: str
    fields: dict[str, str]

    @property
    def hardware(self) -> str | None:
        return self.fields.get("Hardware")

    @property
    def shape(self) -> str | None:
        return self.fields.get("Shape")

    def to_dict(self) -> dict[str, object]:
        return {"name": self.name, "endpoint": self.endpoint, "fields": dict(self.fields)}


def parse_session_listing(stdout: str) -> list[SessionRecord] | None:
    """None means unrecognized; only the explicit empty notice proves absence."""
    stdout = _UPDATE_NOTICE.sub("", stdout, count=1)
    lines = [line for raw in stdout.splitlines() if (line := raw.strip()) and not _PRUNED.fullmatch(line)]
    if lines == [_EMPTY]:
        return []
    records = []
    for line in lines:
        match = _ROW.fullmatch(line)
        if match is None:
            return None
        fields: dict[str, str] = {}
        for part in match["rest"].split("|"):
            key, sep, value = part.strip().partition(":")
            if not sep or not key.strip():
                return None
            fields[key.strip()] = value.strip()
        if "Hardware" not in fields:
            return None
        records.append(SessionRecord(match["name"], match["endpoint"], fields))
    return records or None
