---
name: herdr-orchestration
description: Delegate a bounded coding, review, or planning task when the user explicitly requests Herdr.
---

# Herdr orchestration

Before controlling Herdr, load its release-matched operating contract:

```bash
herdr --skill
```

Follow that contract for commands, identifiers, lifecycle, and safety. For each delegation, create
a dedicated tab in the current workspace and launch in its root pane. For supported Herdr kinds,
start a uniquely named agent. Name the tab `<agent>-<task-slug>`, or `<agent>-<model>-<task-slug>`
when a model is specified. Do not split the current tab for delegation.

Give each agent a bounded task contract: goal, relevant context, scope, constraints, success
criteria, and requested output.

Read only the reference for the agent being launched:

- Antigravity CLI: [references/antigravity.md](references/antigravity.md)
- Claude Code: [references/claude-code.md](references/claude-code.md)
- NanoCode: [references/nanocode.md](references/nanocode.md)
- OMP: [references/omp.md](references/omp.md)
- Pi: [references/pi.md](references/pi.md)

For other agents, consult the agent CLI's current `--help` or official reference. Preserve
user-requested choices and rely on configured defaults otherwise. With `herdr agent start`, pass
native launch arguments only after Herdr's `--` separator.
