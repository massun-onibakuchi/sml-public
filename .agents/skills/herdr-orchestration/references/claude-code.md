# Claude Code

Pass user-requested model and reasoning choices through Claude Code's native `--model` and
`--effort` flags after Herdr's `--` separator. Omit either flag when it was not requested.

For authorized unattended work, pass `--permission-mode bypassPermissions` to avoid waiting
at approval prompts. Keep the delegated task within the user's authorized scope; this flag
does not authorize additional actions. If an action needs new approval, return it to the
parent rather than expanding the task's permissions.
