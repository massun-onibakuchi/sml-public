# NanoCode

If `herdr agent` does not list a `nanocode` kind, run `nanocode` with `herdr pane run` in the
dedicated tab's root pane. Send prompts and read replies with `herdr pane` commands;
`herdr agent wait` does not track NanoCode in this mode.

For Gemini subscription turns, pass `--harness antigravity --google-auth antigravity` and select
an exact model ID with `--model` (e.g. `gemini-4-neon-high`).
