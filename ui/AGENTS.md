# UI

`ui/` supports board play and review. It consumes `splendor_ai`; the
library must not import or package the UI.

- Match logs are operator evidence. Retain actor
  payload identity and actual play conditions, including assistance and timeouts.
- `ui/static` is also the browser board (`web/`)

## Testing

- For the localhost board browser E2E, install the root Python test dependencies with
  `uv sync --locked --group dev --group native --group ui --extra export --extra onnxruntime`,
  then install Chromium with `uv run python -m playwright install chromium`.
  Run the UI tests with `uv run pytest ui/tests`.
