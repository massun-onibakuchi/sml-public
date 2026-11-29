# Build and run

Set up the [repository environment](../README.md#quick-start) and activate the Emscripten SDK. From the repository root:

```sh
cd web
npm ci
uv run python scripts/stage_models.py --bundle-webgpu-runtime
npm run build
npm run serve
```

Open <http://127.0.0.1:8780/>. To benchmark the running site, use a second terminal:

```sh
cd web
npm run bench
```
