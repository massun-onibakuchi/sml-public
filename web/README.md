# Build and run

Set up the [repository environment](../README.md#quick-start) and activate the Emscripten SDK. From the repository root:

```sh
cd web
npm ci
npm run e2e:prepare
npm run serve
```

Open <http://127.0.0.1:8780/>. To benchmark the running site, use a second terminal:

```sh
cd web
npm run bench
```

## Deploy to Cloudflare

Build with `npm run e2e:prepare` as above and verify that `dist/`:

```sh
npx playwright install chromium
npm run test:e2e -- --project=chromium -g 'Tonkotsu and Lapis'
```

On a WebGPU-capable browser, open the local site, select Lapis and **GPU (WebGPU)**
under Advanced in Custom Game, and verify that Lapis makes a move. Publish the
same `dist/` with `npx wrangler deploy`.

Deploy targets the `sml-web` Worker in `wrangler.toml`. Both ONNX runtimes are included;
no external runtime URL is needed. The build packages WebGPU's WASM as a gzip asset
and rejects any file over Cloudflare's 25 MiB limit.
