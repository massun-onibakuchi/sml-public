// The Emscripten factory `web/engine` builds; `src/worker/engine.ts` types its module.
declare module "sml-engine" {
  const createEngine: (options?: object) => Promise<unknown>;
  export default createEngine;
}
