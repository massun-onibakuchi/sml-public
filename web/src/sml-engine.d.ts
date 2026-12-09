// Emscripten output; `src/worker/engine.ts` types the module.
declare module "sml-engine" {
  const createEngine: (options?: object) => Promise<unknown>;
  export default createEngine;
}
