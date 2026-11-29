// Shapes the worker reads itself: the staged setup and its actors. Match state, logs and
// listings cross as the native host's JSON text, which the board reads.

export type Json = null | boolean | number | string | Json[] | { [key: string]: Json };

export interface ModelRef {
  label: string;
  actor: { kind: string; payload_sha256: string };
}

// How a model's scores become its policy (`docs/specs/model-training.md#policy-law`).
export type PolicyLaw = "leaf" | "staged";

export interface StagedFile {
  path: string;
  sha256: string;
  byte_count: number;
}

export interface EatActor extends ModelRef {
  graph: StagedFile;
  policy_law: PolicyLaw;
}

export interface NnueActor extends ModelRef {
  value: StagedFile;
  policy: StagedFile;
}

export type StagedModel = EatActor | NnueActor;

// `setup.json`, written by `scripts/stage_models.py`.
export interface Setup {
  setup_contract: string;
  max_game_plies: number;
  search: { [key: string]: Json };
  models: StagedModel[];
  // Null disables WebGPU; otherwise an external HTTPS URL or explicit bundled `ort/` path.
  webgpu_runtime_url: string | null;
}
