// Shapes the worker reads itself; match state, logs and listings stay native JSON text.

import contract from "../../setup-contract.json";

export type Json = null | boolean | number | string | Json[] | { [key: string]: Json };

export interface ModelRef {
  label: string;
  actor: { kind: string; payload_sha256: string };
}

// `docs/specs/model-training.md#policy-law`.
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

export type Family = "eat" | "nnue";

// A family's play search and belief (`docs/specs/versus.md#agent-search`), checked natively.
export type Operator = {
  search: { [key: string]: Json };
  belief: { temperature: number; floor: number } | null;
};

// Written by `scripts/stage_models.py`; `defaults` labels each backend's default AI seat.
export interface Setup {
  setup_contract: string;
  max_game_plies: number;
  operators: Record<Family, Operator>;
  defaults: Record<"wasm" | "webgpu", string>;
  models: StagedModel[];
}

export async function loadSetup(base: string): Promise<Setup> {
  const response = await fetch(new URL("setup.json", base));
  if (!response.ok) throw new Error(`cannot load setup.json: HTTP ${response.status}`);
  const setup = await response.json() as Setup;
  if (setup.setup_contract !== contract.setup_contract) throw new Error(`setup.json is not ${contract.setup_contract}`);
  return setup;
}
