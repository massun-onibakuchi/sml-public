---
name: repo-docs
description: Create, update, or delete normative subsystem contracts under docs/specs/.
---

## Specification contract

Each file under `docs/specs/` is the normative contract for its scope's intended end
state — not proof of what the code currently does.

- Prefer executable contracts for mechanically checkable details. Reference canonical
  types, schemas, and tests instead of restating their definitions in prose.

## Specs change

Change specs when intended contracts change or their prose needs correction or removal.
Exploratory choices do not establish requirements until adopted.

Neither the code nor the prose automatically wins a disagreement.
