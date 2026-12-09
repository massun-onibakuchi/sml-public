"""Window plans of a study's arms over restored generations (docs/specs/eat-generations.md#window-fit).

An arms file describes where restored generations live and what each arm fits:

    {"generations": {"<g>": {"directory": "<work-relative pattern with {s}>", "lanes": L}},
     "windows": {"<W>": {"anchors": [names], "teachers": [names]?, "subset": {"fold", "folds"}?,
                         "lineages": [{"generation": g, "role": r, "chunks": c, "hold_chunks": h,
                                       "seeds": [s, ...]?}]}},
     "recipes": {"<R>": {recipe overrides}}}

A lineage of a window reads seeds 1 and 2 of its generation unless it lists `seeds` (`chunks` an
integer for every seed, or one count per seed 1 and 2); anchors, teachers and `init` name
`<name>.pt` in the first of the checkpoint directories that holds it. A plan names exactly the chunk
extent it reads, so extra chunks of a restore never enter, and every chunk of that extent must exist.
A lineage is named `<g>-<s>`: its hold-out's scores are published as `hold<g>-<s>`.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path


def checkpoint_path(name: str, directories: Sequence[Path]) -> Path:
    """`<name>.pt` in the first directory that holds it."""
    for directory in directories:
        if (path := directory / f"{name}.pt").is_file():
            return path.resolve()
    raise FileNotFoundError(f"checkpoint {name}.pt is in none of {[str(d) for d in directories]}")


def window_plan(arms: Mapping, window: str, recipe: str, work: Path, checkpoints: Sequence[Path],
                init: str | None = None) -> dict:
    """`init`: a checkpoint whose weights the fit continues from (default: the recipe's fresh model)."""
    spec, generations = arms["windows"][window], arms["generations"]
    plan = {"anchors": [str(checkpoint_path(name, checkpoints)) for name in spec["anchors"]],
            "lineages": [], "recipe": arms["recipes"][recipe]}
    if init is not None:
        plan["init"] = str(checkpoint_path(init, checkpoints))
    if "teachers" in spec:
        plan["teachers"] = [str(checkpoint_path(name, checkpoints)) for name in spec["teachers"]]
    if "subset" in spec:
        plan["subset"] = dict(spec["subset"])
    for item in spec["lineages"]:
        generation = generations[str(item["generation"])]
        for s in item.get("seeds", (1, 2)):
            chunks = item["chunks"] if isinstance(item["chunks"], int) else item["chunks"][s - 1]
            directory = (work / generation["directory"].format(s=s)).resolve()
            first = item["hold_chunks"] if item["role"] in ("distill", "reanalyse") else 0
            missing = [name for lane in range(generation["lanes"]) for index in range(first, chunks)
                       if not (directory / (name := f"chunk-{lane}-{index:03d}") / "manifest.json").is_file()]
            if missing:
                raise FileNotFoundError(f"{directory}: window chunks missing: {missing}")
            entry = {"directory": str(directory), "role": item["role"], "lanes": generation["lanes"],
                     "chunks": chunks, "hold_chunks": item["hold_chunks"], "name": f"{item['generation']}-{s}"}
            if "store" in item:
                entry["store"] = str((work / item["store"].format(s=s)).resolve())
            plan["lineages"].append(entry)
    return plan


__all__ = ["checkpoint_path", "window_plan"]
