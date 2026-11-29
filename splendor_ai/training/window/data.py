"""A training window over evidence stores and the prefetching loader that feeds a fit.

A window is an ordered list of sources, each one evidence store with its per-decision value
targets `[D, 3]`, policy and value weights, and per-candidate policy target. Decisions are
numbered across sources in order; a batch is any set of window decisions.

A background gather overlaps host and device work:

- host (a background thread, `depth` batches ahead): each source's batch rows and candidate
  members, then the `uint8` codes and targets gathered from the memory-mapped columns into
  pinned tensors (about 1.7 KB per decision);
- device: non-blocking transfer of packed columns and decode through exact float32 tables.

The page-cache footprint is the compact window itself, shared by every process on the host that
maps the same files.
"""
from __future__ import annotations

import queue
import threading
from dataclasses import dataclass

import numpy as np
import torch

from splendor_ai.bindings import STANDARD_CATALOG
from splendor_ai.bindings._cppsml import _eat_pool_card_tokens
from splendor_ai.eat.rows import pack_decision_rows
from splendor_ai.preparation.evidence.labels import value_targets
from splendor_ai.preparation.evidence.store import CODED, EvidenceStore, input_columns, lookup


@dataclass
class Source:
    store: EvidenceStore
    # Scoring reads only inputs; it never allocates window-sized dummy labels.
    values: np.ndarray | None = None  # [D, 3] value distribution
    policy: np.ndarray | None = None  # [M] packed probabilities
    policy_weight: np.ndarray | None = None  # [D]; absent means unit mass
    search_weight: float = 0.75  # if no explicit WDL teacher is supplied

    def __len__(self) -> int:
        return len(self.store)


class Window:
    def __init__(self, sources: list[Source], device):
        self.sources = list(sources)
        self.device = torch.device(device)
        self.tables = {key: torch.from_numpy(lookup(key).reshape(-1)).to(self.device) for key in CODED}
        self.bases = {key: torch.arange(lookup(key).shape[0], device=self.device) * 256 for key in CODED}
        self.bounds = np.cumsum([0, *(len(s) for s in sources)], dtype=np.int64)
        stores = [s.store for s in sources]
        self.candidate_bases = np.cumsum([0, *(store.offsets[-1] for store in stores)], dtype=np.int64)
        self.columns = input_columns(stores)
        self.columns["pool_card_tokens"] = _eat_pool_card_tokens(str(STANDARD_CATALOG))
        self.pool = torch.from_numpy(self.columns["pool_card_tokens"]).to(self.device)
        self.weighted = any(s.policy_weight is not None for s in sources)

    def __len__(self) -> int:
        return int(self.bounds[-1])

    def gather(self, index: np.ndarray) -> dict[str, torch.Tensor]:
        """Host part of a batch of ascending window decisions `index`: pinned tensors."""
        out, gather = pack_decision_rows(self.columns, index)
        del out["pool_card_tokens"]  # static table already on the device
        if self.sources[0].policy is not None:
            # Features have a fixed layout across stores. Labels may mix mapped f16/f32
            # teachers and search targets: materialize only this batch, in feature order.
            out["wdl_target"] = np.empty((len(index), 3), np.float32)
            out["policy_targets"] = np.empty(len(gather), np.float32)
            if self.weighted:
                out["policy_weight"] = np.ones(len(index), np.float32)
            for k, source in enumerate(self.sources):
                lo, hi = index.searchsorted(self.bounds[k:k + 2])
                if lo == hi:
                    continue
                rows = index[lo:hi] - self.bounds[k]
                out["wdl_target"][lo:hi] = (value_targets(source.store, source.search_weight, rows)
                                             if source.values is None else source.values[rows])
                if source.policy_weight is not None:
                    out["policy_weight"][lo:hi] = source.policy_weight[rows]
                first, last = gather.searchsorted(self.candidate_bases[k:k + 2])
                out["policy_targets"][first:last] = source.policy[gather[first:last] - self.candidate_bases[k]]
        pinned = {}
        for name, value in out.items():
            tensor = torch.from_numpy(np.ascontiguousarray(value))
            pinned[name] = tensor.pin_memory() if self.device.type == "cuda" else tensor
        return pinned

    def _decode(self, key: str, codes: torch.Tensor) -> torch.Tensor:
        return self.tables[key][codes.long() + self.bases[key]]

    def feed(self, host: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Decode to the same packed feature and target names as a prepared cache batch."""
        batch = {key: value.to(self.device, non_blocking=True) for key, value in host.items()}
        for key, (name, _) in CODED.items():
            batch[name] = self._decode(key, batch[name])
        batch["entity_reference_indices"] = batch["entity_reference_indices"].long()
        batch["pool_card_tokens"] = self.pool
        return batch


class Loader:
    """Batches of `order` (window decisions), gathered `depth` ahead in a thread."""

    def __init__(self, window: Window, order: np.ndarray, batch: int, depth: int = 4):
        self.window, self.order, self.batch, self.depth = window, order, batch, depth

    def __len__(self) -> int:
        return (len(self.order) + self.batch - 1) // self.batch

    def __iter__(self):
        slots: queue.Queue = queue.Queue(self.depth)
        failure: list[BaseException] = []
        stop = threading.Event()

        def produce():
            try:
                for low in range(0, len(self.order), self.batch):
                    if stop.is_set():
                        return
                    slots.put(self.window.gather(np.sort(self.order[low: low + self.batch])))
            except BaseException as error:      # surfaced in the consumer
                failure.append(error)
            finally:
                slots.put(None)
        worker = threading.Thread(target=produce, daemon=True)
        worker.start()
        try:
            while True:
                item = slots.get()
                if item is None:
                    break
                yield item
        finally:
            stop.set()
            while worker.is_alive():
                try:
                    slots.get_nowait()
                except queue.Empty:
                    worker.join(0.01)
        if failure:
            raise failure[0]


class WindowBatches:
    """One finite optimizer-step budget of shuffled passes. Resume at the next unread batch."""

    def __init__(self, window: Window, rows: np.ndarray, batch: int, seed: int, steps: int):
        self.window, self.rows, self.batch = window, rows, batch
        self.seed, self.steps = seed, steps
        self.per_pass = (len(rows) + batch - 1) // batch
        if not self.per_pass:
            raise ValueError("a training window must select at least one decision")
        self.next_batch = 0

    def __len__(self):
        return self.steps

    def state_dict(self):
        return {"next_batch": self.next_batch}

    def load_state_dict(self, state):
        self.next_batch = state["next_batch"]

    def __iter__(self):
        while self.next_batch < self.steps:
            epoch, position = divmod(self.next_batch, self.per_pass)
            order = np.random.default_rng([self.seed, epoch]).permutation(len(self.rows))
            start = position * self.batch
            order = self.rows[order[start:start + (self.steps - self.next_batch) * self.batch]]
            for host in Loader(self.window, order, self.batch):
                self.next_batch += 1
                yield host
