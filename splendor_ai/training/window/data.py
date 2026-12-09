"""A training window over evidence stores and its loader: a host thread gathers pinned `uint8`
codes `depth` batches ahead; the device decodes them."""
from __future__ import annotations

import queue
import threading
from dataclasses import dataclass

import numpy as np
import torch

from splendor_ai.bindings import STANDARD_CATALOG
from splendor_ai.bindings._cppsml import _eat_pool_card_tokens
from splendor_ai.eat.features import pack_decision_rows
from splendor_ai.preparation.evidence.labels import value_targets
from splendor_ai.preparation.evidence.store import CODED, EvidenceStore, input_columns, lookup


@dataclass
class Source:
    store: EvidenceStore
    values: np.ndarray | None = None  # [D, 3] value distribution
    policy: np.ndarray | None = None  # [M] packed probabilities
    policy_weight: np.ndarray | None = None  # [D]; absent: unit mass
    value_weight: np.ndarray | None = None  # [D]; absent: unit mass
    search_weight: float = 0.75  # without a WDL teacher
    # `aux_*` batch name -> target
    auxiliary: dict[str, np.ndarray] | None = None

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
        self.weighted = {name for name in ("policy_weight", "value_weight")
                         if any(getattr(s, name) is not None for s in sources)}
        self.auxiliary = sources[0].auxiliary is not None
        if any((s.auxiliary is not None) != self.auxiliary for s in sources):
            raise ValueError("auxiliary targets must cover every source of the window or none")
        self.policy_dtype = (
            np.float16
            if sources[0].policy is not None and all(s.policy.dtype == np.float16 for s in sources)
            else np.float32
        )

    def __len__(self) -> int:
        return int(self.bounds[-1])

    def gather(self, index: np.ndarray) -> dict[str, torch.Tensor]:
        out, gather = pack_decision_rows(self.columns, index)
        del out["pool_card_tokens"]  # static, already on device
        if self.sources[0].policy is not None:
            # Labels may mix dtypes: materialize this batch only.
            out["wdl_target"] = np.empty((len(index), 3), np.float32)
            out["policy_targets"] = np.empty(len(gather), self.policy_dtype)
            for name in self.weighted:
                out[name] = np.ones(len(index), np.float32)
            for k, source in enumerate(self.sources):
                lo, hi = index.searchsorted(self.bounds[k:k + 2])
                if lo == hi:
                    continue
                rows = index[lo:hi] - self.bounds[k]
                out["wdl_target"][lo:hi] = (value_targets(source.store, source.search_weight, rows)
                                             if source.values is None else source.values[rows])
                for name in self.weighted:
                    if getattr(source, name) is not None:
                        out[name][lo:hi] = getattr(source, name)[rows]
                first, last = gather.searchsorted(self.candidate_bases[k:k + 2])
                out["policy_targets"][first:last] = source.policy[gather[first:last] - self.candidate_bases[k]]
                if self.auxiliary:
                    for name, column in source.auxiliary.items():
                        if name not in out:
                            dtype = np.int32 if column.dtype == np.uint16 else column.dtype
                            out[name] = np.empty((len(index), *column.shape[1:]), dtype)
                        target = out[name][lo:hi]
                        if column.flags.c_contiguous and column.dtype == target.dtype:
                            # Rows in bounds; `clip` avoids a buffer.
                            np.take(np.asarray(column), rows, axis=0, out=target, mode="clip")
                        else:
                            target[:] = column[rows]
        pinned = {}
        for name, value in out.items():
            tensor = torch.from_numpy(np.ascontiguousarray(value))
            pinned[name] = tensor.pin_memory() if self.device.type == "cuda" else tensor
        return pinned

    def _decode(self, key: str, codes: torch.Tensor) -> torch.Tensor:
        return self.tables[key][codes.long() + self.bases[key]]

    def feed(self, host: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        batch = {key: value.to(self.device, non_blocking=True) for key, value in host.items()}
        for key, (name, _) in CODED.items():
            batch[name] = self._decode(key, batch[name])
        batch["entity_reference_indices"] = batch["entity_reference_indices"].long()
        batch["pool_card_tokens"] = self.pool
        return batch


class Loader:
    """Batches gathered `depth` ahead; `order=None` streams contiguous rows for scoring."""

    def __init__(self, window: Window, order: np.ndarray | None, batch: int, depth: int = 4):
        self.window, self.order, self.batch, self.depth = window, order, batch, depth
        self.size = len(window) if order is None else len(order)

    def __len__(self) -> int:
        return (self.size + self.batch - 1) // self.batch

    def __iter__(self):
        slots: queue.Queue = queue.Queue(self.depth)
        failure: list[BaseException] = []
        stop = threading.Event()

        def produce():
            try:
                for low in range(0, self.size, self.batch):
                    if stop.is_set():
                        return
                    high = min(low + self.batch, self.size)
                    indices = np.arange(low, high) if self.order is None else np.sort(self.order[low:high])
                    slots.put(self.window.gather(indices))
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
    """Step budget of shuffled passes; resumes at the next unread batch."""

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
