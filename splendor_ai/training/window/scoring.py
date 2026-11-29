"""Score ordered evidence decisions and candidates, without a trainer or dummy targets."""
from pathlib import Path

import numpy as np
import torch

from splendor_ai.preparation.evidence.store import EvidenceStore
from splendor_ai.training.network import EatTrainingNetwork
from splendor_ai.training.objective import masked_log_softmax
from splendor_ai.training.window.data import Loader, Source, Window


@torch.inference_mode()
def predict(model, store: EvidenceStore, device, batch: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Score a store in order, keeping only one batch of logits/probabilities on the device."""
    window = Window([Source(store)], device)
    network = EatTrainingNetwork(model.eval())
    values = np.empty((len(store), 3), np.float32)
    policy = np.empty(int(store.offsets[-1]), np.float32)
    for i, host in enumerate(Loader(window, np.arange(len(store)), batch)):
        feed = window.feed(host)
        logits, wdl = network.outputs(feed)
        logp = masked_log_softmax(logits.float(), feed["action_masks"])
        packed = logp.view(-1).index_select(0, feed["candidate_pad_index"])
        lo, hi = i * batch, i * batch + len(wdl)
        values[lo:hi] = wdl.float().softmax(-1).cpu().numpy()
        policy[store.offsets[lo]:store.offsets[hi]] = packed.exp().cpu().numpy()
    return values, policy


def score(model, sets, output: Path, name: str, device) -> None:
    for label, store in sets:
        wdl, policy = predict(model, store, device)
        np.savez_compressed(output / f"{name}-{label}.npz", wdl=wdl, policy=policy)
