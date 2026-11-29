"""Extract frozen EAT value-head inputs for readout fits, without building a replay store."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from splendor_ai.bindings import STANDARD_CATALOG
from splendor_ai.bindings._cppsml import _eat_pool_card_tokens
from splendor_ai.eat.features import extract_feature_columns
from splendor_ai.eat.model import load_eat_checkpoint
from splendor_ai.eat.rows import pack_decision_rows


def _parts(chunks):
    for chunk in chunks:
        if chunk.is_file():
            yield chunk
        else:
            parts = sorted((chunk / "decisions").glob("*.parquet"))
            if not parts:
                raise FileNotFoundError(f"no decisions Parquet parts in {chunk}")
            yield from parts


def _batches(parts, pool, cuda, max_game_plies):
    for part in parts:
        with pq.ParquetFile(part) as file:
            for record in file.iter_batches(batch_size=256, columns=["observation", "decision_phase"],
                                            use_threads=False):
                if not record.num_rows:
                    continue
                cols, _ = extract_feature_columns(pa.Table.from_batches([record]), STANDARD_CATALOG, max_game_plies)
                cols["pool_card_tokens"] = pool
                counts = np.diff(cols["candidate_offsets"])
                lo = 0
                while lo < len(counts):
                    # Bound the candidate-pool padded reduction as well as packed query storage.
                    hi = len(counts)
                    while (hi - lo) * int(counts[lo:hi].max()) > 16384 and hi - lo > 1:
                        hi = lo + (hi - lo) // 2
                    arrays, _gather = pack_decision_rows(cols, np.arange(lo, hi))
                    del arrays["pool_card_tokens"]  # one static table on the target device
                    host = {k: torch.from_numpy(v) for k, v in arrays.items()}
                    yield {k: v.pin_memory() for k, v in host.items()} if cuda else host
                    lo = hi


@torch.no_grad()
def value_head_inputs(checkpoint: Path, chunks: list[Path], device: torch.device, *, max_game_plies: int) -> torch.Tensor:
    """Return contiguous FP32 [decisions, readout width] inputs, usable in autograd.

    Chunks are self-play source directories or decision Parquet files. Preserve caller
    order, lexical part order within a source, and physical row order within each part.
    """
    device = torch.device(device)
    cuda = device.type == "cuda"
    parts = list(_parts(chunks))
    n = sum(pq.read_metadata(p).num_rows for p in parts)
    model = load_eat_checkpoint(checkpoint).eval().to(device)
    head = 'value_head' if model.value_pool_heads is None else 'value_pool_head'
    (width,) = getattr(model, head)[0].normalized_shape
    # Only this private frozen copy is modified: its ordinary graph now stops at the head input.
    setattr(model, head, torch.nn.Identity())
    pool = _eat_pool_card_tokens(str(STANDARD_CATALOG))
    static = torch.from_numpy(pool).to(device)
    result = torch.empty((n, width), device=device, dtype=torch.float32)
    batches = _batches(parts, pool, cuda, max_game_plies)
    offset = 0

    def consume(host):
        nonlocal offset
        batch = {k: v.to(device, non_blocking=cuda) for k, v in host.items()}
        _, features = model.forward_packed(**batch, pool_card_tokens=static)
        result[offset:offset + len(features)].copy_(features)
        offset += len(features)

    threads = torch.get_num_threads()
    try:
        with torch.autocast(device.type, enabled=False):
            if cuda:
                # One pinned batch ahead. Do not queue unbounded async GPU work if I/O is fast.
                with ThreadPoolExecutor(max_workers=1) as worker:
                    host = next(batches, None)
                    while host is not None:
                        ahead = worker.submit(next, batches, None)
                        consume(host)
                        torch.cuda.current_stream(device).synchronize()
                        host = ahead.result()
            else:
                torch.set_num_threads(min(threads, 4))
                for host in batches:
                    consume(host)
    finally:
        batches.close()
        if not cuda:
            torch.set_num_threads(threads)
    if offset != n:
        raise RuntimeError(f"expected {n} decision rows, encoded {offset}")
    return result
