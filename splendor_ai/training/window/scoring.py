"""Score ordered evidence decisions and candidates, without a trainer or dummy targets."""
from contextlib import ExitStack, contextmanager, nullcontext
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
import torch

from splendor_ai.artifacts.output import atomic_output, replacement_path
from splendor_ai.preparation._storage import StreamedArray
from splendor_ai.preparation.evidence.labels import (
    Mix, apply_surprise_weights, calibrated_roots, fast_rows, hybrid_policy, hybrid_value, policy_surprise,
    regularised_targets, row_mixes, trajectory_value_targets)
from splendor_ai.preparation.evidence.store import EvidenceStore
from splendor_ai.training.checkpoint import load_eat_model
from splendor_ai.training.network import EatTrainingNetwork
from splendor_ai.training.objective import masked_log_softmax
from splendor_ai.training.window.data import Loader, Source, Window
from splendor_ai.training.window.metrics import decision_rows


def _member_batches(models, store: EvidenceStore, device, batch: int, *, window: Window | None = None,
                    precision: str = "float32") -> Iterator[tuple[int, int, list[tuple[torch.Tensor, torch.Tensor]]]]:
    """`(lo, hi, members)` in order: each model's float32 WDL and packed policy probabilities on device.
    `precision` `bf16` runs the models under CUDA bfloat16 autocast (softmaxes stay float32); otherwise
    scoring is float32 even inside an autocast region."""
    if precision not in ("float32", "bf16"):
        raise ValueError("scoring precision is float32 or bf16")
    window = Window([Source(store)], device) if window is None else window
    networks = [EatTrainingNetwork(model.eval()) for model in models]
    if not networks:
        raise ValueError("an ensemble needs at least one member")
    mixed = precision == "bf16" and window.device.type == "cuda"
    for lo, host in zip(range(0, len(store), batch), Loader(window, None, batch), strict=True):
        feed = window.feed(host)
        members = []
        for network in networks:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed):
                logits, wdl = network.outputs(feed)
            logp = masked_log_softmax(logits.float(), feed["action_masks"])
            members.append((wdl.float().softmax(-1),
                            logp.view(-1).index_select(0, feed["candidate_pad_index"]).exp_()))
        yield lo, min(lo + batch, len(store)), members


@torch.inference_mode()
def ensemble_batches(models, store: EvidenceStore, device, batch: int = 4096, precision: str = "float32"
                     ) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """`(lo, hi, wdl, policy)` in order: member means, reduced in float64 (one member: none)."""
    for lo, hi, members in _member_batches(models, store, device, batch, precision=precision):
        wdl, policy = members[0]
        if len(members) > 1:
            # MPS cannot reduce float64 on device.
            accumulation = "cpu" if policy.device.type == "mps" else policy.device
            wdl, policy = (column.to(device=accumulation, dtype=torch.float64) for column in members[0])
            for member_wdl, member_policy in members[1:]:
                wdl.add_(member_wdl.to(wdl.device))
                policy.add_(member_policy.to(policy.device))
            wdl.div_(len(members))
            policy.div_(len(members))
        yield lo, hi, wdl.cpu().numpy(), policy.cpu().numpy()


def _consume_batches(models, store, device, batch, consume, precision: str = "float32"):
    """One ordered host writer overlaps a native solve or compression with the next forward."""
    with ThreadPoolExecutor(1) as host:
        pending = None
        for item in ensemble_batches(models, store, device, batch, precision):
            if pending is not None:
                pending.result()
            pending = host.submit(consume, *item)
        if pending is not None:
            pending.result()


@contextmanager
def _score_archive(path: Path, store: EvidenceStore, *, compressed: bool):
    """Stream the large ragged column into the final NPZ member. ZIP members cannot interleave;
    retain only the small WDL column until the policy member closes."""
    wdl = np.empty((len(store), 3), np.float32)
    with (replacement_path(path) as temporary,
          ZipFile(temporary, "w", ZIP_DEFLATED if compressed else ZIP_STORED) as archive):
        with archive.open("policy.npy", "w", force_zip64=True) as stream:
            np.lib.format.write_array_header_1_0(stream, {
                "descr": wdl.dtype.str, "fortran_order": False, "shape": (int(store.offsets[-1]),)})

            def append(lo, hi, values, policy):
                wdl[lo:hi] = values
                stream.write(memoryview(np.ascontiguousarray(policy, np.float32)).cast("B"))

            yield append
        with archive.open("wdl.npy", "w", force_zip64=True) as stream:
            np.save(stream, wdl, allow_pickle=False)


def package_score_archive(pred_dir: Path, destination: Path, *, compressed: bool = True) -> Path:
    """Package cached float32 member predictions (`policy.npy`, `wdl.npy`) into a score `.npz`."""
    policy_path, wdl_path = pred_dir / "policy.npy", pred_dir / "wdl.npy"
    if not (policy_path.is_file() and wdl_path.is_file()):
        raise FileNotFoundError(f"{pred_dir}: incomplete member prediction cache")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (replacement_path(destination) as temporary,
          ZipFile(temporary, "w", ZIP_DEFLATED if compressed else ZIP_STORED) as archive):
        archive.write(policy_path, arcname="policy.npy")
        archive.write(wdl_path, arcname="wdl.npy")
    return destination


@torch.inference_mode()
def monitor_models(
    entries: Sequence[tuple[torch.nn.Module, Path | None]],
    store: EvidenceStore,
    device,
    *,
    window: Window | None = None,
    main: np.ndarray | None = None,
    batch: int = 4096,
) -> list[dict[str, float]]:
    """Score one or more models on `store` in a single host gather + device decode pass; a model with
    an archive path also publishes these predictions as its score."""
    if not entries:
        return []
    mask = store.main() if main is None else main
    target_device = torch.device(device) if window is None else window.device
    if not store.has("reference_n") and target_device.type != "mps" and all(archive is None for _, archive in entries):
        acc = torch.zeros((len(entries), 3), dtype=torch.float64, device=target_device)
        for lo, hi, members in _member_batches([model for model, _ in entries], store, device, batch,
                                                window=window):
            m_slice = np.asarray(mask[lo:hi], bool)
            offsets = np.asarray(store.offsets[lo:hi + 1], np.int64)
            c_lo, c_hi = int(offsets[0]), int(offsets[-1])
            qpi_masked = np.where(
                np.repeat(m_slice, np.diff(offsets)),
                np.asarray(store.qpi[c_lo:c_hi], np.float64),
                0.0,
            )
            score_dev = torch.from_numpy(np.ascontiguousarray(store.score[lo:hi], np.float64)).to(target_device)
            m_dev = torch.from_numpy(np.ascontiguousarray(m_slice)).to(target_device)
            qpi_dev = torch.from_numpy(qpi_masked).to(target_device)
            for idx, (wdl, policy) in enumerate(members):
                wdl_d = wdl.to(torch.float64)
                share = (wdl_d[:, 2] + 0.5 * wdl_d[:, 1]).clamp_(1e-9, 1.0 - 1e-9)
                v_loss = -1000.0 * (score_dev * share.log() + (1.0 - score_dev) * (-share).log1p())
                log_pol = policy.to(torch.float64).clamp_(1e-30, 1.0).log_()
                acc[idx, 0] += v_loss[m_dev].sum()
                acc[idx, 1] -= torch.dot(qpi_dev, log_pol)
                acc[idx, 2] += v_loss.sum()
        count = int(mask.sum())
        return [
            {
                "policy_ce": float(pol_ce / count) if count else float("nan"),
                "value_mnat": float(val_main / count) if count else float("nan"),
                "value_mnat_all": float(val_all / len(store)) if len(store) else float("nan"),
            }
            for val_main, pol_ce, val_all in acc.cpu().tolist()
        ]
    keys = ("value", "policy_ce", *(("kl", "nll", "tail") if store.has("reference_n") else ()))
    totals = [dict.fromkeys(keys, 0.0) for _ in entries]
    all_values = [0.0 for _ in entries]
    with ExitStack() as stack, ThreadPoolExecutor(1) as host_pool:
        appends = [
            stack.enter_context(_score_archive(archive, store, compressed=True)) if archive is not None else None
            for _, archive in entries
        ]

        def observe(lo: int, hi: int, preds: list[tuple[np.ndarray, np.ndarray]]) -> None:
            m_slice = mask[lo:hi]
            for idx, (wdl, policy) in enumerate(preds):
                if appends[idx] is not None:
                    appends[idx](lo, hi, wdl, policy)
                rows = decision_rows(store, wdl, policy, start=lo)
                all_values[idx] += rows["value"].sum()
                for key in keys:
                    totals[idx][key] += rows[key][m_slice].sum()

        pending = None
        for lo, hi, members in _member_batches([model for model, _ in entries], store, device, batch,
                                                window=window):
            preds = [(wdl.cpu().numpy(), policy.cpu().numpy()) for wdl, policy in members]
            if pending is not None:
                pending.result()
            pending = host_pool.submit(observe, lo, hi, preds)
        if pending is not None:
            pending.result()

    count = mask.sum()
    results = []
    for idx in range(len(entries)):
        means = {key: float(total / count) if count else float("nan") for key, total in totals[idx].items()}
        means["value_mnat"] = means.pop("value")
        means["value_mnat_all"] = float(all_values[idx] / len(store)) if len(store) else float("nan")
        results.append(means)
    return results


def score(model, sets, output: Path, name: str, device) -> None:
    for label, store in sets:
        with _score_archive(output / f"{name}-{label}.npz", store, compressed=True) as append:
            _consume_batches([model], store, device, 4096, append)


def load_ensemble(anchors: Sequence[Path], device) -> list[torch.nn.Module]:
    if not anchors:
        raise ValueError("an ensemble needs at least one member")
    return [load_eat_model(anchor).to(device) for anchor in anchors]


def _anchored(store, lo, hi, wdl, policy):
    offsets = store.offsets[lo:hi + 1]
    c_lo, c_hi = int(offsets[0]), int(offsets[-1])
    candidates = slice(c_lo, c_hi)
    rel_offsets = np.asarray(offsets, np.int64) - c_lo if c_lo else np.asarray(offsets, np.int64)
    value = wdl[:, 2] - wdl[:, 0] if wdl.dtype in (np.float32, np.float64) else wdl[:, 2].astype(np.float64) - wdl[:, 0].astype(np.float64)
    return regularised_targets(rel_offsets, store.n[candidates], store.q[candidates], policy,
                               value, store.visit_share[lo:hi], store.qpi[candidates])


def write_labels(store: EvidenceStore, models, output: Path, predictions: Path | None, device,
                 batch: int = 4096) -> dict[str, float]:
    """Publish generator-anchored policy labels, optionally saving the same pass's predictions."""
    peak = total = 0.0
    if predictions is not None and predictions.suffix != ".npz":
        predictions = Path(str(predictions) + ".npz")  # np.savez filename convention
    archive = _score_archive(predictions, store, compressed=False) if predictions is not None else nullcontext()
    with (replacement_path(output) as temporary, StreamedArray(temporary, np.float16) as labels,
          archive as append):
        def write(lo, hi, wdl, policy):
            nonlocal peak, total
            qpi = _anchored(store, lo, hi, wdl, policy)
            labels.append(qpi)
            if append is not None:
                append(lo, hi, wdl, policy)
            # Diagnostics compare the unquantized targets, not their float16 storage.
            qpi -= store.qpi[store.offsets[lo]:store.offsets[hi]]
            np.abs(qpi, out=qpi)
            peak = max(peak, float(qpi.max()))
            total += qpi.sum(dtype=np.float64)

        _consume_batches(models, store, device, batch, write)
    return {"max_abs_vs_stored": peak, "mean_abs_vs_stored": total / int(store.offsets[-1]),
            "rewritten_share": float(np.mean(store.visit_share))}


def _bootstrap_roots(store: EvidenceStore, full: Mix, fast: Mix | None) -> np.ndarray | None:
    """The store's calibrated roots when its mixes ask for them, else None (the stored roots)."""
    if fast is not None and fast.calibrated != full.calibrated:
        raise ValueError("the full and fast mixes of a lineage share `calibrated`")
    return calibrated_roots(store) if full.calibrated else None


def _td_values(store: EvidenceStore, full: Mix, fast: Mix | None, root: np.ndarray | None) -> np.ndarray | None:
    """Same-seat `TD_seat(lambda)` win shares `[D]` over `root` when either row class mixes TD value."""
    use_full = full.td > 0.0
    use_fast = fast is not None and fast.td > 0.0
    if not (use_full or use_fast):
        return None
    if use_full and use_fast and full.td_lambda != fast.td_lambda:
        full_td, _ = trajectory_value_targets(store, full.td_lambda, (), root)
        fast_td, _ = trajectory_value_targets(store, fast.td_lambda, (), root)
        return np.where(fast_rows(store), fast_td, full_td).astype(np.float32)
    td_lambda = full.td_lambda if use_full else fast.td_lambda
    td, _ = trajectory_value_targets(store, td_lambda, (), root)
    return td


def _finalize_policy_weights(
    store: EvidenceStore, full: Mix, fast: Mix | None, base_weights: np.ndarray, surprise: np.ndarray
) -> np.ndarray:
    weights = base_weights
    is_fast = fast_rows(store)
    if full.surprise_weight > 0.0:
        weights = apply_surprise_weights(weights, surprise, full.surprise_weight, full.surprise_cap, ~is_fast)
    if fast is not None and fast.surprise_weight > 0.0:
        weights = apply_surprise_weights(weights, surprise, fast.surprise_weight, fast.surprise_cap, is_fast)
    return weights


def ensure_member_predictions(
    store: EvidenceStore,
    checkpoint: Path,
    cache_dir: Path,
    device,
    batch: int = 4096,
    precision: str = "float32",
    model: torch.nn.Module | None = None,
) -> Path:
    """Cache one checkpoint's float32 `wdl.npy` `[D, 3]` and `policy.npy` `[M]` on `store`."""
    if (cache_dir / "wdl.npy").is_file() and (cache_dir / "policy.npy").is_file():
        return cache_dir
    owned = model is None
    if owned:
        model = load_eat_model(checkpoint).to(device)
    try:
        with (atomic_output(cache_dir, "member predictions") as scratch,
              StreamedArray(scratch / "wdl.npy", np.float32, (3,)) as wdl_file,
              StreamedArray(scratch / "policy.npy", np.float32) as policy_file):
            def write(lo, hi, wdl, policy):
                wdl_file.append(wdl)
                policy_file.append(policy)

            _consume_batches([model], store, device, batch, write, precision)
    finally:
        if owned:
            del model
    return cache_dir


def _member_mean(members: Sequence[np.ndarray], span: slice) -> np.ndarray:
    """One member's float32 rows, or the members' mean reduced in float64."""
    if len(members) == 1:
        return members[0][span]
    total = np.array(members[0][span], np.float64)
    for member in members[1:]:
        total += member[span]
    total /= len(members)
    return total


def write_teacher(
    store: EvidenceStore,
    pred_dirs: Sequence[Path],
    full: Mix,
    fast: Mix | None,
    output: Path,
    batch: int = 65536,
) -> None:
    """Hybrid targets mixed on host from member prediction caches (`ensure_member_predictions`):
    `output/policy.npy` `[M]` float16, `value.npy` `[D, 3]` float32, `policy_weight.npy` and
    `value_weight.npy` `[D]` float32. `output` must not exist and appears only once every file is
    complete."""
    if not pred_dirs:
        raise ValueError("teacher target mixing needs at least one member prediction cache")
    coefficients = row_mixes(store, full, fast)
    root = _bootstrap_roots(store, full, fast)
    td_values = _td_values(store, full, fast, root)
    use_surprise = full.surprise_weight > 0.0 or (fast is not None and fast.surprise_weight > 0.0)
    pure_prior = (
        not use_surprise
        and all(x == 1.0 for x in full.t)
        and (fast is None or all(x == 1.0 for x in fast.t))
    )
    surprise = np.empty(len(store), np.float64) if use_surprise else None
    wdls = [np.load(Path(d) / "wdl.npy", mmap_mode="r") for d in pred_dirs]
    policies = [np.load(Path(d) / "policy.npy", mmap_mode="r") for d in pred_dirs]
    with (atomic_output(output, "teacher targets") as scratch,
          StreamedArray(scratch / "policy.npy", np.float16) as policy_file,
          StreamedArray(scratch / "value.npy", np.float32, (3,)) as value_file,
          ThreadPoolExecutor(1) as writer):
        np.save(scratch / "value_weight.npy", coefficients["value_weight"])
        if not use_surprise:
            np.save(scratch / "policy_weight.npy", coefficients["policy_weight"])

        def flush_batch(pol_chunk: np.ndarray, val_chunk: np.ndarray) -> None:
            policy_file.append(pol_chunk)
            value_file.append(val_chunk)

        pending = None
        for lo in range(0, len(store), batch):
            hi = min(lo + batch, len(store))
            offsets = np.asarray(store.offsets[lo:hi + 1], np.int64)
            c_lo, c_hi = int(offsets[0]), int(offsets[-1])
            wdl = _member_mean(wdls, slice(lo, hi))
            policy = _member_mean(policies, slice(c_lo, c_hi))
            policy_f32 = policy if policy.dtype == np.float32 else policy.astype(np.float32)
            if pure_prior:
                pol_out = policy_f32.astype(np.float16)
            else:
                qpi = _anchored(store, lo, hi, wdl, policy)
                if surprise is not None:
                    surprise[lo:hi] = policy_surprise(offsets - c_lo, qpi, policy_f32)
                pol_out = hybrid_policy(qpi, policy_f32, coefficients["t"][lo:hi], np.diff(offsets))
            val_out = hybrid_value(
                store, wdl, coefficients["value"][lo:hi], slice(lo, hi),
                None if td_values is None else td_values[lo:hi],
                None if td_values is None else coefficients["td"][lo:hi], root,
            )
            if pending is not None:
                pending.result()
            pending = writer.submit(flush_batch, pol_out, val_out)
        if pending is not None:
            pending.result()
        if surprise is not None:
            weights = _finalize_policy_weights(store, full, fast, coefficients["policy_weight"], surprise)
            np.save(scratch / "policy_weight.npy", weights)
