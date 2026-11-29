"""Private worker for run.py: one model/variant, exclusive use of the assigned L4."""
from __future__ import annotations

import copy
import datetime as dt
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from splendor_ai.eat.config import default_eat_model_config
from splendor_ai.training.network import EatTrainingNetwork
from splendor_ai.training.optimization import learning_rate_at_step, update_average
from splendor_ai.training.window import fit
from splendor_ai.training.window.data import Loader, Window

BATCH, WARMUP, TIMED = 1024, 24, 200
PARAMETER_SEED, ORDER_SEED = 101, 201


def batch_losses(model, feed):
    network = EatTrainingNetwork(model)
    objective = {"search_value_mix": None, "value_loss_weight": 1.0}
    losses = network.losses(network.prepare(feed), objective, use_search_value=True)
    return losses["policy_loss"], losses["value_loss"]


class TimedWindow(Window):
    def gather(self, index):
        start = time.perf_counter()
        host = super().gather(index)
        self.gather_ms.append(1000 * (time.perf_counter() - start))
        return host


def parity(model, window, scratch, arm, width, *, batch=BATCH):
    """Same initialized parameters and actual window batches in independent workers."""
    result = []
    for seed in (31, 37, 41):
        index = np.sort(np.random.default_rng(seed).choice(len(window), batch, replace=False))
        feed = window.feed(window.gather(index))
        if arm == 'varlen' and 'entity_offsets' not in feed:
            raise RuntimeError('varlen overlay did not supply sequence offsets')
        model.zero_grad(set_to_none=True)
        with torch.autocast(window.device.type, dtype=torch.bfloat16):
            policy, value = batch_losses(model, feed)
        (policy + value).backward()
        losses = torch.stack((policy, value)).detach().cpu()
        params = {name: p for name, p in model.named_parameters() if p.grad is not None}
        grads = torch.cat([p.grad.detach().cpu().reshape(-1) for p in params.values()])
        if not (losses.isfinite().all() and grads.isfinite().all()):
            raise FloatingPointError(f'non-finite loss/gradient on parity batch {seed}')
        path = scratch / f'ref-{width}-{seed}.pt'
        if arm == 'eager':
            torch.save((list(params), losses, grads), path)
            reference, base = losses, grads
        else:
            names, reference, base = torch.load(path, map_location='cpu', weights_only=True)
            if names != list(params):
                raise RuntimeError('different set/order of parameters receiving gradients')
        dp, dv = (losses - reference).abs().tolist()
        relative = ((grads - base).norm() / base.norm()).item()
        result.append(dict(seed=seed, policy=losses[0].item(), value=losses[1].item(),
                           abs_policy_error=dp, abs_value_error=dv, relative_gradient_l2=relative,
                           passed=dp < .001 and dv < .001 and relative < .03))
    model.zero_grad(set_to_none=True)
    return result


def measure(model, window, out):
    # The initial 224 full batches of the study permutation. Same AdamW, clip, EMA and
    # warmup/cosine schedule as a 45,080-step fit, not a cosine schedule shortened to 224.
    n = (WARMUP + TIMED) * BATCH
    if len(window) < n:
        raise ValueError('window is too small for the fixed full-batch timing prefix')
    order = np.random.default_rng([ORDER_SEED, 0]).permutation(len(window))[:n].copy()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-4, fused=True)
    schedule = {'warmup_steps': round(.02 * 45080), 'minimum_lr_ratio': 0.0}
    lr = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: learning_rate_at_step(s, 45080, 1., schedule))
    ema = copy.deepcopy(model).requires_grad_(False)
    window.gather_ms.clear()
    totals = torch.zeros(2, device=window.device)
    periods, waits = [], []
    batches = iter(Loader(window, order, BATCH))
    csv = out / 'gpu.csv'
    with csv.open('w') as log:
        monitor = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,utilization.gpu',
                                    '--format=csv,noheader,nounits', '--loop-ms=250'], stdout=log)
        try:
            for i in range(WARMUP + TIMED):
                if i == WARMUP:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    begin = time.time()
                    periods.append(time.perf_counter())
                t = time.perf_counter()
                host = next(batches)
                waits.append(1000 * (time.perf_counter() - t))
                feed = window.feed(host)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    policy, value = batch_losses(model, feed)
                loss = policy + value
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                lr.step()
                update_average(ema, model, .999)
                if i >= WARMUP:
                    totals += torch.stack((policy.detach(), value.detach()))
                    if (i + 1 - WARMUP) % 50 == 0:
                        torch.cuda.synchronize()
                        periods.append(time.perf_counter())
            end = time.time()
        finally:
            monitor.terminate()
            monitor.wait(timeout=5)
            batches.close()
    util = []
    for line in csv.read_text().splitlines():
        stamp, pct = line.split(', ')
        if begin <= dt.datetime.strptime(stamp, '%Y/%m/%d %H:%M:%S.%f').timestamp() <= end:
            util.append(int(pct))
    sec = (periods[-1] - periods[0]) / TIMED
    losses = (totals / TIMED).tolist()
    if not all(map(math.isfinite, losses)):
        raise FloatingPointError('non-finite training loss')
    return dict(seconds_per_step=sec, decisions_per_second=BATCH / sec,
                seconds_per_step_50=(np.diff(periods) / 50).tolist(),
                gpu_utilization_percent=np.mean(util).item() if util else None, gpu_samples=len(util),
                gather_ms=np.mean(window.gather_ms[WARMUP:]).item(), loader_wait_ms=np.mean(waits[WARMUP:]).item(),
                peak_gpu_gib=torch.cuda.max_memory_allocated() / 2**30, mean_losses=losses)


def main(arm, width, scratch, out, stores):
    if not Path(fit.__file__).resolve().is_relative_to(Path.cwd() / 'splendor_ai'):
        raise RuntimeError('imported a different tree than the requested arm')
    if not torch.cuda.is_bf16_supported(including_emulation=False) or 'L4' not in torch.cuda.get_device_name():
        raise RuntimeError('requires native bf16 on the assigned Colab L4')
    torch.set_num_threads(2)
    sources = [fit._source({**fit.SOURCE_FIELDS, 'store': str(path)}, None) for path in stores]
    window = TimedWindow(sources, 'cuda')
    window.gather_ms = []
    config = dict(default_eat_model_config(), width=width, state_layers=6, attention_heads=width // 32,
                  feed_forward_width=4 * width, value_readout={'kind': 'candidate_pool', 'heads': 4})
    model = fit.build_initial({'config': config}, PARAMETER_SEED).to(window.device).train()
    if arm == 'compile':
        # Compile the packed entry the fit actually calls (not forward's dense export interface).
        model.forward_packed = torch.compile(model.forward_packed, dynamic=True, fullgraph=True)
    t = time.perf_counter()
    checks = parity(model, window, scratch, arm, width)
    row = dict(arm=arm, config=config, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
               batch=BATCH, warmup=WARMUP, timed=TIMED, stores={p.name: len(s) for p, s in zip(stores, sources)},
               parity=checks, parity_seconds_including_compile=time.perf_counter() - t)
    (out / 'parity.json').write_text(json.dumps(checks, indent=2, allow_nan=False) + '\n')
    row.update(measure(model, window, out))
    (out / 'metrics.json').write_text(json.dumps(row, indent=2, allow_nan=False) + '\n')
    print(json.dumps(row), flush=True)
    if not all(r['passed'] for r in checks):
        raise RuntimeError('loss/gradient parity exceeded tolerance; see metrics.json')


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), list(map(Path, sys.argv[5:])))
