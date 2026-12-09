"""Optimizer operations shared by policy/value supervision and PPO. No learner dependencies."""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

import torch
from torch import Tensor

_MUON_FIELDS = {"kind", "muon_lr", "momentum", "ns_steps", "head_split", "weight_decay", "normuon", "normuon_beta2"}
_ADAMW_ONLY_SUFFIXES = (
    "entity_embedding.0.weight",
    "candidate_embedding.0.weight",
    "context_projection.weight",
    "policy_scorer.3.weight",
    "value_head.3.weight",
    "value_pool_head.3.weight",
    "value_pool_scorer.weight",
)


def learning_rate_at_step(
    step: int,
    total_steps: int,
    base_lr: float,
    schedule: Mapping[str, Any] | None,
) -> float:
    if schedule is None:
        return base_lr
    warmup = int(schedule["warmup_steps"])
    minimum = schedule["minimum_lr_ratio"]
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = min(max((step - warmup) / max(1, total_steps - warmup - 1), 0.0), 1.0)
    return base_lr * (minimum + (1 - minimum) * (1 + math.cos(math.pi * progress)) / 2)


_FUSED_ADAMW_DTYPES = frozenset({torch.float32, torch.float64, torch.bfloat16, torch.float16})


def _newton_schulz_quintic(gradient: Tensor, steps: int = 5) -> Tensor:
    """Quintic polar orthogonalization on 2D `[m, n]` or batched 3D `[b, m, n]` matrices,
    scaled to Moonshot RMS `0.2 * sqrt(max(m, n))` so learning rates transfer across shapes."""
    if gradient.ndim not in (2, 3):
        raise ValueError("Newton-Schulz expects a 2D or batched 3D matrix")
    a, b, c = 3.4445, -4.7750, 2.0315
    work_dtype = torch.bfloat16 if gradient.is_cuda and torch.cuda.is_bf16_supported() else torch.float32
    squeeze_2d = gradient.ndim == 2
    x = (gradient.unsqueeze(0) if squeeze_2d else gradient).to(dtype=work_dtype)
    rows, cols = x.shape[-2], x.shape[-1]
    transposed = rows > cols
    if transposed:
        x = x.mT
    x = x / torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True).clamp_min(1.0e-7)
    for _ in range(steps):
        gram = torch.bmm(x, x.mT)
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, poly, x, beta=a)
    if transposed:
        x = x.mT
    if squeeze_2d:
        x = x.squeeze(0)
    scale = 0.2 * math.sqrt(max(rows, cols))
    return x.to(dtype=gradient.dtype).mul_(scale)


class _MuonAdamW(torch.optim.Optimizer):
    """Single optimizer combining Head/Block-Split Muon for 2D hidden matrices and AdamW for
    1D, embedding, input and output parameters. Standard PyTorch `state_dict` for exact resume."""

    def __init__(self, param_groups: list[dict[str, Any]]) -> None:
        defaults = {
            "lr": 1e-3,
            "weight_decay": 0.0,
            "use_muon": False,
            "momentum": 0.95,
            "nesterov": True,
            "ns_steps": 5,
            "split_axis": None,
            "split_chunks": 1,
            "normuon": False,
            "normuon_beta2": 0.95,
            "betas": (0.9, 0.999),
            "eps": 1e-8,
            "fused": None,
        }
        super().__init__(param_groups, defaults)

    def _step_muon_group(self, group: dict[str, Any]) -> None:
        lr = group["lr"]
        weight_decay = group["weight_decay"]
        momentum = group["momentum"]
        nesterov = group["nesterov"]
        ns_steps = group["ns_steps"]
        split_axis = group["split_axis"]
        split_chunks = group["split_chunks"]
        use_normuon = bool(group.get("normuon", False))
        beta2 = float(group.get("normuon_beta2", 0.95))

        params: list[Tensor] = []
        grads: list[Tensor] = []
        bufs: list[Tensor] = []
        for param in group["params"]:
            grad = param.grad
            if grad is None:
                continue
            state = self.state[param]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(param)
            params.append(param)
            grads.append(grad)
            bufs.append(state["momentum_buffer"])
        if not params:
            return

        torch._foreach_lerp_(bufs, grads, 1.0 - momentum)
        updates = list(torch._foreach_lerp(grads, bufs, momentum)) if nesterov else bufs

        buckets: dict[tuple[torch.Size, torch.dtype, torch.device], list[int]] = {}
        for index, param in enumerate(params):
            buckets.setdefault((param.shape, param.dtype, param.device), []).append(index)

        orths: list[Tensor] = [updates[0]] * len(params)
        for (shape, _dtype, device), indices in buckets.items():
            rows, cols = shape
            count = len(indices)
            stacked = (
                updates[indices[0]].unsqueeze(0)
                if count == 1
                else torch.stack([updates[i] for i in indices], dim=0)
            )
            if split_chunks > 1 and split_axis == 0:
                batched = stacked.reshape(count * split_chunks, rows // split_chunks, cols)
                orth = _newton_schulz_quintic(batched, ns_steps).reshape(count, rows, cols)
            elif split_chunks > 1 and split_axis == 1:
                batched = (
                    stacked.reshape(count, rows, split_chunks, cols // split_chunks)
                    .transpose(1, 2)
                    .contiguous()
                    .reshape(count * split_chunks, rows, cols // split_chunks)
                )
                orth = (
                    _newton_schulz_quintic(batched, ns_steps)
                    .reshape(count, split_chunks, rows, cols // split_chunks)
                    .transpose(1, 2)
                    .reshape(count, rows, cols)
                )
            else:
                orth = _newton_schulz_quintic(stacked, ns_steps)

            if use_normuon:
                row_vs: list[Tensor] = []
                steps: list[int] = []
                for i in indices:
                    state = self.state[params[i]]
                    if "row_v" not in state:
                        state["row_v"] = torch.zeros((rows, 1), dtype=torch.float32, device=device)
                        state["step"] = 0
                    state["step"] = int(state["step"]) + 1
                    row_vs.append(state["row_v"])
                    steps.append(state["step"])
                orth_f = orth.float()
                pre_norm = torch.linalg.vector_norm(orth_f, dim=(-2, -1), keepdim=True).clamp_min_(1.0e-12)
                row_mean_sq = orth_f.pow(2).mean(dim=-1, keepdim=True)
                row_v_stacked = row_vs[0].unsqueeze(0).clone() if count == 1 else torch.stack(row_vs, dim=0)
                row_v_stacked.mul_(beta2).add_(row_mean_sq, alpha=1.0 - beta2)
                if count == 1:
                    row_vs[0].copy_(row_v_stacked.squeeze(0))
                else:
                    torch._foreach_copy_(row_vs, list(row_v_stacked.unbind(0)))
                if len(set(steps)) == 1:
                    bias2: float | Tensor = 1.0 - beta2 ** steps[0]
                else:
                    bias2 = torch.tensor(
                        [1.0 - beta2 ** step for step in steps], dtype=torch.float32, device=device
                    ).view(-1, 1, 1)
                v_hat = row_v_stacked / bias2
                scaled = orth_f / v_hat.sqrt_().add_(1.0e-8)
                post_norm = torch.linalg.vector_norm(scaled, dim=(-2, -1), keepdim=True).clamp_min_(1.0e-12)
                orth = scaled.mul_(pre_norm / post_norm).to(dtype=orth.dtype)

            if count == 1:
                orths[indices[0]] = orth.squeeze(0)
            else:
                for i, member_orth in zip(indices, orth.unbind(0), strict=True):
                    orths[i] = member_orth

        if weight_decay != 0.0:
            torch._foreach_mul_(params, 1.0 - lr * weight_decay)
        torch._foreach_add_(params, orths, alpha=-lr)

    def _step_adamw_group(self, group: dict[str, Any]) -> None:
        lr = group["lr"]
        weight_decay = group["weight_decay"]
        beta1, beta2 = group["betas"]
        eps = group["eps"]
        active = [(param, param.grad) for param in group["params"] if param.grad is not None]
        if not active:
            return
        want_fused = group.get("fused")
        use_fused = (want_fused is not False) and all(
            param.device.type in {"cpu", "cuda"} and param.dtype in _FUSED_ADAMW_DTYPES
            for param, _ in active
        )
        params: list[Tensor] = []
        grads: list[Tensor] = []
        exp_avgs: list[Tensor] = []
        exp_avg_sqs: list[Tensor] = []
        state_steps: list[Tensor] = []
        for param, grad in active:
            state = self.state[param]
            step_device = param.device if use_fused else torch.device("cpu")
            if "step" not in state:
                state["step"] = torch.zeros((), dtype=torch.float32, device=step_device)
                state["exp_avg"] = torch.zeros_like(param)
                state["exp_avg_sq"] = torch.zeros_like(param)
            else:
                step = state["step"]
                if not torch.is_tensor(step):
                    state["step"] = torch.tensor(float(step), dtype=torch.float32, device=step_device)
                elif step.device != step_device or step.dtype != torch.float32:
                    state["step"] = step.to(dtype=torch.float32, device=step_device)
            params.append(param)
            grads.append(grad)
            exp_avgs.append(state["exp_avg"])
            exp_avg_sqs.append(state["exp_avg_sq"])
            state_steps.append(state["step"])
        torch.optim._functional.adamw(
            params,
            grads,
            exp_avgs,
            exp_avg_sqs,
            [],
            state_steps,
            foreach=not use_fused,
            fused=use_fused,
            amsgrad=False,
            beta1=beta1,
            beta2=beta2,
            lr=lr,
            weight_decay=weight_decay,
            eps=eps,
            maximize=False,
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if group["use_muon"]:
                self._step_muon_group(group)
            else:
                self._step_adamw_group(group)
        return loss


def resolve_optimizer_config(raw: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """None (AdamW) or resolved Muon config `{kind: "muon", ...}`."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping) or "kind" not in raw:
        raise ValueError("optimizer config must be a mapping with a kind")
    kind = raw["kind"]
    if kind == "adamw":
        if set(raw) != {"kind"}:
            raise ValueError("adamw optimizer config accepts only kind")
        return None
    if kind != "muon":
        raise ValueError(f"unsupported optimizer kind {kind!r}")
    extra = set(raw) - _MUON_FIELDS
    if extra:
        raise ValueError(f"unknown muon optimizer fields {sorted(extra)}")
    momentum = float(raw.get("momentum", 0.95))
    if not 0.0 <= momentum < 1.0:
        raise ValueError("muon momentum must lie in [0, 1)")
    ns_steps = int(raw.get("ns_steps", 5))
    if isinstance(raw.get("ns_steps", 5), bool) or ns_steps < 1 or ns_steps > 10:
        raise ValueError("muon ns_steps must be an integer in [1, 10]")
    head_split = raw.get("head_split", True)
    if not isinstance(head_split, bool):
        raise ValueError("muon head_split must be a boolean")
    normuon = raw.get("normuon", False)
    if not isinstance(normuon, bool):
        raise ValueError("muon normuon must be a boolean")
    normuon_beta2 = float(raw.get("normuon_beta2", 0.95))
    if not math.isfinite(normuon_beta2) or not 0.0 <= normuon_beta2 < 1.0:
        raise ValueError("muon normuon_beta2 must lie in [0, 1)")
    resolved: dict[str, Any] = {
        "kind": "muon",
        "momentum": momentum,
        "ns_steps": ns_steps,
        "head_split": head_split,
    }
    if normuon:
        resolved["normuon"] = True
        resolved["normuon_beta2"] = normuon_beta2
    if "muon_lr" in raw and raw["muon_lr"] is not None:
        lr = float(raw["muon_lr"])
        if not math.isfinite(lr) or lr <= 0.0:
            raise ValueError("muon_lr must be finite and positive")
        resolved["muon_lr"] = lr
    if "weight_decay" in raw and raw["weight_decay"] is not None:
        wd = float(raw["weight_decay"])
        if not math.isfinite(wd) or wd < 0.0:
            raise ValueError("muon weight_decay must be finite and nonnegative")
        resolved["weight_decay"] = wd
    return resolved


def _muon_split(name: str, shape: tuple[int, ...], attention_heads: int | None, head_split: bool) -> tuple[int | None, int]:
    """`(split_axis, split_chunks)` for fused projections (SwiGLU gate/value, multi-head QKV/O)."""
    if name.endswith("feed_forward.gate_value.weight") and shape[0] % 2 == 0:
        return 0, 2
    if name.endswith("seat_pool_query.weight") and shape[0] % 3 == 0:
        return 0, 3
    if head_split and attention_heads is not None and attention_heads > 1:
        if (
            any(name.endswith(s) for s in (
                ".query.weight", ".key.weight", ".value.weight", ".attention_gate.weight", ".policy_cross_gate.weight"
            ))
            and shape[0] % attention_heads == 0
        ):
            return 0, attention_heads
        if name.endswith("attention.output.weight") and shape[1] % attention_heads == 0:
            return 1, attention_heads
    return None, 1


def _is_muon_parameter(name: str, param: torch.nn.Parameter) -> bool:
    if param.ndim != 2 or min(param.shape) < 16:
        return False
    if ".auxiliary." in name or name.startswith("auxiliary."):
        return False
    return not any(name.endswith(suffix) for suffix in _ADAMW_ONLY_SUFFIXES)


def _build_muon_adamw(
    named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
    adamw: Mapping[str, Any],
    muon: Mapping[str, Any],
    *,
    attention_heads: int | None = None,
    device_type: str | None = None,
    gradient_scaler: bool = False,
) -> _MuonAdamW:
    muon_lr = float(muon.get("muon_lr", adamw["learning_rate"]))
    muon_wd = float(muon.get("weight_decay", adamw["weight_decay"]))
    momentum = float(muon.get("momentum", 0.95))
    ns_steps = int(muon.get("ns_steps", 5))
    head_split = bool(muon.get("head_split", True))
    normuon = bool(muon.get("normuon", False))
    normuon_beta2 = float(muon.get("normuon_beta2", 0.95))
    muon_buckets: dict[tuple[int | None, int], list[torch.nn.Parameter]] = {}
    adamw_params: list[torch.nn.Parameter] = []
    for name, param in named_parameters:
        if not param.requires_grad:
            continue
        if _is_muon_parameter(name, param):
            key = _muon_split(name, tuple(param.shape), attention_heads, head_split)
            muon_buckets.setdefault(key, []).append(param)
        else:
            adamw_params.append(param)
    groups: list[dict[str, Any]] = []
    for (axis, chunks), params in sorted(muon_buckets.items(), key=lambda item: (str(item[0][0]), item[0][1])):
        groups.append({
            "params": params,
            "use_muon": True,
            "lr": muon_lr,
            "weight_decay": muon_wd,
            "momentum": momentum,
            "nesterov": True,
            "ns_steps": ns_steps,
            "split_axis": axis,
            "split_chunks": chunks,
            "normuon": normuon,
            "normuon_beta2": normuon_beta2,
            "fused": False,
        })
    if adamw_params:
        fused = (device_type is None or device_type in {"cpu", "cuda"}) and not gradient_scaler
        groups.append({
            "params": adamw_params,
            "use_muon": False,
            "lr": adamw["learning_rate"],
            "betas": tuple(adamw["betas"]),
            "eps": adamw["eps"],
            "weight_decay": adamw["weight_decay"],
            "fused": fused,
        })
    return _MuonAdamW(groups)


def build_adamw(
    parameters: Iterable[torch.nn.Parameter],
    adamw: Mapping[str, Any],
    *,
    device_type: str,
    gradient_scaler: bool = False,
) -> torch.optim.AdamW:
    """Fused (CPU/CUDA, no float16 scaler) updates in one pass per parameter."""
    fused = device_type in {"cpu", "cuda"} and not gradient_scaler
    return torch.optim.AdamW(
        parameters,
        lr=adamw["learning_rate"],
        betas=tuple(adamw["betas"]),
        eps=adamw["eps"],
        weight_decay=adamw["weight_decay"],
        amsgrad=False,
        **({"fused": True} if fused else {}),
    )


def build_optimizer(
    named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
    optimization: Mapping[str, Any],
    *,
    device_type: str,
    gradient_scaler: bool = False,
    attention_heads: int | None = None,
) -> torch.optim.Optimizer:
    muon = resolve_optimizer_config(optimization.get("optimizer"))
    if muon is None:
        return build_adamw(
            (param for _, param in named_parameters),
            optimization["adamw"],
            device_type=device_type,
            gradient_scaler=gradient_scaler,
        )
    return _build_muon_adamw(
        named_parameters,
        optimization["adamw"],
        muon,
        attention_heads=attention_heads,
        device_type=device_type,
        gradient_scaler=gradient_scaler,
    )


def clip_gradient_norm(
    parameters: Iterable[torch.nn.Parameter],
    max_norm: float,
    *,
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    """On CPU, BLAS `dot` is 5× faster than `clip_grad_norm_` (0.6 vs 3.2 ms, 10.8M grads); a
    fused `optimizer` takes the coefficient as its next step's gradient scale instead."""
    parameters = list(parameters)
    if parameters and parameters[0].is_cuda:
        torch.nn.utils.clip_grad_norm_(parameters, max_norm, foreach=True)
        return
    gradients = [
        parameter.grad for parameter in parameters if parameter.grad is not None
    ]
    if not gradients:
        return
    total_norm = torch.sqrt(
        torch.stack(
            [gradient.flatten().dot(gradient.flatten()) for gradient in gradients]
        ).sum()
    )
    coefficient = (max_norm / (total_norm + 1.0e-6)).clamp(max=1.0)
    if isinstance(optimizer, torch.optim.AdamW) and all(
        group.get("fused") for group in optimizer.param_groups
    ):
        optimizer.grad_scale = coefficient.reciprocal()
        return
    torch._foreach_mul_(gradients, coefficient)


@torch.no_grad()
def update_average(
    average: torch.nn.Module, module: torch.nn.Module, decay: float
) -> None:
    """`average ← decay · average + (1 − decay) · module`, one fused step; buffers copied."""
    torch._foreach_lerp_(list(average.parameters()), list(module.parameters()), 1.0 - decay)
    buffers = list(average.buffers())
    if buffers:
        torch._foreach_copy_(buffers, list(module.buffers()))
