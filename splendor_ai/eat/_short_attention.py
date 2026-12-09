"""Native one-tile masked attention for short BF16 heads; imported only by qualified CUDA fits."""
import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op, wrap_triton


@triton.jit
def _rows(X, b, h, row, col, count: tl.constexpr, strides: tl.constexpr):
    address = b * strides[0] + row[:, None] * strides[1] + h * strides[2] + col[None, :] * strides[3]
    return tl.load(X + address, row[:, None] < count, other=0.)


@triton.jit
def _store(X, value, b, h, row, col, count: tl.constexpr, heads: tl.constexpr):
    address = ((b * count + row[:, None]) * heads + h) * 32 + col[None, :]
    tl.store(X + address, value, row[:, None] < count)


@triton.jit
def _attention(Q, K, V, MASK, OUT, DY, DQ, DK, DV, HEADS: tl.constexpr, NQ: tl.constexpr, NK: tl.constexpr,
               SQ: tl.constexpr, SK: tl.constexpr, SV: tl.constexpr, SM: tl.constexpr, SDY: tl.constexpr,
               BACKWARD: tl.constexpr):
    b, h = tl.program_id(0), tl.program_id(1)
    row, col = tl.arange(0, 32), tl.arange(0, 32)
    q = _rows(Q, b, h, row, col, NQ, SQ)
    k = _rows(K, b, h, row, col, NK, SK)
    v = _rows(V, b, h, row, col, NK, SV)
    # Every EAT decision has present keys. Tail queries have zero adjoints in backward.
    valid = tl.load(MASK + b * SM[0] + row * SM[1], row < NK, other=0) != 0
    scale: tl.constexpr = 0.1767766952966369  # 1 / sqrt(head width 32)
    scores = tl.where(valid[None, :], tl.dot(q, tl.trans(k)) * scale, -float('inf'))
    numerator = tl.exp(scores - tl.max(scores, 1)[:, None])
    p = numerator / tl.sum(numerator, 1)[:, None]
    if BACKWARD:
        dy = _rows(DY, b, h, row, col, NQ, SDY)
        dp = tl.dot(dy, tl.trans(v))
        ds = (p * (dp - tl.sum(p * dp, 1)[:, None]) * scale).to(q.dtype)
        _store(DQ, tl.dot(ds, k), b, h, row, col, NQ, HEADS)
        _store(DK, tl.dot(tl.trans(ds), q), b, h, row, col, NK, HEADS)
        _store(DV, tl.dot(tl.trans(p.to(q.dtype)), dy), b, h, row, col, NK, HEADS)
    else:
        _store(OUT, tl.dot(p.to(q.dtype), v), b, h, row, col, NQ, HEADS)


@triton_op('sml_eat::short_attention', mutates_args={})
def attention(q: Tensor, k: Tensor, v: Tensor, mask: Tensor) -> Tensor:
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    wrap_triton(_attention)[(q.shape[0], q.shape[2])](
        q, k, v, mask, out, out, out, out, out, q.shape[2], q.shape[1], k.shape[1],
        q.stride(), k.stride(), v.stride(), mask.stride(), out.stride(), False)
    return out


@triton_op('sml_eat::short_attention_grad', mutates_args={})
def _grad(q: Tensor, k: Tensor, v: Tensor, mask: Tensor, dy: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    dq, dk, dv = (torch.empty_like(x, memory_format=torch.contiguous_format) for x in (q, k, v))
    wrap_triton(_attention)[(q.shape[0], q.shape[2])](
        q, k, v, mask, dq, dy, dq, dk, dv, q.shape[2], q.shape[1], k.shape[1],
        q.stride(), k.stride(), v.stride(), mask.stride(), dy.stride(), True)
    return dq, dk, dv


def _save(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _backward(ctx, dy):
    return (*_grad(*ctx.saved_tensors, dy), None)


attention.register_autograd(_backward, setup_context=_save)
