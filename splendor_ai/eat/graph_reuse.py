"""Reuse of this process's last exported EAT graph for new weights of the same model.

Initializers are parameters, structural constants or parameter-only folds, so a repeat
export rebinds parameters and recomputes folds, byte-identical to tracing. A perturbed
copy traced afresh must match its rebinding; any failure, or a template with duplicate
tensors (possibly merged), keeps tracing for the process.
"""

from __future__ import annotations

import copy
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import onnx
import torch
from onnx.reference import ReferenceEvaluator

_LOG = logging.getLogger(__name__)


@dataclass
class _Template:
    key: tuple
    graph: onnx.ModelProto  # optimized, before export metadata
    source: dict[str, np.ndarray]
    planned: bool = False
    folds: dict[str, ReferenceEvaluator] = field(default_factory=dict)
    structural: set[str] = field(default_factory=set)


_lock = threading.Lock()
_last: _Template | None = None
_declined: set[tuple] = set()

# Shape/dtype-only inputs.
_STRUCTURAL_INPUTS = {"Shape": (0,), "Size": (0,), "CastLike": (1,)}

Trace = Callable[[torch.nn.Module, bool], onnx.ModelProto]


def _state(model: torch.nn.Module) -> dict[str, np.ndarray]:
    return {name: value.detach().cpu().numpy() for name, value in model.state_dict().items()}


def _key(model: torch.nn.Module, state: dict[str, np.ndarray]) -> tuple:
    return (repr(model.config), tuple((name, value.shape, value.dtype.str) for name, value in state.items()))


def _distinct(state: dict[str, np.ndarray]) -> bool:
    buckets: dict[tuple[tuple[int, ...], str], list[np.ndarray]] = {}
    for value in state.values():
        buckets.setdefault((value.shape, value.dtype.str), []).append(value)
    for group in buckets.values():
        if len(group) < 2:
            continue
        seen = set()
        for value in group:
            raw = np.ascontiguousarray(value).tobytes()
            if raw in seen:
                return False
            seen.add(raw)
    return True


def remember(model: torch.nn.Module, graph: onnx.ModelProto) -> None:
    global _last
    state = _state(model)
    key = _key(model, state)
    with _lock:
        if key in _declined:
            return
        if not _distinct(state):
            _last = None
            return
        template = onnx.ModelProto()
        template.CopyFrom(graph)
        _last = _Template(key, template, {name: value.copy() for name, value in state.items()})


def _fold(
    name: str,
    raw: onnx.ModelProto,
    parameters: set[str],
    producers: dict[str, onnx.NodeProto],
    initializers: dict[str, onnx.TensorProto],
) -> onnx.ModelProto | None | bool:
    """Parameter-only program for `name`; None if structural; False if unproven."""
    needed, used, constants, structural = set(), set(), set(), False
    pending = [name]
    while pending:
        value = pending.pop()
        if not value or value in needed or value in used or value in constants:
            continue
        if value in parameters:
            used.add(value)
        elif value in initializers:
            constants.add(value)
        elif value in producers:
            node = producers[value]
            needed.add(value)
            skipped = _STRUCTURAL_INPUTS.get(node.op_type, ())
            structural |= bool(skipped)
            pending.extend(item for index, item in enumerate(node.input) if index not in skipped)
        else:
            return False
    if not used:
        return None
    if structural:
        return False
    nodes = [node for node in raw.graph.node if any(output in needed for output in node.output)]
    graph = onnx.helper.make_graph(
        nodes, f"fold-{name}",
        [onnx.helper.make_tensor_value_info(item, initializers[item].data_type, initializers[item].dims)
         for item in sorted(used)],
        [onnx.helper.make_empty_tensor_value_info(name)],
        [initializers[item] for item in sorted(constants)])
    return onnx.helper.make_model(graph, opset_imports=raw.opset_import, ir_version=raw.ir_version,
                                  functions=raw.functions)


def _encoded(value: np.ndarray, item: onnx.TensorProto) -> bytes | None:
    value = np.asarray(value)
    if (value.dtype != onnx.helper.tensor_dtype_to_np_dtype(item.data_type)
            or value.shape != tuple(item.dims)):
        return None
    return np.ascontiguousarray(value).tobytes()


def _fused_unsqueeze_axes(
    item: onnx.TensorProto,
    optimized: onnx.GraphProto,
    raw: onnx.GraphProto,
    parameters: dict[str, np.ndarray],
    producers: dict[str, onnx.NodeProto],
    literals: dict[str, onnx.TensorProto],
) -> bool:
    if item.data_type != onnx.TensorProto.INT64 or tuple(item.dims) != (2,):
        return False
    if any(output.name == item.name for output in optimized.output):
        return False
    if any(a.HasField("g") or a.graphs for node in optimized.node for a in node.attribute):
        return False
    dynamic = parameters.keys() | {value.name for value in raw.input}

    def axis(name):
        if name in dynamic:
            return None
        tensor = literals.get(name)
        if tensor is not None:
            if tensor.data_location == onnx.TensorProto.EXTERNAL:
                return None
            value = onnx.numpy_helper.to_array(tensor)
        else:
            constant = producers.get(name)
            if constant is None or constant.domain or constant.op_type != "Constant":
                return None
            if len(constant.attribute) != 1:
                return None
            attribute = constant.attribute[0]
            if attribute.name == "value_ints":
                value = np.array(attribute.ints, dtype=np.int64)
            elif attribute.name == "value" and attribute.t.data_location != onnx.TensorProto.EXTERNAL:
                value = onnx.numpy_helper.to_array(attribute.t)
            else:
                return None
        return int(value[0]) if value.dtype == np.int64 and value.shape == (1,) and value[0] >= 0 else None

    def unsqueeze(node):
        return node is not None and not node.domain and node.op_type == "Unsqueeze" and len(node.input) == 2

    uses = [node for node in optimized.node if item.name in node.input]
    for node in uses:
        if not unsqueeze(node) or node.input[1] != item.name or node.input[0] == item.name:
            return False
        outer = producers.get(node.output[0])
        if not unsqueeze(outer):
            return False
        inner = producers.get(outer.input[0])
        if not unsqueeze(inner):
            return False
        first, second = axis(inner.input[1]), axis(outer.input[1])
        if first is None or second is None:
            return False
        axes = sorted((first + (second <= first), second))
        if _encoded(np.array(axes, dtype=np.int64), item) != item.raw_data:
            return False
    return bool(uses)


def _prove(template: _Template, unoptimized: onnx.ModelProto) -> str | None:
    """Returns the rejection reason, if any."""
    producers = {output: node for node in unoptimized.graph.node for output in node.output}
    initializers = {item.name: item for item in unoptimized.graph.initializer}
    consumed = set(initializers) & set(template.source)
    known = set(initializers) | set(producers)
    accounted = set()
    for item in template.graph.graph.initializer:
        if not item.HasField("raw_data") or item.data_location == onnx.TensorProto.EXTERNAL:
            return f"initializer {item.name} is not stored as raw data"
        if item.name in template.source:
            if _encoded(template.source[item.name], item) != item.raw_data:
                return f"initializer {item.name} differs from its parameter"
            accounted.add(item.name)
            continue
        if item.name not in known:
            if not _fused_unsqueeze_axes(
                item, template.graph.graph, unoptimized.graph, template.source,
                producers, initializers,
            ):
                return f"optimizer-introduced initializer {item.name} has no traced provenance"
            template.structural.add(item.name)
            continue
        program = _fold(item.name, unoptimized, consumed, producers, initializers)
        if program is False:
            return f"initializer {item.name} has no parameter-only provenance"
        if program is None:
            template.structural.add(item.name)
            continue
        evaluator = ReferenceEvaluator(program)
        feeds = {name: template.source[name] for name in evaluator.input_names}
        if _encoded(evaluator.run(None, feeds)[0], item) != item.raw_data:
            return f"reference kernels do not reproduce folded {item.name}"
        template.folds[item.name] = evaluator
        accounted.update(evaluator.input_names)
    if not consumed <= accounted:
        return f"parameters {sorted(consumed - accounted)[:3]} are read but never rebound"
    return None


def _perturbed(model: torch.nn.Module) -> torch.nn.Module:
    """Caller RNG untouched."""
    other = copy.deepcopy(model)
    generator = torch.Generator().manual_seed(0x5EED)
    with torch.no_grad():
        for value in other.state_dict().values():
            if value.is_floating_point():
                value.add_(torch.randn(value.shape, generator=generator, dtype=value.dtype) * 1e-2)
    return other


def _rebind(template: _Template, state: dict[str, np.ndarray]) -> onnx.ModelProto:
    graph = onnx.ModelProto()
    graph.CopyFrom(template.graph)
    for item in graph.graph.initializer:
        if item.name in template.structural:
            continue
        if item.name in template.folds:
            evaluator = template.folds[item.name]
            value = evaluator.run(None, {name: state[name] for name in evaluator.input_names})[0]
        else:
            value = state[item.name]
        encoded = _encoded(value, item)
        if encoded is None:
            raise RuntimeError(f"rebound EAT ONNX initializer {item.name} changed shape or dtype")
        item.raw_data = encoded
    return graph


def _plan(template: _Template, model: torch.nn.Module, trace: Trace) -> str | None:
    reason = _prove(template, trace(model, False))
    if reason is not None:
        return reason
    other = _perturbed(model)
    if (_rebind(template, _state(other)).SerializeToString()
            != trace(other, True).SerializeToString()):
        return "a perturbed copy's fresh graph differs from its rebound graph"
    return None


def refreshed(model: torch.nn.Module, trace: Trace) -> onnx.ModelProto | None:
    """None: trace afresh."""
    global _last
    state = _state(model)
    with _lock:
        template = _last
        if template is None or template.key != _key(model, state):
            return None
        try:
            if not template.planned:
                reason = _plan(template, model, trace)
                if reason is not None:
                    raise RuntimeError(reason)
                template.planned = True
            return _rebind(template, state)
        except Exception as error:  # failure keeps tracing
            _LOG.warning("EAT ONNX export keeps tracing this configuration: %s", error)
            _declined.add(template.key)
            _last = None
            return None


__all__ = ["refreshed", "remember"]
