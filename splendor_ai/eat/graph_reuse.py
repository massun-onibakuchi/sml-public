"""Reuse of this process's last exported EAT graph for new weights of the same model.

The exported graph of an EAT model is a function of its configuration and parameter shapes,
not of its weights: every initializer is a parameter, a structural constant, or a constant
the ONNX optimizer folded from parameters alone (a transpose, a selected row, a product).
A repeated export of one configuration therefore rebinds the parameters, and recomputes
each folded constant from its unoptimized subgraph with the optimizer's own ONNX reference
kernels, instead of tracing and optimizing again. The rebound graph is byte-identical to a
fresh export; the caller's parity probes still validate every export.

Planning classifies initializers using the unoptimized graph and the template's own weights,
then checks the rebinding differentially: a copy of the model with every floating tensor
perturbed is traced afresh and must equal its rebound graph
byte for byte, which exposes merged or weight-dependent constants the structure cannot show.
A configuration that fails either step, or any later rebinding, stays on the tracing path for
the rest of the process. A template whose own weights contain two identical tensors is never
kept, since the optimizer may have merged them. The process retains one template: its
optimized graph and a copy of its weights.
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
    source: dict[str, np.ndarray]  # the template's own parameter and buffer values
    planned: bool = False
    folds: dict[str, ReferenceEvaluator] = field(default_factory=dict)
    structural: set[str] = field(default_factory=set)


_lock = threading.Lock()
_last: _Template | None = None
_declined: set[tuple] = set()  # configurations whose graph cannot be rebound exactly

# Inputs these operators read for their static shape or element type only: an initializer
# behind them depends on no tensor value there.
_STRUCTURAL_INPUTS = {"Shape": (0,), "Size": (0,), "CastLike": (1,)}

Trace = Callable[[torch.nn.Module, bool], onnx.ModelProto]  # (model, optimize) -> graph


def _state(model: torch.nn.Module) -> dict[str, np.ndarray]:
    return {name: value.detach().cpu().numpy() for name, value in model.state_dict().items()}


def _key(model: torch.nn.Module, state: dict[str, np.ndarray]) -> tuple:
    return (repr(model.config), tuple((name, value.shape, value.dtype.str) for name, value in state.items()))


def _distinct(state: dict[str, np.ndarray]) -> bool:
    seen = set()
    for value in state.values():
        identity = (value.shape, value.dtype.str, np.ascontiguousarray(value).tobytes())
        if identity in seen:
            return False
        seen.add(identity)
    return True


def remember(model: torch.nn.Module, graph: onnx.ModelProto) -> None:
    """Keep a fresh export's graph as its configuration's template."""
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


def _fold(name: str, raw: onnx.ModelProto, parameters: set[str]) -> onnx.ModelProto | None | bool:
    """The parameter-only program computing `name`; None for a structural constant; False when
    its provenance is unproven or it reads a model input."""
    producers = {output: node for node in raw.graph.node for output in node.output}
    initializers = {item.name: item for item in raw.graph.initializer}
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
            return False  # a model input, or a name the optimizer introduced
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


def _prove(template: _Template, unoptimized: onnx.ModelProto) -> str | None:
    """Classify optimized initializers as parameters, structural constants, or reproducible
    folds. Return the reason to reject a template that cannot be classified."""
    consumed = {item.name for item in unoptimized.graph.initializer} & set(template.source)
    known = {item.name for item in unoptimized.graph.initializer} | {
        output for node in unoptimized.graph.node for output in node.output}
    weight_types = {value.dtype for value in template.source.values()}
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
            if onnx.helper.tensor_dtype_to_np_dtype(item.data_type) in weight_types:
                return f"optimizer-introduced initializer {item.name} has a weight type"
            template.structural.add(item.name)
            continue
        program = _fold(item.name, unoptimized, consumed)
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
    """A copy with every floating tensor moved independently (caller RNG untouched)."""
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
    """`model`'s graph rebuilt from its configuration's template, or None to trace afresh.

    A configuration's first rebinding plans its template with one unoptimized and one
    optimized trace."""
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
        except Exception as error:  # any planning or rebinding failure keeps the tracing path
            _LOG.warning("EAT ONNX export keeps tracing this configuration: %s", error)
            _declined.add(template.key)
            _last = None
            return None


__all__ = ["refreshed", "remember"]
