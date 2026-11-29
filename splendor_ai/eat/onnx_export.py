"""EAT models as ONNX graphs qualified against PyTorch and native inference, published as
`sml-eat-onnx-v5` actors."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from splendor_ai.artifacts.identity import (
    canonical_json_bytes,
    manifest_payload_sha256,
    sha256_bytes,
    sha256_file,
)
from splendor_ai.artifacts.kinds import EAT_ONNX_KIND
from splendor_ai.artifacts.output import atomic_output
from splendor_ai.eat.actor import OnnxModelArtifact
from splendor_ai.eat.config import EAT_MODEL_CONTRACT, eat_interface, resolve_eat_model_config
from splendor_ai.eat.model import EatTensorBatch
from splendor_ai.eat.layout import (
    CANDIDATE_REFERENCE_RANGES,
    CANDIDATE_REFERENCE_WIDTH,
    CANDIDATE_WIDTH,
    CARD_COUNT,
    CARD_KIND_COLUMN,
    CONCEALED_COLUMN,
    DECISION_CONTEXT_WIDTH,
    DECK_COUNT_COLUMN,
    EAT_INPUT_CONTRACT,
    EAT_ONNX_INTERFACE,
    ENTITY_COUNT,
    ENTITY_WIDTH,
    KIND_COLUMNS,
    NOBLE_REFERENCE_COLUMN,
    PLAYER_COUNT,
    PLAYER_ROW_BASE,
    POOL_SIZE_COLUMN,
    RESERVE_ROW_BASE,
    RESERVE_SLOTS_PER_PLAYER,
    SEAT_COLUMN_BASE,
    TARGET_REFERENCE_COLUMN,
    TIER_COLUMN_BASE,
    TIER_COUNT,
    TIER_ROW_BASE,
    UNKNOWN_ZONE_COLUMN,
    VISIBLE_NOBLE_COUNT,
    WDL_CLASS_ORDER,
    ZONE_COLUMNS,
)

_INPUT_NAMES = tuple(item["name"] for item in eat_interface()["inputs"])
_OUTPUT_NAMES = tuple(item["name"] for item in eat_interface()["outputs"])


@dataclass(frozen=True)
class EatOnnxExport:
    path: Path
    graph_sha256: str
    source_checkpoint_sha256: str
    max_policy_difference: float | None
    max_wdl_difference: float | None


def _probe(
    batch_size: int, candidate_count: int, valid_counts: tuple[int, ...]
) -> EatTensorBatch:
    if len(valid_counts) != batch_size or any(
        count < 1 or count > candidate_count for count in valid_counts
    ):
        raise ValueError("invalid EAT export probe shape")
    generator = torch.Generator().manual_seed(batch_size * 1009 + candidate_count)
    entities = (
        torch.randn((batch_size, ENTITY_COUNT, ENTITY_WIDTH), generator=generator) * 0.1
    )
    entity_masks = torch.ones((batch_size, ENTITY_COUNT), dtype=torch.bool)
    # Categorical columns are exact one-hots; the content columns keep their noise.
    entities[:, :, : TIER_COLUMN_BASE] = 0.0
    entities[:, :, TIER_COLUMN_BASE : TIER_COLUMN_BASE + TIER_COUNT] = 0.0
    entities[:, 0, KIND_COLUMNS["bank"]] = 1.0
    for seat in range(PLAYER_COUNT):
        entities[:, PLAYER_ROW_BASE + seat, KIND_COLUMNS["player"]] = 1.0
        entities[:, PLAYER_ROW_BASE + seat, SEAT_COLUMN_BASE + seat] = 1.0
    # Reference targets need their promised kind: the native interface rejects a
    # reference to an absent or wrong-kind row.
    (market, _), (actor_reserve, _), (tiers, _) = CANDIDATE_REFERENCE_RANGES[0]
    ((noble, _),) = CANDIDATE_REFERENCE_RANGES[1]
    for index in range(*market):
        entities[:, index, CARD_KIND_COLUMN] = 1.0
        entities[:, index, ZONE_COLUMNS["market"]] = 1.0
    for seat in range(PLAYER_COUNT):
        for slot in range(RESERVE_SLOTS_PER_PLAYER):
            index = RESERVE_ROW_BASE + seat * RESERVE_SLOTS_PER_PLAYER + slot
            entities[:, index, CARD_KIND_COLUMN] = 1.0
            entities[:, index, ZONE_COLUMNS["reserve"]] = 1.0
            entities[:, index, SEAT_COLUMN_BASE + seat] = 1.0
            entities[:, index, TIER_COLUMN_BASE + slot % TIER_COUNT] = 1.0
            # Another seat's reserves are concealed: tier and flag, no attributes.
            if seat:
                entities[:, index, TIER_COLUMN_BASE + TIER_COUNT :] = 0.0
                entities[:, index, CONCEALED_COLUMN] = 1.0
    for index in range(*noble):
        entities[:, index, KIND_COLUMNS["noble"]] = 1.0
    for tier in range(TIER_COUNT):
        entities[:, tiers[0] + tier, KIND_COLUMNS["tier"]] = 1.0
        entities[:, tiers[0] + tier, TIER_COLUMN_BASE + tier] = 1.0
    # The pool table: card rows of the unknown zone with noisy content, the tiers spread
    # evenly; each decision's pool holds a random subset with one card of every tier.
    pool_card_tokens = (
        torch.randn((CARD_COUNT, ENTITY_WIDTH), generator=generator) * 0.1
    )
    pool_card_tokens[:, : TIER_COLUMN_BASE + TIER_COUNT] = 0.0
    pool_card_tokens[:, CARD_KIND_COLUMN] = 1.0
    pool_card_tokens[:, UNKNOWN_ZONE_COLUMN] = 1.0
    card_tiers = torch.arange(CARD_COUNT) * TIER_COUNT // CARD_COUNT
    pool_card_tokens[torch.arange(CARD_COUNT), TIER_COLUMN_BASE + card_tiers] = 1.0
    unknown_cards = torch.rand((batch_size, CARD_COUNT), generator=generator) < 0.6
    for tier in range(TIER_COUNT):
        unknown_cards[:, int(torch.nonzero(card_tiers == tier)[0])] = True
    candidates = (
        torch.randn((batch_size, candidate_count, CANDIDATE_WIDTH), generator=generator)
        * 0.1
    )
    references = torch.full(
        (batch_size, candidate_count, CANDIDATE_REFERENCE_WIDTH),
        -1,
        dtype=torch.int64,
    )
    # Card targets, with a blind reservation's tier summary every sixth MAIN target.
    targets = [*range(*market), *range(*actor_reserve)]
    tier_targets = list(range(*tiers))
    nobles = list(range(*noble))
    action_masks = torch.zeros((batch_size, candidate_count), dtype=torch.bool)
    # Even rows are MAIN decisions routing eligible-noble sets of every cardinality;
    # odd rows are CLEANUP decisions naming their selected noble.
    contexts = torch.zeros((batch_size, DECISION_CONTEXT_WIDTH), dtype=torch.float32)
    eligible = torch.zeros(
        (batch_size, candidate_count, VISIBLE_NOBLE_COUNT), dtype=torch.bool
    )
    for row, count in enumerate(valid_counts):
        main = row % 2 == 0
        contexts[row, 0 if main else 1] = 1.0
        action_masks[row, :count] = True
        candidates[row, count:] = 0.0
        for action in range(count):
            step = row + action
            if step % 3 != 0:
                references[row, action, TARGET_REFERENCE_COLUMN] = targets[
                    step % len(targets)
                ]
            elif main and step % 6 == 3:
                references[row, action, TARGET_REFERENCE_COLUMN] = tier_targets[
                    step % TIER_COUNT
                ]
            if main:
                eligible[row, action, : step % (VISIBLE_NOBLE_COUNT + 1)] = True
            elif step % 4 == 1:
                references[row, action, NOBLE_REFERENCE_COLUMN] = nobles[step % len(nobles)]
    return EatTensorBatch(
        entities,
        entity_masks,
        candidates,
        references,
        action_masks,
        contexts,
        eligible,
        unknown_cards,
        pool_card_tokens,
    )


def _dynamic_shapes() -> dict[str, dict[int, Any]]:
    batch = torch.export.Dim("B", min=1)
    candidates = torch.export.Dim("K", min=1)
    result = {
        name: {0: batch} for name in _INPUT_NAMES if name != "pool_card_tokens"
    }
    result["pool_card_tokens"] = {}
    for name in (
        "candidate_action_tokens",
        "entity_reference_indices",
        "action_masks",
        "eligible_nobles",
    ):
        result[name][1] = candidates
    return result


def _onnx_shape(value_info: Any) -> list[str | int]:
    result: list[str | int] = []
    for dimension in value_info.type.tensor_type.shape.dim:
        if dimension.dim_param:
            result.append(dimension.dim_param)
        elif dimension.HasField("dim_value"):
            result.append(dimension.dim_value)
        else:
            raise RuntimeError("EAT ONNX graph has an unnamed dynamic dimension")
    return result


def _metadata(source_checkpoint_sha256: str, config: dict[str, Any], row_layout: str) -> dict[str, str]:
    return {
        "sml.interface_contract": EAT_ONNX_INTERFACE,
        "sml.feature_contract": EAT_INPUT_CONTRACT,
        "sml.model_contract": EAT_MODEL_CONTRACT,
        "sml.model_config": json.dumps(config, sort_keys=True, separators=(",", ":")),
        "sml.source_checkpoint_sha256": source_checkpoint_sha256,
        "sml.wdl_class_order": ",".join(WDL_CLASS_ORDER),
        "sml.row_layout": row_layout,
    }


def _validate_graph(
    path: Path, source_checkpoint_sha256: str, config: dict[str, Any], row_layout: str
) -> None:
    try:
        import onnx
    except ImportError as error:
        raise RuntimeError(
            "EAT ONNX export requires the project export extra"
        ) from error
    graph = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(graph)
    # An Erf node means GELU stayed decomposed, which ONNX Runtime does not fuse.
    if any(node.op_type == "Erf" for node in graph.graph.node):
        raise RuntimeError("EAT ONNX graph keeps GELU decomposed; export at opset >= 20")
    expected_inputs = eat_interface()["inputs"]
    expected_outputs = eat_interface()["outputs"]
    expected_types = {
        "float32": onnx.TensorProto.FLOAT,
        "bool": onnx.TensorProto.BOOL,
        "int64": onnx.TensorProto.INT64,
    }
    if [value.name for value in graph.graph.input] != list(_INPUT_NAMES):
        raise RuntimeError("EAT ONNX input order is incompatible")
    if [value.name for value in graph.graph.output] != list(_OUTPUT_NAMES):
        raise RuntimeError("EAT ONNX output order is incompatible")
    for actual, expected in zip(graph.graph.input, expected_inputs, strict=True):
        if (
            actual.type.tensor_type.elem_type != expected_types[expected["dtype"]]
            or _onnx_shape(actual) != expected["shape"]
        ):
            raise RuntimeError(f"EAT ONNX input {expected['name']} is incompatible")
    for actual, expected in zip(graph.graph.output, expected_outputs, strict=True):
        if (
            actual.type.tensor_type.elem_type != expected_types[expected["dtype"]]
            or _onnx_shape(actual) != expected["shape"]
        ):
            raise RuntimeError(f"EAT ONNX output {expected['name']} is incompatible")
    metadata = {item.key: item.value for item in graph.metadata_props}
    if row_layout == "dense" and any(n.op_type in {"NonZero", "Compress"} for n in graph.graph.node):
        raise RuntimeError("dense EAT graph has mask-dependent row shapes")
    if metadata != _metadata(source_checkpoint_sha256, config, row_layout):
        raise RuntimeError("EAT ONNX metadata is incompatible")


def _create_session(path, providers, *, pool=None):
    try:
        import onnxruntime as ort
    except ImportError as error:
        raise RuntimeError(
            "EAT ONNX execution requires the onnxruntime extra"
        ) from error
    options = ort.SessionOptions()
    # Qualification has one caller, like each native Run; avoid a competing pool.
    options.intra_op_num_threads = 1
    requested = providers[0][0] if isinstance(providers[0], tuple) else providers[0]
    source = str(path)
    names = list(_INPUT_NAMES)
    if pool is not None:
        # Native binds this table before ORT graph optimization. In particular,
        # constant-folding a projection is not the same as running it at lower precision.
        import onnx

        graph = onnx.load(path)
        if graph.graph.input[-1].name != 'pool_card_tokens':
            raise ValueError('expected pool_card_tokens as the last public input')
        names.pop()
        del graph.graph.input[-1]
        graph.graph.initializer.append(onnx.numpy_helper.from_array(pool.numpy(), 'pool_card_tokens'))
        source = graph.SerializeToString()
    session = ort.InferenceSession(source, sess_options=options, providers=providers)
    session.disable_fallback()
    if session.get_providers()[0] != requested:
        raise RuntimeError("EAT ONNX requested execution provider was not activated")
    if [item.name for item in session.get_inputs()] != names or [
        item.name for item in session.get_outputs()
    ] != list(_OUTPUT_NAMES):
        raise RuntimeError("EAT ONNX runtime interface is incompatible")
    return session


def _run_session(session, batch):
    arguments = batch.model_args()
    input_names = {item.name for item in session.get_inputs()}
    outputs = session.run(
        list(_OUTPUT_NAMES),
        {
            name: value.detach().numpy()
            for name, value in zip(_INPUT_NAMES, arguments, strict=True)
            if name in input_names
        },
    )
    policy = torch.from_numpy(np.asarray(outputs[0], dtype=np.float32))
    wdl = torch.from_numpy(np.asarray(outputs[1], dtype=np.float32))
    expected_policy = (
        batch.entity_tokens.shape[0],
        batch.candidate_action_tokens.shape[1],
    )
    if policy.shape != expected_policy or wdl.shape != (
        batch.entity_tokens.shape[0],
        3,
    ):
        raise RuntimeError("EAT ONNX runtime returned incompatible output shapes")
    if not torch.isfinite(policy).all() or not torch.isfinite(wdl).all():
        raise RuntimeError("EAT ONNX runtime returned non-finite values")
    return policy, wdl


def _native_outputs(
    graph: Path, runtime_library: Path, batch: EatTensorBatch
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from splendor_ai.bindings._cppsml import _evaluate_eat_onnx_flat

    arrays = [
        np.ascontiguousarray(batch.entity_tokens.numpy()).reshape(-1),
        np.ascontiguousarray(batch.entity_masks.numpy(), dtype=np.uint8).reshape(-1),
        np.ascontiguousarray(batch.candidate_action_tokens.numpy()).reshape(-1),
        np.ascontiguousarray(
            batch.entity_reference_indices.numpy(), dtype=np.int64
        ).reshape(-1),
        np.ascontiguousarray(batch.action_masks.numpy(), dtype=np.uint8).reshape(-1),
        np.ascontiguousarray(batch.decision_context.numpy(), dtype=np.float32).reshape(-1),
        np.ascontiguousarray(batch.eligible_nobles.numpy(), dtype=np.uint8).reshape(-1),
        np.ascontiguousarray(batch.unknown_cards.numpy(), dtype=np.uint8).reshape(-1),
        np.ascontiguousarray(batch.pool_card_tokens.numpy(), dtype=np.float32).reshape(-1),
    ]
    policy, wdl, values = _evaluate_eat_onnx_flat(
        str(graph),
        str(runtime_library),
        batch.entity_tokens.shape[0],
        batch.candidate_action_tokens.shape[1],
        *arrays,
    )
    return torch.from_numpy(policy), torch.from_numpy(wdl), torch.from_numpy(values)


def _check_mixed_outputs(expected, policy, value, mask) -> None:
    if not torch.equal(policy[~mask], expected[0][~mask]):
        raise ValueError('CUDA mixed-FP16 padded policy differs')
    # Arithmetic deliberately differs from the strict graph. Compare the laws
    # the tree consumes; matching the native path to its own graph stays strict.
    logp, logq = (x.double().masked_fill(~mask, -torch.inf).log_softmax(-1) for x in (expected[0], policy))
    kl = (logp.exp() * (logp-logq)).masked_fill(~mask, 0).sum(-1).mean()
    wdl = expected[1].double().softmax(-1)
    rmse = (value - (wdl[:, 2]-wdl[:, 0])).square().mean().sqrt()
    if not (kl < 1e-4 and rmse < 1e-3):
        raise ValueError(f'CUDA mixed-FP16 export exceeds drift budget (policy KL={float(kl)}, value RMS={float(rmse)})')


def _assert_inference_parity(expected, actual, mask) -> None:
    """Validate consumed distributions and separately account for value conversion."""
    policy, wdl = actual[:2]
    if (
        policy.shape != expected[0].shape
        or wdl.shape != expected[1].shape
        or (len(actual) == 3 and actual[2].shape != (policy.shape[0],))
        or not all(bool(torch.isfinite(value).all()) for value in actual)
        or not torch.equal(policy[~mask], expected[0][~mask])
    ):
        raise AssertionError("inference shape, finiteness, or mask mismatch")

    # Relative error around an arbitrary logit zero is not a probability contract.
    torch.testing.assert_close(policy[mask], expected[0][mask], rtol=0, atol=1e-4)
    reference_policy = expected[0].double().masked_fill(~mask, -torch.inf).softmax(-1)
    ideal_policy = policy.double().masked_fill(~mask, -torch.inf).softmax(-1)
    # Native search subtracts the maximum in float32 before its double exp/sum.
    shifted = policy.masked_fill(~mask, -torch.inf)
    deployed_policy = (
        (shifted - shifted.max(-1, keepdim=True).values).double().softmax(-1)
    )
    for probabilities in (ideal_policy, deployed_policy):
        torch.testing.assert_close(probabilities, reference_policy, rtol=0, atol=1e-5)
        if bool(((probabilities - reference_policy).abs().sum(-1) / 2 > 1e-4).any()):
            raise AssertionError("policy total variation exceeds 1e-4")
    reference_logits = expected[0].masked_fill(~mask, -torch.inf)
    changed = shifted.argmax(-1) != reference_logits.argmax(-1)
    if policy.shape[1] > 1:
        top = reference_logits.topk(2, dim=-1).values
        if bool((changed & (top[:, 0] - top[:, 1] > 2e-4)).any()):
            raise AssertionError("policy argmax changed outside the near-tie budget")

    probabilities = wdl.double().softmax(-1)
    reference_wdl = expected[1].double().softmax(-1)
    torch.testing.assert_close(probabilities, reference_wdl, rtol=0, atol=1e-5)
    own_value = probabilities[:, 2] - probabilities[:, 0]
    reference_value = reference_wdl[:, 2] - reference_wdl[:, 0]
    torch.testing.assert_close(own_value, reference_value, rtol=0, atol=2e-5)
    if len(actual) == 3:
        # Conversion is checked against the exact heads the native evaluator saw.
        torch.testing.assert_close(actual[2].double(), own_value, rtol=0, atol=1e-6)
        torch.testing.assert_close(
            actual[2].double(), reference_value, rtol=0, atol=2.1e-5
        )


def _trace(model: torch.nn.Module, path: Path, *, optimize: bool) -> None:
    torch.onnx.export(
        model,
        _probe(2, 5, (5, 3)).model_args(),
        path,
        input_names=list(_INPUT_NAMES),
        output_names=list(_OUTPUT_NAMES),
        dynamic_shapes=_dynamic_shapes(),
        dynamo=True,
        external_data=False,
        # Opset 20 emits exact-erf GELU as one Gelu node; ONNX Runtime does not fuse
        # opset 18's Div/Erf/Add/Mul decomposition.
        opset_version=20,
        optimize=optimize,
    )


def _traced_graph(model: torch.nn.Module, optimize: bool):
    import onnx

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "traced.onnx"
        _trace(model, path, optimize=optimize)
        return onnx.load(path, load_external_data=False)


def _clear_node_metadata(graph) -> None:
    """Drop the exporter's per-node debug metadata (stack traces carry absolute
    checkout paths), so graph bytes depend only on configuration and weights."""
    for node in graph.node:
        del node.metadata_props[:]
        for attribute in node.attribute:
            if attribute.HasField("g"):
                _clear_node_metadata(attribute.g)
            for subgraph in attribute.graphs:
                _clear_node_metadata(subgraph)


def _export_eat_model(
    model: torch.nn.Module,
    source_digest: str,
    destination: Path,
    row_layout: str,
) -> EatOnnxExport:
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise ValueError("EAT ONNX export requires float32 checkpoint parameters")
    destination.parent.mkdir(parents=True, exist_ok=True)
    trace_batch = _probe(2, 5, (5, 3))
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".onnx",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
    try:
        import onnx

        from splendor_ai.eat import graph_reuse

        # A repeated export of one configuration in this process rebinds the last
        # export's graph (byte-identical to tracing again, which dominates export time).
        if row_layout == "dense":
            from splendor_ai.eat.dense_graph import DenseGraph

            traced = DenseGraph(model)
        elif row_layout == "packed":
            traced = model
        else:
            raise ValueError(f"unknown EAT row layout {row_layout!r}")
        graph = graph_reuse.refreshed(traced, _traced_graph)
        if graph is None:
            _trace(traced, temporary, optimize=True)
            graph = onnx.load(temporary, load_external_data=False)
            graph_reuse.remember(traced, graph)
        _clear_node_metadata(graph.graph)
        onnx.helper.set_model_props(graph, _metadata(source_digest, model.config, row_layout))
        onnx.save(graph, temporary)
        _validate_graph(temporary, source_digest, model.config, row_layout)
        max_policy = 0.0
        max_wdl = 0.0
        # Tier 1's unknown pool emptied: its summary row stays, with no card to pool.
        empty_tier = _probe(2, 4, (4, 2))
        empty_tier.unknown_cards[:, empty_tier.pool_card_tokens[:, TIER_COLUMN_BASE] > 0.5] = (
            False
        )
        empty_tier.entity_tokens[:, TIER_ROW_BASE, POOL_SIZE_COLUMN] = 0.0
        empty_tier.entity_tokens[:, TIER_ROW_BASE, DECK_COUNT_COLUMN] = 0.0
        # Wide dynamic-shape stress probe at the proven MAIN choice bound (the 554 leaf
        # bound plus three blind reservations), not a runtime candidate cap.
        wide = _probe(1, 557, (557,))
        probes = (
            trace_batch,
            _probe(1, 1, (1,)),
            _probe(3, 9, (9, 4, 2)),
            empty_tier,
            wide,
        )
        from splendor_ai.bindings.onnx_runtime import execution_info, runtime_library

        runtime_path = runtime_library()
        execution = execution_info()
        # Reuse only within this export: later exports may overwrite the graph path.
        cpu_session = _create_session(temporary, ["CPUExecutionProvider"])
        # Matched heads isolate native I/O from provider arithmetic. TensorRT has no
        # Python counterpart session; its native heads are gated against PyTorch only.
        cuda = execution['resolved_provider'] == 'CUDAExecutionProvider'
        mixed = 'cuda.precision=mixed-fp16' in execution['configuration'].split(';')

        public_cuda = _create_session(temporary, execution['provider_chain']) if cuda else None

        def matched_cuda(probe):
            session = _create_session(temporary, execution['provider_chain'], pool=probe.pool_card_tokens)
            return _run_session(session, probe)

        with torch.inference_mode():
            for probe in probes:
                expected = model(*probe.model_args())
                actual = _run_session(cpu_session, probe)
                _assert_inference_parity(expected, actual, probe.action_masks)
                if public_cuda is not None:
                    _assert_inference_parity(expected, _run_session(public_cuda, probe), probe.action_masks)
                native_policy, native_wdl, native_value = _native_outputs(
                    temporary, runtime_path, probe
                )
                _assert_inference_parity(
                    expected,
                    (native_policy, native_wdl, native_value),
                    probe.action_masks,
                )
                if execution['provider_chain']:
                    matched = matched_cuda(probe) if cuda else actual
                    torch.testing.assert_close(
                        native_policy, matched[0], rtol=1e-5, atol=1e-5
                    )
                    torch.testing.assert_close(
                        native_wdl, matched[1], rtol=1e-5, atol=1e-5
                    )
                max_policy = max(
                    max_policy, float((actual[0] - expected[0]).abs().max())
                )
                max_wdl = max(max_wdl, float((actual[1] - expected[1]).abs().max()))
            if mixed:
                from splendor_ai.eat.cuda_fp16 import lower

                # Reload from disk; the strict export template is reusable and must
                # never acquire precision casts from one publication.
                half = onnx.load(temporary)
                lower(half, model.config)
                onnx.save(half, temporary)
                for probe in probes:
                    expected = model(*probe.model_args())
                    matched = matched_cuda(probe)
                    policy, wdl, value = _native_outputs(temporary, runtime_path, probe)
                    _assert_inference_parity(matched, (policy, wdl, value), probe.action_masks)
                    torch.testing.assert_close(policy, matched[0], rtol=1e-5, atol=1e-5)
                    torch.testing.assert_close(wdl, matched[1], rtol=1e-5, atol=1e-5)
                    _check_mixed_outputs(expected, policy, value, probe.action_masks)
                    max_policy = max(max_policy, float((policy-expected[0]).abs().max()))
                    max_wdl = max(max_wdl, float((wdl-expected[1]).abs().max()))
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return EatOnnxExport(
        destination, sha256_file(destination), source_digest, max_policy, max_wdl
    )


def publish_onnx_actor(
    model: torch.nn.Module, source: dict[str, str], destination: str | Path, *, row_layout: str = "packed"
) -> OnnxModelArtifact:
    """Publish `model`, the weights of the checkpoint `source` references, as a verified
    `sml-eat-onnx-v5` actor at `destination`."""
    target = Path(destination).absolute()
    with atomic_output(target, "ONNX") as temporary:
        graph_path = temporary / "model.onnx"
        _export_eat_model(model.cpu().eval(), source["payload_sha256"], graph_path, row_layout)
        config = resolve_eat_model_config(model.config)
        manifest: dict[str, Any] = {
            "artifact_contract": EAT_ONNX_KIND,
            "feature_contract": EAT_INPUT_CONTRACT,
            "model_contract": config["contract"],
            "model_config": config,
            "model_config_sha256": sha256_bytes(canonical_json_bytes(config)),
            "interface": eat_interface(),
            "source_checkpoint": dict(source),
            "graph": {
                "path": "model.onnx",
                "byte_count": str(graph_path.stat().st_size),
                "sha256": sha256_file(graph_path),
            },
        }
        manifest["payload_sha256"] = manifest_payload_sha256(manifest)
        (temporary / "manifest.json").write_bytes(canonical_json_bytes(manifest))
    return OnnxModelArtifact(target, manifest)


__all__ = ["EatOnnxExport", "publish_onnx_actor"]
