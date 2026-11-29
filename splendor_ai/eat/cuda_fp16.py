"""CUDA lowering of the qualified gated 256×6 packed trunk. Public I/O, masks,
softmax, candidate reference partial products and folded readouts stay in FP32.
"""

from __future__ import annotations


def lower(m, config) -> None:
    """Rewrite an exporter-produced, validated FP32 ModelProto in place."""
    import onnx
    from onnx import TensorProto as T, helper

    if (
        config["width"],
        config["state_layers"],
        config["attention_heads"],
        config["feed_forward_width"],
    ) != (256, 6, 8, 640) or (
        config.get("architecture")
        != dict(
            relation_bias=False,
            unknown_pool="tier",
            feed_forward="swiglu",
            attention_gate=True,
        )
        or config.get("value_readout") != dict(kind="candidate_pool", heads=4)
        or "policy_law" in config
        or {p.key: p.value for p in m.metadata_props}.get("sml.row_layout") != "packed"
    ):
        raise ValueError(
            "cuda-fp16 requires the packed 256×6 gated candidate-pool architecture"
        )
    # Named module weights identify Linear projections. Rank-3 Linear and SDPA
    # matmuls in the policy attention region have decomposed/generated weight names.
    # Scope the latter by data flow, not unstable numeric node IDs.
    nodes = list(m.graph.node)
    producer = {v: n for n in nodes for v in n.output}
    sdpa_products = set()
    mask_adds = set()
    for n in nodes:
        if n.op_type == "Softmax" and any(
            p.op_type == "IsNaN" and n.output[0] in p.input for p in nodes
        ):
            # upstream query-key product through mask addition, stopping at the first
            # MatMul on each path. Do not descend into the (shared) mask generator.
            add = producer[n.input[0]]
            qk = [
                producer[v]
                for v in add.input
                if v in producer and producer[v].op_type == "MatMul"
            ]
            if len(qk) != 1:
                raise ValueError(f"unexpected SDPA lowering at {n.name}")
            sdpa_products.add(qk[0].name)
            mask_adds.add(add.name)
    # Remaining MatMuls are folded FP32 readout, deck or candidate-reference products,
    # except the softmax/value product explicitly named by the SDPA exporter.
    products = [
        n
        for n in nodes
        if (
            n.op_type == "Gemm"
            and n.input[1].endswith(".weight")
            and n.input[1] != "value_pool_scorer.weight"
        )
        or (
            n.op_type == "MatMul"
            and (n.name in sdpa_products or "scaled_dot_product_attention" in n.name)
        )
    ]
    if not sdpa_products or not any(
        n.input[1].startswith("state_blocks.") for n in products
    ):
        raise ValueError("expected packed transformer projections")
    selected = {n.name for n in products}
    # Keep row placement, residuals and activations half *between* products. A cast
    # around every matrix alone needlessly moves full-width FP32 grids. Limit this
    # treatment to the state and policy trunk regions of the packed export. The fold,
    # reference routing, pooling and all mask/softmax operations stay FP32.
    weights = {
        v: i for i, n in enumerate(nodes) for v in n.input if v.endswith(".weight")
    }
    depth = config["state_layers"]
    # Norm parameters at initialization can be shared by ONNX constant folding;
    # follow the first query input instead of relying on a named norm initializer.
    norm = producer[nodes[weights["state_blocks.0.attention.query.weight"]].input[0]]
    end = weights[f"state_blocks.{depth - 1}.feed_forward.output.weight"] + 1
    if (
        norm.op_type != "LayerNormalization"
        or nodes[end].op_type != "Add"
        or nodes[end - 1].output[0] not in nodes[end].input
    ):
        raise ValueError("unexpected packed state-block lowering")
    regions = [
        range(nodes.index(norm), end + 1),
        range(
            weights["candidate_embedding.2.weight"],
            weights["policy_scorer.3.weight"] + 1,
        ),
    ]
    for region in regions:
        for i in region:
            n = nodes[i]
            if (
                n.op_type
                in {
                    "MatMul",
                    "Add",
                    "Mul",
                    "Sigmoid",
                    "Gelu",
                    "LayerNormalization",
                    "Reshape",
                    "Gather",
                    "Transpose",
                    "Split",
                    "Concat",
                }
                and n.name not in mask_adds
            ):
                selected.add(n.name)
    types = {
        v.name: v.type.tensor_type.elem_type
        for v in [*m.graph.input, *m.graph.value_info, *m.graph.output]
    }
    types.update({v.name: v.data_type for v in m.graph.initializer})
    half = set()
    half_output = set()
    widened = set()
    del m.graph.node[:]

    def cast(value, to_half):
        alt = value + "/study_half"
        m.graph.node.append(
            helper.make_node(
                "Cast",
                [value if to_half else alt],
                [alt if to_half else value],
                to=T.FLOAT16 if to_half else T.FLOAT,
            )
        )

    for n in nodes:
        use_half = n.name in selected and all(types[v] == T.FLOAT for v in n.output)
        for i, value in enumerate(n.input):
            if types[value] != T.FLOAT:
                continue
            if use_half or (n.op_type == "Shape" and value in half_output):
                if value not in half:
                    cast(value, True)
                    half.add(value)
                n.input[i] = value + "/study_half"
            elif value in half_output and value not in widened:
                cast(value, False)
                widened.add(value)
        if use_half:
            for i, value in enumerate(n.output):
                half.add(value)
                half_output.add(value)
                n.output[i] = value + "/study_half"
        m.graph.node.append(n)
    for v in m.graph.output:
        if v.name in half_output and v.name not in widened:
            cast(v.name, False)
    for v in m.graph.value_info:
        if v.name in half_output:
            v.name += "/study_half"
            v.type.tensor_type.elem_type = T.FLOAT16
    onnx.checker.check_model(m, full_check=True)
    m.metadata_props.add(key="sml.cuda_precision", value="mixed-fp16")
