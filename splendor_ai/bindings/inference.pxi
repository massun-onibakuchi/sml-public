from libcpp.utility cimport pair


cdef extern from "cppsml/inference/search_evaluator.hpp" namespace "cppsml":
    cppclass EvaluatorWork:
        uint64_t requests
        uint64_t calls
        uint64_t rows
        uint64_t candidates
        uint64_t padded_candidates
    EvaluatorWork evaluator_work() except +

def _evaluator_work():
    cdef EvaluatorWork work = evaluator_work()
    return {"evaluator_requests": work.requests, "evaluator_calls": work.calls,
            "evaluator_rows": work.rows, "candidate_cells": work.candidates,
            "padded_candidate_cells": work.padded_candidates}


cdef extern from "cppsml/inference/onnx.hpp" namespace "cppsml":
    cppclass TensorInterfaceSpec:
        string name
        string dtype
        vector[int64_t] dimensions
        vector[string] symbols
    cppclass OnnxProviderSpec:
        string name
        vector[pair[string, string]] options
    cppclass OnnxExecutionInfo:
        string resolved_provider
        string configuration
        vector[OnnxProviderSpec] provider_chain
    OnnxExecutionInfo native_onnx_execution_info "cppsml::onnx_execution_info"(
        const string& runtime_library_path,
    ) except +
    vector[TensorInterfaceSpec] native_eat_onnx_input_specs "cppsml::eat_onnx_input_specs" () except +
    vector[TensorInterfaceSpec] native_onnx_output_specs "cppsml::onnx_output_specs" () except +
    void evaluate_eat_onnx_tensors(
        const string& graph_path,
        const string& runtime_library_path,
        size_t batch_size,
        size_t candidate_width,
        const float* entity_tokens,
        const uint8_t* entity_masks,
        const float* candidate_action_tokens,
        const int64_t* entity_reference_indices,
        const uint8_t* action_masks,
        const float* decision_context,
        const uint8_t* eligible_nobles,
        const uint8_t* unknown_cards,
        const float* pool_card_tokens,
        float* policy_logits,
        float* wdl_logits,
        float* wdl_values,
    ) except + nogil


cdef _tensor_specs(const vector[TensorInterfaceSpec]& specs):
    cdef size_t index
    cdef size_t axis
    cdef list rows = []
    cdef list dimensions
    cdef list symbols
    for index in range(specs.size()):
        dimensions = []
        symbols = []
        for axis in range(specs[index].dimensions.size()):
            dimensions.append(specs[index].dimensions[axis])
        for axis in range(specs[index].symbols.size()):
            symbols.append(specs[index].symbols[axis].decode("ascii"))
        rows.append((
            specs[index].name.decode("ascii"),
            specs[index].dtype.decode("ascii"),
            tuple(dimensions),
            tuple(symbols),
        ))
    return tuple(rows)


EAT_ONNX_INPUT_SPECS = _tensor_specs(native_eat_onnx_input_specs())
ONNX_OUTPUT_SPECS = _tensor_specs(native_onnx_output_specs())


def _onnx_execution_info(str runtime_library_path):
    cdef string library = runtime_library_path.encode("utf-8")
    cdef OnnxExecutionInfo info = native_onnx_execution_info(library)
    cdef OnnxProviderSpec provider
    cdef pair[string, string] option
    cdef list chain = []
    cdef dict options
    for provider in info.provider_chain:
        options = {}
        for option in provider.options:
            options[option.first.decode("utf-8")] = option.second.decode("utf-8")
        chain.append((provider.name.decode("utf-8"), options))
    return {
        "resolved_provider": info.resolved_provider.decode("utf-8"),
        "configuration": info.configuration.decode("utf-8"),
        "provider_chain": chain,
    }


def _evaluate_eat_onnx_flat(
    str graph_path,
    str runtime_library_path,
    size_t batch_size,
    size_t candidate_width,
    const float[::1] entity_tokens,
    const uint8_t[::1] entity_masks,
    const float[::1] candidate_action_tokens,
    const int64_t[::1] entity_reference_indices,
    const uint8_t[::1] action_masks,
    const float[::1] decision_context,
    const uint8_t[::1] eligible_nobles,
    const uint8_t[::1] unknown_cards,
    const float[::1] pool_card_tokens,
):
    if batch_size == 0 or candidate_width == 0:
        raise ValueError("EAT ONNX batch dimensions must be positive")
    layout = dict(EAT_LAYOUT)
    entities, width = layout["entity_count"], layout["entity_width"]
    expected = (
        (entity_tokens.shape[0], batch_size * entities * width, "entity_tokens"),
        (entity_masks.shape[0], batch_size * entities, "entity_masks"),
        (
            candidate_action_tokens.shape[0],
            batch_size * candidate_width * layout["candidate_width"],
            "candidate_action_tokens",
        ),
        (
            entity_reference_indices.shape[0],
            batch_size * candidate_width * layout["reference_width"],
            "entity_reference_indices",
        ),
        (action_masks.shape[0], batch_size * candidate_width, "action_masks"),
        (
            decision_context.shape[0],
            batch_size * layout["decision_context_width"],
            "decision_context",
        ),
        (
            eligible_nobles.shape[0],
            batch_size * candidate_width * layout["visible_noble_count"],
            "eligible_nobles",
        ),
        (unknown_cards.shape[0], batch_size * layout["card_count"], "unknown_cards"),
        (pool_card_tokens.shape[0], layout["card_count"] * width, "pool_card_tokens"),
    )
    for actual, wanted, name in expected:
        if actual != wanted:
            raise ValueError(f"{name} has an invalid size")
    cdef bytes graph_bytes = graph_path.encode("utf-8")
    cdef bytes library_bytes = runtime_library_path.encode("utf-8")
    cdef string native_graph = graph_bytes
    cdef string native_library = library_bytes
    import numpy as np
    policy = np.empty((batch_size, candidate_width), dtype=np.float32)
    wdl = np.empty((batch_size, 3), dtype=np.float32)
    values = np.empty(batch_size, dtype=np.float32)
    cdef float[:, ::1] policy_out = policy
    cdef float[:, ::1] wdl_out = wdl
    cdef float[::1] values_out = values
    with nogil:
        evaluate_eat_onnx_tensors(
            native_graph,
            native_library,
            batch_size,
            candidate_width,
            &entity_tokens[0],
            &entity_masks[0],
            &candidate_action_tokens[0],
            &entity_reference_indices[0],
            &action_masks[0],
            &decision_context[0],
            &eligible_nobles[0],
            &unknown_cards[0],
            &pool_card_tokens[0],
            &policy_out[0, 0],
            &wdl_out[0, 0],
            &values_out[0],
        )
    return policy, wdl, values
