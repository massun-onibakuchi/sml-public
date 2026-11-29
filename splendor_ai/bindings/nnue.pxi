cdef extern from "cppsml/arrow/nnue.hpp" namespace "cppsml::arrow":
    string native_nnue_row_contract "cppsml::arrow::nnue_row_contract" () except +
    string native_nnue_value_contract "cppsml::arrow::nnue_value_contract" () except +
    void* nnue_row_table_arrow(uint8_t seat_offsets, const string& catalog_path) except +
    void* extract_nnue_rows_arrow(
        void* decision_stream,
        const string& catalog_path,
        uint32_t max_game_plies,
        uint8_t seat_offsets,
    ) except + nogil
    void* evaluate_nnue_arrow(
        void* decision_stream,
        const string& catalog_path,
        uint32_t max_game_plies,
        const string& weights_path,
    ) except + nogil
    string native_nnue_choice_row_contract "cppsml::arrow::nnue_choice_row_contract" () except +
    void* nnue_choice_row_table_arrow(uint8_t seat_offsets) except +
    void* extract_nnue_choice_rows_arrow(
        void* decision_stream,
        const string& catalog_path,
        uint32_t max_game_plies,
        uint8_t seat_offsets,
    ) except + nogil
    string native_nnue_policy_contract "cppsml::arrow::nnue_policy_contract" () except +
    void* evaluate_nnue_policy_arrow(
        void* decision_stream,
        const string& catalog_path,
        uint32_t max_game_plies,
        const string& weights_path,
    ) except + nogil


cdef extern from "splendor/contracts.hpp" namespace "splendor":
    const uint8_t kMinPlayers
    const uint8_t kMaxPlayers


cdef extern from "cppsml/nnue/network.hpp" namespace "cppsml":
    const uint32_t kNnueMaxWidth
    const uint32_t kNnueMaxHidden

    cppclass NnueQuantization:
        uint8_t fraction_bits
        uint8_t shifts[3]
        int64_t accumulator_bound
        string catalog_sha256


cdef extern from "cppsml/nnue/policy.hpp" namespace "cppsml":
    cppclass NnuePolicyQuantization:
        uint8_t fraction_bits
        uint8_t choice_shift
        int64_t accumulator_bound
        string catalog_sha256


cdef extern from *:
    """
    #include "cppsml/nnue/network.hpp"
    // The float network of one export as borrowed spans over the caller's buffers.
    static cppsml::NnueQuantization sml_write_nnue_weights(
        const std::string& catalog_path, const std::string& output_path,
        std::uint8_t seat_offsets, std::uint32_t width, std::uint32_t hidden1,
        std::uint32_t hidden2,
        const float* table, std::size_t table_size, const float* bias, std::size_t bias_size,
        const float* weights1, std::size_t weights1_size,
        const float* bias1, std::size_t bias1_size,
        const float* weights2, std::size_t weights2_size,
        const float* bias2, std::size_t bias2_size,
        const float* weights3, std::size_t weights3_size, float bias3) {
        cppsml::NnueFloatWeights weights;
        weights.seat_offsets = seat_offsets;
        weights.width = width;
        weights.hidden1 = hidden1;
        weights.hidden2 = hidden2;
        weights.table = {table, table_size};
        weights.bias = {bias, bias_size};
        weights.weights1 = {weights1, weights1_size};
        weights.bias1 = {bias1, bias1_size};
        weights.weights2 = {weights2, weights2_size};
        weights.bias2 = {bias2, bias2_size};
        weights.weights3 = {weights3, weights3_size};
        weights.bias3 = bias3;
        return cppsml::write_nnue_weights(weights, catalog_path, output_path);
    }
    """
    NnueQuantization sml_write_nnue_weights(
        const string&, const string&, uint8_t, uint32_t, uint32_t, uint32_t,
        const float*, size_t, const float*, size_t, const float*, size_t,
        const float*, size_t, const float*, size_t, const float*, size_t,
        const float*, size_t, float,
    ) except + nogil


cdef extern from *:
    """
    #include "cppsml/nnue/policy.hpp"
    // The float policy of one export as borrowed spans over the caller's buffers.
    static cppsml::NnuePolicyQuantization sml_write_nnue_policy_weights(
        const std::string& catalog_path, const std::string& output_path,
        std::uint8_t seat_offsets, std::uint32_t width,
        const float* table, std::size_t table_size, const float* bias, std::size_t bias_size,
        const float* choice_table, std::size_t choice_table_size,
        const float* choice_bias, std::size_t choice_bias_size) {
        cppsml::NnuePolicyFloatWeights weights;
        weights.seat_offsets = seat_offsets;
        weights.width = width;
        weights.table = {table, table_size};
        weights.bias = {bias, bias_size};
        weights.choice_table = {choice_table, choice_table_size};
        weights.choice_bias = {choice_bias, choice_bias_size};
        return cppsml::write_nnue_policy_weights(weights, catalog_path, output_path);
    }
    """
    NnuePolicyQuantization sml_write_nnue_policy_weights(
        const string&, const string&, uint8_t, uint32_t,
        const float*, size_t, const float*, size_t, const float*, size_t, const float*, size_t,
    ) except + nogil


NNUE_ROW_CONTRACT = native_nnue_row_contract().decode("ascii")
NNUE_VALUE_CONTRACT = native_nnue_value_contract().decode("ascii")
NNUE_CHOICE_ROW_CONTRACT = native_nnue_choice_row_contract().decode("ascii")
NNUE_POLICY_CONTRACT = native_nnue_policy_contract().decode("ascii")
# Integer-network shape limits, and the seat offsets a row layout may hold
# (`NnueRowLayout`): every seat count the engine supports.
NNUE_MAX_WIDTH = kNnueMaxWidth
NNUE_MAX_HIDDEN = kNnueMaxHidden
NNUE_SEAT_OFFSETS = range(kMinPlayers, kMaxPlayers + 1)


def _nnue_row_table(str catalog_path, uint8_t seat_offsets):
    """One record per NNUE table row, in row order: what each row means."""
    cdef string native_path = catalog_path.encode("utf-8")
    return _export_stream(nnue_row_table_arrow(seat_offsets, native_path)).read_all()


def _extract_nnue_rows_arrow(
    str catalog_path, uint32_t max_game_plies, uint8_t seat_offsets, decision_reader,
):
    cdef string native_path = catalog_path.encode("utf-8")
    input_capsule = decision_reader.__arrow_c_stream__()
    cdef void* input_stream = _stream_pointer(input_capsule, "decision_reader")
    cdef void* output
    with nogil:
        output = extract_nnue_rows_arrow(input_stream, native_path, max_game_plies, seat_offsets)
    return _export_stream(output)

def _nnue_choice_row_table(uint8_t seat_offsets):
    """One record per NNUE choice identity row, in row order from the identity base."""
    return _export_stream(nnue_choice_row_table_arrow(seat_offsets)).read_all()


def _extract_nnue_choice_rows_arrow(
    str catalog_path, uint32_t max_game_plies, uint8_t seat_offsets, decision_reader,
):
    cdef string native_path = catalog_path.encode("utf-8")
    input_capsule = decision_reader.__arrow_c_stream__()
    cdef void* input_stream = _stream_pointer(input_capsule, "decision_reader")
    cdef void* output
    with nogil:
        output = extract_nnue_choice_rows_arrow(
            input_stream, native_path, max_game_plies, seat_offsets)
    return _export_stream(output)



def _evaluate_nnue_arrow(
    str catalog_path, uint32_t max_game_plies, str weights_path, decision_reader,
):
    cdef string native_path = catalog_path.encode("utf-8")
    cdef string native_weights = weights_path.encode("utf-8")
    input_capsule = decision_reader.__arrow_c_stream__()
    cdef void* input_stream = _stream_pointer(input_capsule, "decision_reader")
    cdef void* output
    with nogil:
        output = evaluate_nnue_arrow(input_stream, native_path, max_game_plies, native_weights)
    return _export_stream(output)


def _write_nnue_weights(
    str catalog_path, str output_path, uint8_t seat_offsets,
    const float[:, ::1] table, const float[::1] bias,
    const float[:, ::1] weights1, const float[::1] bias1,
    const float[:, ::1] weights2, const float[::1] bias2,
    const float[::1] weights3, float bias3,
):
    """Rounds a float NNUE-form network to integers natively and writes its weights file."""
    cdef string native_path = catalog_path.encode("utf-8")
    cdef string native_output = output_path.encode("utf-8")
    cdef NnueQuantization quantization
    if min(table.shape[0], table.shape[1], weights1.shape[0], weights2.shape[0]) == 0:
        raise ValueError("NNUE weights must not be empty")
    cdef size_t table_size = table.shape[0] * table.shape[1]
    cdef size_t weights1_size = weights1.shape[0] * weights1.shape[1]
    cdef size_t weights2_size = weights2.shape[0] * weights2.shape[1]
    cdef size_t bias_size = bias.shape[0]
    cdef size_t bias1_size = bias1.shape[0]
    cdef size_t bias2_size = bias2.shape[0]
    cdef size_t weights3_size = weights3.shape[0]
    if min(bias_size, bias1_size, bias2_size, weights3_size, weights1.shape[1],
           weights2.shape[1]) == 0:
        raise ValueError("NNUE weights must not be empty")
    with nogil:
        quantization = sml_write_nnue_weights(
            native_path, native_output, seat_offsets,
            <uint32_t>table.shape[1], <uint32_t>weights1.shape[0], <uint32_t>weights2.shape[0],
            &table[0, 0], table_size, &bias[0], bias_size,
            &weights1[0, 0], weights1_size, &bias1[0], bias1_size,
            &weights2[0, 0], weights2_size, &bias2[0], bias2_size,
            &weights3[0], weights3_size, bias3,
        )
    return {
        "fraction_bits": quantization.fraction_bits,
        "shifts": [quantization.shifts[index] for index in range(3)],
        "accumulator_bound": quantization.accumulator_bound,
        "catalog_sha256": quantization.catalog_sha256.decode("ascii"),
    }


def _write_nnue_policy_weights(
    str catalog_path, str output_path, uint8_t seat_offsets, uint32_t width,
    const float[::1] table, const float[::1] bias, const float[::1] choice_table,
    const float[::1] choice_bias,
):
    """Rounds a float NNUE-form policy to integers natively and writes its weights file.
    Arrays are flat and row-major."""
    cdef string native_path = catalog_path.encode("utf-8")
    cdef string native_output = output_path.encode("utf-8")
    cdef NnuePolicyQuantization quantization
    if min(table.shape[0], bias.shape[0], choice_table.shape[0], choice_bias.shape[0]) == 0:
        raise ValueError("NNUE policy weights must not be empty")
    with nogil:
        quantization = sml_write_nnue_policy_weights(
            native_path, native_output, seat_offsets, width,
            &table[0], table.shape[0], &bias[0], bias.shape[0],
            &choice_table[0], choice_table.shape[0], &choice_bias[0], choice_bias.shape[0],
        )
    return {
        "fraction_bits": quantization.fraction_bits,
        "choice_shift": quantization.choice_shift,
        "accumulator_bound": quantization.accumulator_bound,
        "catalog_sha256": quantization.catalog_sha256.decode("ascii"),
    }


def _evaluate_nnue_policy_arrow(
    str catalog_path, uint32_t max_game_plies, str weights_path, decision_reader,
):
    cdef string native_path = catalog_path.encode("utf-8")
    cdef string native_weights = weights_path.encode("utf-8")
    input_capsule = decision_reader.__arrow_c_stream__()
    cdef void* input_stream = _stream_pointer(input_capsule, "decision_reader")
    cdef void* output
    with nogil:
        output = evaluate_nnue_policy_arrow(input_stream, native_path, max_game_plies, native_weights)
    return _export_stream(output)
