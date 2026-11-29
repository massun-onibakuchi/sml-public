#include "cppsml/eat/graph.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>

namespace cppsml {
namespace {

static_assert(std::endian::native == std::endian::little, "ONNX raw_data is little-endian");

// Field numbers of the onnx.proto messages the binding reads or writes.
constexpr std::uint32_t kModelGraph = 7;
constexpr std::uint32_t kGraphInitializer = 5;
constexpr std::uint32_t kGraphInput = 11;
constexpr std::uint32_t kValueInfoName = 1;
constexpr std::uint32_t kValueInfoType = 2;
constexpr std::uint32_t kTypeTensor = 1;
constexpr std::uint32_t kTypeSequence = 4;
constexpr std::uint32_t kTypeMap = 5;
constexpr std::uint32_t kTypeOpaque = 7;
constexpr std::uint32_t kTypeSparseTensor = 8;
constexpr std::uint32_t kTypeOptional = 9;
constexpr std::uint32_t kTensorTypeElement = 1;
constexpr std::uint32_t kTensorTypeShape = 2;
constexpr std::uint32_t kShapeDimension = 1;
constexpr std::uint32_t kDimensionValue = 1;
constexpr std::uint32_t kDimensionParameter = 2;
constexpr std::uint32_t kTensorDimensions = 1;
constexpr std::uint32_t kTensorDataType = 2;
constexpr std::uint32_t kTensorName = 8;
constexpr std::uint32_t kTensorRawData = 9;
constexpr std::uint64_t kFloatElement = 1;

enum class Wire : std::uint8_t { Varint = 0, Fixed64 = 1, Length = 2, Fixed32 = 5 };

[[noreturn]] void malformed() {
    throw std::invalid_argument("ONNX graph is not a well-formed model message");
}

struct Field {
    std::uint32_t number{};
    Wire wire{};
    std::uint64_t varint{};
    std::string_view payload;
    std::string_view encoded;  // The whole field, tag included.
};

class FieldReader {
public:
    explicit FieldReader(const std::string_view message) : rest_(message) {}

    std::optional<Field> next() {
        if (rest_.empty()) return std::nullopt;
        const std::string_view start = rest_;
        const std::uint64_t tag = varint();
        Field field;
        if ((tag >> 3) == 0 || (tag >> 3) > 0x1FFFFFFF) malformed();
        field.number = static_cast<std::uint32_t>(tag >> 3);
        switch (tag & 7) {
        case 0:
            field.wire = Wire::Varint;
            field.varint = varint();
            break;
        case 1:
            field.wire = Wire::Fixed64;
            take(8);
            break;
        case 2:
            field.wire = Wire::Length;
            field.payload = take(varint());
            break;
        case 5:
            field.wire = Wire::Fixed32;
            take(4);
            break;
        default:  // Groups are deprecated and absent from onnx.proto.
            malformed();
        }
        field.encoded = start.substr(0, start.size() - rest_.size());
        return field;
    }

private:
    std::uint64_t varint() {
        std::uint64_t value = 0;
        for (unsigned shift = 0; shift < 64; shift += 7) {
            if (rest_.empty()) malformed();
            const auto byte = static_cast<std::uint8_t>(rest_.front());
            rest_.remove_prefix(1);
            value |= static_cast<std::uint64_t>(byte & 0x7F) << shift;
            if ((byte & 0x80) == 0) return value;
        }
        malformed();
    }

    std::string_view take(const std::uint64_t count) {
        if (count > rest_.size()) malformed();
        const std::string_view taken = rest_.substr(0, static_cast<std::size_t>(count));
        rest_.remove_prefix(static_cast<std::size_t>(count));
        return taken;
    }

    std::string_view rest_;
};

// The last occurrence of a singular scalar or string field: protobuf's last-one-wins.
std::optional<Field> last_field(const std::string_view message, const std::uint32_t number, const Wire wire) {
    std::optional<Field> found;
    for (FieldReader fields(message); const std::optional<Field> field = fields.next();) {
        if (field->number != number) continue;
        if (field->wire != wire) malformed();
        found = field;
    }
    return found;
}

std::optional<std::string_view> string_field(const std::string_view message, const std::uint32_t number) {
    const std::optional<Field> field = last_field(message, number, Wire::Length);
    return field ? std::optional<std::string_view>(field->payload) : std::nullopt;
}

// Protobuf merges repeated occurrences of a singular message (their payloads concatenated);
// a later occurrence of another member of its oneof (`members`) clears it.
std::optional<std::string> message_field(
    const std::string_view message, const std::uint32_t number,
    const std::initializer_list<std::uint32_t> members) {
    std::optional<std::string> merged;
    for (FieldReader fields(message); const std::optional<Field> field = fields.next();) {
        if (std::find(members.begin(), members.end(), field->number) == members.end()) continue;
        if (field->number != number) {
            merged.reset();
            continue;
        }
        if (field->wire != Wire::Length) malformed();
        if (!merged) merged.emplace();
        merged->append(field->payload);
    }
    return merged;
}

bool declares_pool_table(const std::string_view value_info) {
    const std::optional<std::string> type = message_field(value_info, kValueInfoType, {kValueInfoType});
    const std::optional<std::string> tensor = type
        ? message_field(*type, kTypeTensor,
                        {kTypeTensor, kTypeSequence, kTypeMap, kTypeOpaque, kTypeSparseTensor, kTypeOptional})
        : std::nullopt;
    if (!tensor) return false;
    const std::optional<Field> element = last_field(*tensor, kTensorTypeElement, Wire::Varint);
    const std::optional<std::string> shape = message_field(*tensor, kTensorTypeShape, {kTensorTypeShape});
    if (!element || element->varint != kFloatElement || !shape) return false;
    constexpr std::array<std::uint64_t, 2> expected{kCardCount, kEatEntityWidth};
    std::size_t rank = 0;
    for (FieldReader dimensions(*shape); const std::optional<Field> dimension = dimensions.next();) {
        if (dimension->number != kShapeDimension) continue;
        if (dimension->wire != Wire::Length) malformed();
        // The `value` oneof: the last `dim_value` or `dim_param` occurrence is the set one.
        std::optional<std::uint64_t> value;
        for (FieldReader fields(dimension->payload); const std::optional<Field> field = fields.next();) {
            if (field->number == kDimensionValue) {
                if (field->wire != Wire::Varint) malformed();
                value = field->varint;
            } else if (field->number == kDimensionParameter) {
                if (field->wire != Wire::Length) malformed();
                value.reset();
            }
        }
        if (!value || rank == expected.size() || *value != expected[rank]) return false;
        ++rank;
    }
    return rank == expected.size();
}

void put_varint(std::vector<char>& out, std::uint64_t value) {
    while (value >= 0x80) {
        out.push_back(static_cast<char>((value & 0x7F) | 0x80));
        value >>= 7;
    }
    out.push_back(static_cast<char>(value));
}

void put_varint_field(std::vector<char>& out, const std::uint32_t number, const std::uint64_t value) {
    put_varint(out, (static_cast<std::uint64_t>(number) << 3) | static_cast<std::uint64_t>(Wire::Varint));
    put_varint(out, value);
}

void put_length_field(std::vector<char>& out, const std::uint32_t number, const std::string_view payload) {
    put_varint(out, (static_cast<std::uint64_t>(number) << 3) | static_cast<std::uint64_t>(Wire::Length));
    put_varint(out, payload.size());
    out.insert(out.end(), payload.begin(), payload.end());
}

std::string_view view(const std::vector<char>& bytes) { return {bytes.data(), bytes.size()}; }

std::vector<char> pool_initializer(const EatPoolCardTokens& pool) {
    std::string raw(kCardCount * kEatEntityWidth * sizeof(float), '\0');
    for (std::size_t card = 0; card < kCardCount; ++card) {
        std::memcpy(raw.data() + card * kEatEntityWidth * sizeof(float), pool[card].data(),
                    kEatEntityWidth * sizeof(float));
    }
    std::vector<char> tensor;
    tensor.reserve(raw.size() + 64);
    put_varint_field(tensor, kTensorDimensions, kCardCount);
    put_varint_field(tensor, kTensorDimensions, kEatEntityWidth);
    put_varint_field(tensor, kTensorDataType, kFloatElement);
    put_length_field(tensor, kTensorName, kEatPoolTableInput);
    put_length_field(tensor, kTensorRawData, raw);
    return tensor;
}

std::vector<char> bound_graph(const std::string_view graph, const EatPoolCardTokens& pool) {
    std::vector<char> out;
    out.reserve(graph.size() + kCardCount * kEatEntityWidth * sizeof(float) + 64);
    std::size_t bound = 0;
    for (FieldReader fields(graph); const std::optional<Field> field = fields.next();) {
        const bool input = field->number == kGraphInput;
        if ((input || field->number == kGraphInitializer) && field->wire != Wire::Length) malformed();
        if (input && string_field(field->payload, kValueInfoName) == kEatPoolTableInput) {
            if (!declares_pool_table(field->payload)) {
                throw std::invalid_argument("ONNX graph input pool_card_tokens is not float32 [90, 45]");
            }
            ++bound;
            continue;
        }
        if (field->number == kGraphInitializer
            && string_field(field->payload, kTensorName) == kEatPoolTableInput) {
            throw std::invalid_argument("ONNX graph already initializes pool_card_tokens");
        }
        out.insert(out.end(), field->encoded.begin(), field->encoded.end());
    }
    if (bound != 1) throw std::invalid_argument("ONNX graph must declare one pool_card_tokens input");
    put_length_field(out, kGraphInitializer, view(pool_initializer(pool)));
    return out;
}

}  // namespace

std::vector<char> bind_eat_pool_table(const std::span<const char> graph, const EatPoolCardTokens& pool) {
    const std::string_view model(graph.data(), graph.size());
    std::vector<char> out;
    out.reserve(model.size() + kCardCount * kEatEntityWidth * sizeof(float) + 64);
    // Repeated occurrences of the singular graph merge, as their concatenation parses.
    std::optional<std::string> graph_fields;
    for (FieldReader fields(model); const std::optional<Field> field = fields.next();) {
        if (field->number != kModelGraph) {
            out.insert(out.end(), field->encoded.begin(), field->encoded.end());
            continue;
        }
        if (field->wire != Wire::Length) malformed();
        if (!graph_fields) graph_fields.emplace();
        graph_fields->append(field->payload);
    }
    if (!graph_fields) throw std::invalid_argument("ONNX model has no graph");
    put_length_field(out, kModelGraph, view(bound_graph(*graph_fields, pool)));
    return out;
}

}  // namespace cppsml
