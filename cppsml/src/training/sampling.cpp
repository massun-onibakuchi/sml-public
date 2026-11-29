#include "cppsml/training/sampling.hpp"

#include "splendor/seed.hpp"
#include "splendor/sha256.hpp"
#include "cppsml/common/game.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <limits>
#include <stdexcept>
#include <string>
#include <numeric>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cppsml {
namespace {

using Rank = std::array<std::uint32_t, 4>;

void append_decimal(std::string& out, const std::uint64_t value) {
    std::array<char, std::numeric_limits<std::uint64_t>::digits10 + 1> digits;
    const auto result = std::to_chars(digits.data(), digits.data() + digits.size(), value);
    out.append(digits.data(), result.ptr);
}

// Reuse address storage across rows; bytes are the canonical JSON of the v1 law.
class Addresses {
public:
    explicit Addresses(const std::uint64_t seed) : seed_(std::to_string(seed)) {
        bytes_.reserve(192);
    }

    Rank group(const std::uint64_t coordinate) {
        bytes_ = "{\"contract\":\"sml-cache-sampling-v1\",\"kind\":\"group\",\"seed\":\"";
        bytes_ += seed_;
        bytes_ += "\",\"start_coordinate\":\"";
        append_decimal(bytes_, coordinate);
        bytes_ += "\"}";
        return rank();
    }

    Rank row(const char* kind, const std::uint64_t coordinate,
             const std::uint8_t orientation, const std::uint32_t ordinal) {
        bytes_ = "{\"contract\":\"sml-cache-sampling-v1\",\"decision_ordinal\":";
        append_decimal(bytes_, ordinal);
        bytes_ += ",\"kind\":\"";
        bytes_ += kind;
        bytes_ += "\",\"orientation\":";
        append_decimal(bytes_, orientation);
        bytes_ += ",\"seed\":\"";
        bytes_ += seed_;
        bytes_ += "\",\"start_coordinate\":\"";
        append_decimal(bytes_, coordinate);
        bytes_ += "\"}";
        return rank();
    }

private:
    Rank rank() const {
        const auto digest = splendor::Sha256::digest(bytes_);
        return {digest[0], digest[1], digest[2], digest[3]};
    }

    std::string seed_;
    std::string bytes_;
};

struct RankedRow {
    Rank rank;
    std::size_t index;
};

struct Game {
    std::uint64_t coordinate;
    std::uint8_t orientation;
    bool operator==(const Game&) const = default;
};

struct GameHash {
    std::size_t operator()(const Game& game) const noexcept {
        return std::hash<std::uint64_t>{}(game.coordinate)
            ^ (std::size_t{game.orientation} * 0x9e3779b97f4a7c15ULL);
    }
};

}  // namespace

void select_retained_rows(
    const std::uint64_t seed,
    const std::optional<std::uint64_t> group_quota,
    const std::optional<std::uint64_t> row_budget,
    const std::uint64_t* const start_coordinate,
    const std::uint8_t* const orientation,
    const std::uint32_t* const decision_ordinal,
    const std::size_t row_count,
    std::uint8_t* const retain) {
    Addresses addresses(seed);
    std::fill_n(retain, row_count, std::uint8_t{1});
    std::size_t retained_count = row_count;
    if (group_quota) {
        std::vector<std::uint64_t> groups;
        if (row_count) groups.assign(start_coordinate, start_coordinate + row_count);
        std::sort(groups.begin(), groups.end());
        groups.erase(std::unique(groups.begin(), groups.end()), groups.end());
        if (*group_quota > groups.size()) {
            throw std::invalid_argument("split has fewer admissible groups than group_quota");
        }
        if (*group_quota < groups.size()) {
            struct RankedGroup {
                Rank rank;
                std::uint64_t coordinate;
            };
            std::vector<RankedGroup> ranked;
            ranked.reserve(groups.size());
            for (const auto coordinate : groups) {
                ranked.push_back({addresses.group(coordinate), coordinate});
            }
            const auto quota = static_cast<std::size_t>(*group_quota);
            std::nth_element(ranked.begin(), ranked.begin() + quota, ranked.end(),
                [](const RankedGroup& left, const RankedGroup& right) {
                    return std::tie(left.rank, left.coordinate)
                        < std::tie(right.rank, right.coordinate);
                });
            groups.resize(quota);
            for (std::size_t index = 0; index < quota; ++index) {
                groups[index] = ranked[index].coordinate;
            }
            std::sort(groups.begin(), groups.end());
            retained_count = 0;
            for (std::size_t row = 0; row < row_count; ++row) {
                retain[row] = std::binary_search(groups.begin(), groups.end(), start_coordinate[row]);
                retained_count += retain[row];
            }
        }
    }
    if (!row_budget || *row_budget == retained_count) return;
    if (*row_budget > retained_count) {
        throw std::invalid_argument("split row_budget exceeds the number of retained rows");
    }

    std::unordered_map<Game, RankedRow, GameHash> anchors;
    for (std::size_t row = 0; row < row_count; ++row) {
        if (!retain[row]) continue;
        const RankedRow candidate{
            addresses.row("anchor", start_coordinate[row], orientation[row], decision_ordinal[row]),
            row};
        const auto [it, inserted] = anchors.try_emplace(
            Game{start_coordinate[row], orientation[row]}, candidate);
        if (!inserted && std::tie(candidate.rank, decision_ordinal[row])
                < std::tie(it->second.rank, decision_ordinal[it->second.index])) {
            it->second = candidate;
        }
    }
    if (*row_budget < anchors.size()) {
        throw std::invalid_argument("split row_budget is below the number of retained games");
    }
    // Mark anchors separately from other eligible rows without another row-sized buffer.
    for (const auto& [game, anchor] : anchors) retain[anchor.index] = 2;
    const std::size_t fill_budget = static_cast<std::size_t>(*row_budget) - anchors.size();
    std::vector<RankedRow> fill;
    if (fill_budget) fill.reserve(retained_count - anchors.size());
    for (std::size_t row = 0; row < row_count; ++row) {
        if (fill_budget && retain[row] == 1) {
            fill.push_back({addresses.row(
                "row", start_coordinate[row], orientation[row], decision_ordinal[row]), row});
        }
        retain[row] = retain[row] == 2;
    }
    if (!fill_budget) return;
    const auto less = [&](const RankedRow& left, const RankedRow& right) {
        const auto a = left.index, b = right.index;
        // Original index preserves the stable Python ordering of duplicate identities.
        return std::tie(left.rank, start_coordinate[a], orientation[a], decision_ordinal[a], a)
            < std::tie(right.rank, start_coordinate[b], orientation[b], decision_ordinal[b], b);
    };
    std::nth_element(fill.begin(), fill.begin() + fill_budget, fill.end(), less);
    for (std::size_t index = 0; index < fill_budget; ++index) retain[fill[index].index] = 1;
}

void assign_split_groups(
    const std::string_view prefix,
    const std::string_view suffix,
    const std::uint32_t train_weight,
    const std::uint32_t validation_weight,
    const std::uint32_t test_weight,
    const std::uint64_t* const start_coordinate,
    const std::size_t count,
    std::uint8_t* const codes) {
    const std::uint64_t total = std::uint64_t{train_weight} + validation_weight + test_weight;
    if (total == 0) throw std::invalid_argument("split weights sum to zero");
    splendor::Sha256 address;
    address.update(prefix);
    std::string digits;
    for (std::size_t index = 0; index < count; ++index) {
        digits.clear();
        append_decimal(digits, start_coordinate[index]);
        splendor::Sha256 hash = address;
        const splendor::Sha256::Digest digest = hash.update(digits).update(suffix).finish();
        // The digest as a big-endian integer modulo `total`, word by word: `total` stays
        // below 2^34, so each step fits 64 bits.
        std::uint64_t remainder = 0;
        for (const std::uint32_t word : digest) {
            remainder = ((remainder << 16U) | (word >> 16U)) % total;
            remainder = ((remainder << 16U) | (word & 0xFFFFU)) % total;
        }
        codes[index] = remainder < train_weight ? 0 : remainder < std::uint64_t{train_weight} + validation_weight ? 1 : 2;
    }
}

void training_permutation(
    const std::uint64_t sample_order_seed,
    const std::uint64_t epoch_index,
    std::uint64_t* rows,
    const std::size_t row_count) {
    std::iota(rows, rows + row_count, std::uint64_t{0});
    for (std::uint64_t index = row_count; index > 1; --index) {
        const std::uint64_t position = index - 1;
        const std::array coordinates{epoch_index, position};
        const std::uint64_t swap = derive64(
            sample_order_seed, "training-row-order", coordinates) % index;
        std::swap(rows[static_cast<std::size_t>(position)],
                  rows[static_cast<std::size_t>(swap)]);
    }
}

}  // namespace cppsml
