#pragma once

#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/search/search.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace cppsml::internal {

// Single-allocation shared immutable logit vector (control block + floats in one block).
struct SharedLogits {
    std::shared_ptr<const float[]> data;
    std::uint32_t size{};

    explicit operator bool() const noexcept { return static_cast<bool>(data); }
    std::span<const float> span() const noexcept { return {data.get(), size}; }
    float operator[](const std::size_t index) const noexcept { return data[index]; }
    void reset() noexcept {
        data.reset();
        size = 0;
    }
};

// Lossless for validated actor views in one catalog; equality compares words, not a
// fingerprint.
class ViewKey {
public:
    explicit ViewKey(const Decision& view);
    std::uint64_t progress() const noexcept;
    std::uint64_t hash() const noexcept;
    bool operator==(const ViewKey&) const = default;

private:
    static constexpr std::size_t kFieldBytes = 5 + kPlayerCount * (
        (kTokenColorCount + 1) / 2 + kGemColorCount + 3 + kReserveSlotsPerPlayer)
        + kMarketSlotCount + kVisibleNobleCount;
    static constexpr std::size_t kFieldWords = (kFieldBytes + 7) / 8;
    std::array<std::uint64_t, kFieldWords + (kCardCount + 63) / 64> words_{};
};

struct MemoizedEvaluation {
    SharedLogits logits;
    std::array<float, kPlayerCount> utility{};
};

// First evaluator output per exact view, insertion order. New roots drop unreachable records;
// at the bound the older half goes. Never touches tree statistics or entry policies.
class EvaluationMemo {
public:
    const MemoizedEvaluation* find(const ViewKey& key) const;
    void insert(const ViewKey& key, const SharedLogits& logits,
                const SeatUtilities& utility);
    void discard_before(std::uint64_t floor);

private:
    struct Record {
        ViewKey key;
        MemoizedEvaluation evaluation;
    };
    void place(std::size_t record);
    void rebuild_index();

    std::vector<Record> records_;
    // Low: record position + 1 (0 empty). High: collision filter.
    std::vector<std::uint32_t> index_;
    std::uint64_t floor_{};
};

}  // namespace cppsml::internal
