#pragma once

#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/search/search.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace cppsml::internal {

// Lossless within one worker's catalog, for validated actor views. Equality compares
// the words, not a fingerprint. The key owns no dynamic memory or cached hash.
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
    std::shared_ptr<const std::vector<float>> logits;
    std::array<float, kPlayerCount> utility{};
};

// First evaluator output for each exact view, in insertion order. A new root drops
// unreachable progress; at the bound the older half goes. Neither operation touches
// tree statistics or invalidates an entry's policy.
class EvaluationMemo {
public:
    const MemoizedEvaluation* find(const ViewKey& key) const;
    void insert(const ViewKey& key, const std::shared_ptr<const std::vector<float>>& logits,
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
    // Low half: record position + 1, zero for empty. High half: collision filter only.
    std::vector<std::uint32_t> index_;
    std::uint64_t floor_{};
};

}  // namespace cppsml::internal
