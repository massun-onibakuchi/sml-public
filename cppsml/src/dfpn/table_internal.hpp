#pragma once

#include "game_internal.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <variant>
#include <vector>

namespace cppsml::internal {

struct ProofNumbers {
    std::uint32_t pn{}, dn{};
};

// One horizon of one proof query. The directory pays for empty slots; the
// exact keys and progress records occupy only the populated half. No eviction.
class ProofTable {
public:
    struct Entry {
        ProofNumbers numbers;
        std::uint16_t best;  // choice index (outcome index at an observed draw)
        LevelKey key;
    };

    const Entry* find(const LevelKey& key, std::uint64_t hash) {
        if (!used_) return nullptr;
        const auto id = std::visit([&](auto& dir) -> std::uint32_t {
            return slot(dir, key, hash);
        }, directory_);
        return id ? &row(id - 1) : nullptr;
    }

    void store(const LevelKey& key, std::uint64_t hash, ProofNumbers numbers, std::uint16_t best) {
        if (!capacity_) grow();
        const auto put = [&](auto& dir) {
            auto& id = slot(dir, key, hash);
            if (id) {
                auto& existing = row(id - 1);
                existing.numbers = numbers;
                existing.best = best;
            } else {
                if (used_ == capacity_ / 2) return false;
                if (used_ / kPage == pages_.size()) {
                    pages_.push_back(std::make_unique_for_overwrite<Entry[]>(kPage));
                }
                row(used_) = {numbers, best, key};
                id = ++used_;  // grow() sized the index for this entire half.
            }
            return true;
        };
        if (!std::visit(put, directory_)) {
            grow();
            std::visit(put, directory_);
        }
    }

    std::uint32_t generation() const { return generation_; }
    void clear() {
        used_ = 0;
        if (++generation_ == 0) {
            std::visit([](auto& dir) { for (auto& group : dir) group.generation = 0; }, directory_);
            generation_ = 1;
        }
    }

private:
    static constexpr std::size_t kGroup = 32;
    static constexpr std::size_t kPage = 4096;
    Entry& row(std::size_t i) { return pages_[i / kPage][i % kPage]; }
    template<class Index> struct Group {
        using Id = Index;
        std::uint32_t generation{};
        std::array<Index, kGroup> ids{};
    };
    using Small = std::vector<Group<std::uint16_t>>;
    using Large = std::vector<Group<std::uint32_t>>;
    // Two-seat storage budget, including *reserved*, not just occupied, rows.
    static_assert(kPlayerCount != 2 ||
        3 * (sizeof(Group<std::uint32_t>) + kGroup / 2 * sizeof(Entry)) <= kGroup * 104);

    template<class Directory>
    typename Directory::value_type::Id& slot(Directory& dir, const LevelKey& key, std::uint64_t hash) {
        const auto mask = capacity_ - 1;
        for (std::size_t s = hash & mask;; s = (s + 1) & mask) {
            auto& group = dir[s / kGroup];
            if (group.generation != generation_) {
                group.ids.fill(0);
                group.generation = generation_;
            }
            auto& id = group.ids[s % kGroup];
            if (!id || row(id - 1).key == key) return id;
        }
    }

    void grow() {
        const auto capacity = capacity_ ? 2 * capacity_ : 1024;
        if (capacity <= capacity_ || capacity / 2 > std::numeric_limits<std::uint32_t>::max()) {
            throw std::length_error("proof table exceeds its row address space");
        }
        // Only the first, short page ever moves. Larger tables grow a page at
        // a time on insertion, rather than copying and briefly owning two arenas.
        if (capacity / 2 <= kPage) {
            auto page = std::make_unique_for_overwrite<Entry[]>(capacity / 2);
            if (pages_.empty()) pages_.push_back(std::move(page));
            else {
                std::copy_n(pages_[0].get(), used_, page.get());
                pages_[0] = std::move(page);
            }
        }
        if (capacity / 2 <= std::numeric_limits<std::uint16_t>::max()) {
            directory_ = Small(capacity / kGroup);
        } else {
            directory_ = Large(capacity / kGroup);
        }
        capacity_ = capacity;
        std::visit([&](auto& dir) {
            for (std::size_t i = 0; i < used_; ++i) {
                const auto& key = row(i).key;
                slot(dir, key, key.hash()) = i + 1;
            }
        }, directory_);
    }

    std::variant<Small, Large> directory_;
    std::vector<std::unique_ptr<Entry[]>> pages_;
    std::size_t capacity_{}, used_{};
    std::uint32_t generation_{1};
};

}  // namespace cppsml::internal
