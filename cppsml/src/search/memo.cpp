#include "memo_internal.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <stdexcept>

namespace cppsml::internal {
namespace {

constexpr std::size_t kRecordBound = std::size_t{1} << 14;
constexpr std::size_t kMinimumIndexSize = 64;
constexpr std::uint32_t kPositionMask = 0xffff;
static_assert(kRecordBound <= kPositionMask);

std::uint32_t tag(const std::uint64_t hash) { return (hash >> 32) & ~kPositionMask; }
unsigned plus_one(const std::optional<std::uint16_t>& id) { return id ? *id + 1U : 0U; }

}  // namespace

ViewKey::ViewKey(const Decision& view) {
    const auto& [state, phase] = view;
    const auto& [player_count, current_player, starting_player, game_ply, endgame_triggered,
                 endgame_trigger_player, players, bank_tokens, market_card_ids,
                 unknown_card_ids, noble_ids] = state;
    // validate_state: actor follows starter and ply; bank is supply minus holdings;
    // trigger presence is its flag. Preserve the full ply and even non-game-like but
    // valid prestige/bonus counts (not empirical maxima from two-player games).
    static_assert(kMaxPlayers <= 4 && kNobleCount < 255 && kGemSupply < 16 && kGoldSupply < 16);
    static_cast<void>(current_player);
    static_cast<void>(endgame_triggered);
    static_cast<void>(bank_tokens);
    if (player_count != kPlayerCount) throw std::logic_error("view key seat count mismatch");
    auto* const begin = reinterpret_cast<unsigned char*>(words_.data());
    std::memcpy(begin, &game_ply, sizeof(game_ply));
    auto* out = begin + sizeof(game_ply);
    *out++ = (phase == DecisionPhase::Cleanup ? 1U : 0U) | (starting_player << 1)
        | ((endgame_trigger_player ? *endgame_trigger_player + 1U : 0U) << 3);
    for (std::size_t seat = 0; seat < kPlayerCount; ++seat) {
        const auto& [tokens, bonuses, prestige, purchased_cards, noble_count, reserves] = players[seat];
        static_cast<void>(purchased_cards);  // sum of bonuses
        static_assert(kTokenColorCount % 2 == 0);
        for (std::size_t i = 0; i < tokens.size(); i += 2) *out++ = tokens[i] | (tokens[i + 1] << 4);
        out = std::copy(bonuses.begin(), bonuses.end(), out);
        *out++ = static_cast<unsigned char>(prestige);
        *out++ = prestige >> 8;
        *out++ = noble_count;
        // 0: empty; 1..C: public identity; 129..128+C: private identity;
        // C+1..C+tiers: an unknown private card. A known card fixes its tier.
        static_assert(kCardCount + kTierCount < 128);
        for (const auto& reserve : reserves) {
            if (!reserve) {
                *out++ = 0;
                continue;
            }
            const auto& [tier, id, concealed] = *reserve;
            *out++ = id ? (plus_one(id) | (concealed ? 128U : 0U)) : kCardCount + tier;
        }
    }
    for (const auto& id : market_card_ids) *out++ = plus_one(id);
    for (std::size_t i = 0; i < kVisibleNobleCount; ++i) *out++ = plus_one(noble_ids[i]);
    if (out != begin + kFieldBytes) throw std::logic_error("view key field width mismatch");
    std::copy(unknown_card_ids.words().begin(), unknown_card_ids.words().end(), words_.begin() + kFieldWords);
}

std::uint64_t ViewKey::progress() const noexcept {
    std::uint32_t ply;
    const auto* bytes = reinterpret_cast<const unsigned char*>(words_.data());
    std::memcpy(&ply, bytes, sizeof(ply));
    return std::uint64_t{ply} * 2 + (bytes[sizeof(ply)] & 1U);
}

std::uint64_t ViewKey::hash() const noexcept {
    std::uint64_t hash = 0;
    for (const auto word : words_) {
        hash = (hash ^ word) * 0x9e3779b97f4a7c15ULL;
        hash ^= hash >> 29;
    }
    return hash;
}

const MemoizedEvaluation* EvaluationMemo::find(const ViewKey& key) const {
    if (index_.empty()) return nullptr;
    const std::size_t mask = index_.size() - 1;
    const auto hash = key.hash();
    for (std::size_t slot = hash & mask;; slot = (slot + 1) & mask) {
        const auto entry = index_[slot];
        if (entry == 0) return nullptr;
        if ((entry & ~kPositionMask) != tag(hash)) continue;
        const Record& record = records_[(entry & kPositionMask) - 1];
        if (record.key == key) return &record.evaluation;
    }
}

void EvaluationMemo::insert(
    const ViewKey& key, const std::shared_ptr<const std::vector<float>>& logits,
    const SeatUtilities& utility) {
    if (find(key)) return;
    if (records_.size() >= kRecordBound) {
        records_.erase(records_.begin(), records_.begin() + static_cast<std::ptrdiff_t>(kRecordBound / 2));
        rebuild_index();
    }
    // A worker retains its capacity across roots. Doubling a full table pays for up
    // to a whole unused generation of exact keys (and both buffers during growth).
    // Geometric growth still amortizes moves, without this high-water ratchet.
    const auto size = records_.size();
    if (size == records_.capacity() && size >= 16) {
        records_.reserve(std::min(kRecordBound, size + size / 4));
    }
    auto& record = records_.emplace_back(Record{key, {logits, {}}});
    std::copy_n(utility.begin(), kPlayerCount, record.evaluation.utility.begin());
    if (2 * records_.size() > index_.size()) rebuild_index();
    else place(records_.size() - 1);
}

void EvaluationMemo::discard_before(const std::uint64_t floor) {
    if (floor == floor_) return;
    floor_ = floor;
    const auto kept = std::remove_if(records_.begin(), records_.end(), [floor](const Record& record) {
        return record.key.progress() < floor;
    });
    if (kept == records_.end()) return;
    records_.erase(kept, records_.end());
    rebuild_index();
}

void EvaluationMemo::place(const std::size_t record) {
    const auto hash = records_[record].key.hash();
    const std::size_t mask = index_.size() - 1;
    std::size_t slot = hash & mask;
    while (index_[slot] != 0) slot = (slot + 1) & mask;
    index_[slot] = tag(hash) | static_cast<std::uint32_t>(record + 1);
}

void EvaluationMemo::rebuild_index() {
    const std::size_t size = std::max(kMinimumIndexSize, std::bit_ceil(2 * records_.size()));
    if (index_.size() < size) index_.resize(size);
    std::fill(index_.begin(), index_.end(), 0);
    for (std::size_t record = 0; record < records_.size(); ++record) place(record);
}

}  // namespace cppsml::internal
