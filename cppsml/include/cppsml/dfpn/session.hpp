#pragma once

#include "cppsml/dfpn/proof.hpp"

#include <memory>

namespace cppsml {

// Reuses solver storage at one horizon. Decisions must be the acting seat's validated view; the
// catalog must outlive the session.
class ProofSession {
public:
    ProofSession(std::uint32_t max_game_plies, const Catalog& catalog, std::uint32_t horizon_turns);
    ProofSession(std::uint32_t, Catalog&&, std::uint32_t) = delete;
    ~ProofSession();

    // Covered roots follow the seat's last certificate; only a newly proven root replaces it.
    std::optional<TurnChoice> root_choice(const PlayerView& view, std::uint32_t budget);
    std::optional<TurnChoice> entry_choice(const PlayerView& view, std::uint32_t budget);

    // Budget shared across the other seats.
    LosingChoiceResult losing_choice(const PlayerView& view, const TurnChoice& choice,
                                    std::uint32_t budget);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cppsml
