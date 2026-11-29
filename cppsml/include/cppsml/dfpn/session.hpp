#pragma once

#include "cppsml/dfpn/proof.hpp"

#include <memory>

namespace cppsml {

// Reuses solver storage across bounded proofs at one horizon. Each decision must
// already be the acting seat's validated view. The catalog must outlive the session.
class ProofSession {
public:
    ProofSession(std::uint32_t max_game_plies, const Catalog& catalog, std::uint32_t horizon_turns);
    ProofSession(std::uint32_t, Catalog&&, std::uint32_t) = delete;
    ~ProofSession();

    // A root follows its seat's last certified continuation if covered. Only a
    // newly proven root replaces that certificate; hypothetical entries never do.
    std::optional<TurnChoice> root_choice(const PlayerView& view, std::uint32_t budget);
    std::optional<TurnChoice> entry_choice(const PlayerView& view, std::uint32_t budget);

    // One node budget shared across the other seats' public-knowledge proofs.
    LosingChoiceResult losing_choice(const PlayerView& view, const TurnChoice& choice,
                                    std::uint32_t budget);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cppsml
