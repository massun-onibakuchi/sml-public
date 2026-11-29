#include "policy_internal.hpp"

#include "splendor/seed.hpp"
#include "cppsml/common/categorical.hpp"
#include "cppsml/common/game.hpp"
#include "draw_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace cppsml::internal {
namespace {

template <typename Logit>
void softmax_into(const std::vector<Logit>& logits, std::vector<double>& result) {
    if (logits.empty()) throw std::invalid_argument("policy logits are empty");
    if (std::any_of(logits.begin(), logits.end(), [](const Logit value) {
            return !std::isfinite(value);
        })) {
        throw std::invalid_argument("policy logits must be finite");
    }
    const Logit maximum = *std::max_element(logits.begin(), logits.end());
    result.resize(logits.size());
    double total = 0.0;
    for (std::size_t index = 0; index < logits.size(); ++index) {
        result[index] = std::exp(static_cast<double>(logits[index] - maximum));
        total += result[index];
    }
    if (!std::isfinite(total) || total <= 0.0) {
        throw std::invalid_argument("policy softmax is invalid");
    }
    for (double& value : result) value /= total;
}

// The uniform words of one event, in draw order: Philox4x32-10 at counter `(0, n)` for the
// event's `n`-th word.
class AddressedEngine {
public:
    using result_type = std::uint64_t;
    explicit AddressedEngine(const std::uint64_t key) : key_(key) {}
    static constexpr result_type min() { return 0; }
    static constexpr result_type max() { return UINT64_MAX; }
    result_type operator()() { return addressed_draw(key_, 0, counter_++); }

private:
    std::uint64_t key_;
    std::uint64_t counter_{};
};

}  // namespace

void softmax(const std::vector<float>& logits, std::vector<double>& result) {
    softmax_into(logits, result);
}

void softmax(
    const std::vector<float>& logits, std::vector<double>& result, const double temperature) {
    if (logits.empty()) throw std::invalid_argument("policy logits are empty");
    if (std::any_of(logits.begin(), logits.end(), [](const float value) {
            return !std::isfinite(value);
        })) {
        throw std::invalid_argument("policy logits must be finite");
    }
    const double maximum = *std::max_element(logits.begin(), logits.end());
    result.resize(logits.size());
    double total = 0.0;
    for (std::size_t index = 0; index < logits.size(); ++index) {
        // Subtract in double before dividing: finite float logits can differ by > FLT_MAX.
        result[index] = std::exp((static_cast<double>(logits[index]) - maximum) / temperature);
        total += result[index];
    }
    for (double& value : result) value /= total;
}

void softmax(const std::vector<double>& logits, std::vector<double>& result) {
    softmax_into(logits, result);
}

std::vector<double> policy_distribution(std::vector<double> values) {
    const double total = std::accumulate(values.begin(), values.end(), 0.0);
    if (!std::isfinite(total) || total <= 0.0) {
        throw std::logic_error("search policy target is invalid");
    }
    for (double& value : values) value /= total;
    return values;
}

std::uint64_t total_visits(const InfoEntry& entry) {
    return std::accumulate(
        entry.edges.traversed().begin(), entry.edges.traversed().end(), std::uint64_t{0},
        [](const std::uint64_t total, const Edge& edge) { return total + edge.visits; });
}

namespace {

bool eligible_at(const std::vector<bool>* eligible, const std::size_t action) {
    return !eligible || (*eligible)[action];
}

std::uint64_t eligible_maximum_visits(const InfoEntry& entry, const std::vector<bool>* eligible) {
    std::uint64_t maximum = 0;
    for (std::size_t action = 0; action < entry.edges.size(); ++action) {
        if (eligible_at(eligible, action)) maximum = std::max(maximum, entry.edges[action].visits);
    }
    return maximum;
}

// Softmax over the eligible choices; every other choice gets no mass.
void eligible_softmax(std::vector<double>& values, const std::vector<bool>* eligible) {
    if (!eligible) {
        softmax(values, values);
        return;
    }
    std::vector<double> kept;
    for (std::size_t action = 0; action < values.size(); ++action) {
        if ((*eligible)[action]) kept.push_back(values[action]);
    }
    softmax(kept, kept);
    std::size_t next = 0;
    for (std::size_t action = 0; action < values.size(); ++action) {
        values[action] = (*eligible)[action] ? kept[next++] : 0.0;
    }
}

}  // namespace

void completed_q(const InfoEntry& entry, std::vector<double>& q, const std::vector<bool>* eligible) {
    std::uint64_t total = 0;
    for (std::size_t action = 0; action < entry.edges.size(); ++action) {
        if (eligible_at(eligible, action)) total += entry.edges[action].visits;
    }
    double mixed = entry.evaluator_value;
    if (total != 0) {
        double q_prior = 0.0;
        if (eligible) {
            // The eligible visited choices' priors renormalized among themselves, from their
            // logits: the prior-weighted mean survives priors that underflow in the full
            // softmax once a dominant choice leaves play.
            float greatest = -std::numeric_limits<float>::infinity();
            for (std::size_t action = 0; action < entry.edges.size(); ++action) {
                if (entry.edges[action].visits != 0 && (*eligible)[action]) {
                    greatest = std::max(greatest, (*entry.logits)[action]);
                }
            }
            double weighted = 0.0;
            double weight_total = 0.0;
            for (std::size_t action = 0; action < entry.edges.size(); ++action) {
                if (entry.edges[action].visits == 0 || !(*eligible)[action]) continue;
                const double weight = std::exp(static_cast<double>((*entry.logits)[action] - greatest));
                weighted += weight * entry.edges[action].value_total / entry.edges[action].visits;
                weight_total += weight;
            }
            q_prior = weighted / weight_total;
        } else {
            double weighted = 0.0;
            double prior_total = 0.0;
            for (std::size_t action = 0; action < entry.edges.size(); ++action) {
                if (entry.edges[action].visits == 0) continue;
                weighted += entry.priors[action]
                    * entry.edges[action].value_total / entry.edges[action].visits;
                prior_total += entry.priors[action];
            }
            if (!(prior_total > 0.0)) throw std::logic_error("visited prior mass is zero");
            q_prior = weighted / prior_total;
        }
        mixed = (entry.evaluator_value + static_cast<double>(total) * q_prior)
            / (1.0 + static_cast<double>(total));
    }
    q.assign(entry.edges.size(), mixed);
    for (std::size_t action = 0; action < entry.edges.size(); ++action) {
        if (entry.edges[action].visits != 0) {
            q[action] = entry.edges[action].value_total / entry.edges[action].visits;
        }
    }
}

void improved_policy(
    const InfoEntry& entry,
    const double improvement_scale,
    std::vector<double>& policy,
    const std::vector<bool>* eligible) {
    completed_q(entry, policy, eligible);
    const double scale =
        improvement_scale * (50.0 + static_cast<double>(eligible_maximum_visits(entry, eligible)));
    for (std::size_t action = 0; action < policy.size(); ++action) {
        policy[action] = static_cast<double>((*entry.logits)[action]) + scale * policy[action];
    }
    eligible_softmax(policy, eligible);
}

std::vector<double> visited_q(const InfoEntry& entry, const std::vector<bool>* eligible) {
    std::vector<double> q(entry.edges.size(), -std::numeric_limits<double>::infinity());
    for (std::size_t action = 0; action < q.size(); ++action) {
        if (!eligible_at(eligible, action)) continue;
        const Edge& edge = entry.edges[action];
        if (edge.visits == 0) throw std::logic_error("a CLEANUP root choice has no visit");
        q[action] = edge.value_total / static_cast<double>(edge.visits);
    }
    return q;
}

std::vector<double> cleanup_target(const InfoEntry& entry, const std::vector<bool>* eligible) {
    const double scale = 50.0 + static_cast<double>(eligible_maximum_visits(entry, eligible));
    std::vector<double> scores = visited_q(entry, eligible);
    for (std::size_t action = 0; action < scores.size(); ++action) {
        scores[action] = eligible_at(eligible, action) ? scores[action] * scale : 0.0;
    }
    eligible_softmax(scores, eligible);
    return scores;
}

std::size_t greatest_index(const std::vector<double>& values) {
    if (values.empty()) throw std::logic_error("cannot select from an empty vector");
    std::size_t best = 0;
    for (std::size_t index = 1; index < values.size(); ++index) {
        if (values[index] > values[best]) best = index;
    }
    return best;
}

std::size_t select_non_root_gumbel(
    const InfoEntry& entry, const double improvement_scale, std::vector<double>& scratch) {
    improved_policy(entry, improvement_scale, scratch);
    const double denominator = 1.0 + static_cast<double>(total_visits(entry));
    const auto score = [&](const std::size_t action) {
        return scratch[action] - static_cast<double>(entry.edges[action].visits) / denominator;
    };
    std::size_t best = 0;
    double best_score = score(0);
    for (std::size_t action = 1; action < scratch.size(); ++action) {
        const double candidate = score(action);
        if (candidate > best_score) {
            best = action;
            best_score = candidate;
        }
    }
    return best;
}

std::size_t select_puct(
    const InfoEntry& entry,
    const PuctSearchConfig& config,
    const std::vector<double>* root_priors,
    const std::vector<bool>* eligible) {
    const std::vector<double>& priors = root_priors ? *root_priors : entry.puct_priors();
    std::uint64_t total = entry.edges.selection_total();
    if (eligible) {
        for (std::size_t action = 0; action < entry.edges.size(); ++action) {
            if (!(*eligible)[action]) total -= entry.edges[action].selection_visits();
        }
    }
    const double scale = std::sqrt(1.0 + static_cast<double>(total));
    std::size_t best = 0;
    double best_score = -std::numeric_limits<double>::infinity();
    for (std::size_t action = 0; action < entry.edges.size(); ++action) {
        if (!eligible_at(eligible, action)) continue;
        const Edge& edge = entry.edges[action];
        const double q = edge.visits == 0
            ? entry.evaluator_value - config.fpu_reduction
            : edge.value_total / static_cast<double>(edge.visits);
        const double u = config.c_puct * priors[action]
            * scale
            / (1.0 + static_cast<double>(edge.selection_visits()));
        const double score = q + u;
        if (score > best_score) {
            best = action;
            best_score = score;
        }
    }
    return best;
}

std::size_t sample_model_policy(
    const InfoEntry& priors,
    const InfoEntry* model,
    const std::uint64_t draw,
    std::vector<double>& weights) {
    weights.resize(priors.priors.size());
    for (std::size_t action = 0; action < weights.size(); ++action) {
        weights[action] = kModelPolicyPriorWeight * priors.priors[action]
            + (model ? static_cast<double>(model->edges[action].visits) : 0.0);
    }
    return sample_categorical(weights, draw);
}

std::vector<double> noisy_root_priors(
    const InfoEntry& root,
    const PuctSearchConfig& config,
    const std::uint64_t decision_seed) {
    const auto& priors = root.puct_priors();
    if (!config.root_noise) return priors;
    AddressedEngine engine(derive64(decision_seed, "dirichlet"));
    std::gamma_distribution<double> gamma(config.root_noise->alpha, 1.0);
    std::vector<double> noise(root.edges.size());
    double total = 0.0;
    for (double& value : noise) {
        value = gamma(engine);
        total += value;
    }
    if (!std::isfinite(total) || total <= 0.0) {
        throw std::runtime_error("Dirichlet sampling produced invalid mass");
    }
    std::vector<double> result(priors.size());
    for (std::size_t action = 0; action < result.size(); ++action) {
        const double eta = noise[action] / total;
        result[action] = (1.0 - config.root_noise->epsilon) * priors[action]
            + config.root_noise->epsilon * eta;
    }
    return result;
}

std::vector<std::uint64_t> effective_puct_counts(
    const InfoEntry& root,
    const std::vector<std::uint64_t>& noise_counts) {
    if (noise_counts.size() != root.edges.size()) {
        throw std::logic_error("PUCT noise counts are not candidate-aligned");
    }
    std::vector<std::uint64_t> clean(root.edges.size());
    std::uint64_t raw_total = 0;
    std::uint64_t clean_total = 0;
    for (std::size_t action = 0; action < root.edges.size(); ++action) {
        if (noise_counts[action] > root.edges[action].visits) {
            throw std::logic_error("PUCT noise visits exceed aggregate visits");
        }
        raw_total += root.edges[action].visits;
        clean[action] = root.edges[action].visits - noise_counts[action];
        clean_total += clean[action];
    }
    if (!puct_clean_support_fallback(raw_total, raw_total - clean_total)) return clean;
    std::vector<std::uint64_t> raw;
    raw.reserve(root.edges.size());
    for (std::size_t i = 0; i < root.edges.size(); ++i) raw.push_back(root.edges[i].visits);
    return raw;
}

std::vector<double> normalized_counts(const std::vector<std::uint64_t>& counts) {
    const std::uint64_t total = std::accumulate(counts.begin(), counts.end(), std::uint64_t{0});
    if (total == 0) throw std::logic_error("PUCT visit total is zero");
    std::vector<double> result(counts.size());
    for (std::size_t action = 0; action < counts.size(); ++action) {
        result[action] = static_cast<double>(counts[action]) / static_cast<double>(total);
    }
    return result;
}

std::vector<double> tempered_counts(
    const std::vector<std::uint64_t>& counts,
    const double temperature) {
    std::vector<double> result(counts.size());
    if (temperature == 0.0) {
        const std::uint64_t maximum = *std::max_element(counts.begin(), counts.end());
        for (std::size_t action = 0; action < counts.size(); ++action) {
            if (counts[action] == maximum) {
                result[action] = 1.0;
                break;
            }
        }
        return result;
    }
    double maximum_log = -std::numeric_limits<double>::infinity();
    for (const std::uint64_t count : counts) {
        if (count != 0) {
            maximum_log = std::max(
                maximum_log, std::log(static_cast<double>(count)) / temperature);
        }
    }
    double total = 0.0;
    for (std::size_t action = 0; action < counts.size(); ++action) {
        if (counts[action] != 0) {
            result[action] = std::exp(
                std::log(static_cast<double>(counts[action])) / temperature - maximum_log);
            total += result[action];
        }
    }
    for (double& value : result) value /= total;
    return result;
}

std::vector<double> halving_scores(
    const InfoEntry& root,
    const std::vector<double>& z,
    const double improvement_scale,
    const std::vector<bool>* eligible) {
    std::vector<double> scores;
    completed_q(root, scores, eligible);
    const std::uint64_t maximum = eligible_maximum_visits(root, eligible);
    for (std::size_t action = 0; action < scores.size(); ++action) {
        scores[action] = eligible_at(eligible, action)
            ? z[action] + improvement_scale * (50.0 + static_cast<double>(maximum)) * scores[action]
            : -std::numeric_limits<double>::infinity();
    }
    return scores;
}

}  // namespace cppsml::internal
