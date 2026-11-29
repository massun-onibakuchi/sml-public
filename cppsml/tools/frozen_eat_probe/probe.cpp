#include "decision_internal.hpp"
#include "game_internal.hpp"
#include "cppsml/actor/actor.hpp"
#include "cppsml/episode/fixed_state.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace py = pybind11;
using namespace cppsml;
namespace {
class Probe {
public:
    Probe(const std::string& catalog, const std::string& graph, const std::string& law,
          const std::string& identity, const std::string& ort, unsigned threads)
        : catalog_(Catalog::load(catalog)), actor_(open_actor(
            {EatOnnxActorFiles{graph, policy_law_named(law)}, identity}, catalog_, {ort, threads})) {}

    py::tuple run(py::capsule stream, py::array_t<uint64_t, py::array::c_style> ids,
                  uint32_t budget, uint64_t root, uint16_t concurrent) {
        auto* input = PyCapsule_GetPointer(stream.ptr(), "arrow_array_stream");
        if (!input) throw py::error_already_set();
        if (ids.ndim() != 1 || ids.size() == 0) throw std::invalid_argument("nonempty coordinate vector required");
        arrow_internal::DecisionBatches batches(input);
        std::vector<EpisodeStart> starts;
        starts.reserve(ids.size());
        while (batches.next()) for (size_t j=0; j<batches.rows(); ++j) {
            auto d = batches.decision(j, 160, catalog_, "frozen EAT probe");
            if (d.phase != DecisionPhase::Main || starts.size() >= static_cast<size_t>(ids.size()))
                throw std::runtime_error("MAIN decisions and coordinates required");
            // The canonical fixed-state driver takes complete starts and projects them
            // back to the actor before search. No completion may alter the observation.
            const auto other = next_seat(d.state, d.state.current_player);
            if (!knows_own_reserves(d.state, other)) {
                auto original = d.state;
                internal::fill_concealed(d.state, other, catalog_);
                if (observe(d.state, d.state.current_player) != original)
                    throw std::logic_error("incompatible reserve completion");
            }
            starts.push_back({ids.data()[starts.size()], std::move(d.state)});
        }
        if (starts.size() != static_cast<size_t>(ids.size())) throw std::runtime_error("missing decisions");
        PuctSearchConfig config{};
        config.simulation_budget = config.model_simulations = budget;
        config.c_puct = 0.75;
        config.proof = SearchProofConfig{4, 100000, 0};
        config.cleanup = PuctCleanupAllocation{budget, 0};
        const auto begin = std::chrono::steady_clock::now();
        auto records = search_fixed_states(starts, catalog_, 160, config, *actor_.evaluator, root, concurrent);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
        py::array_t<double> output({ids.size(), py::ssize_t(9)});
        auto v = output.mutable_unchecked<2>();
        for (size_t i=0; i<records.size(); ++i) {
            const auto& r = records[i].base;
            const auto& n = r.visit_counts;
            const auto action = std::find(r.candidate_keys.begin(), r.candidate_keys.end(), r.decision.selected_action_key);
            if (action == r.candidate_keys.end() || n.size()<2) throw std::runtime_error("bad choice alignment");
            const auto a = static_cast<size_t>(action-r.candidate_keys.begin());
            const auto leader = static_cast<size_t>(std::max_element(n.begin(), n.end())-n.begin());
            size_t b = leader==0 ? 1 : 0;
            for (size_t k=0; k<n.size(); ++k) if (k!=leader && n[k]>n[b]) b=k;
            v(i,0)=a;
            v(i,1)=std::max_element(r.root_priors.begin(),r.root_priors.end())-r.root_priors.begin();
            v(i,2)=r.root_value; v(i,3)=records[i].root_evaluator_value;
            v(i,4)=n[b] && n[leader] ? std::abs(r.mean_action_values[leader].value()-r.mean_action_values[b].value()) : std::numeric_limits<double>::infinity();
            v(i,5)=r.completed_simulations; v(i,6)=r.model_simulations;
            v(i,7)=n[leader]; v(i,8)=n[b];
        }
        return py::make_tuple(seconds,output);
    }
private:
    Catalog catalog_;
    OpenedActor actor_;
};
}
PYBIND11_MODULE(_frozen_eat_probe, m) {
    py::class_<Probe>(m,"Probe").def(py::init<const std::string&,const std::string&,const std::string&,const std::string&,const std::string&,unsigned>()).def("run",&Probe::run);
}
