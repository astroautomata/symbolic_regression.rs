// A whole search: the host allocates, launches one kernel after another, and reads results back between iterations.
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "evolve.cuh"
#include "sweep.cuh"

namespace sr {

// RunningSearchStatistics from adaptive_parsimony.rs in symbolic_regression.
class SizeStatistics {
public:
    SizeStatistics(int maxsize, double window) : count(maxsize, 1.0), window(window) {}

    void add(const unsigned long long (&members)[MAX_NODES]) {
        for (size_t s = 0; s < count.size(); ++s) count[s] += double(members[s]);
        move_window();
    }

    void fill(Iteration& iteration) const {
        const SearchOptions& options = iteration.options;
        for (int s = 0; s < MAX_NODES; ++s) {
            const double share = s < int(count.size()) ? count[s] / sum() : 0.0;
            iteration.frequency[s] = float(share);
            iteration.crowding[s] = options.use_frequency_in_tournament
                                        ? float(std::exp(options.adaptive_parsimony_scaling * share))
                                        : 1.0f;
        }
    }

private:
    std::vector<double> count;
    double window;

    double sum() const {
        double total = 0;
        for (double c : count) total += c;
        return total;
    }

    // Takes the same amount from every size that has more than one, until the window is met.
    void move_window() {
        double excess = sum() - window;
        for (int pass = 0; excess > 0 && pass <= 1000; ++pass) {
            int above = 0;
            double smallest = INFINITY;
            for (double c : count)
                if (c > 1) {
                    ++above;
                    smallest = std::min(smallest, c);
                }
            if (above == 0) return;
            const double amount = std::min(excess / above, smallest - 1);
            for (double& c : count)
                if (c > 1) c -= amount;
            excess -= amount * above;
            if (amount * above < 1e-6) return;
        }
    }
};

class Evolution {
public:
    Evolution(const EvolutionSettings& requested, const HostData& host)
        : settings(requested), data(upload(host)),
          sizes(settings.options.maxsize, 100000.0 / (96 * 256) * island_count() * settings.population),
          hall(MAX_NODES, Formula{{}, INFINITY}) {
        const size_t count = island_count(), members = count * settings.population, sizes_total = count * MAX_NODES;
        state.count = int(count);
        state.population = settings.population;
        allocate(state.trees, members);
        allocate(new_trees, members);
        allocate(state.scores, members);
        allocate(state.losses, members);
        allocate(state.improved, members);
        allocate(state.arrival, members);
        allocate(state.oldest, count);
        allocate(state.rng, count);
        allocate(state.events, count);
        allocate(state.search_counts, count);
        allocate(state.optimizer_counts, count);
        allocate(state.best_trees, sizes_total);
        allocate(state.best_losses, sizes_total);
        allocate(top, count * TOP_N);
        allocate(front, MAX_NODES);
        allocate(totals, 1);
        allocate(next_ticket, 1);
        allocate(segments_done, count / LANES);

        // The baseline is the loss of the formula 0, evaluated once for all islands.
        double baseline = 0;
        for (float y : host.y) baseline += double(y) * y;
        iteration = {settings.options, data.features, settings.cycles, settings.events_per_cycle(),
                     float(baseline / host.rows)};
        upload_constants();
        prepare_islands<<<sweep_blocks(count), SWEEP_THREADS>>>(settings.seed);
        const int shared = int(LossEvaluator::shared_bytes(data));
        reserve_shared_memory(evolve, shared);
        synchronize();
    }
    Evolution(const Evolution&) = delete;
    Evolution& operator=(const Evolution&) = delete;
    ~Evolution() {
        for (void* p : allocations) cudaFree(p);
        cudaFree(const_cast<float*>(data.x));
        cudaFree(const_cast<float*>(data.y));
    }

    void iterate() {
        upload_constants();
        SR_CUDA(cudaMemset(next_ticket, 0, sizeof *next_ticket));
        SR_CUDA(cudaMemset(segments_done, 0, state.count / LANES * sizeof *segments_done));
        SR_CUDA(cudaMemset(state.events, 0, state.count * sizeof *state.events));
        evolve<<<blocks, LossEvaluator::WARPS_PER_BLOCK * LANES, LossEvaluator::shared_bytes(data)>>>(
            data, first_iteration ? settings.population : 0, next_ticket, segments_done);
        synchronize();

        const size_t members = size_t(state.count) * state.population;
        simplify_members<<<sweep_blocks(members), SWEEP_THREADS>>>();
        optimize_constants(data, settings.optimizer, state.trees, state.losses, state.improved, members,
                           state.optimizer_counts, state.population, nullptr);
        synchronize();

        Totals result{};
        std::fill(result.best, result.best + MAX_NODES, ~0ull);
        SR_CUDA(cudaMemcpy(totals, &result, sizeof result, cudaMemcpyHostToDevice));
        finish_islands<<<sweep_blocks(state.count), SWEEP_THREADS>>>(totals, top);
        SR_CUDA(cudaGetLastError());
        SR_CUDA(cudaMemcpy(&result, totals, sizeof result, cudaMemcpyDeviceToHost));
        update_hall(result);

        first_iteration = false;
        sizes.add(result.members);
        upload_constants();
        const int front_size = upload_front();
        migrate<<<sweep_blocks(state.count), SWEEP_THREADS>>>(
            top, front, front_size, settings.fraction_replaced, settings.fraction_replaced_hof, new_trees);
        std::swap(state.trees, new_trees);
        synchronize();
    }

    const Islands& device_state() const { return state; }
    // The best member of every size, by size - 1. The loss is infinite where there is none.
    const std::vector<Formula>& best() const { return hall; }

private:
    static int multiprocessor_count() {
        int count;
        SR_CUDA(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, 0));
        return count;
    }

    EvolutionSettings settings;
    DeviceData data;
    const int multiprocessors = multiprocessor_count();
    const int blocks = LossEvaluator::blocks(multiprocessors);
    Islands state{};
    Iteration iteration{};
    SizeStatistics sizes;
    std::vector<Formula> hall;
    std::vector<void*> allocations;
    Tree* new_trees;
    Formula *top, *front;
    Totals* totals;
    unsigned long long* next_ticket;
    int* segments_done;
    bool first_iteration = true;

    int island_count() const {
        return settings.islands ? settings.islands : multiprocessors * LANES;
    }

    template <class T> void allocate(T*& array, size_t n) {
        SR_CUDA(cudaMalloc(&array, n * sizeof(T)));
        SR_CUDA(cudaMemset(array, 0, n * sizeof(T)));
        allocations.push_back(array);
    }

    static void synchronize() {
        SR_CUDA(cudaGetLastError());
        SR_CUDA(cudaDeviceSynchronize());
    }

    void upload_constants() {
        sizes.fill(iteration);
        SR_CUDA(cudaMemcpyToSymbol(now, &iteration, sizeof iteration));
        SR_CUDA(cudaMemcpyToSymbol(islands, &state, sizeof state));
    }

    void update_hall(const Totals& result) {
        for (int s = 0; s < MAX_NODES; ++s) {
            if (result.best[s] == ~0ull) continue;
            const size_t i = size_t(unpack_island(result.best[s])) * MAX_NODES + s;
            SR_CUDA(cudaMemcpy(&hall[s].tree, state.best_trees + i, sizeof(Tree), cudaMemcpyDeviceToHost));
            SR_CUDA(cudaMemcpy(&hall[s].loss, state.best_losses + i, sizeof(float), cudaMemcpyDeviceToHost));
        }
    }

    // The members of the hall of fame that beat every smaller one. Returns how many there are.
    int upload_front() {
        std::vector<Formula> dominating;
        for (const Formula& m : hall)
            if (std::isfinite(m.loss) && (dominating.empty() || m.loss < dominating.back().loss))
                dominating.push_back(m);
        SR_CUDA(cudaMemcpy(front, dominating.data(), dominating.size() * sizeof(Formula), cudaMemcpyHostToDevice));
        return int(dominating.size());
    }
};

}  // namespace sr
