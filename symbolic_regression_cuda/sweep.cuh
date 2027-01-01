// What happens to the islands before evolution and between iterations.
#pragma once

#include "islands.cuh"

namespace sr {

constexpr int SWEEP_THREADS = 256;  // per block; the kernels below use one thread per island or per member

inline unsigned sweep_blocks(size_t threads) { return unsigned((threads + SWEEP_THREADS - 1) / SWEEP_THREADS); }

__device__ __forceinline__ size_t sweep_index() { return size_t(blockIdx.x) * blockDim.x + threadIdx.x; }

// One value for all islands together, collected by finish_islands.
struct Totals {
    unsigned long long best[MAX_NODES];  // by size - 1: bits of the lowest loss, then the island that holds it
    unsigned long long members[MAX_NODES];  // by size - 1
};

__device__ __forceinline__ unsigned long long pack_best(float loss, int island) {
    return static_cast<unsigned long long>(__float_as_uint(loss)) << 32 | unsigned(island);
}
inline int unpack_island(unsigned long long best) { return int(best & 0xffffffffu); }

__global__ void prepare_islands(uint64_t seed) {
    const size_t island = sweep_index();
    if (island >= size_t(islands.count)) return;
    islands.rng[island] = Rng::stream(seed, island);
    islands.oldest[island] = 0;
    islands.search_counts[island] = islands.optimizer_counts[island] = EvalCounts{};
    for (int s = 0; s < MAX_NODES; ++s) islands.best_losses[island * MAX_NODES + s] = INFINITY;
}

__global__ void simplify_members() {
    const size_t member = sweep_index();
    if (member >= islands.first_member(islands.count)) return;
    islands.losses[member] = islands.scores[member].loss;
    if (!now.options.should_simplify) return;
    Tree tree = islands.trees[member];
    if (simplify(tree)) islands.trees[member] = tree;
}

// Runs after constant optimization: records the best members, counts sizes and picks what other islands may take.
__global__ void finish_islands(Totals* totals, Formula* top) {
    const size_t island = sweep_index();
    if (island >= size_t(islands.count)) return;
    const size_t base = islands.first_member(island);
    const int population = islands.population;

    int members[MAX_NODES] = {}, kept = 0, top_slot[TOP_N];
    float top_cost[TOP_N];
    for (int slot = 0; slot < population; ++slot) {
        const Tree& tree = islands.trees[base + slot];
        const float loss = islands.losses[base + slot];
        islands.consider(island, tree, loss, tree.size);
        ++members[tree.size - 1];

        const float cost = now.cost(loss, tree.size);
        if (kept == TOP_N && !(cost < top_cost[TOP_N - 1])) continue;
        int at = kept < TOP_N ? kept++ : TOP_N - 1;
        for (; at > 0 && cost < top_cost[at - 1]; --at) {
            top_cost[at] = top_cost[at - 1];
            top_slot[at] = top_slot[at - 1];
        }
        top_cost[at] = cost;
        top_slot[at] = slot;
    }
    for (int i = 0; i < TOP_N; ++i)
        top[island * TOP_N + i] = {islands.trees[base + top_slot[i]], islands.losses[base + top_slot[i]]};

    for (int s = 0; s < MAX_NODES; ++s) {
        if (members[s]) atomicAdd(&totals->members[s], static_cast<unsigned long long>(members[s]));
        const float loss = islands.best_losses[island * MAX_NODES + s];
        if (isfinite(loss)) atomicMin(&totals->best[s], pack_best(loss, island));
    }
}

// Knuth's method. A large mean is split because a sum of Poisson variables is a Poisson variable.
SR_HD int poisson(Rng& rng, float mean) {
    int events = 0;
    for (; mean > 0; mean -= 16.0f) {
        const float limit = ::expf(mean < 16.0f ? -mean : -16.0f);
        for (float p = rng.uniform(); p > limit; p *= rng.uniform()) ++events;
    }
    return events;
}

// migrate_into from migration.rs in symbolic_regression. Other islands send their best members first, followed by
// the hall of fame. Write each population in birth order. Unchanged members keep their order, improved members
// are born again in slot order, and migrants come last. The last migrant into a slot wins.
__global__ void migrate(const Formula* top, const Formula* front, int front_size, float fraction_replaced,
                        float fraction_replaced_hof, Tree* new_trees) {
    const int island = int(sweep_index());
    if (island >= islands.count) return;
    const size_t base = islands.first_member(island);
    const int population = islands.population, foreign = (islands.count - 1) * TOP_N;

    auto for_each_migrant = [&](Rng rng, auto&& visit) {
        int arrival = 0;
        for (int n = min(poisson(rng, population * fraction_replaced), min(population, foreign)); n > 0; --n) {
            const int slot = rng.below(population);
            int source = rng.below(foreign);
            if (source >= island * TOP_N) source += TOP_N;  // skip this island's own
            visit(slot, ++arrival, top[source]);
        }
        for (int n = min(poisson(rng, population * fraction_replaced_hof), min(population, front_size)); n > 0; --n) {
            const int slot = rng.below(population);
            visit(slot, ++arrival, front[rng.below(front_size)]);
        }
        return rng;
    };
    uint16_t* arrivals = islands.arrival + base;
    for (int slot = 0; slot < population; ++slot) arrivals[slot] = 0;
    const Rng advanced = for_each_migrant(
        islands.rng[island], [&](int slot, int arrival, const Formula&) { arrivals[slot] = uint16_t(arrival); });

    size_t to = base;
    auto write = [&](const Tree& tree, float loss) {
        TreeWords(tree).store(new_trees[to]);
        islands.scores[to++] = {loss, tree.size};
    };
    for (int k = 0; k < population; ++k) {
        const int slot = (islands.oldest[island] + k) % population;
        if (!arrivals[slot] && !islands.improved[base + slot])
            write(islands.trees[base + slot], islands.losses[base + slot]);
    }
    for (int slot = 0; slot < population; ++slot)
        if (!arrivals[slot] && islands.improved[base + slot])
            write(islands.trees[base + slot], islands.losses[base + slot]);
    for_each_migrant(islands.rng[island], [&](int slot, int arrival, const Formula& migrant) {
        if (arrivals[slot] != arrival) return;
        write(migrant.tree, migrant.loss);
        islands.consider(island, migrant.tree, migrant.loss, migrant.tree.size);
    });
    islands.rng[island] = advanced;
    islands.oldest[island] = 0;
}

}  // namespace sr
