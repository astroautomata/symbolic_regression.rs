// The state of a search in device memory.
#pragma once

#include "adam.cuh"
#include "mutate.cuh"

namespace sr {

constexpr int LANES = 32;
constexpr int TOURNAMENT_N = 4;  // fixed so a tournament stays in registers
constexpr int TOP_N = 12;  // the best members each island offers to the others after an iteration

struct EvolutionSettings {
    SearchOptions options;
    OptimizerSettings optimizer;
    int islands = 0;  // a multiple of LANES; 0 gives each multiprocessor one warp of islands
    int population = 256, cycles = 5;
    uint64_t seed = 0;
    float fraction_replaced = 0.00036f;     // of a population, by the best members of other islands
    float fraction_replaced_hof = 0.0614f;  // of a population, by the hall of fame

    int events_per_cycle() const { return (population + TOURNAMENT_N - 1) / TOURNAMENT_N; }
};

// What every island can read and no island changes during an iteration.
struct Iteration {
    SearchOptions options;
    int features = 0, cycles = 0, events_per_cycle = 0;
    float baseline_loss = 0;          // of predicting zero
    float frequency[MAX_NODES] = {};  // share of all recent members, by size - 1
    float crowding[MAX_NODES] = {};   // factor on the cost in tournaments, by size - 1

    SR_HD float temperature(int cycle) const {
        return options.annealing && cycles > 1 ? 1.0f - float(cycle) / float(cycles - 1) : 1.0f;
    }
    SR_HD float cost(float loss, int size) const { return loss_to_cost(options, loss, size, baseline_loss); }
};
__constant__ Iteration now;

// A tree in registers. Copying a Tree by assignment moves `node` byte by byte, and every byte waits for memory.
class TreeWords {
public:
    __device__ __forceinline__ explicit TreeWords(const Tree& tree) {
#pragma unroll
        for (int i = 0; i < COUNT; ++i) word[i] = reinterpret_cast<const uint32_t*>(&tree)[i];
    }
    __device__ __forceinline__ void store(Tree& tree) const {
#pragma unroll
        for (int i = 0; i < COUNT; ++i) reinterpret_cast<uint32_t*>(&tree)[i] = word[i];
    }

private:
    static constexpr int COUNT = sizeof(Tree) / sizeof(uint32_t);
    uint32_t word[COUNT];
};

struct alignas(8) Score {
    float loss;
    int size;  // of the member's tree

    // The adjusted cost in selection.rs in symbolic_regression.
    __device__ float tournament_cost() const { return now.cost(loss, size) * now.crowding[size - 1]; }
};

// Per-member arrays hold island * population + slot, per-size arrays island * MAX_NODES + size - 1.
struct Islands {
    int count, population;
    // Every iteration starts with the members in order of birth. Births only increase while an island evolves, so its
    // slots are then a ring: the oldest member is replaced, and the next slot holds the oldest one.
    Tree* trees;
    Score* scores;
    int* oldest;
    Rng* rng;
    int* events;  // completed in this iteration
    EvalCounts *search_counts, *optimizer_counts;
    // The best member of every size that was ever in the island. The loss is infinite where there is none.
    Tree* best_trees;
    float* best_losses;
    // Only between two evolutions, when `scores` is out of date.
    float* losses;
    unsigned char* improved;  // by constant optimization
    uint16_t* arrival;        // number of the migrant that takes the slot, or 0

    __device__ size_t first_member(int island) const { return size_t(island) * population; }

    __device__ void consider(int island, const Tree& tree, float loss, int size) const {
        const size_t i = size_t(island) * MAX_NODES + size - 1;
        if (loss < best_losses[i]) {
            best_losses[i] = loss;
            TreeWords(tree).store(best_trees[i]);
        }
    }
};
__constant__ Islands islands;

}  // namespace sr
