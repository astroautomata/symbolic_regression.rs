// Initial populations and regularized evolution: a whole iteration of every island in one kernel launch.
//
// Few warps fit on a multiprocessor alongside the evaluator, and L1 holds only a few stack words per lane.
// Keeping a value live across evaluate() can cost a memory stall for every tree. A separate call to advance()
// lets each lane load its island state in one go and batch reads from device memory.
#pragma once

#include <new>

#include "loss.cuh"
#include "islands.cuh"

namespace sr {

constexpr int CYCLES_PER_SEGMENT = 10;

struct Tournament {
    int slot[TOURNAMENT_N];
    Score score[TOURNAMENT_N];
};

struct Parent {
    int slot = 0;
    Score score{};
};

// One lane's island while it evolves.
struct EvolvingIsland {
    // What becomes of the child that is being scored.
    enum Fate : int { NO_CHILD, MAY_JOIN, JOINS, JOINS_BEFORE_SIBLING };

    Rng rng;
    EvalCounts counts;
    int id, oldest;
    int unborn;          // initial members still to create
    int events;          // completed in this iteration
    int last_event;      // where this segment ends
    int unrecorded = 0;  // members added since the last record_best
    Fate fate = NO_CHILD;
    Score parent{};      // of a child that MAY_JOIN

    __device__ EvolvingIsland(int id, int unborn, int cycles)
        : rng(islands.rng[id]), counts(islands.search_counts[id]), id(id), oldest(islands.oldest[id]), unborn(unborn),
          events(islands.events[id]),
          last_event(min(events / now.events_per_cycle + cycles, now.cycles) * now.events_per_cycle) {}

    __device__ void save() const {
        islands.rng[id] = rng;
        islands.search_counts[id] = counts;
        islands.events[id] = events;
        islands.oldest[id] = oldest;
    }

    // Split best_of_sample from selection.rs so both tournaments of a crossover wait for memory together.
    __device__ void draw(Tournament& tournament) {
#pragma unroll
        for (int i = 0; i < TOURNAMENT_N; ++i) {
            bool repeated;
            do {
                tournament.slot[i] = rng.below(islands.population);
                repeated = false;
#pragma unroll
                for (int j = 0; j < i; ++j) repeated |= tournament.slot[j] == tournament.slot[i];
            } while (repeated);
        }
        const Score* scores = islands.scores + islands.first_member(id);
#pragma unroll
        for (int i = 0; i < TOURNAMENT_N; ++i) tournament.score[i] = scores[tournament.slot[i]];
    }
    __device__ Parent winner(const Tournament& tournament) {
        const int place = tournament_place(rng, now.options, TOURNAMENT_N);
        float cost[TOURNAMENT_N];
#pragma unroll
        for (int i = 0; i < TOURNAMENT_N; ++i) cost[i] = tournament.score[i].tournament_cost();
        Parent best;
#pragma unroll
        for (int i = 0; i < TOURNAMENT_N; ++i) {
            int ahead = 0;  // equal costs rank in the order they were drawn
#pragma unroll
            for (int j = 0; j < TOURNAMENT_N; ++j) ahead += cost[j] < cost[i] || (cost[j] == cost[i] && j < i);
            if (ahead == place) best = {tournament.slot[i], tournament.score[i]};
        }
        return best;
    }

    __device__ void replace_oldest(const Tree& child, float loss) {
        const size_t member = islands.first_member(id) + oldest;
        TreeWords(child).store(islands.trees[member]);
        islands.scores[member] = {loss, child.size};
        if (++oldest == islands.population) oldest = 0;
        ++unrecorded;
    }

    // Looks for new best members among those added since the last call. Must be called before they are replaced.
    __device__ void record_best() {
        const size_t base = islands.first_member(id);
        for (; unrecorded > 0; --unrecorded) {
            const size_t member = base + (oldest >= unrecorded ? oldest : oldest + islands.population) - unrecorded;
            const Score score = islands.scores[member];
            islands.consider(id, islands.trees[member], score.loss, score.size);
        }
    }

    // Counts the child that was scored and decides whether it replaces the oldest member.
    __device__ void settle(const Tree& child, float loss) {
        if (fate == NO_CHILD) return;
        ++counts.evals;
        counts.nodes += child.size;
        if (fate == MAY_JOIN) {
            const float temperature = now.temperature((events - 1) / now.events_per_cycle);
            if (!accept_mutation(rng, now.options, now.cost(parent.loss, parent.size), now.cost(loss, child.size),
                                 parent.size, child.size, temperature, now.frequency))
                return;
        }
        replace_oldest(child, loss);
    }

    // Runs the next event up to the scoring of its children.
    __device__ void next_event(Tree& child, Tree& sibling) {
        const Tree* trees = islands.trees + islands.first_member(id);
        const float temperature = now.temperature(events++ / now.events_per_cycle);
        const bool crosses = !(rng.uniform() > now.options.crossover_probability);
        Tournament first, second;
        draw(first);
        if (crosses) draw(second);
        const Parent mother = winner(first), father = crosses ? winner(second) : mother;
        const Proposal proposal = propose(rng, now.options, now.features, crosses, trees[mother.slot],
                                          trees[father.slot], temperature, child, sibling);
        parent = mother.score;
        if (proposal == Proposal::KeepLoss) replace_oldest(child, parent.loss);
        fate = proposal != Proposal::Evaluate ? NO_CHILD : crosses ? JOINS_BEFORE_SIBLING : MAY_JOIN;
    }
};

// Settles the child scored in the last round and brings the next one. The second child of a crossover waits for a round
// of its own. An event that needs no score leaves the island without a child. Returns false at the end of the segment.
__device__ __noinline__ bool advance(EvolvingIsland& saved, Tree (&children)[2], int& turn, float loss, bool records) {
    EvolvingIsland island = saved;
    island.settle(children[turn], loss);
    if (records) island.record_best();
    bool active = true;
    if (island.fate == EvolvingIsland::JOINS_BEFORE_SIBLING) {
        turn = 1;
        island.fate = EvolvingIsland::JOINS;
    } else {
        turn = 0;
        island.fate = EvolvingIsland::NO_CHILD;
        if (island.unborn > 0) {
            --island.unborn;
            new (&children[0]) Tree(initial_tree(island.rng, now.options, now.features));  // without a temporary copy
            island.fate = EvolvingIsland::JOINS;
        } else if (island.events < island.last_event) {
            island.next_event(children[0], children[1]);
        } else {
            island.record_best();
            active = false;
        }
    }
    saved = island;
    return active;
}

// The islands evolve in groups of 32, one per lane. All that the lanes do together is score: in every round, each lane
// brings the next tree its island needs scored, if any.
//
// Warps take a few cycles at a time from a queue to stay busy until the end. Every group gets segment s before
// any gets segment s + 1. A warp waits until the group's previous segment is done. There are at most as many
// active warps as groups, so that segment was assigned a full pass of the queue earlier and is usually long done.
__global__ void __launch_bounds__(LossEvaluator::WARPS_PER_BLOCK * LANES)
evolve(DeviceData data, int initial_members, unsigned long long* next_ticket, int* segments_done) {
    extern __shared__ char shared[];
    LossEvaluator evaluator;
    evaluator.begin(data, shared);
    const int lane = threadIdx.x % LANES, groups = islands.count / LANES;
    const unsigned long long segments = (now.cycles + CYCLES_PER_SEGMENT - 1) / CYCLES_PER_SEGMENT;
    if (int(blockIdx.x + gridDim.x * (threadIdx.x / LANES)) >= groups) return;  // spreads a small search over the GPU
    for (;;) {
        unsigned long long ticket = 0;
        if (lane == 0) ticket = atomicAdd(next_ticket, 1ull);
        ticket = __shfl_sync(~0u, ticket, 0);
        if (ticket >= segments * groups) return;
        const int group = ticket % groups, segment = ticket / groups;
        // Only lane 0 touches the group's counter. The barriers pass what it acquires on to the other lanes, and what
        // they wrote to it before it releases, so the order of barrier and fence matters.
        if (lane == 0)
            while (atomicAdd(&segments_done[group], 0) != segment) {}
        __threadfence();
        __syncwarp();

        EvolvingIsland island(group * LANES + lane, segment == 0 ? initial_members : 0, CYCLES_PER_SEGMENT);
        Tree children[2] = {};
        int turn = 0;
        float loss = INFINITY;
        for (int round = 1;; ++round) {
            // Every member that joins was proposed in a round of its own, so none is replaced before it is recorded.
            const bool records = round % min(64, islands.population) == 0;
            if (!__any_sync(~0u, advance(island, children, turn, loss, records))) break;
            loss = evaluator.evaluate(island.fate != EvolvingIsland::NO_CHILD, children[turn]);
        }
        island.save();

        __syncwarp();
        __threadfence();
        if (lane == 0) atomicAdd(&segments_done[group], 1);
    }
}

}  // namespace sr
