// Checks evolution against a direct implementation of the search on the host.
//
// The reference follows symbolic_regression: birth dates, a search for the oldest member, tournaments by
// sorting, and a hall of fame that looks at the whole population after every cycle. It asks the device for the results
// of the functions both sides share (proposals, scores, acceptance, constant optimization), because the last bits of
// exp, log and cos differ between host and device and would soon send the two searches down different paths. The
// comparison is exact. Losses and the number of optimizer passes are also checked against the host's own arithmetic.
#include "evolution.cuh"
#include "testing.h"
using namespace sr;

namespace {

enum class Task : uint8_t { None, Birth, Place, Mutation, Crossover, Simplification };

struct Request {
    Task task = Task::None;
    Rng rng{};
    float temperature = 0;
    Formula parent[2]{};
};

struct Reply {
    Rng rng;
    int place;
    bool accepted;
    int scored;  // children that were evaluated
    Formula child[2];
};

// Real calls keep the compiler from building all of them into one function.
namespace calls {
__device__ __noinline__ void initial(Rng& rng, Tree& child) { child = initial_tree(rng, now.options, now.features); }
__device__ __noinline__ Proposal mutation(Rng& rng, const Tree& parent, float temperature, Tree& child) {
    return propose(rng, now.options, now.features, false, parent, parent, temperature, child, child);
}
__device__ __noinline__ bool crossover(Rng& rng, const Tree& mother, const Tree& father, Tree& child, Tree& sibling) {
    return propose(rng, now.options, 1, true, mother, father, 0.0f, child, sibling) != Proposal::Failed;
}
}  // namespace calls

__global__ void __launch_bounds__(LossEvaluator::WARPS_PER_BLOCK * LANES)
serve(DeviceData data, const Request* requests, Reply* replies, int count) {
    extern __shared__ char shared[];
    LossEvaluator evaluator;
    evaluator.begin(data, shared);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i / LANES >= count / LANES) return;
    Request request = requests[i];
    const Formula &a = request.parent[0], &b = request.parent[1];
    Reply reply{};
    Proposal proposal = Proposal::Failed;
    if (request.task == Task::Birth) {
        calls::initial(request.rng, reply.child[0].tree);
        reply.scored = 1;
    } else if (request.task == Task::Place) {
        reply.place = tournament_place(request.rng, now.options, TOURNAMENT_N);
    } else if (request.task == Task::Mutation) {
        proposal = calls::mutation(request.rng, a.tree, request.temperature, reply.child[0].tree);
        reply.scored = proposal == Proposal::Evaluate;
    } else if (request.task == Task::Crossover) {
        if (calls::crossover(request.rng, a.tree, b.tree, reply.child[0].tree, reply.child[1].tree))
            reply.scored = 2;
    } else if (request.task == Task::Simplification) {
        reply.child[0] = a;
        simplify(reply.child[0].tree);
    }
    for (int c = 0; c < 2; ++c) {
        const float loss = evaluator.evaluate(c < reply.scored, reply.child[c].tree);
        if (c < reply.scored) reply.child[c].loss = loss;
    }
    reply.accepted = reply.scored > 0;
    if (proposal == Proposal::KeepLoss) {
        reply.child[0].loss = a.loss;
        reply.accepted = true;
    } else if (proposal == Proposal::Evaluate) {
        const int old_size = a.tree.size, new_size = reply.child[0].tree.size;
        reply.accepted =
            accept_mutation(request.rng, now.options, now.cost(a.loss, old_size),
                            now.cost(reply.child[0].loss, new_size), old_size, new_size, request.temperature,
                            now.frequency);
    }
    reply.rng = request.rng;
    replies[i] = reply;
}

constexpr int UNDECIDED = -1;
// Nudging changed one disputed count in 16,657 optimized trees. Allow about three times that rate.
constexpr double MAX_UNDECIDED = 0.00019;

struct DatedMember {
    Formula member;
    long long birth;
};

struct ReferenceIsland {
    std::vector<DatedMember> members;
    Rng rng;
    long long births = 0;
    EvalCounts search_counts{}, optimizer_counts{};
    std::vector<Formula> best = std::vector<Formula>(MAX_NODES, Formula{{}, INFINITY});

    int oldest() const {
        return int(std::min_element(members.begin(), members.end(),
                                    [](auto& a, auto& b) { return a.birth < b.birth; }) - members.begin());
    }
    void replace_oldest(const Formula& child) { members[oldest()] = {child, births++}; }
    void consider(const Formula& m) {
        Formula& best_of_size = best[m.tree.size - 1];
        if (m.loss < best_of_size.loss) best_of_size = m;
    }
    void consider_all() {
        for (const DatedMember& m : members) consider(m.member);
    }
    void count(const Reply& reply) {
        for (int c = 0; c < reply.scored; ++c) {
            ++search_counts.evals;
            search_counts.nodes += reply.child[c].tree.size;
        }
    }
};

class ReferenceSearch {
public:
    std::vector<ReferenceIsland> islands;
    long long optimized_trees = 0, undecided_trees = 0, wrong_passes = 0;

    ReferenceSearch(const EvolutionSettings& s, const HostData& host)
        : islands(s.islands), settings(s), host(host), data(upload(host)),
          sizes(s.options.maxsize, 100000.0 * s.islands * s.population / (96 * 256)) {
        double baseline = 0;
        for (float y : host.y) baseline += double(y) * y;
        iteration = {s.options, data.features, s.cycles, s.events_per_cycle(), float(baseline / host.rows)};
        sizes.fill(iteration);
        for (int i = 0; i < s.islands; ++i) islands[i].rng = Rng::stream(s.seed, i);
        for (int m = 0; m < s.population; ++m) {
            const auto replies = ask([](int) { return Request{Task::Birth}; });
            for (int i = 0; i < s.islands; ++i) {
                islands[i].members.push_back({replies[i].child[0], islands[i].births++});
                islands[i].count(replies[i]);
            }
        }
        for (ReferenceIsland& island : islands) island.consider_all();
    }

    void iterate() {
        for (int cycle = 0; cycle < settings.cycles; ++cycle) {
            for (int event = 0; event < settings.events_per_cycle(); ++event) run_event(iteration.temperature(cycle));
            for (ReferenceIsland& island : islands) island.consider_all();
        }
        sweep();
        unsigned long long members[MAX_NODES] = {};
        for (ReferenceIsland& island : islands) {
            island.consider_all();
            for (const DatedMember& m : island.members) ++members[m.member.tree.size - 1];
        }
        sizes.add(members);
        sizes.fill(iteration);
        migrate();
    }

    std::vector<Formula> best() const {
        std::vector<Formula> hall(MAX_NODES, Formula{{}, INFINITY});
        for (const ReferenceIsland& island : islands)
            for (int s = 0; s < MAX_NODES; ++s)
                if (island.best[s].loss < hall[s].loss) hall[s] = island.best[s];
        return hall;
    }

private:
    EvolutionSettings settings;
    const HostData& host;
    DeviceData data;
    SizeStatistics sizes;
    Iteration iteration;

    // One request per island, answered on the device. Advances the random stream of every island that asked.
    template <class F> std::vector<Reply> ask(F&& request_of) {
        std::vector<Request> requests(islands.size());
        for (size_t i = 0; i < islands.size(); ++i) {
            requests[i] = request_of(int(i));
            requests[i].rng = islands[i].rng;
        }
        Request* device_requests;
        Reply* device_replies;
        SR_CUDA(cudaMalloc(&device_requests, requests.size() * sizeof(Request)));
        SR_CUDA(cudaMalloc(&device_replies, requests.size() * sizeof(Reply)));
        SR_CUDA(cudaMemset(device_replies, 0, requests.size() * sizeof(Reply)));  // the padding in it, too
        SR_CUDA(cudaMemcpy(device_requests, requests.data(), requests.size() * sizeof(Request),
                           cudaMemcpyHostToDevice));
        const int threads = LossEvaluator::WARPS_PER_BLOCK * LANES, shared = int(LossEvaluator::shared_bytes(data));
        SR_CUDA(cudaMemcpyToSymbol(now, &iteration, sizeof iteration));
        reserve_shared_memory(serve, shared);
        serve<<<(requests.size() + threads - 1) / threads, threads, shared>>>(data, device_requests, device_replies,
                                                                              int(requests.size()));
        SR_CUDA(cudaGetLastError());
        const std::vector<Reply> replies = download(device_replies, requests.size());
        SR_CUDA(cudaFree(device_requests));
        SR_CUDA(cudaFree(device_replies));
        for (size_t i = 0; i < islands.size(); ++i) islands[i].rng = replies[i].rng;
        return replies;
    }

    float cost(const Formula& m) const { return iteration.cost(m.loss, m.tree.size); }

    // The slots that enter a tournament, best first.
    std::vector<int> draw(int island) {
        std::vector<int> drawn;
        while (int(drawn.size()) < TOURNAMENT_N) {
            const int slot = islands[island].rng.below(settings.population);
            if (std::find(drawn.begin(), drawn.end(), slot) == drawn.end()) drawn.push_back(slot);
        }
        auto adjusted = [&](int slot) {
            const Formula& m = islands[island].members[slot].member;
            return cost(m) * iteration.crowding[m.tree.size - 1];
        };
        std::stable_sort(drawn.begin(), drawn.end(), [&](int a, int b) { return adjusted(a) < adjusted(b); });
        return drawn;
    }

    Formula winner(int island, const std::vector<int>& ranking, int place) const {
        return ranking.empty() ? Formula{} : islands[island].members[ranking[place]].member;
    }

    void run_event(float temperature) {
        std::vector<bool> crosses(islands.size());
        std::vector<std::vector<int>> first(islands.size()), second(islands.size());
        for (size_t i = 0; i < islands.size(); ++i) {
            crosses[i] = !(islands[i].rng.uniform() > settings.options.crossover_probability);
            first[i] = draw(int(i));
            if (crosses[i]) second[i] = draw(int(i));
        }
        const auto first_place = ask([&](int) { return Request{Task::Place}; });
        const auto second_place = ask([&](int i) { return Request{crosses[i] ? Task::Place : Task::None}; });
        const auto replies = ask([&](int i) {
            Request request{crosses[i] ? Task::Crossover : Task::Mutation, {}, temperature};
            request.parent[0] = winner(i, first[i], first_place[i].place);
            request.parent[1] = winner(i, second[i], second_place[i].place);
            return request;
        });
        for (size_t i = 0; i < islands.size(); ++i) {
            islands[i].count(replies[i]);
            if (!replies[i].accepted) continue;
            islands[i].replace_oldest(replies[i].child[0]);
            if (crosses[i]) islands[i].replace_oldest(replies[i].child[1]);
        }
    }

    void sweep() {
        const size_t count = islands.size() * settings.population;
        std::vector<Tree> trees;
        std::vector<float> losses;
        trees.reserve(count);
        losses.reserve(count);
        for (int slot = 0; slot < settings.population; ++slot) {
            if (!settings.options.should_simplify) break;
            const auto replies = ask([&](int i) {
                Request request{Task::Simplification};
                request.parent[0] = islands[i].members[slot].member;
                return request;
            });
            for (size_t i = 0; i < islands.size(); ++i) islands[i].members[slot].member = replies[i].child[0];
        }
        for (const ReferenceIsland& island : islands)
            for (const DatedMember& m : island.members) {
                trees.push_back(m.member.tree);
                losses.push_back(m.member.loss);
            }
        const auto result = optimize_on_device<EvalCounts>(data, settings.optimizer, trees, losses);
        const auto& counts = result.counts;
        const auto passes = optimizer_passes_of(trees, counts);
        size_t next = 0;
        for (ReferenceIsland& island : islands)
            for (DatedMember& m : island.members) {
                m.member = {result.trees[next], result.losses[next]};
                const unsigned long long evals = passes[next] == UNDECIDED ? counts[next].evals : passes[next];
                if (counts[next].evals != evals && wrong_passes++ < 5)
                    printf("  optimizer passes device %llu host %llu  %s\n", counts[next].evals, evals,
                           to_infix(trees[next]).c_str());
                island.optimizer_counts.evals += evals;
                island.optimizer_counts.nodes += evals * trees[next].size;
                optimized_trees += passes[next] != 0;
                undecided_trees += passes[next] == UNDECIDED;
                if (result.improved[next++]) m.birth = island.births++;
            }
    }

    std::vector<int> optimizer_passes_of(const std::vector<Tree>& trees, const std::vector<EvalCounts>& device) const {
        std::vector<int> passes(trees.size());
        on_all_cores(trees.size(), [&](size_t i) {
            const auto single = host_adam<float>(trees[i], host, settings.optimizer);
            passes[i] = single.passes;
            if (unsigned(single.passes) != device[i].evals && !decided_adam(trees[i], host, settings.optimizer, single))
                passes[i] = UNDECIDED;
        });
        return passes;
    }

    void migrate() {
        std::vector<std::vector<Formula>> top(islands.size());
        for (size_t i = 0; i < islands.size(); ++i) {
            for (const DatedMember& m : islands[i].members) top[i].push_back(m.member);
            std::stable_sort(top[i].begin(), top[i].end(), [&](auto& a, auto& b) { return cost(a) < cost(b); });
            top[i].resize(TOP_N);
        }
        std::vector<Formula> front;
        for (const Formula& m : best())
            if (m.loss < (front.empty() ? INFINITY : front.back().loss)) front.push_back(m);
        for (size_t i = 0; i < islands.size(); ++i) {
            std::vector<Formula> candidates;
            for (size_t j = 0; j < islands.size(); ++j)
                if (j != i) candidates.insert(candidates.end(), top[j].begin(), top[j].end());
            migrate_into(islands[i], candidates, settings.fraction_replaced);
            migrate_into(islands[i], front, settings.fraction_replaced_hof);
            islands[i].consider_all();
            // Slots matter only for the order in which improved members are born again. Renumber them by age.
            std::sort(islands[i].members.begin(), islands[i].members.end(),
                      [](auto& a, auto& b) { return a.birth < b.birth; });
        }
    }

    void migrate_into(ReferenceIsland& island, const std::vector<Formula>& migrants, float fraction) {
        const int population = settings.population;
        const int replaced = std::min({poisson(island.rng, population * fraction), population, int(migrants.size())});
        for (int n = 0; n < replaced; ++n) {
            const int slot = island.rng.below(population);
            island.members[slot] = {migrants[island.rng.below(int(migrants.size()))], island.births++};
        }
    }
};

inline bool same_tree(const Tree& a, const Tree& b) {
    return a.size == b.size && a.n_constants == b.n_constants && std::equal(a.node, a.node + a.size, b.node) &&
           std::equal(a.constant, a.constant + a.n_constants, b.constant);
}

struct Tally {
    long long members = 0, wrong_members = 0, wrong_counts = 0, wrong_best = 0;
    long long checked_losses = 0, undecided_losses = 0, wrong_losses = 0, wrong_validity = 0;

    bool passed() const {
        // The largest undecided share in either vocabulary was 37 of 3020 losses (1.23%) in one iteration.
        return wrong_members + wrong_counts + wrong_best + wrong_validity + wrong_losses == 0 &&
               undecided_losses <= 0.037 * (checked_losses + undecided_losses);
    }
};

inline void check_losses(const std::vector<Formula>& members, const HostData& host, Tally& tally) {
    std::vector<LossReference> refs(members.size());
    on_all_cores(members.size(), [&](size_t i) { refs[i] = reference_loss(members[i].tree, host, 1e-5); });
    for (size_t i = 0; i < members.size(); ++i) {
        const auto& ref = refs[i];
        if (!ref.decided) {
            ++tally.undecided_losses;
            continue;
        }
        ++tally.checked_losses;
        const float loss = members[i].loss;
        if (ref.valid != std::isfinite(loss)) ++tally.wrong_validity;
        else if (ref.valid) tally.wrong_losses += !losses_agree(loss, ref.loss, 1e-4);
    }
}

inline bool same_counts(const EvalCounts& a, const EvalCounts& b) { return a.evals == b.evals && a.nodes == b.nodes; }

inline Tally compare(const Evolution& search, const ReferenceSearch& reference, const HostData& host) {
    const Islands& islands = search.device_state();
    const size_t count = size_t(islands.count) * islands.population;
    const auto trees = download(islands.trees, count);
    const auto scores = download(islands.scores, count);
    const auto search_counts = download(islands.search_counts, islands.count);
    const auto optimizer_counts = download(islands.optimizer_counts, islands.count);
    const auto best = download(islands.best_losses, size_t(islands.count) * MAX_NODES);
    const auto best_trees = download(islands.best_trees, size_t(islands.count) * MAX_NODES);
    Tally tally;
    std::vector<Formula> members;
    for (int i = 0; i < islands.count; ++i) {
        const ReferenceIsland& expected = reference.islands[i];
        const size_t base = size_t(i) * islands.population;
        for (int slot = 0; slot < islands.population; ++slot) {  // both are in order of birth now
            const Tree& tree = trees[base + slot];
            const Score& score = scores[base + slot];
            const Formula& m = expected.members[slot].member;
            ++tally.members;
            tally.wrong_members += !same_tree(tree, m.tree) || score.loss != m.loss || score.size != m.tree.size;
            if (slot % 8 == 0) members.push_back({tree, score.loss});
        }
        tally.wrong_counts += !same_counts(search_counts[i], expected.search_counts) ||
                              !same_counts(optimizer_counts[i], expected.optimizer_counts);
        for (int s = 0; s < MAX_NODES; ++s) {
            const size_t b = size_t(i) * MAX_NODES + s;
            tally.wrong_best += best[b] != expected.best[s].loss ||
                                (std::isfinite(best[b]) && best_trees[b].size != s + 1);
            if (std::isfinite(best[b])) members.push_back({best_trees[b], best[b]});
        }
    }
    check_losses(members, host, tally);
    const std::vector<Formula> hall = reference.best();
    for (int s = 0; s < MAX_NODES; ++s) tally.wrong_best += search.best()[s].loss != hall[s].loss;
    return tally;
}

bool self_test(const HostData& host, const EvolutionSettings& settings) {
    Evolution search(settings, host);
    ReferenceSearch reference(settings, host);
    bool passed = true;
    const int expected = settings.cycles * settings.events_per_cycle();
    for (int i = 1; i <= 6; ++i) {  // the window of the size statistics is full after four
        search.iterate();
        reference.iterate();
        const Tally t = compare(search, reference, host);
        const Islands& state = search.device_state();
        const auto events = download(state.events, state.count);
        const int completed = int(std::count(events.begin(), events.end(), expected));
        printf("self-test population %d iteration %d: %lld members, %lld differ; islands with wrong counters %lld; "
               "wrong best members %lld; %lld losses checked on the host, %lld wrong, %lld with the wrong validity; "
               "%lld losses undecided; optimizer passes undecided for %lld of %lld trees, "
               "%lld wrong pass counts; islands completed %d of %d\n",
               settings.population, i, t.members, t.wrong_members, t.wrong_counts, t.wrong_best, t.checked_losses,
               t.wrong_losses, t.wrong_validity, t.undecided_losses, reference.undecided_trees,
               reference.optimized_trees, reference.wrong_passes, completed, settings.islands);
        passed &= t.passed() && completed == settings.islands;
    }
    return passed && reference.wrong_passes == 0 &&
           reference.undecided_trees <= MAX_UNDECIDED * reference.optimized_trees;
}

}  // namespace

int main() {
    const HostData host = housing_table(0);
    EvolutionSettings settings;
    settings.islands = 96;
    settings.population = 40;
    settings.cycles = 12;
    settings.seed = 7;
    settings.fraction_replaced = 0.05f;
    bool passed = self_test(host, settings);
    // The smallest population: members are replaced soonest after they joined, and the hall of fame may miss none.
    settings.population = TOP_N;
    settings.islands = 512;
    settings.cycles = 40;
    passed &= self_test(host, settings);
    printf("%s\n", passed ? "CORRECT" : "INCORRECT");
    return passed ? 0 : 1;
}
