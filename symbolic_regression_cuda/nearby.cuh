// The nearby search: tries every small change to the best formulas of every size, and fits the constants of each new
// formula before comparing it with the others.
#pragma once

#include <cfloat>
#include <numeric>
#include <set>

#include "fit.cuh"
#include "mutate.cuh"

namespace sr {

struct NearbySettings {
    int width = 64;                         // formulas kept of every size
    int expanded = 2;                       // of these, how many of every size have their changes tried per round
    int changed = 160000, crossed = 40000;  // ceilings for the two random sources
    double random_ratio = 1;                // random candidates per systematic edit, or 0 for fixed batches
    int steps = 4, final_steps = 6;         // of the first fit, and of the finalists' fit on all rows
    int screen_rows = 256;                  // of the first fit
};

namespace nearby {

template <class T> struct Buffer {
    T* data = nullptr;
    size_t capacity = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() { if (data) cudaFree(data); }

    T* reserve(size_t count) {
        if (count > capacity) {
            if (data) SR_CUDA(cudaFree(data));
            capacity = std::max(count, 2 * capacity);
            SR_CUDA(cudaMalloc(&data, capacity * sizeof(T)));
        }
        return data;
    }
    void put(const std::vector<T>& source) {
        if (source.empty()) return;
        SR_CUDA(cudaMemcpy(reserve(source.size()), source.data(), source.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
};

// What the edits need to know about the operators, found by evaluating them, and about the columns.
struct Rules {
    int features, reversed = 0;
    float mean[MAX_FEATURES] = {};
    Node reverse[BINARY] = {};        // the operators for which the order of the operands matters
    uint8_t neutral[BINARY][2] = {};  // 0 if a 0 as the right (or left) operand changes nothing, else 1

    explicit Rules(const HostData& host) : features(host.features) {
        for (int f = 0; f < features; ++f) {
            const auto first = host.x.begin() + size_t(f) * host.rows;
            mean[f] = float(std::accumulate(first, first + host.rows, 0.0) / host.rows);
        }
        for (int b = 0; b < NUM_BINARY; ++b) {
            auto apply = [b](float l, float r) { return visit_binary<float>(b, [=](auto o) { return o.eval(l, r); }); };
            bool symmetric = true;
            for (float x : {-2.5f, 0.25f, 3.5f}) {
                symmetric &= apply(x, 1.25f) == apply(1.25f, x);
                neutral[b][0] |= apply(x, 0) != x;
                neutral[b][1] |= apply(0, x) != x;
            }
            if (!symmetric) reverse[reversed++] = Node(BINARY + b);
        }
    }
};

// A formula with what its edits need: where the subtree and the right operand of every node start, and its constants.
struct Parent {
    Tree tree;
    uint8_t begin[MAX_NODES], right[MAX_NODES], slot[MAX_NODES + 1];

    bool equal(int a, int b) const {
        const int l = begin[a], r = begin[b];
        return a - l == b - r && std::equal(tree.node + l, tree.node + a + 1, tree.node + r) &&
               !std::memcmp(tree.constant + slot[l], tree.constant + slot[r], (slot[a + 1] - slot[l]) * sizeof(float));
    }

    bool matches(int i, float value) const {
        return !std::memcmp(tree.constant + slot[i], &value, sizeof value);
    }
};

enum Edit : uint8_t { Keep, Replace, Exchange, Wrap, Attach };

// Consecutive candidate numbers on one node. The holes between runs are illegal or duplicate edits.
struct Offset {
    int end, base, parent;
    uint8_t root;
    Edit edit;
};

// Numbers every edit of a formula that is legal and different from the others, from `count` on, and returns the end.
inline int number(Parent& p, int parent, const Limits& limits, const Rules& rules, std::vector<Offset>& runs,
                  int count) {
    const Tree& t = p.tree;
    const Children links = link_children(t);
    uint8_t height[MAX_NODES], level[MAX_NODES]{};
    p.slot[0] = 0;
    for (int i = 0; i < t.size; ++i) {
        const Node n = t.node[i];
        p.slot[i + 1] = p.slot[i] + is_constant(n);
        p.begin[i] = is_leaf(n) ? i : p.begin[links.left[i]];
        p.right[i] = is_binary(n) ? p.begin[links.right[i]] : p.begin[i];
        height[i] = is_leaf(n) ? 1 : 1 + height[links.left[i]];
        if (is_binary(n)) height[i] = std::max<int>(height[i], 1 + height[links.right[i]]);
    }
    for (int i = t.size - 1; i >= 0; --i) {
        if (!is_leaf(t.node[i])) level[links.left[i]] = level[i] + 1;
        if (is_binary(t.node[i])) level[links.right[i]] = level[i] + 1;
    }
    const int first_leaf = t.n_constants < MAX_CONSTANTS ? CONSTANT : FEATURE;
    for (int i = 0; i < t.size; ++i) {
        const Node n = t.node[i];
        const int l = links.left[i], r = links.right[i];
        const bool identical = is_binary(n) && p.equal(l, r);
        auto emit = [&](Edit edit, int from, int to) {
            if (from >= to) return;
            runs.push_back({count + to - from, from - count, parent, uint8_t(i), edit});
            count += to - from;
        };
        // Removing this operator and removing one below it coincide exactly when the kept child
        // starts with the same operator and has the same untouched operand.
        if (!is_leaf(n)) {
            if (n != t.node[l] || (is_binary(n) && !p.equal(links.right[l], r))) emit(Keep, 0, 1);
            if (is_binary(n) && !identical && (n != t.node[r] || !p.equal(l, links.left[r]))) emit(Keep, 1, 2);
        }
        const int low = is_leaf(n) ? first_leaf : is_binary(n) ? BINARY : 0;
        const int high = is_leaf(n) ? FEATURE + rules.features : is_binary(n) ? BINARY + NUM_BINARY : NUM_UNARY;
        emit(Replace, low, n);
        emit(Replace, n + 1, high);
        if (is_binary(n) && !identical) emit(Exchange, 0, rules.reversed);
        if (level[i] + height[i] >= limits.maxdepth || t.size == limits.maxsize) continue;
        emit(Wrap, 0, std::min<int>(n, NUM_UNARY));
        emit(Wrap, n + 1, NUM_UNARY);
        if (t.size + 2 > limits.maxsize) continue;

        // Number by new leaf, then by operator and orientation. Wrapping a subtree already of the
        // form (x op leaf) with the same op and leaf also occurs when wrapping x.
        const int ways = NUM_BINARY + rules.reversed;
        int next = (first_leaf - CONSTANT) * ways;
        auto omit = [&](int k) {
            emit(Attach, next, k);
            next = k + 1;
        };
        if (is_binary(n)) {
            const int b = binary_index(n);
            auto duplicate = [&](int j, int side, int way) {
                if (t.node[j] < first_leaf) return -1;
                if (is_constant(t.node[j]) && !p.matches(j, rules.neutral[b][side])) return -1;
                return (t.node[j] - CONSTANT) * ways + way;
            };
            int a = duplicate(r, 0, b), z = -1;
            for (int j = 0; j < rules.reversed; ++j)
                if (rules.reverse[j] == n) z = duplicate(l, 1, NUM_BINARY + j);
            if (z < a) std::swap(a, z);
            if (a >= 0) omit(a);
            if (z >= 0) omit(z);
        } else if (n >= first_leaf) {
            for (int j = 0; j < rules.reversed; ++j) {
                const auto* neutral = rules.neutral[binary_index(rules.reverse[j])];
                if (is_feature(n) || (neutral[0] == neutral[1] && p.matches(i, neutral[0])))
                    omit((n - CONSTANT) * ways + NUM_BINARY + j);
            }
        }
        emit(Attach, next, (rules.features + 1) * ways);
    }
    return count;
}

__global__ void systematic(Rules rules, const Parent* parents, const Offset* runs, int n, Tree* trees, int count) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= count) return;
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (k < runs[mid].end) hi = mid;
        else lo = mid + 1;
    }
    const Offset run = runs[lo];
    const Parent& p = parents[run.parent];
    const Tree& t = p.tree;
    const int i = run.root, begin = p.begin[i], right = p.right[i], choice = k + run.base;
    Tree out{};
    auto push = [&](Node node, float value = 0.0f) {
        out.node[out.size++] = node;
        if (is_constant(node)) out.constant[out.n_constants++] = value;
    };
    auto copy = [&](int a, int b) {
        for (int j = a; j < b; ++j) out.node[out.size++] = t.node[j];
        for (int j = p.slot[a]; j < p.slot[b]; ++j) out.constant[out.n_constants++] = t.constant[j];
    };
    copy(0, begin);
    switch (run.edit) {
        case Keep:
            if (!is_binary(t.node[i]) || choice) copy(right, i);
            else copy(begin, right);
            break;
        case Replace:
            copy(begin, i);
            push(Node(choice), choice == CONSTANT ? rules.mean[feature_index(t.node[i])] : 0.0f);
            break;
        case Exchange:
            copy(right, i);
            copy(begin, right);
            push(rules.reverse[choice]);
            break;
        case Wrap:
            copy(begin, i + 1);
            push(Node(choice));
            break;
        case Attach: {
            const int ways = NUM_BINARY + rules.reversed;
            const int way = choice % ways;
            const bool first = way >= NUM_BINARY;
            const Node op = first ? rules.reverse[way - NUM_BINARY] : Node(BINARY + way);
            const Node leaf = Node(CONSTANT + choice / ways);
            const float value = rules.neutral[binary_index(op)][first];
            if (first) push(leaf, value);
            copy(begin, i + 1);
            if (!first) push(leaf, value);
            push(op);
            break;
        }
    }
    copy(i + 1, t.size);
    trees[k] = out;
}

struct Pool {
    const Tree* trees;
    int sizes, begin[MAX_NODES + 1];
    __device__ const Tree& pick(Rng& rng) const {
        const int s = rng.below(sizes);
        return trees[begin[s] + rng.below(begin[s + 1] - begin[s])];
    }
};

// Two or three random changes of a formula from the pool, or a crossover of two.
__global__ void jumps(SearchOptions options, int features, Pool pool, uint64_t seed, Tree* trees, int changed,
                      int total) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= total) return;
    Rng rng = Rng::stream(seed, k);
    Tree current = pool.pick(rng), next, sibling;
    const bool crosses = k >= changed;
    int left = crosses ? 1 : 2 + rng.coin();
    while (left > 0) {
        const Tree& donor = crosses ? pool.pick(rng) : current;
        if (propose(rng, options, features, crosses, current, donor, 0, next, sibling) != Proposal::Evaluate) continue;
        if (!crosses) {
            bool different = current.size != next.size;
            for (int j = 0; !different && j < current.size; ++j) different = next.node[j] != current.node[j];
            if (!different) continue;
        }
        current = next;
        --left;
    }
    trees[k] = current;
}

struct Batch {
    int systematic, changed, crossed;
    int count() const { return systematic + changed + crossed; }
};

// Builds the candidates of a round in GPU memory: every small change to the parents, then random ones from the pool.
class Builder {
public:
    std::vector<int> offsets;  // the edits of parent i are offsets[i] to offsets[i + 1]
    Tree* trees = nullptr;

    Builder(const Limits& limits, const HostData& host) : options{limits}, rules(host) {
        // Every candidate gets its constants fitted, so only draw changes to the formula itself.
        for (int kind : {mutation::Constant, mutation::Simplify, mutation::Nothing}) options.mutation_weight[kind] = 0;
    }

    // `changed` and `crossed` are numbers of random candidates. If random_ratio is not 0 they are ceilings, and both
    // are scaled down to random_ratio candidates per small change, but not below 4,000 together.
    Batch build(const std::vector<Tree>& parents, const std::vector<Tree>& pool, int changed, int crossed,
                uint64_t seed, double random_ratio = 0) {
        offsets.assign(1, 0);
        source.resize(parents.size());
        runs.clear();
        for (int i = 0; i < int(parents.size()); ++i) {
            source[i].tree = parents[i];
            offsets.push_back(number(source[i], i, options, rules, runs, offsets.back()));
        }
        const int n = offsets.back(), limit = changed + crossed;
        if (random_ratio > 0 && limit > 4000) {
            const int take = int(std::clamp(random_ratio * n, 4000.0, double(limit)));
            changed = int((int64_t(changed) * take + limit / 2) / limit);
            crossed = take - changed;
        }
        trees = storage.reserve(n + changed + crossed);
        if (n) {
            d_source.put(source);
            d_runs.put(runs);
            systematic<<<(n + 127) / 128, 128>>>(rules, d_source.data, d_runs.data, runs.size(), trees, n);
            SR_CUDA(cudaGetLastError());
        }
        if (changed + crossed) {
            d_pool.put(pool);
            Pool selection{d_pool.data};
            for (int i = 0; i < int(pool.size()); ++i)
                if (!i || pool[i].size != pool[i - 1].size) selection.begin[selection.sizes++] = i;
            selection.begin[selection.sizes] = pool.size();
            jumps<<<(changed + crossed + 127) / 128, 128>>>(options, rules.features, selection, seed, trees + n,
                                                          changed, changed + crossed);
            SR_CUDA(cudaGetLastError());
        }
        return {n, changed, crossed};
    }

private:
    SearchOptions options;
    Rules rules;
    std::vector<Parent> source;
    std::vector<Offset> runs;
    Buffer<Parent> d_source;
    Buffer<Offset> d_runs;
    Buffer<Tree> d_pool, storage;
};

// The same subset screens every round, even if the input rows were sorted by the target.
inline DeviceData upload_shuffled(HostData host) {
    Rng rng = Rng::stream(0, 0);
    for (int i = host.rows - 1; i > 0; --i) {
        const int j = rng.below(i + 1);
        std::swap(host.y[i], host.y[j]);
        for (int f = 0; f < host.features; ++f) {
            const size_t start = size_t(f) * host.rows;
            std::swap(host.x[start + i], host.x[start + j]);
        }
    }
    return upload(host);
}

// Nonnegative floats have the same order as their bits. A single integer comparison also breaks ties.
inline uint64_t rank(float loss, int i) {
    uint32_t bits;
    std::memcpy(&bits, &loss, sizeof bits);
    return uint64_t(bits) << 32 | uint32_t(i);
}

// Shrink each list whenever it has twice as many scores as needed. Later ties with the
// first excluded loss cannot win, because candidates arrive in number order.
struct Shortlist {
    std::vector<uint64_t> items;
    uint64_t cutoff;

    void reset(float limit) {
        items.clear();
        cutoff = rank(limit, 0);
    }
    void trim(int keep) {
        if (int(items.size()) <= keep) return;
        std::nth_element(items.begin(), items.begin() + keep, items.end());
        cutoff = items[keep];
        items.resize(keep);
    }
    void add(float loss, int i, int keep) {
        const auto key = rank(loss, i);
        if (key < cutoff) {
            items.push_back(key);
            if (int(items.size()) == 2 * keep) trim(keep);
        }
    }
    void append(std::vector<int>& out, int keep) {
        trim(keep);
        for (uint64_t key : items) out.push_back(int(uint32_t(key)));
    }
};

struct alignas(8) Score {
    float loss;
    int size;
};

__global__ void tag_losses(const Tree* trees, const float* losses, Score* scores, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) scores[i] = {losses[i], trees[i].size};
}

__global__ void gather(const Tree* trees, const int* indices, Tree* out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = trees[indices[i]];
}

struct Entry : Formula {
    bool expanded = false;  // whether its small changes have been tried
};

}  // namespace nearby

// Keeps a beam: the best formulas of every size. Each round tries changes of them, and once the beam stops improving,
// the search starts over from the single columns.
class NearbySearch {
public:
    struct Stats {
        unsigned long long rounds = 0, restarts = 0;
        unsigned long long systematic = 0, changed = 0, crossed = 0;  // candidates, by kind
        unsigned long long finalists = 0;                             // candidates fitted on all rows
    } stats;

    NearbySearch(const NearbySettings& settings, const Limits& limits, const HostData& host, uint64_t seed)
        : settings(settings), limits(limits), data(nearby::upload_shuffled(host)), builder(limits, host), seed(seed),
          winners(MAX_NODES, Formula{{}, INFINITY}) {
        for (auto& bucket : buckets) bucket.reserve(settings.width + 1);
        const float mean = float(std::accumulate(host.y.begin(), host.y.end(), 0.0) / host.rows);
        first.push_back(Tree{{CONSTANT}, 1, 1, {mean}});
        for (int f = 0; f < host.features; ++f) first.push_back(Tree{{Node(FEATURE + f)}, 1, 0, {}});
        offer(first);
    }
    NearbySearch(const NearbySearch&) = delete;
    ~NearbySearch() {
        cudaFree(const_cast<float*>(data.x));
        cudaFree(const_cast<float*>(data.y));
    }

    // The best formula of every size so far, by size - 1. The loss is infinite where there is none.
    const std::vector<Formula>& best() const { return winners; }
    const std::vector<nearby::Entry>& beam(int size) const { return buckets[size]; }

    // Fits these formulas, and keeps those that are good enough for the beam.
    void offer(const std::vector<Tree>& trees) {
        final.clear();
        for (const Tree& tree : trees)
            if (tree.size && satisfies_constraints(tree, limits)) final.push_back(tree);
        if (final.empty()) return;
        d_final.put(final);
        selected.resize(final.size());
        std::iota(selected.begin(), selected.end(), 0);
        finish();
    }

    // Returns false if there was nothing to try.
    bool round() {
        if (stalled()) start_over();
        parents.clear();
        pool.clear();
        for (auto& bucket : buckets) {
            int left = settings.expanded;
            for (auto& entry : bucket) {
                pool.push_back(entry.tree);
                if (left && !entry.expanded) {
                    parents.push_back(entry.tree);
                    entry.expanded = true;
                    --left;
                }
            }
        }
        if (pool.empty()) return false;  // not even the first formulas have a finite loss
        const auto batch = builder.build(parents, pool, settings.changed, settings.crossed, seed + stats.rounds,
                                         settings.random_ratio);
        const int n = batch.count();
        if (!n) return false;
        ++stats.rounds;
        stats.systematic += batch.systematic;
        stats.changed += batch.changed;
        stats.crossed += batch.crossed;

        fit_constants(data, {settings.steps, settings.screen_rows}, builder.trees, losses.reserve(n), n);
        nearby::tag_losses<<<(n + 255) / 256, 256>>>(builder.trees, losses.data, scores.reserve(n), n);
        SR_CUDA(cudaGetLastError());
        screen.resize(n);
        SR_CUDA(cudaMemcpy(screen.data(), scores.data, n * sizeof *scores.data, cudaMemcpyDeviceToHost));
        select();
        if (selected.empty()) return true;
        const int finalists = selected.size();
        stats.finalists += finalists;
        d_indices.put(selected);
        d_final.reserve(finalists);
        nearby::gather<<<(finalists + 127) / 128, 128>>>(builder.trees, d_indices.data, d_final.data, finalists);
        SR_CUDA(cudaGetLastError());
        finish();
        return true;
    }

private:
    NearbySettings settings;
    Limits limits;
    DeviceData data;
    nearby::Builder builder;
    uint64_t seed;
    nearby::Buffer<float> losses;
    nearby::Buffer<nearby::Score> scores;
    nearby::Buffer<int> d_indices;
    nearby::Buffer<Tree> d_final;
    std::vector<Tree> first;       // where every descent starts
    std::vector<Formula> winners;  // of all descents
    struct {
        int rounds = 0, improved = 0;  // so far, and until the last improvement
        double level = INFINITY;
    } descent;
    std::vector<nearby::Entry> buckets[MAX_NODES + 1];  // the beam, by size and then by loss
    std::set<std::pair<float, int>> known;              // the loss and size of every formula in it
    std::vector<Tree> parents, pool, final;
    std::vector<nearby::Score> screen;
    nearby::Shortlist choices[MAX_NODES + 1];
    std::vector<int> selected;  // the numbers of the finalists among the candidates
    std::vector<std::pair<uint64_t, int>> order;
    std::vector<float> final_loss;

    // Mean logarithm of the lowest loss up to each size in this descent.
    double level() const {
        double lowest = FLT_MAX, sum = 0;
        for (int s = 1; s <= limits.maxsize; ++s) {
            if (!buckets[s].empty()) lowest = std::min<double>(lowest, buckets[s].front().loss);
            sum += std::log(lowest);
        }
        return sum / limits.maxsize;
    }

    // Whether the descent has gone as long without a gain of 0.1% as it took to get here.
    bool stalled() {
        const double now = level();
        if (now < descent.level - 1e-3) {
            descent.level = now;
            descent.improved = descent.rounds;
        }
        return descent.rounds++ > 2 * descent.improved + 20;
    }

    void start_over() {
        ++stats.restarts;
        descent = {};
        for (auto& bucket : buckets) bucket.clear();
        known.clear();
        offer(first);
    }

    float cutoff(int size) const {
        const auto& bucket = buckets[size];
        return int(bucket.size()) == settings.width ? bucket.back().loss : INFINITY;
    }

    void select() {
        const int keep = 2 * settings.width;
        // A loss on a sample cannot be compared to the beam's full-data cutoff.
        for (int s = 1; s <= limits.maxsize; ++s) choices[s].reset(settings.screen_rows ? INFINITY : cutoff(s));
        for (int i = 0; i < int(screen.size()); ++i) choices[screen[i].size].add(screen[i].loss, i, keep);
        selected.clear();
        for (auto& list : choices) list.append(selected, keep);
    }

    // Whether the beam has a formula with this loss that is not larger. It is a copy then, written in another way.
    bool duplicate(int size, float loss) const {
        constexpr double tolerance = 3e-6;
        auto it = known.lower_bound({float(loss * (1 - tolerance)), 0});
        for (; it != known.end() && it->first * (1 - tolerance) <= loss; ++it)
            if (it->second <= size && std::abs(double(it->first) - loss) <= tolerance * std::max(it->first, loss))
                return true;
        return false;
    }

    void insert(const Tree& tree, float loss) {
        const int size = tree.size;
        auto& bucket = buckets[size];
        if (loss >= cutoff(size) || duplicate(size, loss)) return;
        const auto pos = std::lower_bound(bucket.begin(), bucket.end(), loss,
                                          [](const Formula& a, float l) { return a.loss < l; });
        bucket.insert(pos, nearby::Entry{{tree, loss}});
        known.emplace(loss, size);
        if (int(bucket.size()) > settings.width) {
            known.erase({bucket.back().loss, size});
            bucket.pop_back();
        }
        if (loss < winners[size - 1].loss) winners[size - 1] = bucket.front();
    }

    // Fits the formulas in d_final on all rows and inserts them, the best first. Ties go to the lower candidate number.
    void finish() {
        const int n = selected.size();
        fit_constants(data, {settings.final_steps}, d_final.data, losses.reserve(n), n);
        final.resize(n);
        final_loss.resize(n);
        SR_CUDA(cudaMemcpy(final.data(), d_final.data, n * sizeof(Tree), cudaMemcpyDeviceToHost));
        SR_CUDA(cudaMemcpy(final_loss.data(), losses.data, n * sizeof(float), cudaMemcpyDeviceToHost));
        order.clear();
        for (int i = 0; i < n; ++i)
            if (final_loss[i] < cutoff(final[i].size)) order.emplace_back(nearby::rank(final_loss[i], selected[i]), i);
        std::sort(order.begin(), order.end());
        for (auto [key, i] : order) insert(final[i], final_loss[i]);
    }
};

}  // namespace sr
