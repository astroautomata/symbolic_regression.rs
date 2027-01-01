// Checks the changes that the search makes against an independent list of them, and the rules of the search itself.
#include <numeric>
#include <set>

#include "nearby.cuh"
#include "testing.h"

using namespace sr;

namespace {

template <class... Args> void check(bool ok, const char* message, Args... args) {
    if (ok) return;
    std::fprintf(stderr, "test_nearby: ");
    if constexpr (sizeof...(args)) std::fprintf(stderr, message, args...);
    else std::fputs(message, stderr);
    std::fprintf(stderr, "\n");
    std::exit(1);
}

void validate(const Tree& t, const Limits& limits, int features, int index) {
    check(t.size && t.size <= limits.maxsize && t.n_constants <= MAX_CONSTANTS,
          "tree %d has size %d, constants %d", index, t.size, t.n_constants);
    int stack = 0, constants = 0;
    for (int i = 0; i < t.size; ++i) {
        const Node n = t.node[i];
        const bool known = is_feature(n) ? feature_index(n) < features : is_constant(n) ||
                           (is_binary(n) ? binary_index(n) < NUM_BINARY : unary_index(n) < NUM_UNARY);
        check(known && stack >= arity(n), "tree %d invalid node %d at %d (stack %d)", index, n, i, stack);
        stack += 1 - arity(n);
        constants += is_constant(n);
    }
    check(stack == 1 && constants == t.n_constants && depth(t) <= limits.maxdepth,
          "tree %d has bad shape, depth or constant count", index);
    for (int i = 0; i < constants; ++i)
        check(std::isfinite(t.constant[i]), "tree %d nonfinite constant %d", index, i);
}

// Unused slots can differ even when the formulas are identical.
int compare(const Tree& a, const Tree& b) {
    if (a.size != b.size) return int(a.size) - b.size;
    if (a.n_constants != b.n_constants) return int(a.n_constants) - b.n_constants;
    const int nodes = std::memcmp(a.node, b.node, a.size);
    return nodes ? nodes : std::memcmp(a.constant, b.constant, a.n_constants * sizeof(float));
}

struct Binary {
    bool commutes = true;
    float left = 1, right = 1;
};

struct Oracle {
    Binary binary[NUM_BINARY];
    std::vector<float> mean;

    explicit Oracle(const HostData& data) {
        for (int f = 0; f < data.features; ++f) {
            const auto first = data.x.begin() + f * data.rows;
            mean.push_back(float(std::accumulate(first, first + data.rows, 0.0) / data.rows));
        }
        for (int b = 0; b < NUM_BINARY; ++b) {
            binary[b] = visit_binary<Binary>(b, [](auto op) {
                Binary result;
                bool left_zero = true, right_zero = true;
                for (double x : {-2.5, -0.75, 0.25, 3.0}) {
                    result.commutes &= op.eval(x, 1.75) == op.eval(1.75, x);
                    left_zero &= op.eval(0.0, x) == x;
                    right_zero &= op.eval(x, 0.0) == x;
                }
                // A neutral one and the fallback both give one.
                if (left_zero) result.left = 0;
                if (right_zero) result.right = 0;
                return result;
            });
        }
    }

    auto neighbors(const Tree& parent, const Limits& limits) const {
        auto less = [](const Tree& a, const Tree& b) { return compare(a, b) < 0; };
        std::set<Tree, decltype(less)> result(less);
        const Children links = link_children(parent);
        auto start = [&](int root) {
            while (!is_leaf(parent.node[root])) root = links.left[root];
            return root;
        };
        Tree t{};
        auto push = [&](Node n, float value = 0) {
            t.node[t.size++] = n;
            if (is_constant(n)) t.constant[t.n_constants++] = value;
        };
        auto copy = [&](int from, int to) {
            for (int j = from; j < to; ++j) {
                const Node n = parent.node[j];
                push(n, is_constant(n) ? parent.constant[links.constant_slot[j]] : 0);
            }
        };
        auto prefix = [&](int count) {
            t.size = t.n_constants = 0;
            copy(0, count);
        };
        for (int i = 0; i < parent.size; ++i) {
            const Node n = parent.node[i];
            const int first = start(i);
            auto keep = [&] {
                copy(i + 1, parent.size);
                if (depth(t) <= limits.maxdepth && compare(t, parent)) result.insert(t);
            };
            for (int side = 0; side < arity(n); ++side) {
                const int child = side ? links.right[i] : links.left[i];
                prefix(first);
                copy(start(child), child + 1);
                keep();
            }
            for (int u = 0; u < NUM_UNARY; ++u) {
                if (parent.size < limits.maxsize) {
                    prefix(i + 1);
                    push(Node(u));
                    keep();
                }
                if (arity(n) == 1 && n != u) {
                    prefix(i);
                    push(Node(u));
                    keep();
                }
            }
            for (int b = 0; b < NUM_BINARY; ++b) {
                const Node op = Node(BINARY + b);
                const Binary& rule = binary[b];
                if (is_binary(n)) {
                    if (op != n) {
                        prefix(i);
                        push(op);
                        keep();
                    }
                    if (!rule.commutes) {
                        const int right = start(links.right[i]);
                        prefix(first);
                        copy(right, i);
                        copy(first, right);
                        push(op);
                        keep();
                    }
                }
                if (parent.size + 2 > limits.maxsize) continue;
                for (int leaf = CONSTANT; leaf < FEATURE + int(mean.size()); ++leaf) {
                    if (leaf == CONSTANT && parent.n_constants == MAX_CONSTANTS) continue;
                    prefix(i + 1);
                    push(Node(leaf), rule.right);
                    push(op);
                    keep();
                    if (!rule.commutes) {
                        prefix(first);
                        push(Node(leaf), rule.left);
                        copy(first, i + 1);
                        push(op);
                        keep();
                    }
                }
            }
            if (!is_leaf(n)) continue;
            for (int leaf = CONSTANT; leaf < FEATURE + int(mean.size()); ++leaf) {
                if (leaf == n || (leaf == CONSTANT && parent.n_constants == MAX_CONSTANTS)) continue;
                prefix(i);
                push(Node(leaf), leaf == CONSTANT ? mean[feature_index(n)] : 0);
                keep();
            }
        }
        return result;
    }
};

std::vector<Tree> corpus(const Limits& limits, int features) {
    Rng rng = Rng::stream(101, 0);
    std::vector<Tree> trees;
    for (int size = 1; size <= limits.maxsize; ++size)
        for (int k = 0; k < 8; ++k) {
            const Tree t = random_tree(rng, features, size, limits.maxdepth);
            check(t.size == size, "missing random parent of size %d", size);
            trees.push_back(t);
        }
    for (int u = 0; u < NUM_UNARY; ++u) {
        Tree chain{{FEATURE}, 1, 0, {}};
        while (chain.size < limits.maxdepth) chain.node[chain.size++] = Node(u);
        trees.push_back(chain);
    }
    for (int b = 0; b < NUM_BINARY; ++b) {
        const Node op = Node(BINARY + b);
        trees.push_back(Tree{{FEATURE, FEATURE, op, FEATURE, FEATURE, op, op}, 7, 0, {}});
        trees.push_back(Tree{{CONSTANT, CONSTANT, op}, 3, 2, {1, 1}});
        trees.push_back(Tree{{CONSTANT, CONSTANT, op}, 3, 2, {0, 1}});
        trees.push_back(Tree{{CONSTANT, CONSTANT, op}, 3, 2, {-0.0f, 0.0f}});
        trees.push_back(Tree{{CONSTANT, FEATURE, op, CONSTANT, op}, 5, 2, {-0.0f, -0.0f}});
        Tree full{};
        auto balanced = [&](auto&& self, int leaves) -> void {
            if (leaves == 1) {
                full.node[full.size++] = CONSTANT;
                full.constant[full.n_constants] = float(full.n_constants) - 6.25f;
                ++full.n_constants;
            } else {
                self(self, leaves / 2);
                self(self, leaves - leaves / 2);
                full.node[full.size++] = op;
            }
        };
        balanced(balanced, MAX_CONSTANTS);
        trees.push_back(full);
        full.node[full.size++] = Node(rng.below(NUM_UNARY));
        trees.push_back(full);
    }
    std::stable_sort(trees.begin(), trees.end(), [](const Tree& a, const Tree& b) { return a.size < b.size; });
    for (int i = 0; i < int(trees.size()); ++i) validate(trees[i], limits, features, i);
    return trees;
}

void check_builder(const HostData& data, const Limits& limits) {
    const auto parents = corpus(limits, data.features);
    const Oracle oracle(data);
    nearby::Builder builder(limits, data);
    builder.build(parents, {}, 0, 0, 101);
    const auto& offsets = builder.offsets;
    check(offsets.size() == parents.size() + 1 && offsets.front() == 0 &&
          std::is_sorted(offsets.begin(), offsets.end()), "bad systematic offsets");
    const auto edits = download(builder.trees, offsets.back());
    for (int p = 0; p < int(parents.size()); ++p) {
        auto expected = oracle.neighbors(parents[p], limits);
        for (int i = offsets[p]; i < offsets[p + 1]; ++i) {
            const Tree& t = edits[i];
            validate(t, limits, data.features, i);
            if (!compare(t, parents[p]) || !expected.erase(t))
                check(false, "parent %d %s, unexpected, unchanged or duplicate edit %d: %s", p,
                      to_infix(parents[p]).c_str(), i, to_infix(t).c_str());
        }
        if (!expected.empty())
            check(false, "parent %d %s missing %zu edits, e.g. %s", p, to_infix(parents[p]).c_str(),
                  expected.size(), to_infix(*expected.begin()).c_str());
    }
    printf("%zu parents, %zu systematic edits\n", parents.size(), edits.size());

    constexpr int changed = 65535, crossed = 32767;
    auto draw = [&](uint64_t seed) {
        builder.build({parents.front()}, parents, changed, crossed, seed);
        auto batch = download(builder.trees + builder.offsets.back(), changed + crossed);
        for (int i = 0; i < int(batch.size()); ++i) validate(batch[i], limits, data.features, i);
        return batch;
    };
    const auto first = draw(101);
    const auto repeat = draw(101);
    const auto other = draw(102);
    int different[2]{};
    for (int i = 0; i < int(first.size()); ++i) {
        check(!compare(first[i], repeat[i]), "same seed changed random tree %d", i);
        different[i >= changed] += compare(first[i], other[i]) != 0;
    }
    check(different[0] && different[1], "changed or crossed trees ignored the seed");
    printf("%d changed and %d crossed trees\n", changed, crossed);
}

void check_loss(const Formula& m, const HostData& data) {
    const auto exact = evaluate_reference<double>(m.tree, data);
    const auto single = evaluate_reference<float>(m.tree, data);
    if (!exact.valid || !single.valid || !std::isfinite(m.loss) || m.loss < 0 ||
        (losses_agree(single.loss, exact.loss, 1e-3) && !losses_agree(m.loss, exact.loss, 1e-3)))
        check(false, "loss %.9g, host %.9g (float), %.9g (double) for %s", m.loss, single.loss, exact.loss,
              to_infix(m.tree).c_str());
}

std::vector<nearby::Entry> run(const HostData& data, const Limits& limits, int screen_rows) {
    NearbySettings settings;
    settings.width = 8;
    settings.changed = 1024;
    settings.crossed = 512;
    settings.screen_rows = screen_rows;
    settings.final_steps = screen_rows ? 8 : 25;
    NearbySearch search(settings, limits, data, 101);
    std::vector<Tree> offered;
    for (int b = 0; b < NUM_BINARY; ++b) offered.push_back({{FEATURE, Node(FEATURE + 3), Node(BINARY + b)}, 3, 0, {}});
    search.offer(offered);
    check(!search.beam(3).empty(), "offer lost all size-3 formulas");
    for (const auto& m : search.beam(3)) {
        validate(m.tree, limits, data.features, 3);
        check_loss(m, data);
    }
    constexpr int rounds = 4;
    for (int r = 0; r < rounds; ++r) search.round();
    check(search.stats.rounds == rounds && search.stats.systematic &&
          search.stats.changed == rounds * unsigned(settings.changed) &&
          search.stats.crossed == rounds * unsigned(settings.crossed) && search.stats.finalists,
          "missing round, candidates or finalists");
    const auto& best = search.best();
    check(best.size() == MAX_NODES, "got %zu best slots", best.size());
    std::vector<nearby::Entry> entries;
    for (int s = 1; s <= limits.maxsize; ++s) {
        const auto& beam = search.beam(s);
        const Formula& winner = best[s - 1];
        check(int(beam.size()) <= settings.width, "beam %d too large", s);
        if (beam.empty()) {
            check(winner.loss == INFINITY, "best present without beam %d", s);
            continue;
        }
        for (const auto& entry : beam) {
            validate(entry.tree, limits, data.features, s);
            check(entry.tree.size == s, "size %d in beam %d", entry.tree.size, s);
            check_loss(entry, data);
            if (&entry != &beam.front()) {
                const double prev = entries.back().loss;
                check(entry.loss - prev > 3e-6 * prev, "beam %d unsorted or duplicate: %.9g and %.9g",
                      s, prev, entry.loss);
            }
            entries.push_back(entry);
        }
        validate(winner.tree, limits, data.features, s);
        check(!compare(winner.tree, beam.front().tree) && winner.loss == beam.front().loss,
              "best disagrees with beam %d", s);
    }
    check(!entries.empty() && !search.beam(1).empty() && !search.beam(2).empty(), "missing initial or grown beam");
    return entries;
}

void check_ties() {
    HostData data{256, 5, {}, {}};
    data.y.resize(data.rows);
    const Node op = BINARY;
    const float result = visit_binary<float>(0, [](auto o) { return o.eval(1.25f, 2.75f); });
    for (float x : {result, result * 1.000001f, 1.25f, 2.75f, result})
        data.x.insert(data.x.end(), data.rows, x);
    NearbySettings settings;
    settings.final_steps = 0;
    NearbySearch search(settings, Limits{}, data, 101);
    bool first = false;
    for (const auto& member : search.beam(1)) {
        first |= member.tree.node[0] == FEATURE;
        check(member.tree.node[0] != FEATURE + 1, "a near-duplicate displaced the earlier, better column");
        check(member.tree.node[0] != FEATURE + 4, "the later column won a tie");
    }
    check(first, "lost the first column");
    const Tree same{{Node(FEATURE + 2), Node(FEATURE + 3), op}, 3, 0, {}};
    search.offer({same});
    check(search.beam(3).empty(), "accepted a copy of a smaller formula");
}

void check_shortlist() {
    constexpr int keep = 128;
    nearby::Shortlist list;
    Rng rng = Rng::stream(101, 0);
    for (int trial = 0; trial < 3; ++trial) {
        const float cutoff = trial == 0 ? INFINITY : 500;
        list.reset(cutoff);
        std::vector<std::pair<float, int>> expected;
        for (int i = 0; i < 10000; ++i) {
            const float loss = trial == 0 ? float(9999 - i) : trial == 1 ? float(rng.below(700)) : 42.0f;
            list.add(loss, i, keep);
            if (loss < cutoff) expected.emplace_back(loss, i);
        }
        std::vector<int> got, want;
        list.append(got, keep);
        std::sort(expected.begin(), expected.end());
        for (int i = 0; i < keep; ++i) want.push_back(expected[i].second);
        std::sort(want.begin(), want.end());
        std::sort(got.begin(), got.end());
        check(got == want, "lost a finalist or broke a tie in shortlist %d", trial);
    }
}

void check_screening() {
    HostData data{1500, 3, {}, {}};
    data.y.resize(data.rows);
    for (float x : {2.0f, 3.0f, 4.0f}) data.x.insert(data.x.end(), data.rows, x);
    NearbySettings settings;
    settings.width = 1;
    settings.steps = settings.final_steps = settings.changed = settings.crossed = 0;
    auto first = [&](int rows) {
        settings.screen_rows = rows;
        NearbySearch search(settings, Limits{}, data, 101);
        search.round();
        return search.stats;
    };
    // The constant already predicts the target exactly. After a screening, two worse single columns must still get to
    // the fit on all rows, since the beam's losses were measured on other rows.
    const auto full = first(0), screen = first(256);
    check(screen.finalists == full.finalists + 2, "a full-table cutoff removed screened candidates");
    settings.changed = 8000;
    settings.crossed = 4000;
    const auto small = first(256);
    check(small.changed == 2667 && small.crossed == 1333, "did not scale the first random batch");
    settings.random_ratio = 0;
    const auto fixed = first(256);
    check(fixed.changed == 8000 && fixed.crossed == 4000, "fixed batches lost candidates");
}

// The squares of this target overflow, so no formula has a finite loss.
void check_overflow() {
    HostData data{256, 1, std::vector<float>(256, 1), {}};
    for (int r = 0; r < data.rows; ++r) data.y.push_back(r % 2 ? 1e20f : -1e20f);
    NearbySearch search({}, Limits{}, data, 101);
    check(search.beam(1).empty() && !search.round(), "searched without a formula to start from");
}

void check_search(const HostData& data, const Limits& limits, int screen_rows) {
    const auto first = run(data, limits, screen_rows);
    const auto repeat = run(data, limits, screen_rows);
    check(first.size() == repeat.size(), "same seed changed retained count");
    printf("screen_rows=%d, %zu retained, best per size:\n", screen_rows, first.size());
    for (size_t i = 0; i < first.size(); ++i) {
        const auto& a = first[i];
        const auto& b = repeat[i];
        check(!compare(a.tree, b.tree) && a.expanded == b.expanded && losses_agree(a.loss, b.loss, 1e-6),
              "same seed changed retained formula %zu", i);
        if (!i || first[i - 1].tree.size != a.tree.size)
            printf("  %2d %.9g %s\n", a.tree.size, a.loss, to_infix(a.tree).c_str());
    }
}

// Starting over must neither lose the best formulas of earlier descents nor make the search unrepeatable.
void check_restarts(const HostData& data, const Limits& limits) {
    NearbySettings settings;
    settings.width = 8;
    settings.changed = 1024;
    settings.crossed = 512;
    std::vector<Formula> best[2];
    unsigned long long rounds[2];
    for (int repeat : {0, 1}) {
        NearbySearch search(settings, limits, data, 101);
        auto before = search.best();
        for (int r = 0; search.stats.restarts < 3; ++r) {
            check(r < 20000, "%llu restarts in %d rounds", search.stats.restarts, r);
            search.round();
            for (int s = 1; s <= limits.maxsize; ++s) {
                const float loss = search.best()[s - 1].loss;
                const auto& beam = search.beam(s);
                check(loss <= before[s - 1].loss, "round %d made the best of size %d worse", r, s);
                check(beam.empty() || loss <= beam.front().loss, "round %d: beam %d has a better formula", r, s);
            }
            before = search.best();
        }
        best[repeat] = before;
        rounds[repeat] = search.stats.rounds;
    }
    printf("3 restarts in %llu rounds\n", rounds[0]);
    check(rounds[0] == rounds[1], "same seed needed %llu and %llu rounds", rounds[0], rounds[1]);
    for (int s = 0; s < limits.maxsize; ++s)
        check(!compare(best[0][s].tree, best[1][s].tree), "same seed changed the best formula of size %d", s + 1);
}

}  // namespace

int main() {
    const HostData data = housing_table(101);
    const Limits limits;
    check_builder(data, limits);
    check_ties();
    check_shortlist();
    check_screening();
    check_overflow();
    check_search(data, limits, 0);
    check_search(data, limits, 256);
    check_restarts(data, limits);
    printf("CORRECT\n");
}
