// A table, random formulas and host checks of the loss, its gradient and Adam.
#pragma once

#include <atomic>
#include <cstring>
#include <thread>
#include <type_traits>

#include "reference.h"

namespace sr {

// A synthetic table that looks like house prices: 12 columns, a nearly linear target, and noise.
inline HostData housing_table(uint64_t seed, int rows = 1500) {
    uint64_t state = 0xA1E50001ULL ^ seed;
    auto next = [&state] {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return (float(uint32_t(state >> 32)) / 4294967295.0f) * 2.0f - 1.0f;
    };
    HostData data;
    data.rows = rows;
    data.features = 12;
    data.x.resize(size_t(rows) * 12);
    data.y.resize(rows);
    for (int r = 0; r < rows; ++r) {
        const float lot_area = 5000.0f + std::fabs(next()) * 25000.0f;
        const float overall_qual = 1.0f + std::round(std::fabs(next()) * 9.0f);
        const float year_built = 1880.0f + std::fabs(next()) * 140.0f;
        const float gr_liv_area = 600.0f + std::fabs(next()) * 3500.0f;
        const float bedrooms = std::round(1.0f + std::fabs(next()) * 5.0f);
        const float total_rooms = bedrooms + 2.0f + std::round(std::fabs(next()) * 6.0f);
        const float garage_area = std::fabs(next()) * 1200.0f;
        const float wood_deck = std::fabs(next()) * 500.0f;
        const float full_bath = 1.0f + std::round(std::fabs(next()) * 3.0f);
        const float first_floor = 600.0f + std::fabs(next()) * 2400.0f;
        const float open_porch = std::fabs(next()) * 400.0f;
        const float masonry = std::fabs(next()) * 1000.0f;

        const float age = year_built - 1880.0f;
        const float qual_factor = overall_qual * 10000.0f;
        const float area_factor = gr_liv_area * 60.0f;
        const float garage_factor = garage_area * 30.0f;
        const float extras = wood_deck * 15.0f + open_porch * 20.0f + masonry * 25.0f;
        const float rooms_factor = (total_rooms - bedrooms) * 4000.0f + full_bath * 5000.0f;
        const float age_premium = age * 200.0f;
        const float nonlinear = std::sqrt(overall_qual * gr_liv_area * 0.5f) * 100.0f;
        const float noise = next() * 8000.0f;
        const float price = 30000.0f + qual_factor + area_factor + garage_factor + extras + rooms_factor +
                            age_premium + first_floor * 25.0f + nonlinear + noise;

        const float columns[12] = {
            lot_area / 10000.0f, overall_qual, (year_built - 1900.0f) / 30.0f, gr_liv_area / 1000.0f,
            bedrooms,            total_rooms,  garage_area / 500.0f,           wood_deck / 100.0f,
            full_bath,           first_floor / 1000.0f, open_porch / 100.0f,   masonry / 200.0f,
        };
        for (int f = 0; f < 12; ++f) data.x[size_t(f) * rows + r] = columns[f];
        data.y[r] = std::fmax(price / 100000.0f, 0.1f);
    }
    return data;
}

template <class F> void on_all_cores(size_t count, F&& f) {
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    const size_t workers = std::min<size_t>(count, std::max(1u, std::thread::hardware_concurrency()));
    for (size_t w = 0; w < workers; ++w)
        pool.emplace_back([&] {
            for (size_t i; (i = next++) < count;) f(i);
        });
    for (std::thread& t : pool) t.join();
}

constexpr int NUDGES = 16;

// Math with random errors as large as those of the GPU's functions. Equal arguments get the same error, as there.
struct NudgedMath : Math {
    inline static thread_local uint64_t trial;
    static void seed(int i) { trial = uint64_t(i) << 32; }

    static uint32_t bits(float x) {
        uint32_t word;
        std::memcpy(&word, &x, sizeof word);
        return word;
    }
#ifndef __CUDA_ARCH__
    static Rng stream(unsigned method, float x, float r = 0) {
        return Rng::stream(trial | method, (uint64_t(bits(x)) << 32) | bits(r));
    }
    static float ulps(float y, Rng rng) {
        if (!std::isfinite(y)) return y;
        const int steps = rng.below(5) - 2;
        const float direction = steps < 0 ? -INFINITY : INFINITY;
        for (int i = 0; i < std::abs(steps); ++i) {
            const float next = std::nextafter(y, direction);
            if (!std::isfinite(next)) break;
            y = next;
        }
        return y;
    }
    static float angle(float y, Rng rng) {
        if (!std::isfinite(y)) return y;
        if (std::fabs(y) == 1.0f && rng.coin()) return ulps(y, rng);
        const float moved = y + (2 * rng.uniform() - 1) * 2e-7f;
        return std::fabs(double(moved) - y) <= 2e-7 ? moved : std::nextafter(moved, y);
    }
    static float sin(float x) { return angle(Math::sin(x), stream(0, x)); }
    static float cos(float x) { return angle(Math::cos(x), stream(1, x)); }
    static float exp(float x) { return ulps(Math::exp(x), stream(2, x)); }
    static float log(float x) { return ulps(Math::log(x), stream(3, x)); }
    static float tanh(float x) { return ulps(Math::tanh(x), stream(4, x)); }
    static float div(float l, float r) { return ulps(Math::div(l, r), stream(5, l, r)); }
#endif
};

// A loss is decided if single precision, double precision and NUDGES trials with random errors agree on it.
struct LossReference {
    bool decided, valid;
    double loss;
};

// Whether a formula is valid is decided in single precision, because a double can survive what overflows a float.
inline LossReference reference_loss(const Tree& tree, const HostData& data, double tolerance) {
    const auto single = evaluate_reference<float>(tree, data);
    LossReference result{false, single.valid, INFINITY};
    double low = single.loss, high = single.loss;
    if (single.valid) {
        const auto exact = evaluate_reference<double>(tree, data);
        result.loss = exact.loss;
        if (!exact.valid || !losses_agree(single.loss, exact.loss, tolerance)) return result;
        low = std::min(low, exact.loss);
        high = std::max(high, exact.loss);
    }
    for (int trial = 0; trial < NUDGES; ++trial) {
        NudgedMath::seed(trial);
        const auto sample = evaluate_reference<float, NudgedMath>(tree, data);
        if (single.valid != sample.valid) return result;
        if (!sample.valid) continue;
        low = std::min(low, double(sample.loss));
        high = std::max(high, double(sample.loss));
        if (!losses_agree(low, high, tolerance)) return result;
    }
    result.decided = true;
    return result;
}

inline int depth(const Tree& tree) {  // nodes from the root to the deepest leaf
    int stack[MAX_NODES], top = 0;
    for (int i = 0; i < tree.size; ++i) {
        const int n_children = arity(tree.node[i]);
        int deepest = 0;
        for (int c = 0; c < n_children; ++c) deepest = std::max(deepest, stack[--top]);
        stack[top++] = deepest + 1;
    }
    return stack[0];
}

// Grows a tree by replacing random leaves with operators.
inline Tree random_tree(Rng& rng, int n_features, int target_size, int max_depth) {
    struct Item { Node node; float value; };
    auto leaf = [&]() -> Item {
        if (rng.coin()) return {CONSTANT, rng.normal()};
        return {Node(FEATURE + rng.below(n_features)), 0.0f};
    };
    if (NUM_BINARY == 0) target_size = std::min(target_size, max_depth);  // such a tree is as deep as it is large
    for (;;) {
        std::vector<Item> items{leaf()};
        while (int(items.size()) < target_size) {
            const int room = target_size - int(items.size());
            const int choices = NUM_UNARY + (room >= 2 ? NUM_BINARY : 0);
            if (choices == 0) break;
            const int pick = rng.below(choices);
            std::vector<int> leaves;
            for (int i = 0; i < int(items.size()); ++i)
                if (is_leaf(items[i].node)) leaves.push_back(i);
            const int at = leaves[rng.below(int(leaves.size()))];
            std::vector<Item> grown{leaf()};
            if (pick >= NUM_UNARY) grown.push_back(leaf());
            grown.push_back({Node(pick < NUM_UNARY ? pick : BINARY + pick - NUM_UNARY), 0.0f});
            items.erase(items.begin() + at);
            items.insert(items.begin() + at, grown.begin(), grown.end());
        }
        Tree tree{};
        for (const Item& item : items) {
            tree.node[tree.size++] = item.node;
            if (is_constant(item.node)) tree.constant[tree.n_constants++] = item.value;
        }
        if (depth(tree) <= max_depth) return tree;
    }
}

// Target sizes are uniform on 1..MAX_NODES.
inline std::vector<Tree> random_trees(int count, int n_features, int max_depth = 10, uint64_t seed = 20261225) {
    std::vector<Tree> trees(count);
    Rng rng = Rng::stream(seed, 0);
    for (Tree& tree : trees) tree = random_tree(rng, n_features, 1 + rng.below(MAX_NODES), max_depth);
    return trees;
}

// Every leaf but at most two is a constant, the operators are binary, and operands wait in random order.
inline std::vector<Tree> trees_of_constants(int count, int features) {
    std::vector<Tree> trees(count);
    Rng rng = Rng::stream(20261226, 0);
    constexpr int LEAVES = (MAX_NODES + 1) / 2;
    for (Tree& tree : trees) {
        const int first_feature = rng.below(LEAVES), second_feature = rng.below(LEAVES), n_features = rng.below(3);
        for (int leaves = 0, waiting = 0; tree.size < 2 * LEAVES - 1;) {
            if (leaves < LEAVES && (waiting < 2 || rng.coin())) {
                const bool is_feature =
                    (n_features > 0 && leaves == first_feature) || (n_features > 1 && leaves == second_feature);
                tree.node[tree.size++] = is_feature ? Node(FEATURE + rng.below(features)) : CONSTANT;
                if (!is_feature) tree.constant[tree.n_constants++] = rng.normal();
                ++leaves, ++waiting;
            } else {
                tree.node[tree.size++] = Node(BINARY + rng.below(NUM_BINARY));
                --waiting;
            }
        }
    }
    return trees;
}

// The operator that maps l and r to this result, whatever it is called.
inline Node binary_mapping(float l, float r, float result) {
    for (int i = 0; i < NUM_BINARY; ++i)
        if (visit_binary<float>(i, [&](auto o) { return o.eval(l, r); }) == result) return Node(BINARY + i);
    return 0;
}

// Comparable magnitudes make a flushed reciprocal change a visible, finite answer.
inline std::vector<Tree> extreme_trees(int features, std::vector<int>* shapes = nullptr) {
    const Node ratio = binary_mapping(6, 2, 3), scale = binary_mapping(6, 2, 12);
    std::vector<Tree> trees;
    if (!ratio || !scale) return trees;
    for (int f = 0; f < features; ++f)
        for (float magnitude : {0x1.8p126f, 0x1.8p-127f, 0x1p-149f, 0.0f, INFINITY, NAN})
            for (float r : {magnitude, -magnitude})
                for (int shape = 0; shape < 7; ++shape) {
                    Tree tree{};
                    auto push = [&](Node n) { tree.node[tree.size++] = n; };
                    auto constant = [&](float v) { push(CONSTANT); tree.constant[tree.n_constants++] = v; };
                    auto column = [&] { push(Node(FEATURE + f)); };
                    auto scaled = [&] { column(); constant(r); push(scale); };
                    auto derived = [&] {
                        column();
                        if (std::isfinite(r)) {
                            column(); push(ratio); constant(r); push(scale);
                        } else {
                            constant(0.0f); push(ratio);
                        }
                    };
                    // The right subtree runs in the accumulator while a non-leaf left operand waits in a saved slot.
                    switch (shape) {
                        case 0: scaled(); constant(r); push(ratio); break;
                        case 1: constant(r); scaled(); push(ratio); break;
                        case 2: scaled(); derived(); push(ratio); break;
                        case 3: derived(); scaled(); push(ratio); break;
                        case 4: constant(r); constant(r); push(ratio); column(); push(scale); break;
                        case 5: column(); constant(0.75f); push(scale); constant(r); push(scale);
                                derived(); push(ratio); break;
                        case 6: derived(); derived(); constant(0.75f); push(scale); push(ratio); break;
                    }
                    trees.push_back(tree);
                    if (shapes) shapes->push_back(shape);
                }
    return trees;
}

template <class T> struct Objective : Evaluation<T> {
    T gradient[MAX_CONSTANTS]{};
};

// Forward differentiation as in symbolic_regression, with a backward pass for an independent check.
template <class T, class M = Math, bool Backward = false>
Objective<T> reference_objective(const Tree& tree, const HostData& data) {
    const Children links = link_children(tree);
    Objective<T> out;
    const T inverse_rows = T(1) / data.rows;
    T slope[MAX_NODES][MAX_CONSTANTS];
    if constexpr (!Backward) {
        for (int i = 0; i < tree.size; ++i) {
            if (!is_leaf(tree.node[i])) continue;
            std::fill_n(slope[i], tree.n_constants, T(0));
            if (is_constant(tree.node[i])) slope[i][links.constant_slot[i]] = T(1);
        }
    }
    for (int r = 0; r < data.rows; ++r) {
        T value[MAX_NODES];
        if (!reference_row<T, M>(tree, data, links, r, value)) {
            out.valid = false;
            return out;
        }
        const T residual = value[tree.size - 1] - T(data.y[r]);
        out.loss += residual * residual;
        if constexpr (!Backward) {
            for (int i = 0; i < tree.size; ++i) {
                const Node n = tree.node[i];
                if (is_leaf(n)) continue;
                const T l = value[links.left[i]];
                const T* left = slope[links.left[i]];
                if (is_binary(n)) {
                    const T rhs = value[links.right[i]];
                    const T* right = slope[links.right[i]];
                    visit_binary<int>(binary_index(n), [&](auto o) {
                        const auto dl = o.template dl<M>(l, rhs, value[i]);
                        const auto dr = o.template dr<M>(l, rhs, value[i]);
                        for (int c = 0; c < tree.n_constants; ++c)
                            slope[i][c] = chain(left[c], dl) + chain(right[c], dr);
                        return 0;
                    });
                } else {
                    visit_unary<int>(unary_index(n), [&](auto o) {
                        const auto dx = o.template dx<M>(l, value[i]);
                        // A structurally zero leaf direction skips the multiply. A computed zero does not.
                        const bool leaf = is_leaf(tree.node[links.left[i]]);
                        for (int c = 0; c < tree.n_constants; ++c)
                            slope[i][c] = leaf && left[c] == 0 ? T(0) : chain(left[c], dx);
                        return 0;
                    });
                }
            }
            const T dloss = inverse_rows * (2 * residual);
            for (int c = 0; c < tree.n_constants; ++c)
                out.gradient[c] += dloss * slope[tree.size - 1][c];
        } else {
            // The backward cross-check applies the normalization after the row sum.
            T adjoint[MAX_NODES]{};
            adjoint[tree.size - 1] = 2 * residual;
            for (int i = tree.size - 1; i >= 0; --i) {
                const Node n = tree.node[i];
                const T a = adjoint[i], y = value[i];
                if (is_constant(n)) out.gradient[links.constant_slot[i]] += a;
                if (is_leaf(n)) continue;
                const T l = value[links.left[i]];
                if (is_binary(n)) {
                    const T rhs = value[links.right[i]];
                    const int id = binary_index(n);
                    adjoint[links.left[i]] = visit_binary<T>(id, [&](auto o) {
                        return chain(a, o.template dl<M>(l, rhs, y));
                    });
                    adjoint[links.right[i]] = visit_binary<T>(id, [&](auto o) {
                        return chain(a, o.template dr<M>(l, rhs, y));
                    });
                } else {
                    adjoint[links.left[i]] = visit_unary<T>(unary_index(n), [&](auto o) {
                        return chain(a, o.template dx<M>(l, y));
                    });
                }
            }
        }
    }
    out.loss /= data.rows;
    if constexpr (Backward)
        for (int c = 0; c < tree.n_constants; ++c) out.gradient[c] /= data.rows;
    out.valid = std::isfinite(out.loss);
    if constexpr (std::is_same_v<M, NudgedMath>) {
        // A sequential float sum of n terms can accumulate n * 2^-24 relative error (8.9e-5 for 1,500 rows).
        // Use the same errors whenever a trial returns to the same constants.
        uint64_t key = NudgedMath::trial;
        for (int c = 0; c < tree.n_constants; ++c)
            key = (key ^ NudgedMath::bits(tree.constant[c])) * 1099511628211ULL;
        auto perturb = [&](T& v, int index) {
            auto rng = Rng::stream(key, index);
            v *= 1 + (2 * rng.uniform() - 1) * (data.rows * 0x1p-24f);
        };
        perturb(out.loss, 0);
        for (int c = 0; c < tree.n_constants; ++c) perturb(out.gradient[c], c + 1);
    }
    return out;
}

constexpr int ADAM_TRIALS = 1024;

inline bool usable(double slope) { return std::fabs(slope) < 1e20; }

struct AdamOutcome {
    double loss = 0;
    bool improved = false;
    int passes = 0;
};

// As on the device, x and both moments are doubles. Only the constants published to a pass are floats.
template <class T, class M = Math, bool Backward = false, class Settings>
AdamOutcome host_adam(Tree tree, const HostData& host, const Settings& settings, int trial = 0) {
    if (!tree.n_constants) return {};
    if constexpr (std::is_same_v<M, NudgedMath>) NudgedMath::seed(trial);
    double x[MAX_CONSTANTS], mean[MAX_CONSTANTS]{}, square[MAX_CONSTANTS]{};
    std::copy_n(tree.constant, tree.n_constants, x);
    double baseline = 0, best = 0;
    for (int t = 1; t <= settings.steps + 1; ++t) {
        const auto pass = reference_objective<T, M, Backward>(tree, host);
        if (!pass.valid) {
            if (t <= settings.steps) return {0, false, t};
            break;
        }
        if (t == 1) best = baseline = pass.loss;
        best = std::min(best, double(pass.loss));
        if (t > settings.steps) break;
        const double weight1 = 1 - std::pow(0.9, t), weight2 = 1 - std::pow(0.999, t);
        for (int c = 0; c < tree.n_constants; ++c) {
            const double g = pass.gradient[c];
            if (!usable(g)) continue;
            mean[c] = 0.9 * mean[c] + (1 - 0.9) * g;
            square[c] = 0.999 * square[c] + (1 - 0.999) * g * g;
            x[c] -= settings.learning_rate * (mean[c] / weight1) / (std::sqrt(square[c] / weight2) + 1e-8);
            tree.constant[c] = float(x[c]);
        }
    }
    return {best, best < baseline, settings.steps + 1};
}

template <class Settings>
bool decided_adam(const Tree& tree, const HostData& host, const Settings& settings, const AdamOutcome& single) {
    double low = single.loss, high = single.loss;
    auto agree = [&](const AdamOutcome& sample) {
        if (single.passes != sample.passes || single.improved != sample.improved) return false;
        if (!single.improved) return true;
        low = std::min(low, sample.loss);
        high = std::max(high, sample.loss);
        return losses_agree(low, high, 1e-3);
    };
    if (!agree(host_adam<double>(tree, host, settings))) return false;
    if (!agree(host_adam<float, Math, true>(tree, host, settings))) return false;
    for (int trial = 0; trial < ADAM_TRIALS; ++trial)
        if (!agree(host_adam<float, NudgedMath>(tree, host, settings, trial))) return false;
    return true;
}

// One counter per tree lets the tests check how many passes each tree needed.
template <class Counts> struct Optimized {
    std::vector<Tree> trees;
    std::vector<float> losses;
    std::vector<unsigned char> improved;
    std::vector<Counts> counts;
};

template <class Counts, class Settings>
Optimized<Counts> optimize_on_device(const DeviceData& data, const Settings& settings, const std::vector<Tree>& trees,
                                     const std::vector<float>& losses) {
    const size_t count = trees.size();
    Tree* device_trees;
    float* device_losses;
    unsigned char* device_improved;
    Counts* device_counts;
    SR_CUDA(cudaMalloc(&device_trees, count * sizeof(Tree)));
    SR_CUDA(cudaMalloc(&device_losses, count * sizeof(float)));
    SR_CUDA(cudaMalloc(&device_improved, count));
    SR_CUDA(cudaMalloc(&device_counts, count * sizeof(Counts)));
    SR_CUDA(cudaMemcpy(device_trees, trees.data(), count * sizeof(Tree), cudaMemcpyHostToDevice));
    SR_CUDA(cudaMemcpy(device_losses, losses.data(), count * sizeof(float), cudaMemcpyHostToDevice));
    SR_CUDA(cudaMemset(device_improved, 0x55, count));
    SR_CUDA(cudaMemset(device_counts, 0, count * sizeof(Counts)));
    optimize_constants(data, settings, device_trees, device_losses, device_improved, count, device_counts, 1, nullptr);
    SR_CUDA(cudaDeviceSynchronize());
    Optimized<Counts> result{download(device_trees, count), download(device_losses, count),
                             download(device_improved, count), download(device_counts, count)};
    SR_CUDA(cudaFree(device_trees));
    SR_CUDA(cudaFree(device_losses));
    SR_CUDA(cudaFree(device_improved));
    SR_CUDA(cudaFree(device_counts));
    return result;
}

}  // namespace sr
