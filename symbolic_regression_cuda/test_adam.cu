// Checks Adam against the host and prints its speed. A disagreement about a slope, an improvement, its loss or its
// pass count must survive checks in double precision, with reverse differentiation and with perturbed arithmetic.
#include <chrono>
#include <cstring>

#include "adam.cuh"
#include "testing.h"
using namespace sr;

static_assert(NUM_BINARY > 0, "the trees with many constants need a binary operator");
constexpr int CHECKED = 1 << 13, DISTINCT = 1 << 17, COPIES = 64;

std::vector<Tree> trees_with_constants(int features) {
    std::vector<Tree> trees = random_trees(DISTINCT * 5 / 4, features);
    trees.erase(std::remove_if(trees.begin(), trees.end(), [](const Tree& t) { return t.n_constants == 0; }),
                trees.end());
    if (trees.size() < DISTINCT) { fprintf(stderr, "corpus too small\n"); exit(2); }
    trees.resize(DISTINCT);
    return trees;
}

inline bool slopes_agree(double a, double b) {
    if (!usable(a) || !usable(b)) return usable(a) == usable(b);
    return losses_agree(a, b, 1e-3);
}

// One gradient pass per tree. slopes[i * MAX_CONSTANTS + c]
using BenchObjective = optimizer::WarpObjective<8, 6, 12>;
__global__ __maxnreg__(BenchObjective::REGISTERS)
void one_pass(DeviceData data, const Tree* trees, float* slopes, int count) {
    BenchObjective objective(data);
    const int lane = threadIdx.x % 32, warps = gridDim.x * (blockDim.x / 32);
    for (int i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; i < count; i += warps) {
        objective.set_tree(trees[i]);
        float slope = 0.0f;
        const float loss = objective.evaluate(true, slope);
        if (lane < objective.n_constants) slopes[i * MAX_CONSTANTS + lane] = isfinite(loss) ? slope : INFINITY;
    }
}

bool check_gradients(const DeviceData& data, const HostData& host, const std::vector<Tree>& trees,
                     std::vector<float>& start_losses) {
    Tree* device_trees;
    float* device_slopes;
    constexpr size_t count = CHECKED * MAX_CONSTANTS;
    SR_CUDA(cudaMalloc(&device_trees, CHECKED * sizeof(Tree)));
    SR_CUDA(cudaMalloc(&device_slopes, count * sizeof(float)));
    SR_CUDA(cudaMemcpy(device_trees, trees.data(), CHECKED * sizeof(Tree), cudaMemcpyHostToDevice));
    const int shared = int(BenchObjective::shared_bytes(data));
    reserve_shared_memory(one_pass, shared);
    one_pass<<<64, BenchObjective::WARPS * 32, shared>>>(data, device_trees, device_slopes, CHECKED);
    SR_CUDA(cudaGetLastError());
    SR_CUDA(cudaDeviceSynchronize());
    const auto slopes = download(device_slopes, count);
    SR_CUDA(cudaFree(device_trees));
    SR_CUDA(cudaFree(device_slopes));
    struct Tally { int checked = 0, undecided = 0, wrong = 0; };
    std::vector<Tally> tallies(CHECKED);
    on_all_cores(CHECKED, [&](size_t i) {
        const Tree& tree = trees[i];
        const auto single = reference_objective<float>(tree, host);
        if (!single.valid) return;
        start_losses[i] = single.loss;
        auto& tally = tallies[i];
        tally.checked = tree.n_constants;
        unsigned disputed = 0;
        double low[MAX_CONSTANTS], high[MAX_CONSTANTS];
        for (int c = 0; c < tree.n_constants; ++c) {
            low[c] = high[c] = single.gradient[c];
            if (!slopes_agree(slopes[i * MAX_CONSTANTS + c], single.gradient[c])) disputed |= 1u << c;
        }
        auto include = [&](const auto& sample) {
            for (int c = 0; c < tree.n_constants; ++c) {
                if (!(disputed & (1u << c))) continue;
                const double g = sample.gradient[c];
                const bool same_use = usable(low[c]) == usable(g);
                low[c] = std::min(low[c], g);
                high[c] = std::max(high[c], g);
                if (!sample.valid || !same_use || !slopes_agree(low[c], high[c])) {
                    ++tally.undecided;
                    disputed &= ~(1u << c);
                }
            }
        };
        if (disputed) include(reference_objective<double>(tree, host));
        if (disputed) include(reference_objective<float, Math, true>(tree, host));
        for (int trial = 0; trial < ADAM_TRIALS && disputed; ++trial) {
            NudgedMath::seed(trial);
            include(reference_objective<float, NudgedMath>(tree, host));
        }
        for (int c = 0; c < tree.n_constants; ++c) {
            if (!(disputed & (1u << c))) continue;
            ++tally.wrong;
            printf("  slope %d device %.9g host %.9g  %s\n", c, slopes[i * MAX_CONSTANTS + c],
                   single.gradient[c], to_infix(tree).c_str());
        }
    });
    Tally total;
    for (const auto& t : tallies) {
        total.checked += t.checked;
        total.undecided += t.undecided;
        total.wrong += t.wrong;
    }
    printf("slopes checked=%d undecided=%d (%.3f%%) wrong=%d\n", total.checked, total.undecided,
           100.0 * total.undecided / total.checked, total.wrong);
    // Allow three times the largest measured undecided share (571 of 25,735 slopes).
    return total.checked > 5000 && total.wrong == 0 && total.undecided <= 0.067 * total.checked;
}

struct AdamCase {
    HostData host;
    std::vector<Tree> trees;
};

// At 2^20 a single step of 0.05 rounds away, but eight steps together can still change the constant.
inline AdamCase large_constants() {
    AdamCase set{{1, 0, {}, {1e6f}}, {}};
    const Node scale = binary_mapping(6, 2, 12);
    // A residual of 512 keeps the rounding of a product near 1e6 small relative to the loss.
    for (float x : {1e5f, 1e6f, 1.5e6f, 2e6f, 3e6f, 4e6f, 6e6f, 8e6f, 1e7f, 1e8f})
        for (float c : {x, -x}) {
            set.host.x.push_back((set.host.y[0] + 512) / c);
            set.trees.push_back(Tree{{Node(FEATURE + set.host.features++), CONSTANT, scale}, 3, 1, {c}});
        }
    return set;
}

// Small residuals let the reverse pass multiply by 1/r and -y/r before the scale cancels.
struct ExtremeAdam {
    HostData host{64, 12, {}, {}};
    std::vector<int> shapes;
    std::vector<Tree> trees = extreme_trees(host.features, &shapes);

    ExtremeAdam() {
        host.x.resize(host.rows * host.features);
        host.y.resize(host.rows);
        for (int row = 0; row < host.rows; ++row) {
            host.y[row] = row % 2 ? 0.875f : 1.125f;
            for (int f = 0; f < host.features; ++f)
                host.x[f * host.rows + row] = 1.0f + ((row * (2 * f + 1) + f) % 31 - 15) * 0x1p-7f;
        }
    }

    bool coverage(const std::vector<unsigned char>& flags) const {
        int improved[2][2]{};
        for (size_t i = 0; i < trees.size(); ++i) {
            if (!flags[i] || (shapes[i] != 5 && shapes[i] != 6)) continue;
            const float r = trees[i].constant[shapes[i] == 5 ? 1 : 0];
            if (std::fpclassify(r) == FP_SUBNORMAL) ++improved[shapes[i] - 5][0];
            if (std::fabs(r) > 0x1p126f) ++improved[shapes[i] - 5][1];
        }
        printf("extreme improvements left tiny=%d huge=%d right tiny=%d huge=%d\n",
               improved[0][0], improved[0][1], improved[1][0], improved[1][1]);
        for (const auto& side : improved)
            for (int n : side) if (n < host.features) return false;
        return true;
    }
};

// The device determines which trees need the expensive check. Only the host trajectories decide the answer.
bool check_adam(const char* name, const HostData& host, const std::vector<Tree>& before,
                const Optimized<EvalCounts>& result, double max_undecided) {
    const OptimizerSettings settings{};
    const auto& after = result.trees;
    const auto& losses = result.losses;
    const auto& flags = result.improved;
    const auto& counts = result.counts;
    struct Result {
        AdamOutcome single;
        bool wrong_flag, wrong_loss, wrong_passes, undecided, touched, stale, uncertain_write;
    };
    std::vector<Result> results(counts.size());
    on_all_cores(counts.size(), [&](size_t i) {
        const Tree& tree = before[i];
        auto& r = results[i];
        r.single = host_adam<float>(tree, host, settings);
        r.wrong_flag = flags[i] != unsigned(r.single.improved);
        r.wrong_loss = r.single.improved && flags[i] && !losses_agree(losses[i], r.single.loss, 1e-3);
        r.wrong_passes = counts[i].evals != unsigned(r.single.passes);
        r.touched = flags[i] > 1 || counts[i].nodes != counts[i].evals * tree.size ||
                    (!flags[i] && (losses[i] != INFINITY ||
                                   std::memcmp(&tree, &after[i], sizeof(Tree))));
        if (r.wrong_flag || r.wrong_loss || r.wrong_passes)
            r.undecided = !decided_adam(tree, host, settings, r.single);
        if (flags[i]) {
            const auto score = evaluate_reference<float>(after[i], host);
            if (!score.valid || !losses_agree(losses[i], score.loss, 1e-3)) {
                r.stale = reference_loss(after[i], host, 1e-4).decided;
                r.uncertain_write = !r.stale;
            }
        }
    });
    size_t wrong_flag = 0, wrong_loss = 0, wrong_passes = 0, undecided = 0, touched = 0, stale = 0;
    size_t optimized = 0, written = 0, uncertain_writes = 0;
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        optimized += before[i].n_constants != 0;
        written += flags[i] != 0;
        undecided += r.undecided;
        uncertain_writes += r.uncertain_write;
        stale += r.stale;
        touched += r.touched;
        if (!r.undecided) {
            wrong_flag += r.wrong_flag;
            wrong_loss += r.wrong_loss;
            wrong_passes += r.wrong_passes;
        }
        if (r.stale || r.touched || (!r.undecided && (r.wrong_flag || r.wrong_loss || r.wrong_passes)))
            printf("  %s device %.9g/%u/%llu host %.9g/%d/%d  %s -> %s\n", name, losses[i], unsigned(flags[i]),
                   counts[i].evals, r.single.loss, int(r.single.improved), r.single.passes,
                   to_infix(before[i]).c_str(), to_infix(after[i]).c_str());
    }
    printf("%s optimized=%zu undecided=%zu (%.3f%%) wrong_loss=%zu wrong_improved=%zu wrong_passes=%zu "
           "invalid_writes_or_counts=%zu written=%zu stale=%zu undecided_writes=%zu\n",
           name, optimized, undecided, 100.0 * undecided / optimized, wrong_loss, wrong_flag, wrong_passes,
           touched, written, stale, uncertain_writes);
    // For 13 of 2,681 improvements, rounding decides whether rescoring agrees. Allow three times that share.
    return optimized > 0 && wrong_flag + wrong_loss + wrong_passes + touched + stale == 0 &&
           undecided <= max_undecided * optimized && uncertain_writes <= 0.0146 * written;
}

Optimized<EvalCounts> optimize_from_infinity(const DeviceData& data, const std::vector<Tree>& trees) {
    const std::vector<float> losses(trees.size(), INFINITY);
    return optimize_on_device<EvalCounts>(data, OptimizerSettings{}, trees, losses);
}

bool check_batch(const char* name, const HostData& host, const DeviceData& data, const std::vector<Tree>& trees,
                 double max_undecided = 0) {
    return check_adam(name, host, trees, optimize_from_infinity(data, trees), max_undecided);
}

int main() {
    const HostData host = housing_table(0);
    const std::vector<Tree> trees = trees_with_constants(host.features);
    std::vector<float> start_losses(DISTINCT, INFINITY);
    const DeviceData data = upload(host);
    bool ok = check_gradients(data, host, trees, start_losses);
    // Allow three times the largest measured undecided shares: 23/2048 for many constants, 604/8192 for random trees.
    ok &= check_batch("many constants", host, data, trees_of_constants(2048, host.features), 0.034);
    std::vector<Tree> zeros;
    for (int op = 0; op < NUM_BINARY; ++op)
        zeros.push_back(Tree{{FEATURE, CONSTANT, Node(BINARY + op)}, 3, 1, {0.0f}});
    ok &= check_batch("x0 and zero", host, data, zeros);
    const auto large = large_constants();
    ok &= check_batch("large constants", large.host, upload(large.host), large.trees);
    const ExtremeAdam extreme;
    const auto edges = optimize_from_infinity(upload(extreme.host), extreme.trees);
    ok &= extreme.coverage(edges.improved);
    ok &= check_adam("extreme", extreme.host, extreme.trees, edges, 0);
    const std::vector<Tree> sample(trees.begin(), trees.begin() + CHECKED);
    const auto scored = optimize_from_infinity(data, sample);
    ok &= check_adam("infinite stored loss", host, sample, scored, 0.222);
    for (int rows : {91, 701}) {  // how the last rows are read depends on how many there are
        const HostData part = housing_table(0, rows);
        ok &= check_batch((std::to_string(rows) + " rows").c_str(), part, upload(part), sample, 0.222);
    }

    const size_t count = size_t(DISTINCT) * COPIES;
    Tree* device_trees;
    float* device_losses;
    unsigned char* device_improved;
    EvalCounts* device_counts;
    SR_CUDA(cudaMalloc(&device_trees, count * sizeof(Tree)));
    SR_CUDA(cudaMalloc(&device_losses, count * sizeof(float)));
    SR_CUDA(cudaMalloc(&device_improved, count));
    SR_CUDA(cudaMalloc(&device_counts, COPIES * sizeof(EvalCounts)));
    std::vector<EvalCounts> counts(COPIES);
    std::vector<double> rates, node_rates;
    for (int repeat = -1; repeat < 3; ++repeat) {  // the first run warms up
        const size_t used = repeat < 0 ? DISTINCT : count;
        for (int copy = 0; copy < COPIES; ++copy) {
            SR_CUDA(cudaMemcpy(device_trees + size_t(copy) * DISTINCT, trees.data(),
                               DISTINCT * sizeof(Tree), cudaMemcpyHostToDevice));
            SR_CUDA(cudaMemcpy(device_losses + size_t(copy) * DISTINCT, start_losses.data(),
                               DISTINCT * sizeof(float), cudaMemcpyHostToDevice));
        }
        SR_CUDA(cudaMemset(device_counts, 0, COPIES * sizeof(EvalCounts)));
        SR_CUDA(cudaDeviceSynchronize());
        const auto start = std::chrono::steady_clock::now();
        optimize_constants(data, {}, device_trees, device_losses, device_improved, used, device_counts, DISTINCT, 0);
        SR_CUDA(cudaDeviceSynchronize());
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        SR_CUDA(cudaMemcpy(counts.data(), device_counts, COPIES * sizeof(EvalCounts), cudaMemcpyDeviceToHost));
        if (repeat < 0) continue;
        double evals = 0, nodes = 0;
        for (const EvalCounts& c : counts) evals += c.evals, nodes += c.nodes;
        rates.push_back(evals / seconds);
        node_rates.push_back(nodes * host.rows / seconds);
        if (repeat == 0)
            printf("trees=%zu passes=%.0f mean_nodes=%.2f seconds=%.3f\n", count, evals, nodes / evals, seconds);
    }
    std::sort(rates.begin(), rates.end());
    std::sort(node_rates.begin(), node_rates.end());
    printf("passes_per_s=%.4e min=%.4e max=%.4e node_rows_per_s=%.4e\n", rates[1], rates[0], rates[2], node_rates[1]);

    // Every copy must have given the same bits, whatever warp ran it.
    const auto after = download(device_trees, DISTINCT);
    const auto losses = download(device_losses, DISTINCT);
    const auto improved = download(device_improved, DISTINCT);
    std::vector<Tree> other(DISTINCT);
    bool repeatable = true;
    for (int copy = 1; copy < COPIES; copy += COPIES / 4) {
        SR_CUDA(cudaMemcpy(other.data(), device_trees + size_t(copy) * DISTINCT,
                           DISTINCT * sizeof(Tree), cudaMemcpyDeviceToHost));
        repeatable &= std::memcmp(other.data(), after.data(), DISTINCT * sizeof(Tree)) == 0;
        repeatable &= counts[copy].evals == counts[0].evals && counts[copy].nodes == counts[0].nodes;
    }
    uint64_t checksum = 14695981039346656037ULL;  // equal for two versions that give the same bits
    for (size_t i = 0; i < DISTINCT * sizeof(Tree); ++i)
        checksum = (checksum ^ reinterpret_cast<const uint8_t*>(after.data())[i]) * 1099511628211ULL;
    // The timed run has one counter per copy. Its sampled outputs must match the individually counted run.
    for (int i = 0; i < CHECKED; ++i) {
        const float expected = scored.improved[i] ? scored.losses[i] : start_losses[i];
        repeatable &= losses[i] == expected && improved[i] == scored.improved[i] &&
                      std::memcmp(&scored.trees[i], &after[i], sizeof(Tree)) == 0;
    }
    printf("repeatable=%d improved=%.3f checksum=%016llx\n", repeatable,
           std::count(improved.begin(), improved.end(), 1) / double(DISTINCT), (unsigned long long)checksum);
    ok &= repeatable;
    printf("%s\n", ok ? "CORRECT" : "INCORRECT");
    return ok ? 0 : 1;
}
