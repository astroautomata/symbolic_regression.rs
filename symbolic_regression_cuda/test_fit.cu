// Checks fit_constants against the same fits in double precision on the host, and prints its speed.
#include <chrono>
#include <numeric>

#include "fit.cuh"
#include "testing.h"
using namespace sr;

static_assert(NUM_BINARY > 0, "the trees with many constants need a binary operator");
constexpr int CHECKED = 1 << 13, ALL = 1 << 18;

// The least-squares problem of one tree at one point, in double precision.
struct HostFitter {
    static constexpr int BLOCK = 125;
    const HostData& host;
    const Tree& tree;
    const Children links;
    double sse = 0, jtj[MAX_CONSTANTS][MAX_CONSTANTS], jtr[MAX_CONSTANTS];

    HostFitter(const HostData& host, const Tree& tree) : host(host), tree(tree), links(link_children(tree)) {}

    bool pass(const double* constant) {
        const int n = tree.n_constants, root = tree.size - 1;
        double value[MAX_NODES][BLOCK], adjoint[MAX_NODES][BLOCK], residual[BLOCK];
        sse = 0;
        std::memset(jtj, 0, sizeof jtj);
        std::memset(jtr, 0, sizeof jtr);
        for (int first = 0; first < host.rows; first += BLOCK) {
            const int rows = std::min(BLOCK, host.rows - first);
            for (int i = 0; i <= root; ++i) {
                const Node node = tree.node[i];
                double* const y = value[i];
                const double *l = value[links.left[i]], *r = value[links.right[i]];
                if (is_constant(node)) std::fill_n(y, rows, constant[links.constant_slot[i]]);
                else if (is_feature(node))
                    std::copy_n(&host.x[size_t(feature_index(node)) * host.rows + first], rows, y);
                else if (is_binary(node))
                    visit_binary<int>(binary_index(node), [&](auto o) {
                        for (int k = 0; k < rows; ++k) y[k] = o.eval(l[k], r[k]);
                        return 0;
                    });
                else
                    visit_unary<int>(unary_index(node), [&](auto o) {
                        for (int k = 0; k < rows; ++k) y[k] = o.eval(l[k]);
                        return 0;
                    });
                if (is_leaf(node)) continue;
                for (int k = 0; k < rows; ++k) if (!std::isfinite(y[k])) return false;
            }
            for (int k = 0; k < rows; ++k) {
                residual[k] = value[root][k] - host.y[first + k];
                sse += residual[k] * residual[k];
                adjoint[root][k] = 1;
            }
            for (int i = root; i >= 0; --i) {
                const Node node = tree.node[i];
                const double *a = adjoint[i], *y = value[i], *l = value[links.left[i]], *r = value[links.right[i]];
                double *al = adjoint[links.left[i]], *ar = adjoint[links.right[i]];
                if (is_leaf(node)) continue;
                if (is_binary(node))
                    visit_binary<int>(binary_index(node), [&](auto o) {
                        for (int k = 0; k < rows; ++k)
                            al[k] = chain(a[k], o.dl(l[k], r[k], y[k])), ar[k] = chain(a[k], o.dr(l[k], r[k], y[k]));
                        return 0;
                    });
                else
                    visit_unary<int>(unary_index(node), [&](auto o) {
                        for (int k = 0; k < rows; ++k) al[k] = chain(a[k], o.dx(l[k], y[k]));
                        return 0;
                    });
            }
            const double* slope[MAX_CONSTANTS];
            for (int i = 0; i <= root; ++i) if (is_constant(tree.node[i])) slope[links.constant_slot[i]] = adjoint[i];
            for (int a = 0; a < n; ++a) {
                for (int k = 0; k < rows; ++k) jtr[a] += slope[a][k] * residual[k];
                for (int b = 0; b <= a; ++b)
                    for (int k = 0; k < rows; ++k) jtj[a][b] += slope[a][k] * slope[b][k];
            }
        }
        return std::isfinite(sse);
    }

    bool take_step(double damping, const double* from, double* to) const {
        const int n = tree.n_constants;
        double l[MAX_CONSTANTS][MAX_CONSTANTS], step[MAX_CONSTANTS];
        for (int i = 0; i < n; ++i)
            for (int j = 0; j <= i; ++j) {
                double sum = jtj[i][j] + (i == j ? damping * jtj[i][i] + 1e-300 : 0);
                for (int k = 0; k < j; ++k) sum -= l[i][k] * l[j][k];
                if (i == j && !(sum > 0)) return false;
                l[i][j] = i == j ? std::sqrt(sum) : sum / l[j][j];
            }
        for (int i = 0; i < n; ++i) {
            double sum = -jtr[i];
            for (int k = 0; k < i; ++k) sum -= l[i][k] * step[k];
            step[i] = sum / l[i][i];
        }
        for (int i = n - 1; i >= 0; --i) {
            double sum = step[i];
            for (int k = i + 1; k < n; ++k) sum -= l[k][i] * step[k];
            step[i] = sum / l[i][i];
            to[i] = from[i] + step[i];
            if (!std::isfinite(to[i])) return false;
        }
        return true;
    }
};

// The mean squared error after at most `steps` LM steps from `start`, or infinity.
double host_fit(const Tree& tree, const HostData& host, const double* start, int steps) {
    HostFitter now(host, tree), next(host, tree);
    double constant[MAX_CONSTANTS], trial[MAX_CONSTANTS];
    std::copy_n(start, tree.n_constants, constant);
    if (!now.pass(constant)) return INFINITY;
    double damping = 1e-3;
    for (int step = 0; step < steps && tree.n_constants; ++step) {
        if (now.take_step(damping, constant, trial) && next.pass(trial) && next.sse < now.sse) {
            const bool converged = now.sse - next.sse < 1e-7 * now.sse;
            std::copy_n(trial, tree.n_constants, constant);
            now.sse = next.sse;
            std::memcpy(now.jtj, next.jtj, sizeof now.jtj);
            std::memcpy(now.jtr, next.jtr, sizeof now.jtr);
            damping = std::max(damping * 0.1, 1e-12);
            if (converged) break;
        } else if ((damping *= 10) > 1e8) {
            break;
        }
    }
    return now.sse / host.rows;
}

struct Fitted {
    std::vector<Tree> trees;
    std::vector<float> losses;
    double seconds;
};

Fitted fit_on_device(const DeviceData& data, const FitSettings& settings, const std::vector<Tree>& trees) {
    const size_t count = trees.size();
    Fitted out;
    Tree* device_trees;
    float* device_losses;
    SR_CUDA(cudaMalloc(&device_trees, count * sizeof(Tree)));
    SR_CUDA(cudaMalloc(&device_losses, count * sizeof(float)));
    SR_CUDA(cudaMemcpy(device_trees, trees.data(), count * sizeof(Tree), cudaMemcpyHostToDevice));
    SR_CUDA(cudaMemset(device_losses, 0x55, count * sizeof(float)));
    SR_CUDA(cudaDeviceSynchronize());
    const auto start = std::chrono::steady_clock::now();
    fit_constants(data, settings, device_trees, device_losses, count);
    SR_CUDA(cudaDeviceSynchronize());
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    out.trees = download(device_trees, count);
    out.losses = download(device_losses, count);
    SR_CUDA(cudaFree(device_trees));
    SR_CUDA(cudaFree(device_losses));
    return out;
}

HostData first_rows(const HostData& host, int rows) {
    HostData out{rows, host.features};
    for (int f = 0; f < host.features; ++f)
        out.x.insert(out.x.end(), &host.x[size_t(f) * host.rows], &host.x[size_t(f) * host.rows] + rows);
    out.y.assign(host.y.begin(), host.y.begin() + rows);
    return out;
}

// Checks one batch after `steps` steps:
//   the tree is unchanged apart from its constants, which stay as they are after 0 steps or if the tree is invalid;
//   the loss is that of the constants written, within 1e-3, and infinite exactly for trees that are invalid at the
//   start, wherever perturbed host arithmetic agrees with itself on that; the loss is within 1% of the host's fit or
//   better, for all but `max_worse` of the trees on which that fit is stable. A loss at the level of single-precision
//   rounding counts as zero.
bool check_batch(const char* name, const HostData& host, const DeviceData& data, FitSettings settings,
                 const std::vector<Tree>& before, double max_worse) {
    const Fitted device = fit_on_device(data, settings, before);
    const HostData used = settings.rows ? first_rows(host, settings.rows) : host;
    double square = 0;
    for (float y : used.y) square += double(y) * y / used.rows;
    const double noise = 1e-12 * square;
    struct Result { bool changed, wrong_validity, stale, unclear, fitted, stable, worse, better; double expected; };
    std::vector<Result> results(before.size());
    on_all_cores(before.size(), [&](size_t i) {
        const Tree &from = before[i], &to = device.trees[i];
        Result& r = results[i];
        const float loss = device.losses[i];
        Tree restored = to;
        std::copy_n(from.constant, from.n_constants, restored.constant);
        r.changed = std::memcmp(&restored, &from, sizeof(Tree)) != 0;
        if (settings.steps == 0 || !std::isfinite(loss)) r.changed |= std::memcmp(&to, &from, sizeof(Tree)) != 0;

        // The quick test comes first, because the thorough one evaluates the tree 18 times.
        const auto single = evaluate_reference<float>(from, used);
        const bool overflows =
            single.valid ? single.loss > 1e34 : evaluate_reference<double>(from, used).loss > 1e34;
        if (std::isfinite(loss) != single.valid)
            (reference_loss(from, used, 1e-3).decided && !overflows ? r.wrong_validity : r.unclear) = true;
        if (std::isfinite(loss) && !losses_agree(loss, evaluate_reference<double>(to, used).loss, 1e-3)) {
            const auto written = reference_loss(to, used, 1e-3);
            if (written.decided && !losses_agree(loss, written.loss, 1e-3)) r.stale = true;
            else r.unclear = true;
        }

        r.fitted = from.n_constants > 0 && single.valid;
        if (!r.fitted) return;
        double start[MAX_CONSTANTS], moved[MAX_CONSTANTS];
        std::copy_n(from.constant, from.n_constants, start);
        const double expected = r.expected = host_fit(from, used, start, settings.steps);
        r.stable = std::isfinite(expected);
        Rng rng = Rng::stream(77, i);
        for (int trial = 0; trial < 3 && r.stable; ++trial) {
            for (int c = 0; c < from.n_constants; ++c) moved[c] = start[c] * (1 + (rng.coin() ? 1e-6 : -1e-6));
            const double other = host_fit(from, used, moved, settings.steps);
            r.stable = losses_agree(expected + noise, other + noise, 1e-3);
        }
        r.worse = r.stable && !(loss <= 1.01 * expected + noise);
        r.better = r.stable && loss < 0.99 * expected - noise;
    });
    auto total = [&](bool Result::* field) {
        return std::count_if(results.begin(), results.end(), [&](const Result& r) { return r.*field; });
    };
    const auto stable = total(&Result::stable), worse = total(&Result::worse);
    const bool ok = !total(&Result::changed) && !total(&Result::wrong_validity) && !total(&Result::stale) &&
                    worse <= max_worse * stable;
    printf("%-22s steps=%-2d rows=%-4d trees=%zu changed=%ld wrong_validity=%ld wrong_loss=%ld unclear=%ld | "
           "fitted=%ld stable=%ld worse=%ld (%.2f%%) better=%ld %s\n",
           name, settings.steps, used.rows, before.size(), total(&Result::changed), total(&Result::wrong_validity),
           total(&Result::stale), total(&Result::unclear), total(&Result::fitted), stable, worse,
           stable ? 100.0 * worse / stable : 0.0, total(&Result::better), ok ? "ok" : "WRONG");
    for (size_t i = 0, shown = 0; i < results.size() && shown < 4; ++i) {
        const Result& r = results[i];
        if (!(r.changed || r.wrong_validity || r.stale || (r.worse && !ok))) continue;
        printf("    changed=%d wrong_validity=%d wrong_loss=%d worse=%d loss=%.9g expected=%.9g before %s after %s\n",
               r.changed, r.wrong_validity, r.stale, r.worse, device.losses[i], r.expected, to_infix(before[i]).c_str(),
               to_infix(device.trees[i]).c_str());
        ++shown;
    }
    return ok;
}

// One node, and a constant on each side of every operator.
std::vector<Tree> small_trees(int features) {
    std::vector<Tree> trees;
    for (float c : {0.0f, 1.0f, -3.5f, 1e10f}) trees.push_back(Tree{{CONSTANT}, 1, 1, {c}});
    for (int f = 0; f < features; ++f) {
        trees.push_back(Tree{{Node(FEATURE + f)}, 1, 0, {}});
        for (float c : {0.0f, 1.0f, -3.5f}) {
            for (int o = 0; o < NUM_BINARY; ++o) {
                trees.push_back(Tree{{Node(FEATURE + f), CONSTANT, Node(BINARY + o)}, 3, 1, {c}});
                trees.push_back(Tree{{CONSTANT, Node(FEATURE + f), Node(BINARY + o)}, 3, 1, {c}});
            }
            for (int o = 0; o < NUM_UNARY; ++o) trees.push_back(Tree{{CONSTANT, Node(o)}, 2, 1, {c}});
        }
        for (int o = 0; o < NUM_UNARY; ++o) trees.push_back(Tree{{Node(FEATURE + f), Node(o)}, 2, 0, {}});
    }
    return trees;
}

// The same call must give the same bits, and shuffled trees the same results in the new order.
bool check_repeatable(const DeviceData& data, const FitSettings& settings, const std::vector<Tree>& trees) {
    const Fitted first = fit_on_device(data, settings, trees), second = fit_on_device(data, settings, trees);
    std::vector<uint32_t> order(trees.size());
    std::iota(order.begin(), order.end(), 0u);
    Rng rng = Rng::stream(5, 5);
    for (size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[rng.below(int(i))]);
    std::vector<Tree> shuffled;
    for (uint32_t i : order) shuffled.push_back(trees[i]);
    const Fitted third = fit_on_device(data, settings, shuffled);
    size_t different = 0, moved = 0;
    uint64_t checksum = 14695981039346656037ULL;  // equal for two versions that give the same bits
    for (size_t i = 0; i < trees.size(); ++i) {
        const uint32_t from = order[i];
        different += std::memcmp(&first.trees[i], &second.trees[i], sizeof(Tree)) ||
                     std::memcmp(&first.losses[i], &second.losses[i], 4);
        moved += std::memcmp(&first.trees[from], &third.trees[i], sizeof(Tree)) ||
                 std::memcmp(&first.losses[from], &third.losses[i], 4);
        for (size_t b = 0; b < sizeof(Tree); ++b)
            checksum = (checksum ^ reinterpret_cast<const uint8_t*>(&first.trees[i])[b]) * 1099511628211ULL;
        checksum = (checksum ^ NudgedMath::bits(first.losses[i])) * 1099511628211ULL;
    }
    printf("repeatable: steps=%d rows=%d different=%zu different_when_shuffled=%zu checksum=%016llx\n", settings.steps,
           settings.rows, different, moved, (unsigned long long)checksum);
    return !different && !moved;
}

int main() {
    const HostData host = housing_table(0);
    const DeviceData data = upload(host);
    const std::vector<Tree> trees = random_trees(ALL, host.features);
    std::vector<Tree> sample;
    for (int i = 0; i < CHECKED; ++i) sample.push_back(trees[size_t(i) * ALL / CHECKED]);
    bool ok = true;
    // Single precision changes the path of a fit where constants are strongly correlated, for better or worse. The
    // share of worse ones was at most 1.9% after 25 steps; after 5 steps, which end in the middle of the path, 3.4%.
    for (int steps : {0, 5, 25}) ok &= check_batch("sample", host, data, {steps}, sample, steps == 25 ? 0.02 : 0.05);
    ok &= check_batch("sample", host, data, {3, 256}, sample, 0.05);
    ok &= check_batch("sample", host, data, {5, 256}, sample, 0.05);
    ok &= check_batch("sample", host, data, {5, 512}, sample, 0.05);
    const HostData odd = first_rows(host, 701), few = first_rows(host, 91);
    ok &= check_batch("701 rows", odd, upload(odd), {5}, sample, 0.05);
    ok &= check_batch("91 rows", few, upload(few), {5}, sample, 0.05);
    ok &= check_batch("many constants", host, data, {25}, trees_of_constants(2048, host.features), 0.05);
    ok &= check_batch("many constants", host, data, {25, 256}, trees_of_constants(2048, host.features), 0.05);
    ok &= check_batch("small trees", host, data, {25}, small_trees(host.features), 0);
    // Constants near the ends of the float range. Many of these trees are invalid, and slopes overflow in the others.
    ok &= check_batch("extreme constants", host, data, {25}, extreme_trees(host.features), 1);
    ok &= check_repeatable(data, {5}, trees);
    ok &= check_repeatable(data, {25, 256}, trees);

    // Calls like those of the search: many formulas on few rows, then the finalists on all rows.
    for (const auto& [count, settings] : {std::pair{50000, FitSettings{4, 256}}, std::pair{2000, FitSettings{6}}}) {
        const std::vector<Tree> used(trees.begin(), trees.begin() + count);
        std::vector<double> seconds;
        for (int repeat = 0; repeat < 5; ++repeat) seconds.push_back(fit_on_device(data, settings, used).seconds);
        std::sort(seconds.begin(), seconds.end());
        printf("%d formulas, %d steps, %d rows: %.3f ms\n", count, settings.steps,
               settings.rows ? settings.rows : host.rows, 1e3 * seconds[2]);
    }
    printf("%s\n", ok ? "CORRECT" : "INCORRECT");
    return ok ? 0 : 1;
}
