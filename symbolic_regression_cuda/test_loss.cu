// Checks the loss evaluator and prints its speed.
//
// The kernel has the shape of the evolution loop: every lane owns one tree, and the 32 lanes of a warp call evaluate()
// together. The clock covers tree loading, compilation to the evaluator's own format, and scoring on every row.
#include <chrono>

#include "loss.cuh"
#include "testing.h"
using namespace sr;

__global__ __launch_bounds__(LossEvaluator::WARPS_PER_BLOCK * 32) void score(
    DeviceData data, const Tree* trees, float* losses, unsigned groups, unsigned long long passes,
    unsigned long long* next) {
    extern __shared__ char shared[];
    LossEvaluator evaluator;
    evaluator.begin(data, shared);
    const int lane = threadIdx.x % 32;
    for (;;) {
        unsigned long long group = 0;
        if (lane == 0) group = atomicAdd(next, 1ull);
        group = __shfl_sync(~0u, group, 0);
        if (group >= groups * passes) break;
        const unsigned i = unsigned(group % groups) * 32 + lane;
        const Tree tree = trees[i];
        losses[i] = evaluator.evaluate(true, tree);
    }
}

// Scores every tree `passes` times.
void score_all(const DeviceData& data, const Tree* trees, float* losses, int count, unsigned passes,
               unsigned long long* next) {
    int multiprocessors;
    SR_CUDA(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, 0));
    const size_t shared = LossEvaluator::shared_bytes(data);
    reserve_shared_memory(score, shared);
    SR_CUDA(cudaMemset(next, 0, sizeof *next));
    score<<<LossEvaluator::blocks(multiprocessors), LossEvaluator::WARPS_PER_BLOCK * 32, shared>>>(
        data, trees, losses, count / 32, passes, next);
    SR_CUDA(cudaGetLastError());  // a launch that exceeds the hardware limits is only reported here
    SR_CUDA(cudaDeviceSynchronize());
}

// Compares the losses of the first `checked` trees with the host's.
bool check_losses(const HostData& host, const std::vector<Tree>& trees, const std::vector<float>& losses,
                  int checked) {
    std::vector<int> verdict(checked);
    on_all_cores(checked, [&](size_t i) {
        const auto ref = reference_loss(trees[i], host, 1e-4);
        if (!ref.decided) verdict[i] = 3;
        else if (std::isfinite(losses[i]) != ref.valid) verdict[i] = 2;
        else if (ref.valid && !losses_agree(losses[i], ref.loss, 1e-3)) verdict[i] = 1;
    });
    int tally[4] = {};
    for (int i = 0; i < checked; ++i)
        if (tally[verdict[i]]++ < 3 && (verdict[i] == 1 || verdict[i] == 2))
            printf("  %s device %.8g host %.8g  %s\n", verdict[i] == 1 ? "VALUE" : "VALIDITY", losses[i],
                   evaluate_reference<double>(trees[i], host).loss, to_infix(trees[i]).c_str());
    printf("rows=%d checked=%d wrong_value=%d wrong_validity=%d undecided=%d (%.3f%%)\n", host.rows, checked,
           tally[1], tally[2], tally[3], 100.0 * tally[3] / checked);
    // Allow three times the largest measured undecided share (12.225%).
    return tally[1] + tally[2] == 0 && tally[3] <= 0.37 * checked;
}

// The value of a tree on one row, from a plain postfix interpreter that only uses Math. INFINITY if any node is
// non-finite, even if a later operator hides it.
__device__ float plain_value(const Tree& tree, const DeviceData& data, int row) {
    float stack[(MAX_NODES + 1) / 2];
    int top = 0, slot = 0;
    for (int i = 0; i < tree.size; ++i) {
        const Node n = tree.node[i];
        if (is_constant(n)) {
            stack[top++] = tree.constant[slot++];
        } else if (is_feature(n)) {
            stack[top++] = data.x[size_t(feature_index(n)) * data.stride + row];
        } else if (is_binary(n)) {
            const float r = stack[--top], l = stack[top - 1];
            switch (binary_index(n)) {
#define SR_CASE(Id, ...) case binary_id::Id: stack[top - 1] = op::Id::eval<Math>(l, r); break;
                SR_BINARY_OPS(SR_CASE)
#undef SR_CASE
            }
        } else {
            const float x = stack[top - 1];
            switch (unary_index(n)) {
#define SR_CASE(Id, ...) case unary_id::Id: stack[top - 1] = op::Id::eval<Math>(x); break;
                SR_UNARY_OPS(SR_CASE)
#undef SR_CASE
            }
        }
        if (!isfinite(stack[top - 1])) return INFINITY;
    }
    return stack[0];
}

// The loss of one tree per warp.
__global__ void plain_score(DeviceData data, const Tree* trees, float* losses) {
    const int lane = threadIdx.x % 32, i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const Tree tree = trees[i];
    float sum = 0;
    for (int r = lane; r < data.rows; r += 32) {
        const float residual = plain_value(tree, data, r) - data.y[r];
        sum += residual * residual;
    }
    for (int k = 16; k; k >>= 1) sum += __shfl_down_sync(~0u, sum, k);
    if (lane == 0) losses[i] = isfinite(sum) ? sum / data.rows : INFINITY;
}

// The evaluator may only reject a tree that Math rejects. The opposite can happen: a fast function can miss an exact 0
// or an overflow by one ulp. Both are counted over all trees, however ill conditioned.
bool check_rejections(const DeviceData& data, const std::vector<Tree>& trees, const Tree* device_trees,
                      float* device_losses, const std::vector<float>& losses, int count) {
    plain_score<<<count / 4, 128>>>(data, device_trees, device_losses);
    SR_CUDA(cudaGetLastError());
    const auto plain = download(device_losses, count);
    int rejected = 0, wrong = 0, missed = 0;
    for (int i = 0; i < count; ++i) {
        const bool valid = std::isfinite(losses[i]), plain_valid = std::isfinite(plain[i]);
        rejected += !valid;
        missed += valid && !plain_valid;
        if (!valid && plain_valid && wrong++ < 3)
            printf("  rejected, Math %.9g  %s\n", plain[i], to_infix(trees[i]).c_str());
    }
    printf("rejections checked=%d rejected=%d wrongly_rejected=%d rejected_by_math_only=%d\n",
           count, rejected, wrong, missed);
    return wrong == 0;
}

template <class O> __global__ void compare_functions(float2* values) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float x = float(i + 1) * 0x1p-8f;
    values[i] = make_float2(O::template eval<QuickMath>(x), O::template eval<Math>(x));
}

bool check_folding(const DeviceData& data, Tree* device_trees, float* device_losses, unsigned long long* next) {
    constexpr int random_count = 1 << 14, candidates = 4096, pairs = 128;
    auto trees = random_trees(random_count, data.features, 10, 731);
    Rng rng = Rng::stream(732, 0);
    for (Tree& tree : trees) {
        tree.n_constants = 0;
        for (int i = 0; i < tree.size; ++i) {
            if (!is_leaf(tree.node[i])) continue;
            tree.node[i] = CONSTANT;
            tree.constant[tree.n_constants++] = rng.normal();
        }
    }

    // Pick the two constants on the device. Host libm can round differently from either device implementation.
    const Node ratio = binary_mapping(6, 2, 3), difference = binary_mapping(6, 2, 4);
    if (ratio && difference) {
        for (int id = 0; id < NUM_UNARY; ++id) {
            if (!visit_unary<bool>(id, [&](auto o) {
                    if constexpr (!decltype(o)::quick_range) return false;
                    compare_functions<decltype(o)><<<candidates / 128, 128>>>(reinterpret_cast<float2*>(device_losses));
                    return true;
                })) continue;
            SR_CUDA(cudaGetLastError());
            const auto values = download(reinterpret_cast<float2*>(device_losses), candidates);
            int found = 0;
            for (int i = 0; i < candidates && found < pairs; ++i) {
                const auto v = values[i];
                if (v.x == v.y || !std::isfinite(v.x) || !std::isfinite(v.y)) continue;
                const float x = float(i + 1) * 0x1p-8f;
                for (float subtrahend : {v.x, v.y})
                    trees.push_back(Tree{{CONSTANT, CONSTANT, Node(id), CONSTANT, difference, ratio}, 6, 3,
                                         {1.0f, x, subtrahend}});
                ++found;
            }
            if (found != pairs) {
                printf("folding: only %d distinct fast/standard pairs for unary operator %d\n", found, id);
                return false;
            }
        }
    }
    if (trees.size() == random_count)
        printf("folding: no quick unary, difference and ratio combination; random only\n");

    const int count = int(trees.size());
    SR_CUDA(cudaMemcpy(device_trees, trees.data(), count * sizeof(Tree), cudaMemcpyHostToDevice));
    plain_score<<<count / 4, 128>>>(data, device_trees, device_losses);
    SR_CUDA(cudaGetLastError());
    const auto expected = download(device_losses, count);
    SR_CUDA(cudaMemset(device_losses, 0xff, count * sizeof(float)));
    score_all(data, device_trees, device_losses, count, 1, next);
    const auto actual = download(device_losses, count);
    bool ok = true;
    for (int first : {0, random_count}) {
        const int end = first == 0 ? random_count : count;
        if (first == end) continue;
        int wrong_loss = 0, false_valid = 0, false_invalid = 0, bad_probe = 0;
        for (int i = first; i < end; ++i) {
            const bool valid = std::isfinite(expected[i]);
            if (first && valid != (i % 2 == 0)) ++bad_probe;
            if (valid && !std::isfinite(actual[i])) ++false_invalid;
            else if (!valid && actual[i] != INFINITY) ++false_valid;
            else if (valid && !losses_agree(actual[i], expected[i], 1e-5)) ++wrong_loss;
            else continue;
            if (wrong_loss + false_valid + false_invalid <= 3)
                printf("  folded %.9g Math %.9g  %s\n", actual[i], expected[i], to_infix(trees[i]).c_str());
        }
        printf("folding %s checked=%d wrong_loss=%d falsely_valid=%d falsely_invalid=%d bad_probe=%d\n",
               first ? "cancellation" : "random", end - first, wrong_loss, false_valid, false_invalid, bad_probe);
        ok &= wrong_loss + false_valid + false_invalid + bad_probe == 0;
    }
    return ok;
}

int main() {
    const int count = 1 << 18, checked = 1 << 14;
    const unsigned passes = 400;
    const HostData host = housing_table(0);
    const std::vector<Tree> trees = random_trees(count, host.features);
    double nodes = 0;
    for (const Tree& t : trees) nodes += t.size;

    const DeviceData data = upload(host);
    Tree* device_trees;
    float* device_losses;
    unsigned long long* next;
    SR_CUDA(cudaMalloc(&device_trees, count * sizeof(Tree)));
    SR_CUDA(cudaMalloc(&device_losses, count * sizeof(float)));
    SR_CUDA(cudaMalloc(&next, sizeof *next));
    SR_CUDA(cudaMemcpy(device_trees, trees.data(), count * sizeof(Tree), cudaMemcpyHostToDevice));
    cudaDeviceProp device;
    SR_CUDA(cudaGetDeviceProperties(&device, 0));

    std::vector<double> rates;
    for (int repeat = -1; repeat < 5; ++repeat) {  // the first pass warms up
        const auto start = std::chrono::steady_clock::now();
        score_all(data, device_trees, device_losses, count, repeat < 0 ? 1 : passes, next);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (repeat >= 0) rates.push_back(count * double(passes) / seconds);
    }
    std::sort(rates.begin(), rates.end());

    const auto losses = download(device_losses, count);
    printf("evals_per_s=%.4e min=%.4e max=%.4e node_rows_per_s=%.4e mean_nodes=%.2f device=\"%s\"\n",
           rates[2], rates[0], rates[4], rates[2] * nodes / count * host.rows, nodes / count, device.name);
    bool ok = check_losses(host, trees, losses, checked);
    for (int rows : {1, 91, 257, 701, 1024}) {  // how the last rows are read depends on how many there are
        const HostData part = housing_table(0, rows);
        score_all(upload(part), device_trees, device_losses, checked / 4, 1, next);
        ok &= check_losses(part, trees, download(device_losses, checked / 4), checked / 4);
    }
    ok &= check_rejections(data, trees, device_trees, device_losses, losses, checked);
    ok &= check_folding(data, device_trees, device_losses, next);
    printf("%s\n", ok ? "CORRECT" : "INCORRECT");
    return ok ? 0 : 1;
}
