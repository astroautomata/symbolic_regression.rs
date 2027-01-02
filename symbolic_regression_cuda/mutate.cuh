// Random changes to one formula, crossovers between two, and the rules for selecting and accepting formulas.
// The probabilities follow symbolic_regression's mutate.rs, mutation_functions.rs and selection.rs. The random
// stream is different. As in check_constraints.rs, the default limits are size and depth.
//
// A change that breaks a limit is drawn again, so draws work on bit masks with one bit per node and never touch
// the formula. Everything that cannot break a limit is drawn afterwards: operator names, leaves and constants.
#pragma once

#include <cfloat>
#include <cstring>

#include "tree.cuh"

namespace sr {

struct Limits {
    int maxsize = MAX_NODES;  // 1..MAX_NODES
    int maxdepth = 10;        // nodes from the root to the deepest leaf
};

namespace mutation {
enum Kind : int { Constant, Operator, Feature, Swap, Rotate, Add, Insert, Delete, Simplify, Randomize, Nothing, COUNT };
}

struct SearchOptions : Limits {
    float tournament_selection_p = 0.982f;
    float crossover_probability = 0.3f;
    // Relative chances of the mutation::Kinds, before the adjustments in sample_mutation.
    float mutation_weight[mutation::COUNT] = {0.0346f, 0.293f, 0.1f,     0.198f,    4.26f, 2.47f,
                                              0.0112f, 0.870f, 0.00209f, 0.000502f, 0.273f};
    float perturbation_factor = 0.5f;
    float probability_negate_constant = 0.00743f;
    bool should_simplify = true;

    bool annealing = true;
    float alpha = 3.17f;
    bool use_frequency = true;
    bool use_frequency_in_tournament = true;
    float adaptive_parsimony_scaling = 20.0f;
    float parsimony = 0.0f;
    bool use_baseline = true;
};

// Failed: 10 attempts broke the constraints. KeepLoss: accepted with the parent's loss, without an evaluation.
enum class Proposal : uint8_t { Failed, KeepLoss, Evaluate };

constexpr int MAX_ATTEMPTS = 10;

// ---- Node sets ----

using NodeSet = uint32_t;  // bit i stands for node i
static_assert(MAX_NODES == 30, "node, size and n_constants fill 32 bytes, and a NodeSet holds one tree");

namespace bits {
SR_HD NodeSet below(int n) { return (1u << n) - 1; }  // n <= 31
#ifdef __CUDA_ARCH__
SR_HD int count(uint32_t x) { return __popc(x); }
SR_HD int highest(uint32_t x) { return 31 - __clz(x); }  // -1 if x is 0
SR_HD uint32_t reverse(uint32_t x) { return __brev(x); }
SR_HD uint32_t rotate_right(uint32_t x, int n) { return __funnelshift_r(x, x, n); }
#else
SR_HD int count(uint32_t x) { return __builtin_popcount(x); }
SR_HD int highest(uint32_t x) { return x ? 31 - __builtin_clz(x) : -1; }
SR_HD uint32_t reverse(uint32_t x) {
    uint32_t reversed = 0;
    for (int i = 0; i < 32; ++i) reversed |= ((x >> i) & 1) << (31 - i);
    return reversed;
}
SR_HD uint32_t rotate_right(uint32_t x, int n) { return (x >> (n & 31)) | (x << (-n & 31)); }
#endif

// Position of the set bit that has n set bits below it.
SR_HD int nth(uint32_t x, int n) {
    int position = 0;
#pragma unroll
    for (int half = 16; half > 0; half /= 2) {
        const int skipped = count(x & below(half));
        if (n >= skipped) {
            n -= skipped;
            x >>= half;
            position += half;
        }
    }
    return position;
}

// One pass of a 32 x 8 bit transposition: exchanges a bit of the word number with a bit of the position in the word.
SR_HD void transpose_pass(uint32_t (&word)[8], int distance, int shift, uint32_t low) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i & distance) continue;
        const uint32_t difference = ((word[i] >> shift) ^ word[i + distance]) & low;
        word[i] ^= difference << shift;
        word[i + distance] ^= difference;
    }
}
}  // namespace bits

// Several small choices from one 32-bit number. The bias is below the product of all n divided by 2^32.
struct Choices {
    uint32_t rest;
    SR_HD int below(int n) {
        const uint64_t product = uint64_t(rest) * uint32_t(n);
        rest = uint32_t(product);
        return int(product >> 32);
    }
    SR_HD bool coin() { return below(2); }
    SR_HD int pick(NodeSet set) { return bits::nth(set, below(bits::count(set))); }
};

// The nodes of a tree as 8 bit planes, so that moving a run of nodes takes one shift per plane.
struct NodePlanes {
    uint32_t word[8];
    SR_HD NodeSet plane(int k) const { return word[(k & 3) * 2 + (k >> 2)]; }  // bit k of every node
    SR_HD Node node(int i) const {
        uint32_t n = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) n |= ((plane(k) >> i) & 1) << k;
        return Node(n);
    }

    SR_HD static NodePlanes read(const Tree& tree, int& size) {
        NodePlanes planes;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            memcpy(&planes.word[i], __builtin_assume_aligned(reinterpret_cast<const char*>(&tree) + 4 * i, 4), 4);
        size = int((planes.word[7] >> 16) & 0xff);
        bits::transpose_pass(planes.word, 4, 16, 0x0000ffffu);
        bits::transpose_pass(planes.word, 2, 8, 0x00ff00ffu);
        bits::transpose_pass(planes.word, 1, 4, 0x0f0f0f0fu);
        bits::transpose_pass(planes.word, 4, 2, 0x33333333u);
        bits::transpose_pass(planes.word, 2, 1, 0x55555555u);
        return planes;
    }
    SR_HD void write(Tree& tree, int size, int n_constants) {
        bits::transpose_pass(word, 2, 1, 0x55555555u);
        bits::transpose_pass(word, 4, 2, 0x33333333u);
        bits::transpose_pass(word, 1, 4, 0x0f0f0f0fu);
        bits::transpose_pass(word, 2, 8, 0x00ff00ffu);
        bits::transpose_pass(word, 4, 16, 0x0000ffffu);
        word[7] = (word[7] & 0xffffu) | uint32_t(size) << 16 | uint32_t(n_constants) << 24;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            memcpy(__builtin_assume_aligned(reinterpret_cast<char*>(&tree) + 4 * i, 4), &word[i], 4);
    }
};

struct Shape {
    NodeSet operators, binary;  // `binary` is a subset of `operators`
};

struct Layout : Shape {
    NodePlanes planes;
    NodeSet constants;
    NodeSet height[4];  // bit planes of the number of operands on the evaluation stack after each node
    int size;

    SR_HD NodeSet nodes() const { return bits::below(size); }
    SR_HD bool is_binary(int i) const { return (binary >> i) & 1; }

    // Nodes that leave h operands on the stack.
    SR_HD NodeSet at_height(int h) const {
        NodeSet match = nodes();
#pragma unroll
        for (int k = 0; k < 4; ++k) match &= ~(height[k] ^ (0u - ((unsigned(h) >> k) & 1)));
        return match;
    }
    // First node of the subtree with this root. The stack is one lower just before it, and not again until the root.
    SR_HD int begin(int root) const {
        const NodeSet carry1 = height[0], carry2 = height[1] & carry1, carry3 = height[2] & carry2;
        const NodeSet one_lower = matches(root, ~height[0], height[1] ^ carry1, height[2] ^ carry2, height[3] ^ carry3);
        return bits::highest(one_lower & bits::below(root)) + 1;
    }
    // First node of the right operand of this binary operator.
    SR_HD int right_begin(int root) const {
        const NodeSet as_high = matches(root, height[0], height[1], height[2], height[3]);
        return bits::highest(as_high & bits::below(root - 1)) + 1;
    }

private:
    // Nodes j where the number with bit planes a, b, c, d equals the height after node i.
    SR_HD NodeSet matches(int i, NodeSet a, NodeSet b, NodeSet c, NodeSet d) const {
        auto same = [=](NodeSet plane, NodeSet wanted) { return ~(plane ^ NodeSet(int(wanted << (31 - i)) >> 31)); };
        return nodes() & same(a, height[0]) & same(b, height[1]) & same(c, height[2]) & same(d, height[3]);
    }
};
static_assert(MAX_CONSTANTS < 16, "stack heights fit in 4 bits");

SR_HD Layout layout(const Tree& tree) {
    Layout out;
    out.planes = NodePlanes::read(tree, out.size);
    NodeSet all_low_bits = ~0u;
#pragma unroll
    for (int k = 0; k < 7; ++k) all_low_bits &= out.planes.plane(k);
    const NodeSet feature = out.planes.plane(7);
    out.constants = all_low_bits & ~feature & out.nodes();
    out.operators = ~all_low_bits & ~feature & out.nodes();
    out.binary = out.operators & out.planes.plane(6);

    // A leaf adds 1 to the height and a binary operator removes 1. Sum over all earlier nodes by doubling.
    NodeSet a = ~out.operators | out.binary, b = out.binary, c = b, d = b;
#pragma unroll
    for (int reach = 1; reach < 32; reach *= 2) {
        const NodeSet a2 = a << reach, b2 = b << reach, c2 = c << reach, d2 = d << reach;
        const NodeSet carry_a = a & a2;
        const NodeSet carry_b = (b & b2) | (carry_a & (b | b2));
        const NodeSet carry_c = (c & c2) | (carry_b & (c | c2));
        a ^= a2;
        b ^= b2 ^ carry_a;
        c ^= c2 ^ carry_b;
        d ^= d2 ^ carry_c;
    }
    out.height[0] = a;
    out.height[1] = b;
    out.height[2] = c;
    out.height[3] = d;
    return out;
}

// Whether some path from the root to a leaf has more than `limit` nodes.
SR_HD bool is_deeper_than(int limit, Shape shape, int size) {
    // The root is now the top bit, and the first operand to follow an operator is its last one.
    NodeSet operators = shape.operators << (32 - size), binary = shape.binary << (32 - size);
    NodeSet left_operands = 0;  // bit 31 - k: a left operand on level k is still to visit; no two are on the same level
    int level = 1, deepest = 1;
    for (;;) {
        const int chain = 31 - bits::highest(~operators);  // operators before the next leaf, each one level lower
        left_operands |= (binary & ~(~0u >> chain)) >> (level + 1);
        level += chain;
        deepest = level > deepest ? level : deepest;
        if (left_operands == 0) return deepest > limit;
        operators <<= chain + 1;
        binary <<= chain + 1;
        level = bits::highest(bits::reverse(left_operands));
        left_operands &= left_operands - 1;
    }
}

SR_HD bool satisfies_constraints(Shape shape, int size, const Limits& limits) {
    return size <= limits.maxsize && !is_deeper_than(limits.maxdepth, shape, size);
}

SR_HD bool satisfies_constraints(const Tree& tree, const Limits& limits) {
    return satisfies_constraints(layout(tree), tree.size, limits);
}

// ---- Rearranging trees ----

// A child made of up to four runs of old nodes with up to three new nodes between them:
//     x[0, head)  new_before  y[begin1, end1)  x[begin2, end2)  new_after  x[tail, end)
// x is the parent, and y is too except in a crossover.
struct Rearrangement {
    int head, new_before, begin1, end1, begin2, end2, new_after, tail, end;

    SR_HD static Rearrangement identity(int size) { return {size, 0, 0, 0, 0, 0, 0, size, size}; }
    // Exchanges the neighbors [first, middle) and [middle, last).
    SR_HD static Rearrangement exchange(int first, int middle, int last, int size) {
        return {first, 0, middle, last, first, middle, 0, last, size};
    }
    // Puts y[begin, end) in the place of [first, last).
    SR_HD static Rearrangement replace(int first, int last, int begin, int end, int size) {
        return {first, 0, begin, end, 0, 0, 0, last, size};
    }
    // What the other child of a crossover is made of, whose parent is y.
    SR_HD Rearrangement sibling(int size_y) const { return replace(begin1, end1, head, tail, size_y); }
    SR_HD int added() const { return new_before + new_after; }
    SR_HD int size() const { return head + end1 - begin1 + end2 - begin2 + added() + end - tail; }
    SR_HD int new_operator() const { return size() - (end - tail) - 1; }  // the last new node, just before the tail
};

// A run of nodes in a source and in the child.
struct Run {
    NodeSet target;  // its nodes in the child
    int first, shift;  // its first node in the source, and that minus its first node in the child
    SR_HD Run(int begin, int end, int at) : target(bits::below(end - begin) << at), first(begin), shift(begin - at) {}
    SR_HD NodeSet take(NodeSet source) const { return bits::rotate_right(source, shift) & target; }
};

struct Splice {
    Run run[4];
    SR_HD explicit Splice(const Rearrangement& r)
        : run{{0, r.head, 0},
              {r.begin1, r.end1, r.head + r.new_before},
              {r.begin2, r.end2, r.head + r.new_before + r.end1 - r.begin1},
              {r.tail, r.end, r.size() - (r.end - r.tail)}} {}
    SR_HD NodeSet take(NodeSet x, NodeSet y) const {
        return run[0].take(x) | run[1].take(y) | run[2].take(x) | run[3].take(x);
    }
    SR_HD Shape shape(const Shape& x, const Shape& y) const {
        return {take(x.operators, y.operators), take(x.binary, y.binary)};
    }
};

struct Plan {
    Rearrangement nodes;
    bool adds_binary = false;  // the new operator, if there is one
    int exchanged = -1;        // if not -1, finally exchange this node and the next one
};

SR_HD bool satisfies_constraints(const Plan& plan, const Shape& x, const Shape& y, const Limits& limits) {
    const int size = plan.nodes.size();
    if (size > limits.maxsize) return false;
    Shape shape = Splice(plan.nodes).shape(x, y);
    if (plan.nodes.added()) {
        shape.operators |= 1u << plan.nodes.new_operator();
        shape.binary |= NodeSet(plan.adds_binary) << plan.nodes.new_operator();
    }
    return satisfies_constraints(shape, size, limits);
}

// Stalls on memory cost more than instructions here, so constants are read and written in batches of fixed size.
struct Constants {
    float value[MAX_CONSTANTS];
    SR_HD void write(Tree& tree) const {
#pragma unroll
        for (int k = 0; k < MAX_CONSTANTS; ++k) tree.constant[k] = value[k];
    }
};

// Where the constants of a child come from.
struct ConstantOrigins {
    uint64_t slots;       // 4 bits for each: its number in the source
    int from_y, until_y;  // these come from y and the others from x
    SR_HD Constants read(const Tree& x, const Tree& y) const {
        Constants out;
#pragma unroll
        for (int k = 0; k < MAX_CONSTANTS; ++k)
            out.value[k] = (k >= from_y && k < until_y ? y : x).constant[(slots >> (4 * k)) & 15];
        return out;
    }
};

// Writes the nodes, the size and the number of constants of a child, except for new nodes. `constants` are the CONSTANT
// nodes of the child, new ones included.
SR_HD ConstantOrigins write_nodes(const Plan& plan, const Splice& splice, const Layout& x, const Layout& y,
                                  NodeSet constants, Tree& child) {
    NodePlanes planes;
    const NodeSet exchanged = plan.exchanged < 0 ? 0 : 1u << plan.exchanged;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const NodeSet plane = splice.take(x.planes.word[k], y.planes.word[k]);
        const NodeSet differs = ((plane >> 1) ^ plane) & exchanged;
        planes.word[k] = plane ^ (differs | differs << 1);
    }
    planes.write(child, plan.nodes.size(), bits::count(constants));

    ConstantOrigins origins{0, 0, 0};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const Run& run = splice.run[k];
        const NodeSet source = k == 1 ? y.constants : x.constants;
        const int first = bits::count(source & bits::below(run.first));
        const int at = bits::count(constants & bits::below(run.first - run.shift));
        const int length = bits::count(constants & run.target);
        origins.slots |= ((0xedcba9876543210u >> (4 * first)) & ((uint64_t(1) << (4 * length)) - 1)) << (4 * at);
        if (k == 1) origins.from_y = at, origins.until_y = at + length;
    }
    return origins;
}

// ---- Random trees ----

SR_HD Node random_leaf(Rng& rng, int n_features) {  // a constant half of the time
    const int feature = rng.below(2 * n_features);
    return feature < n_features ? Node(FEATURE + feature) : CONSTANT;
}
SR_HD Node random_operator(Rng& rng, bool binary) {
    return Node((binary ? BINARY : 0) + rng.below(binary ? NUM_BINARY : NUM_UNARY));
}
// Every operator with an allowed number of operands is equally likely.
SR_HD bool random_operator_is_binary(Rng& rng) { return rng.below(NUM_UNARY + NUM_BINARY) >= NUM_UNARY; }

// Replaces a random leaf by a random operator with random leaves, up to `rounds` times or until the tree has `limit`
// nodes. Then draws every constant.
SR_HD void grow(Rng& rng, int n_features, int rounds, int limit, Tree& tree) {
    NodeSet leaves = 1;
    int size = 1;
    for (int round = 0; round < rounds && size < limit; ++round) {
        const bool binary_fits = limit - size >= 2;
        if (NUM_UNARY == 0 && !binary_fits) break;
        const int operands = 1 + (binary_fits && random_operator_is_binary(rng));
        const int at = Choices{rng.u32()}.pick(leaves);
        for (int i = size - 1; i > at; --i) tree.node[i + operands] = tree.node[i];
        for (int k = 0; k < operands; ++k) tree.node[at + k] = random_leaf(rng, n_features);
        tree.node[at + operands] = random_operator(rng, operands == 2);
        leaves = (leaves & bits::below(at)) | bits::below(operands) << at | (leaves >> (at + 1)) << (at + 1 + operands);
        size += operands;
    }
    tree.size = uint8_t(size);
    tree.n_constants = 0;
    for (int i = 0; i < size; ++i)
        if (is_constant(tree.node[i])) tree.constant[tree.n_constants++] = rng.normal();
}

// Start from the constant 0 and add up to three operators. With k operators the tree has at most k + 1 levels.
SR_HD Tree initial_tree(Rng& rng, const SearchOptions& options, int n_features) {
    Tree tree = {};
    tree.node[0] = CONSTANT;
    const int rounds = options.maxdepth < 4 ? options.maxdepth - 1 : 3;
    grow(rng, n_features, rounds, options.maxsize, tree);
    if (tree.size == 1) tree.constant[0] = 0.0f;
    return tree;
}

// ---- Simplification ----

SR_HD bool is_finite(float x) { return fabsf(x) <= FLT_MAX; }

// Applies an operator to constants. A unary operator ignores r.
SR_HD float apply_operator(Node n, float l, float r) {
    if (is_binary(n)) {
        switch (binary_index(n)) {
#define SR_CASE(Id, ...) case binary_id::Id: return op::Id::eval(l, r);
            SR_BINARY_OPS(SR_CASE)
#undef SR_CASE
        }
    }
    switch (unary_index(n)) {
#define SR_CASE(Id, ...) case unary_id::Id: return op::Id::eval(l);
        SR_UNARY_OPS(SR_CASE)
#undef SR_CASE
    }
    return 0.0f;
}

// Replaces every operator on constants by its value, if that is finite.
SR_HD bool fold_constants(Tree& tree) {
    int size = 0, n_constants = 0, next_constant = 0;
    for (int i = 0; i < tree.size; ++i) {
        const Node n = tree.node[i];
        const int operands = arity(n);
        if (is_constant(n)) tree.constant[n_constants++] = tree.constant[next_constant++];
        // An operand is a constant exactly if its last node is, and then that node is all of it.
        if (operands > 0 && is_constant(tree.node[size - 1]) && is_constant(tree.node[size - operands])) {
            const float l = tree.constant[n_constants - operands], r = tree.constant[n_constants - 1];
            const float value = apply_operator(n, l, r);
            if (is_finite(l) && is_finite(r) && is_finite(value)) {
                size -= operands - 1;
                n_constants -= operands - 1;
                tree.constant[n_constants - 1] = value;
                continue;
            }
        }
        tree.node[size++] = n;
    }
    const bool changed = size < tree.size;
    tree.size = uint8_t(size);
    tree.n_constants = uint8_t(n_constants);
    return changed;
}

// The binary operator with this name, or CONSTANT, which is no operator.
constexpr bool same_name(const char* a, const char* b) { return *a == *b && (*a == 0 || same_name(a + 1, b + 1)); }
constexpr Node binary_operator_named(const char* name) {
#define SR_MATCH(Id, token, ...) \
    if (same_name(name, token)) return Node(BINARY + binary_id::Id);
    SR_BINARY_OPS(SR_MATCH)
#undef SR_MATCH
    return CONSTANT;
}
namespace mergeable {
constexpr Node ADD = binary_operator_named("add");
constexpr Node SUB = binary_operator_named("sub");
constexpr Node MUL = binary_operator_named("mul");
}

template <class T> SR_HD void move_down(T* values, int begin, int end, int by) {
    for (int i = begin; i < end; ++i) values[i - by] = values[i];
}

SR_HD int count_constants(const Tree& tree, int begin, int end) {
    int count = 0;
    for (int i = begin; i < end; ++i) count += is_constant(tree.node[i]);
    return count;
}

SR_HD int subtree_begin(const Tree& tree, int root) {
    int i = root;
    for (int missing = arity(tree.node[i]); missing > 0;) missing += arity(tree.node[--i]) - 1;
    return i;
}

// Merges constants in nested sums, products and differences, like combine_node in simplify.rs.
SR_HD bool combine_constants(Tree& tree) {
    using namespace mergeable;
    if (ADD == CONSTANT && SUB == CONSTANT && MUL == CONSTANT) return false;
    Node* const node = tree.node;
    float* const constant = tree.constant;
    const int old_size = tree.size;
    bool changed = false;
    int next_constant = 0;
    // Each operator takes its operands from the last subtrees of the finished prefix.
    tree.size = tree.n_constants = 0;
    for (int i = 0; i < old_size; ++i) {
        const Node n = node[i];
        if (is_constant(n)) constant[tree.n_constants++] = constant[next_constant++];
        node[tree.size++] = n;
        if (!is_binary(n) || (n != ADD && n != SUB && n != MUL)) continue;

        const int end = tree.size;  // the operator is node[end - 1]
        const int right = subtree_begin(tree, end - 2);
        const bool left_is_constant = is_constant(node[right - 1]);
        const int left_slot = tree.n_constants - 1 - count_constants(tree, right, end);  // if left_is_constant
        if (n == SUB && left_is_constant) {
            if (node[end - 2] != SUB) continue;
            const int inner_right = subtree_begin(tree, end - 3);
            const float a = constant[left_slot];
            if (is_constant(node[inner_right - 1])) {  // a - (b - x) = x - (b - a)
                const float b = constant[left_slot + 1], merged = b - a;
                if (!is_finite(a) || !is_finite(b) || !is_finite(merged)) continue;
                move_down(node, right + 1, end - 2, 2);
                node[end - 4] = CONSTANT;
                move_down(constant, left_slot + 2, tree.n_constants, 2);
                constant[tree.n_constants - 2] = merged;
            } else if (is_constant(node[end - 3])) {  // a - (x - b) = (a + b) - x
                const float b = constant[tree.n_constants - 1], merged = a + b;
                if (!is_finite(a) || !is_finite(b) || !is_finite(merged)) continue;
                constant[left_slot] = merged;
            } else {
                continue;
            }
            node[end - 3] = SUB;
        } else {
            if (left_is_constant) {  // a + x = x + a
                const float a = constant[left_slot];
                move_down(node, right, end - 1, 1);
                node[end - 2] = CONSTANT;
                move_down(constant, left_slot + 1, tree.n_constants, 1);
                constant[tree.n_constants - 1] = a;
                changed = true;
            }
            if (!is_constant(node[end - 2]) || node[end - 3] != n) continue;
            // (a . x) . b or (x . a) . b, where the inner operator is node[end - 3].
            const int inner_right = subtree_begin(tree, end - 4);
            const bool inner_left_is_constant = is_constant(node[inner_right - 1]);
            if (!inner_left_is_constant && !is_constant(node[end - 4])) continue;
            const int inner_slot = tree.n_constants - 2 -
                                   (inner_left_is_constant ? count_constants(tree, inner_right, end - 3) : 0);
            const float a = constant[inner_slot], b = constant[tree.n_constants - 1];
            const float merged = n == MUL ? a * b : n == SUB && inner_left_is_constant ? a - b : a + b;
            if (!is_finite(a) || !is_finite(b) || !is_finite(merged)) continue;
            constant[inner_slot] = merged;
        }
        tree.size -= 2;
        tree.n_constants -= 1;
        changed = true;
    }
    return changed;
}

SR_HD bool simplify(Tree& tree) {
    const bool folded = fold_constants(tree);
    return combine_constants(tree) || folded;
}

// ---- Mutation ----

SR_HD int sample_mutation(Rng& rng, const SearchOptions& options, int n_features, const Layout& tree) {
    float weight[mutation::COUNT];
#pragma unroll
    for (int k = 0; k < mutation::COUNT; ++k) weight[k] = options.mutation_weight[k];
    const int n_constants = bits::count(tree.constants);
    if (tree.operators == 0) {  // the other rules do not apply to a single leaf
        weight[mutation::Operator] = weight[mutation::Swap] = weight[mutation::Delete] = weight[mutation::Simplify] = 0;
        if (n_constants) weight[mutation::Feature] = 0;
        else weight[mutation::Constant] = 0;
    } else {
        if (tree.binary == 0) weight[mutation::Swap] = 0;
        weight[mutation::Constant] *= float(n_constants < 8 ? n_constants : 8) / 8;
        if (n_features <= 1) weight[mutation::Feature] = 0;
        if (tree.size >= options.maxsize) weight[mutation::Add] = weight[mutation::Insert] = 0;
        if (!options.should_simplify) weight[mutation::Simplify] = 0;
    }
    float total = 0;
#pragma unroll
    for (int k = 0; k < mutation::COUNT; ++k) total += weight[k];
    float target = rng.uniform() * total;
    int kind = mutation::COUNT - 1;
#pragma unroll
    for (int k = 0; k < mutation::COUNT - 1; ++k) {
        if (kind == mutation::COUNT - 1 && target < weight[k]) kind = k;
        target -= weight[k];
    }
    return kind;
}

// Operators that have an operator as an operand.
SR_HD NodeSet rotation_roots(const Layout& tree) {
    NodeSet roots = tree.operators & (tree.operators << 1);  // the last operand's root comes just before
    // An operator followed by a leaf is a left operand. Its parent is the next node that restores the stack height:
    // a 1 added just behind the operand carries that far.
    NodeSet left_operands = tree.operators & ~(tree.operators >> 1) & ~(1u << (tree.size - 1));
    for (int h = 1; left_operands; ++h) {
        const NodeSet level = tree.at_height(h);
        roots |= (~level + ((left_operands & level) << 1)) & level;
        left_operands &= ~level;
    }
    return roots;
}

// The nodes from which each structural mutation starts. Add chooses between a leaf and the root later.
SR_HD NodeSet mutation_targets(int kind, const Layout& tree) {
    switch (kind) {
        case mutation::Swap: return tree.binary;
        case mutation::Rotate: return rotation_roots(tree);
        case mutation::Add: return tree.nodes() & ~tree.operators;
        case mutation::Insert: return tree.nodes();
        case mutation::Delete: return tree.operators;
        default: return 0;
    }
}

// Rotates along the edge between `root` and one of its operands, the pivot: the root takes over one of the pivot's
// operands, and the pivot takes the root's place. The root's subtree starts at `begin`, its last operand at `right`.
SR_HD Plan rotate(Choices& choose, const Layout& tree, int root, int begin, int right) {
    const bool root_is_binary = tree.is_binary(root);
    int pivot = root - 1;
    if (root_is_binary) {
        const bool left_fits = (tree.operators >> (right - 1)) & 1, right_fits = (tree.operators >> pivot) & 1;
        if (left_fits && (!right_fits || choose.coin())) pivot = right - 1;
    }
    const bool pivot_is_binary = tree.is_binary(pivot);
    const int pivot_right = pivot_is_binary ? tree.right_begin(pivot) : 0;
    const bool takes_right = pivot_is_binary && choose.coin();
    if (root_is_binary && pivot == root - 1 && takes_right)  // x (y z pivot) root becomes y (x z root) pivot
        return {Rearrangement::exchange(begin, right, pivot_right, tree.size), false, pivot};
    // Whatever follows the operand that the root takes, up to the pivot, moves behind the root.
    const int moved = pivot_is_binary && !takes_right ? pivot_right : pivot;
    return {Rearrangement::exchange(moved, pivot + 1, root + 1, tree.size)};
}

SR_HD Plan plan_mutation(Choices choose, int kind, const Layout& tree, NodeSet targets) {
    const int size = tree.size;
    if (targets == 0) return {Rearrangement::identity(size)};
    const bool extends_root = kind == mutation::Add && choose.coin();
    const int root = extends_root ? size - 1 : choose.pick(targets);
    const int begin = tree.begin(root), right = tree.is_binary(root) ? tree.right_begin(root) : begin;
    if (kind == mutation::Rotate) return rotate(choose, tree, root, begin, right);
    if (kind == mutation::Swap) return {Rearrangement::exchange(begin, right, root, size)};
    if (kind == mutation::Delete) {
        const bool keeps_left = tree.is_binary(root) && choose.coin();
        return {Rearrangement::replace(begin, root + 1, keeps_left ? begin : right, keeps_left ? right : root, size)};
    }
    const bool binary = choose.below(NUM_UNARY + NUM_BINARY) >= NUM_UNARY;
    if (kind == mutation::Add && !extends_root)
        return {{root, binary ? 3 : 2, 0, 0, 0, 0, 0, root + 1, size}, binary};
    const bool leaf_goes_first = binary && choose.coin();
    const int new_after = binary && !leaf_goes_first ? 2 : 1;
    return {{begin, leaf_goes_first, begin, root + 1, 0, 0, new_after, root + 1, size}, binary};
}

// Two independent N(0, 1) numbers.
SR_HD void two_normals(Rng& rng, float (&out)[2]) {
    const float radius = sqrtf(-2.0f * logf((float(rng.u32() >> 8) + 1.0f) * 0x1p-24f));
    const float half_turns = 2.0f * rng.uniform();
    out[0] = radius * cospif(half_turns);
    out[1] = radius * sinpif(half_turns);
}

// Draws a random change to a, or exchanges random subtrees of a and b if crosses. Only a crossover uses b and
// writes sibling. The children are undefined on failure. Lanes that mutate and lanes that cross share the reading
// and writing of trees.
SR_HD Proposal propose(Rng& stream, const SearchOptions& options, int n_features, bool crosses, const Tree& a,
                       const Tree& b, float temperature, Tree& child, Tree& sibling) {
    Rng rng = stream;
    const Tree& donor = crosses ? b : a;
    const Layout tree = layout(a), other = layout(donor);
    const int kind = crosses ? int(mutation::COUNT) : sample_mutation(rng, options, n_features, tree);
    const bool keeps_loss = kind == mutation::Nothing || kind == mutation::Simplify;
    const NodeSet targets = mutation_targets(kind, tree);
    Plan plan;
    bool fits = false;
    for (int attempt = 0; attempt < MAX_ATTEMPTS && !fits; ++attempt) {
        if (kind == mutation::Randomize) {
            child.node[0] = random_leaf(rng, n_features);
            grow(rng, n_features, MAX_NODES, 1 + rng.below(options.maxsize), child);
            fits = satisfies_constraints(child, options);
            continue;
        }
        if (crosses) {
            const int root = rng.below(tree.size), donor_root = rng.below(other.size);
            plan = {Rearrangement::replace(tree.begin(root), root + 1, other.begin(donor_root), donor_root + 1,
                                           tree.size)};
        } else {
            plan = plan_mutation({rng.u32()}, kind, tree, targets);
        }
        fits = keeps_loss || satisfies_constraints(plan, tree, other, options);
        // Both children must fit, even when the caller only keeps the first.
        if (crosses && fits) fits = satisfies_constraints(Plan{plan.nodes.sibling(other.size)}, other, tree, options);
    }
    if (!fits || kind == mutation::Randomize) {
        stream = rng;
        return fits ? Proposal::Evaluate : Proposal::Failed;
    }

    // New leaves come just before the new operator, except for one that goes in front of an old subtree.
    const int new_leaves = plan.nodes.added() - 1, new_operator = plan.nodes.new_operator();
    const int new_leaf[2] = {plan.nodes.new_before == 1 ? plan.nodes.head : new_operator - 1, new_operator - 2};
    Node leaf[2] = {};
    NodeSet new_constants = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        if (k >= new_leaves) continue;
        leaf[k] = random_leaf(rng, n_features);
        if (is_constant(leaf[k])) new_constants |= 1u << new_leaf[k];
    }

    // Mutations of a single node keep the shape and are written over the copy at the end.
    const NodeSet candidates = kind == mutation::Operator ? tree.operators
                               : kind == mutation::Feature && n_features > 1
                                   ? tree.nodes() & ~tree.operators & ~tree.constants
                                   : 0;
    int changed = -1;
    Node changed_to = 0;
    if (candidates) {
        changed = Choices{rng.u32()}.pick(candidates);
        if (kind == mutation::Operator) {
            changed_to = random_operator(rng, tree.is_binary(changed));
        } else {
            const int old = feature_index(tree.planes.node(changed)), other_feature = rng.below(n_features - 1);
            changed_to = Node(FEATURE + other_feature + (other_feature >= old));
        }
    }

    const Splice splice(plan.nodes);
    const NodeSet constants = splice.take(tree.constants, other.constants) | new_constants;
    const ConstantOrigins origins = write_nodes(plan, splice, tree, other, constants, child);
    ConstantOrigins sibling_origins{0, 0, 0};
    if (crosses) {
        const Plan sibling_plan{plan.nodes.sibling(other.size)};
        const Splice sibling_splice(sibling_plan.nodes);
        sibling_origins = write_nodes(sibling_plan, sibling_splice, other, tree,
                                      sibling_splice.take(other.constants, tree.constants), sibling);
    }
    Constants values = origins.read(a, donor), sibling_values;
    if (crosses) sibling_values = sibling_origins.read(donor, a);
    if (kind == mutation::Constant) {
        const float max_change = options.perturbation_factor * fmaxf(temperature, 0.0f) + 1.1f;
        const float factor = expf(logf(max_change) * (rng.coin() ? rng.uniform() : -rng.uniform()));
        const bool negate = rng.uniform() > options.probability_negate_constant;
        const int i = rng.below(bits::count(constants));
#pragma unroll
        for (int k = 0; k < MAX_CONSTANTS; ++k)
            if (k == i) values.value[k] *= negate ? -factor : factor;
    }
    values.write(child);
    if (crosses) sibling_values.write(sibling);

    if (new_leaves >= 0) {
        child.node[new_operator] = random_operator(rng, plan.adds_binary);
        float value[2];
        if (new_constants) two_normals(rng, value);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            if (k >= new_leaves) continue;
            child.node[new_leaf[k]] = leaf[k];
            if (is_constant(leaf[k])) child.constant[bits::count(constants & bits::below(new_leaf[k]))] = value[k];
        }
    } else if (changed >= 0) {
        child.node[changed] = changed_to;
    } else if (kind == mutation::Simplify) {
        simplify(child);
    }
    stream = rng;
    return keeps_loss ? Proposal::KeepLoss : Proposal::Evaluate;
}

// ---- Selection and acceptance ----

// The baseline predicts zero. A non-finite loss counts as missing.
SR_HD float loss_to_cost(const SearchOptions& options, float loss, int size, float baseline_loss) {
    const bool has_baseline = options.use_baseline && is_finite(baseline_loss) && baseline_loss >= 0.01f;
    return loss / (has_baseline ? baseline_loss : 0.01f) + options.parsimony * float(size);
}

// 0 for the best of n. Place k has weight p (1 - p)^k.
SR_HD int tournament_place(Rng& rng, const SearchOptions& options, int n) {
    const float q = 1.0f - options.tournament_selection_p;
    float beyond_last = 1.0f;
    for (int k = 0; k < n; ++k) beyond_last *= q;
    const float x = beyond_last + (1.0f - beyond_last) * (float(rng.u32()) * 0x1p-32f);
    int place = 0;
    for (float bound = q; place < n - 1 && x < bound; bound *= q) ++place;
    return place;
}

// normalized_frequency[s - 1] belongs to size s. A child whose cost is NaN is rejected, but any other NaN accepts.
SR_HD bool accept_mutation(Rng& rng, const SearchOptions& options, float old_cost, float new_cost, int old_size,
                           int new_size, float temperature, const float* normalized_frequency) {
    if (new_cost != new_cost) return false;
    float probability = 1.0f;
    if (options.annealing) probability *= expf(-(new_cost - old_cost) / (temperature * options.alpha));
    if (options.use_frequency) {
        auto frequency = [&](int size) {
            return size > 0 && size <= options.maxsize ? normalized_frequency[size - 1] : 1e-6f;
        };
        probability *= frequency(old_size) / frequency(new_size);
    }
    const float u = (float(rng.u32()) + 1.0f) * 0x1p-32f;  // (0, 1], so a probability of 0 always rejects
    return !(probability < u);
}

}  // namespace sr
