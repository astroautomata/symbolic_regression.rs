// Formulas and random numbers, for host and device code.
#pragma once

#include "opset.cuh"

namespace sr {

constexpr int MAX_NODES = 30;
constexpr int MAX_CONSTANTS = (MAX_NODES + 1) / 2;  // every constant is a leaf, and a tree has at most this many leaves
constexpr int MAX_FEATURES = 128;

// Node byte:  0x00..0x3f unary operator | 0x40..0x7e binary operator | 0x7f constant | 0x80..0xff feature
using Node = uint8_t;
constexpr Node BINARY = 0x40;
constexpr Node CONSTANT = 0x7f;
constexpr Node FEATURE = 0x80;

SR_HD bool is_leaf(Node n) { return n >= CONSTANT; }
SR_HD bool is_constant(Node n) { return n == CONSTANT; }
SR_HD bool is_feature(Node n) { return n >= FEATURE; }
SR_HD bool is_binary(Node n) { return n >= BINARY && n < CONSTANT; }
SR_HD int arity(Node n) { return is_leaf(n) ? 0 : 1 + (n >> 6); }
SR_HD int unary_index(Node n) { return n; }
SR_HD int binary_index(Node n) { return n - BINARY; }
SR_HD int feature_index(Node n) { return n - FEATURE; }

// Postfix order: operands before their operator, left operand before right, root last. A subtree is a contiguous
// range of nodes, and its constants are a contiguous range of `constant`.
struct Tree {
    Node node[MAX_NODES];
    uint8_t size;                   // 1..MAX_NODES; this is also the complexity
    uint8_t n_constants;
    float constant[MAX_CONSTANTS];  // values of the CONSTANT nodes, in postfix order
};
static_assert(MAX_NODES % 4 == 2 && sizeof(Tree) == MAX_NODES + 2 + 4 * MAX_CONSTANTS);

struct Formula {
    Tree tree;
    float loss;  // mean squared error
};

// PCG32.
struct Rng {
    uint64_t state, increment;

    // Streams that differ only in their increment are correlated, so the starting state depends on the index too.
    SR_HD static Rng stream(uint64_t seed, uint64_t index) {
        return {scramble(seed ^ scramble(index)), scramble(~index) | 1};
    }
    SR_HD uint32_t u32() {
        const uint64_t old = state;
        state = old * 6364136223846793005ULL + increment;
        const uint32_t shifted = uint32_t(((old >> 18) ^ old) >> 27), turn = uint32_t(old >> 59);
        return (shifted >> turn) | (shifted << ((32 - turn) & 31));
    }
    SR_HD float uniform() { return float(u32() >> 8) * 0x1p-24f; }                       // [0, 1)
    SR_HD int below(int n) { return int((uint64_t(u32()) * uint32_t(n)) >> 32); }        // 0..n-1
    SR_HD bool coin() { return u32() >> 31; }
    SR_HD float normal() {
        const float u = (float(u32() >> 8) + 1.0f) * 0x1p-24f;                           // (0, 1]
        return ::sqrtf(-2.0f * ::logf(u)) * ::cosf(6.28318530718f * uniform());
    }

private:
    SR_HD static uint64_t scramble(uint64_t x) {  // SplitMix64
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }
};

// Where the operands of every operator are, and which value belongs to every CONSTANT node.
struct Children { int left[MAX_NODES], right[MAX_NODES], constant_slot[MAX_NODES]; };

inline Children link_children(const Tree& tree) {
    Children links{};
    int stack[MAX_NODES], top = 0, slot = 0;
    for (int i = 0; i < tree.size; ++i) {
        const Node n = tree.node[i];
        if (is_constant(n)) links.constant_slot[i] = slot++;
        if (is_binary(n)) links.right[i] = stack[--top];
        if (!is_leaf(n)) links.left[i] = stack[--top];
        stack[top++] = i;
    }
    return links;
}

}  // namespace sr
