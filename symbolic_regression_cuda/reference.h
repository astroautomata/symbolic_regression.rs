// Formulas on the host: their loss, and how they are printed.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "data.cuh"
#include "tree.cuh"

namespace sr {

// The mean squared error, and whether every node is finite on every row.
template <class T> struct Evaluation {
    T loss = 0;
    bool valid = true;
};

// Keep every node's value so the tests can also differentiate the formula.
template <class T, class M>
bool reference_row(const Tree& tree, const HostData& data, const Children& links, int r, T* value) {
    for (int i = 0; i < tree.size; ++i) {
        const Node n = tree.node[i];
        const T left = is_leaf(n) ? T(0) : value[links.left[i]];
        const T right = is_binary(n) ? value[links.right[i]] : T(0);
        if (is_constant(n)) value[i] = tree.constant[links.constant_slot[i]];
        else if (is_feature(n)) value[i] = data.x[size_t(feature_index(n)) * data.rows + r];
        else if (is_binary(n))
            value[i] = visit_binary<T>(binary_index(n), [&](auto o) { return o.template eval<M>(left, right); });
        else value[i] = visit_unary<T>(unary_index(n), [&](auto o) { return o.template eval<M>(left); });
        if (!std::isfinite(value[i])) return false;
    }
    return true;
}

template <class T, class M = Math> Evaluation<T> evaluate_reference(const Tree& tree, const HostData& data) {
    const Children links = link_children(tree);
    Evaluation<T> out;
    for (int r = 0; r < data.rows; ++r) {
        T value[MAX_NODES];
        if (!reference_row<T, M>(tree, data, links, r, value)) return {out.loss, false};
        const T residual = value[tree.size - 1] - T(data.y[r]);
        out.loss += residual * residual;
    }
    out.loss /= data.rows;
    out.valid = std::isfinite(out.loss);
    return out;
}

inline bool losses_agree(double a, double b, double tolerance) {
    if (!std::isfinite(a) || !std::isfinite(b)) return std::isfinite(a) == std::isfinite(b);
    return std::fabs(a - b) <= tolerance * std::max(std::fabs(a), std::fabs(b));
}

inline std::string to_infix(const Tree& tree) {
    std::vector<std::string> stack;
    int slot = 0;
    for (int i = 0; i < tree.size; ++i) {
        const Node n = tree.node[i];
        if (is_constant(n)) {
            char text[32];
            snprintf(text, sizeof text, "%.9g", tree.constant[slot++]);
            stack.push_back(text);
        } else if (is_feature(n)) {
            stack.push_back("x" + std::to_string(feature_index(n)));
        } else if (is_binary(n)) {
            const std::string r = stack.back();
            stack.pop_back();
            const auto name = visit_binary<std::string>(binary_index(n), [](auto o) { return o.name; });
            stack.back() = name + "(" + stack.back() + ", " + r + ")";
        } else {
            const auto name = visit_unary<std::string>(unary_index(n), [](auto o) { return o.name; });
            stack.back() = name + "(" + stack.back() + ")";
        }
    }
    return stack.back();
}

}  // namespace sr
