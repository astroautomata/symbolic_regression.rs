// Arithmetic on a block of rows: operators with their derivatives, and values in banks of registers.
#pragma once

#include "tree.cuh"

namespace sr {

// When the operand that needs more space is evaluated first, saving k values at once takes at least min_nodes nodes.
SR_HD constexpr int max_pending() {
    int pending = 0;
    for (int min_nodes = 5; min_nodes <= MAX_NODES; min_nodes = 2 * min_nodes + 1) ++pending;
    return pending;
}

// Nonempty ranges of slopes, in order of first and then last, with last exclusive.
SR_HD constexpr int range_number(int slopes, int first, int last) {
    return first * slopes - first * (first - 1) / 2 + last - first - 1;
}
SR_HD constexpr int range_first(int slopes, int range) {
    int first = 0;
    while (first + 1 < slopes && range_number(slopes, first + 1, first + 2) <= range) ++first;
    return first;
}

// Each of an SM's four schedulers has 512 registers per lane to share among its warps.
constexpr int registers(int warps) { return warps <= 8 ? 255 : 512 / ((warps + 3) / 4) / 8 * 8; }

SR_HD int column_rows(int rows, int block_rows) { return (rows + block_rows - 1) / block_rows * block_rows; }

// Use 32-bit shared addresses. An explicit conversion is faster than the intrinsic in the loss interpreter.
__device__ __forceinline__ uint32_t shared_address(const void* pointer) {
    uint64_t address;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(address) : "l"(pointer));
    return uint32_t(address);
}

__device__ __forceinline__ float sum_over_lanes(float x) {
    for (int offset = 16; offset; offset >>= 1) x += __shfl_xor_sync(~0u, x, offset);
    return x;
}

template <class O, int ROWS, class... Operands>
__device__ __forceinline__ bool outside_range(bool exact, const float (&first)[ROWS], const Operands&... rest) {
    if constexpr (O::quick_range) {
        unsigned test = 0;
#pragma unroll
        for (int k = 0; k < ROWS; ++k)
            test |= __float_as_uint(O::template eval<QuickMath::RangeTest>(first[k], rest[k]...));
        return exact || (test & QuickMath::OUTSIDE);
    }
    return false;
}

template <int ROWS> struct Stored {  // a copy in thread-local memory
    float value[ROWS];
    __device__ __forceinline__ explicit Stored(const float (&x)[ROWS]) {
#pragma unroll
        for (int k = 0; k < ROWS; ++k) value[k] = x[k];
    }
};
template <class O, class... T> __device__ __noinline__ void eval_rows_any_range(float* y, int rows, const T*... x) {
    for (int k = 0; k < rows; ++k) y[k] = O::eval(x[k]...);
}

// y[k] = O(x[k]...) on all rows. y may be one of the operands. QuickMath can overflow where Math just does not,
// so a caller can request Math by setting `exact`.
template <class O, int ROWS, class... Operands>
__device__ __forceinline__ void eval_rows(bool exact, float (&y)[ROWS], const Operands&... x) {
    if constexpr (O::quick_range) {
        if (outside_range<O>(exact, x...)) {
            float result[ROWS];
            eval_rows_any_range<O>(result, ROWS, Stored<ROWS>(x).value...);
#pragma unroll
            for (int k = 0; k < ROWS; ++k) y[k] = result[k];
            return;
        }
    }
#pragma unroll
    for (int k = 0; k < ROWS; ++k) y[k] = O::template eval<InRange<O>>(x[k]...);
}

// QuickMath for derivatives, which share work with the value and with each other. Sine and cosine, within 2e-7, take
// their multiple of pi from the other function, which the value needs. Quotients, within 2 ulp, share a reciprocal.
#ifdef __CUDA_ARCH__
struct SlopeMath : QuickMath {
    using QuickMath::cos;
    using QuickMath::div;
    using QuickMath::sin;
    __device__ static float cos(float x) {
        const float turns = RangeTest::sin(x);
        return even_cosine(x, turns - ROUND, turns);
    }
    __device__ static float sin(float x) {
        const float turns = RangeTest::cos(x);
        return -even_cosine(x, turns - ROUND_ODD + 0.5f * UNIT, turns);
    }
    __device__ static float div(float l, float r) {
        const float inverse = reciprocal(r);
        return l * fmaf(fmaf(-r, inverse, 1.0f), inverse, inverse);
    }

private:
    __device__ static float even_cosine(float x, float turns, float parity) {
        const float r = fmaf(turns, 8.74227766e-8f / UNIT, fmaf(turns, -3.14159274f / UNIT, x)), s = r * r;
        float u = fmaf(2.31924023e-05f, s, -0.00138558447f);
        u = fmaf(u, s, 0.0416639782f);
        u = fmaf(u, s, -0.499999315f);
        u = fmaf(u, s, 1.0f);
        return __uint_as_float(__float_as_uint(u) + (__float_as_uint(parity) << 31));
    }
};
#else
using SlopeMath = QuickMath;
#endif
template <class O> using SlopesInRange = std::conditional_t<O::quick_range, SlopeMath, Math>;

// For operands in range. `poison` stays zero unless a non-finite intermediate result could go unnoticed.
template <class O, bool GRADIENT, int ROWS>
__device__ __forceinline__ void unary_in_range(float (&value)[ROWS], float (&derivative)[ROWS], float& poison) {
#pragma unroll
    for (int k = 0; k < ROWS; ++k) {
        const float x = value[k];
        if constexpr (O::hides_nonfinite) poison += x * 0.0f;
        value[k] = O::template eval<InRange<O>>(x);
        if constexpr (GRADIENT)
            derivative[k] = chain(derivative[k], O::template dx<SlopesInRange<O>>(x, value[k]));
    }
}

// Which derivatives of a binary operator are needed, as a set: with respect to the operand held in the accumulator, and
// with respect to the other one.
enum Needs { NEITHER, HELD, OTHER_ONLY, BOTH };

// One row of a binary operator, with math M for its value and S for its derivatives. `value` is its left or right
// operand and becomes the result. Multiply `derivative` by the derivative with respect to that operand and replace
// `other` by the derivative with respect to the other one, as requested by NEEDS.
template <class O, class M, class S, bool LEFT, int NEEDS>
__device__ __forceinline__ void apply_binary(float& value, float& derivative, float& other) {
    const float l = LEFT ? value : other, r = LEFT ? other : value;
    const float y = O::template eval<M>(l, r);
    if constexpr (NEEDS & HELD)
        derivative = LEFT ? chain(derivative, O::template dl<S>(l, r, y))
                          : chain(derivative, O::template dr<S>(l, r, y));
    if constexpr (NEEDS & OTHER_ONLY)
        other = LEFT ? chain(1.0f, O::template dr<S>(l, r, y)) : chain(1.0f, O::template dl<S>(l, r, y));
    value = y;
}
template <class O, bool LEFT, int NEEDS, bool CHECK_OTHER, int ROWS>
__device__ __forceinline__ void binary_in_range(float (&value)[ROWS], float (&derivative)[ROWS], float (&other)[ROWS],
                                                float& poison) {
#pragma unroll
    for (int k = 0; k < ROWS; ++k) {
        if constexpr (O::hides_nonfinite) {
            poison += value[k] * 0.0f;
            if constexpr (CHECK_OTHER) poison += other[k] * 0.0f;
        }
        apply_binary<O, InRange<O>, SlopesInRange<O>, LEFT, NEEDS>(value[k], derivative[k], other[k]);
    }
}
template <class O, bool LEFT, int NEEDS>
__device__ __noinline__ void binary_any_range(float* value, float* derivative, float* other, int rows) {
    for (int k = 0; k < rows; ++k) apply_binary<O, Math, Math, LEFT, NEEDS>(value[k], derivative[k], other[k]);
}

// Moves blocks of ROWS values in and out of banks of ROWS registers. A bank is part of the PTX array sr_bank, which the
// kernel declares.
template <int ROWS> struct Banks {
    static_assert(ROWS % 4 == 0);
    static constexpr int QUADS = ROWS / 4;
    using Rows = float[ROWS];
    using Slot = float4[QUADS];

    template <int BANKS> __device__ __forceinline__ static void declare_registers() {
        asm volatile(".reg .f32 sr_bank<%0>;" :: "n"(BANKS * ROWS));
    }

    template <int BANK, int K = 0, int N> __device__ __forceinline__ static void set(const float (&to)[N]) {
        asm volatile("mov.f32 sr_bank%1, %0;" :: "f"(to[K]), "n"(BANK * ROWS + K));
        if constexpr (K + 1 < N) set<BANK, K + 1>(to);
    }
    template <int BANK, int K = 0, int N> __device__ __forceinline__ static void get(float (&to)[N]) {
        asm volatile("mov.f32 %0, sr_bank%1;" : "=f"(to[K]) : "n"(BANK * ROWS + K));
        if constexpr (K + 1 < N) get<BANK, K + 1>(to);
    }
    template <int BANK, int K = 0> __device__ __forceinline__ static void set_to_one() {
        asm volatile("mov.f32 sr_bank%0, 0f3F800000;" :: "n"(BANK * ROWS + K));
        if constexpr (K + 1 < ROWS) set_to_one<BANK, K + 1>();
    }
    template <int TO, int FROM, int K = 0> __device__ __forceinline__ static void copy() {
        asm volatile("mov.f32 sr_bank%0, sr_bank%1;" :: "n"(TO * ROWS + K), "n"(FROM * ROWS + K));
        if constexpr (K + 1 < ROWS) copy<TO, FROM, K + 1>();
    }
    template <int TO, int BY, int K = 0> __device__ __forceinline__ static void multiply() {
        asm volatile("mul.f32 sr_bank%0, sr_bank%0, sr_bank%1;" :: "n"(TO * ROWS + K), "n"(BY * ROWS + K));
        if constexpr (K + 1 < ROWS) multiply<TO, BY, K + 1>();
    }
    template <int BY, int FIRST, int LAST> __device__ __forceinline__ static void scale_slopes() {
        multiply<FIRST, BY>();
        if constexpr (FIRST + 1 < LAST) scale_slopes<BY, FIRST + 1, LAST>();
    }

    template <int BY, int BASE, int SLOPES, int RANGE> __device__ __forceinline__ static void scale_range() {
        constexpr int FIRST = range_first(SLOPES, RANGE), LAST = RANGE - range_number(SLOPES, FIRST, 0);
        scale_slopes<BY, BASE + FIRST, BASE + LAST>();
    }

    template <int VALUE, int SLOPE> __device__ __forceinline__ static void start_constant(uint32_t operand) {
        Rows value;
#pragma unroll
        for (int k = 0; k < ROWS; ++k) value[k] = __uint_as_float(operand);
        set<VALUE>(value);
        set_to_one<SLOPE>();
    }
    template <int NEEDS, int VALUE, int DERIVATIVE, int OTHER>
    __device__ __forceinline__ static void finish_binary(const Rows& value, const Rows& derivative, const Rows& other) {
        set<VALUE>(value);
        if constexpr (NEEDS & HELD) set<DERIVATIVE>(derivative);
        if constexpr (NEEDS & OTHER_ONLY) set<OTHER>(other);
    }

    __device__ __forceinline__ static void load(Rows& to, const float4* from, int stride) {
#pragma unroll
        for (int q = 0; q < QUADS; ++q) {
            const float4 quad = from[q * stride];
            to[4 * q] = quad.x, to[4 * q + 1] = quad.y, to[4 * q + 2] = quad.z, to[4 * q + 3] = quad.w;
        }
    }
    __device__ __forceinline__ static void save(Slot& to, const Rows& from) {
#pragma unroll
        for (int q = 0; q < QUADS; ++q)
            to[q] = make_float4(from[4 * q], from[4 * q + 1], from[4 * q + 2], from[4 * q + 3]);
    }
    // `rows` is the address in shared memory of this lane's first row of feature 0.
    template <int BANK, int QUAD = 0>
    __device__ __forceinline__ static void load_feature(uint32_t column, uint32_t rows) {
        constexpr int K = BANK * ROWS + QUAD * 4;
        asm volatile("ld.shared.v4.f32 {sr_bank%1, sr_bank%2, sr_bank%3, sr_bank%4}, [%0+%5];"
                     :: "r"(rows + column), "n"(K), "n"(K + 1), "n"(K + 2), "n"(K + 3), "n"(QUAD * 512));
        if constexpr (QUAD + 1 < QUADS) load_feature<BANK, QUAD + 1>(column, rows);
    }
};

}  // namespace sr
