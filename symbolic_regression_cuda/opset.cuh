// The operators. The kernels, the reference on the host, the random changes and the printing are all generated from the
// two lists in SR_OPSET, so other operators only need another list.
//
//   SR_UNARY_OPS(X)   X(Id, "name", value, d_dx, traits)           x: operand,     y: value
//   SR_BINARY_OPS(X)  X(Id, "name", value, d_dl, d_dr, traits)     l, r: operands, y: value
//
// `value` and the derivatives are expressions over a scalar type T that call math functions through M. Write a
// derivative that is always +1 or -1 as PlusOne{} or MinusOne{} so evaluators can skip the multiply.
//
// Traits:
//   HIDES_NONFINITE  on the device, a non-finite operand can give a finite value, so evaluators must check the operands
//   QUICK_RANGE      evaluators may use QuickMath for operands that pass its range test. Only for an operator whose
//                    value is a single call of M::sin, M::cos or M::div, and whose derivatives call them with the same
//                    x or r. All other operators use Math.
#pragma once

#include <cmath>
#include <cstdint>
#include <type_traits>

#ifndef SR_OPSET
#define SR_OPSET "opsets/common.inc"
#endif

#ifdef __CUDACC__
#define SR_HD __host__ __device__ __forceinline__
#else
#define SR_HD inline
#endif

namespace sr {

enum Traits : unsigned { NO_TRAITS = 0, HIDES_NONFINITE = 1, QUICK_RANGE = 2 };

struct PlusOne {};
struct MinusOne {};

template <class T> SR_HD T chain(T adjoint, PlusOne) { return adjoint; }
template <class T> SR_HD T chain(T adjoint, MinusOne) { return -adjoint; }
template <class T> SR_HD T chain(T adjoint, T derivative) { return adjoint * derivative; }

// Accurate for every argument: within 2 ulp on the device, libm on the host. Division is IEEE division, except that on
// the device a non-finite divisor gives NaN, so that a quotient of 0 cannot hide it.
struct Math {
    SR_HD static double sin(double x) { return ::sin(x); }
    SR_HD static double cos(double x) { return ::cos(x); }
    SR_HD static double exp(double x) { return ::exp(x); }
    SR_HD static double log(double x) { return ::log(x); }
    SR_HD static double sqrt(double x) { return ::sqrt(x); }
    SR_HD static double tanh(double x) { return ::tanh(x); }
    SR_HD static double div(double l, double r) { return l / r; }

    SR_HD static float sin(float x) { return ::sinf(x); }
    SR_HD static float cos(float x) { return ::cosf(x); }
    SR_HD static float exp(float x) { return ::expf(x); }
    SR_HD static float log(float x) { return ::logf(x); }
    SR_HD static float sqrt(float x) { return ::sqrtf(x); }
    SR_HD static float tanh(float x) { return ::tanhf(x); }
    SR_HD static float div(float l, float r) {
#ifdef __CUDA_ARCH__
        return isfinite(r) ? l / r : NAN;
#else
        return l / r;
#endif
    }
};

// Cheaper device versions for operands that pass RangeTest: sin and cos within 2e-7, div within 2 ulp.
struct QuickMath : Math {
#ifdef __CUDA_ARCH__
    using Math::cos;
    using Math::div;
    using Math::sin;

    // Both subtract the multiple of pi (sin) or odd multiple of pi/2 (cos) nearest to x and take the sine of the rest.
    SR_HD static float sin(float x) {
        const float turns = RangeTest::sin(x);
        return odd_sine(remainder(x, turns - ROUND), turns);
    }
    SR_HD static float cos(float x) {
        const float turns = RangeTest::cos(x);
        return odd_sine(remainder(x, turns - ROUND_ODD + 0.5f * UNIT), turns);
    }
    // One Newton step on the hardware reciprocal, which is 0 or infinite unless |r| is in [2^-126, 2^126].
    SR_HD static float div(float l, float r) {
        const float inverse = reciprocal(r), quotient = l * inverse;
        return fmaf(fmaf(-r, quotient, l), inverse, quotient);
    }

    // The bits of OUTSIDE are clear in the result of these functions if the ones above are accurate, and one of them is
    // set if they are not. So one test on the OR of many results covers all of them.
    static constexpr unsigned OUTSIDE = 0xbff00000u;
    struct RangeTest {
        // The number of whole half turns in x, in the low bits. It reaches OUTSIDE for |x| between 1e6 and 1.7e6.
        SR_HD static float sin(float x) { return fmaf(x, UNIT_PER_RADIAN, ROUND); }
        SR_HD static float cos(float x) { return __fmaf_rd(x, UNIT_PER_RADIAN, ROUND_ODD); }
        // r times its reciprocal, subtracted from 3.125: within an ulp of 2.125, or 3.125, or not finite.
        SR_HD static float div(float, float r) { return fmaf(-r, reciprocal(r), 3.125f); }
    };

protected:
    static constexpr float UNIT = 0x1p-22f;  // one half turn: the last bit of a float in [2, 4)
    static constexpr float UNIT_PER_RADIAN = 0.318309886f * UNIT;
    static constexpr float ROUND = 2.125f, ROUND_ODD = ROUND + UNIT;

    SR_HD static float reciprocal(float x) {
        float inverse;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inverse) : "f"(x));
        return inverse;
    }
    SR_HD static float remainder(float x, float turns) {
        return fmaf(turns, 8.74227766e-8f / UNIT, fmaf(turns, -3.14159274f / UNIT, x));
    }
    // Sine for |r| <= pi/2, negated if `turns` is odd by adding its last bit to the sign bit.
    SR_HD static float odd_sine(float r, float turns) {
        const float s = r * r;
        float u = fmaf(2.60831598e-6f, s, -1.98106907e-4f);
        u = fmaf(u, s, 8.33307858e-3f);
        u = fmaf(u, s, -1.66666597e-1f);
        u = fmaf(s * u, r, r);
        return __uint_as_float(__float_as_uint(u) + (__float_as_uint(turns) << 31));
    }
#else
    static constexpr unsigned OUTSIDE = 0;
    struct RangeTest : Math {};
#endif
};

}  // namespace sr

#include SR_OPSET

namespace sr {

namespace op {
#define SR_DEFINE_UNARY(Id, token, value, d_dx, traits)                                                     \
    struct Id {                                                                                             \
        static constexpr const char* name = token;                                                          \
        static constexpr bool hides_nonfinite = (traits) & HIDES_NONFINITE;                                 \
        static constexpr bool quick_range = (traits) & QUICK_RANGE;                                         \
        template <class M = Math, class T> SR_HD static T eval(T x) { return value; }                       \
        template <class M = Math, class T> SR_HD static auto dx(T x, T y) {                                 \
            (void)x; (void)y;                                                                               \
            return d_dx;                                                                                    \
        }                                                                                                   \
    };
#define SR_DEFINE_BINARY(Id, token, value, d_dl, d_dr, traits)                                              \
    struct Id {                                                                                             \
        static constexpr const char* name = token;                                                          \
        static constexpr bool hides_nonfinite = (traits) & HIDES_NONFINITE;                                 \
        static constexpr bool quick_range = (traits) & QUICK_RANGE;                                         \
        template <class M = Math, class T> SR_HD static T eval(T l, T r) { return value; }                  \
        template <class M = Math, class T> SR_HD static auto dl(T l, T r, T y) {                            \
            (void)l; (void)r; (void)y;                                                                      \
            return d_dl;                                                                                    \
        }                                                                                                   \
        template <class M = Math, class T> SR_HD static auto dr(T l, T r, T y) {                            \
            (void)l; (void)r; (void)y;                                                                      \
            return d_dr;                                                                                    \
        }                                                                                                   \
    };
SR_UNARY_OPS(SR_DEFINE_UNARY)
SR_BINARY_OPS(SR_DEFINE_BINARY)
#undef SR_DEFINE_UNARY
#undef SR_DEFINE_BINARY
}  // namespace op

#define SR_ENUMERATOR(Id, ...) Id,
namespace unary_id { enum : int { SR_UNARY_OPS(SR_ENUMERATOR) COUNT }; }
namespace binary_id { enum : int { SR_BINARY_OPS(SR_ENUMERATOR) COUNT }; }
#undef SR_ENUMERATOR

constexpr int NUM_UNARY = unary_id::COUNT;
constexpr int NUM_BINARY = binary_id::COUNT;
static_assert(NUM_UNARY <= 64 && NUM_BINARY <= 63 && NUM_UNARY + NUM_BINARY > 0);

// The math for operands that pass the range test of operator O.
template <class O> using InRange = std::conditional_t<O::quick_range, QuickMath, Math>;

// The device compilers can skip a multiplication by one and postpone a change of sign.
enum DerivativeKind { PLUS_ONE, MINUS_ONE, GENERAL };
template <class D>
constexpr DerivativeKind KIND = std::is_same_v<D, PlusOne>    ? PLUS_ONE
                                : std::is_same_v<D, MinusOne> ? MINUS_ONE
                                                              : GENERAL;
SR_HD DerivativeKind binary_derivative(int op, bool left) {
    switch (op) {
#define SR_CASE(Id, ...)                                                     \
    case binary_id::Id:                                                      \
        return left ? KIND<decltype(op::Id::dl(0.0f, 0.0f, 0.0f))> : KIND<decltype(op::Id::dr(0.0f, 0.0f, 0.0f))>;
        SR_BINARY_OPS(SR_CASE)
#undef SR_CASE
    }
    return GENERAL;
}
SR_HD DerivativeKind unary_derivative(int op) {
    switch (op) {
#define SR_CASE(Id, ...) case unary_id::Id: return KIND<decltype(op::Id::dx(0.0f, 0.0f))>;
        SR_UNARY_OPS(SR_CASE)
#undef SR_CASE
    }
    return GENERAL;
}

// Calls f(op::Id{}) for the operator with this index.
template <class T, class F> T visit_unary(int id, F&& f) {
    switch (id) {
#define SR_CASE(Id, ...) case unary_id::Id: return f(op::Id{});
        SR_UNARY_OPS(SR_CASE)
#undef SR_CASE
    }
    return T{};
}
template <class T, class F> T visit_binary(int id, F&& f) {
    switch (id) {
#define SR_CASE(Id, ...) case binary_id::Id: return f(op::Id{});
        SR_BINARY_OPS(SR_CASE)
#undef SR_CASE
    }
    return T{};
}

}  // namespace sr
