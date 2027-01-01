// Constant fitting on the device: Levenberg-Marquardt (LM) on the mean squared error, for many small trees at once.
//
// On few rows, all trees advance together in rounds of two kernels. `slope_pass` makes one pass over the rows for every
// tree that needs one, a warp per tree, and sums up the squared residuals and the normal equations. `update` handles 32
// trees per warp: it accepts or rejects the constants just tried, solves the damped normal equations in double
// precision, and queues the trees that need another pass. On more rows, and for trees with many constants, `fit_alone`
// keeps a warp on one tree until its fit is done. The last pass of a tree only sums up the loss.
//
// A pass interprets a program on ROWS rows per lane and instruction. The slopes of all constants are carried forward in
// registers, and are always those of the subtree that has just been evaluated. Most operators leave them alone:
//   - a derivative of +1 or -1 changes no slope, except for signs, which are applied once per tree;
//   - the derivative of x * c or x / c with respect to x is the same on every row, so it is applied between passes;
//   - an operator with a constant as an operand writes the slope of that constant itself.
// Only the other operators are followed by an instruction that multiplies the slopes of a range of constants.
#pragma once

#include <cfloat>
#include <type_traits>
#include <utility>

#include "data.cuh"
#include "rows.cuh"

namespace sr {

struct FitSettings {
    int steps = 5;  // trial steps; 0 only computes the loss
    int rows = 0;   // fit and score on the first `rows` rows only (a multiple of 256); 0 stands for all
    float first_damping = 1e-3f;
};

namespace fitting {

// ---- Programs ----

// What a program can do, whatever the number of constants. The accumulator is the value of the latest subtree. The held
// operand of an operator is in the accumulator; the other one is a feature, a constant or a value set aside.
// The slopes that are needed, a set of HELD and OTHER_ONLY, are added to a BinaryKind.
enum BinaryKind { BY_FEATURE = 0, BY_PENDING = 2, BY_CONSTANT = 6, BINARY_KINDS = 8 };
SR_HD constexpr int binary_form(int op, bool left, int kind) { return (op * 2 + left) * BINARY_KINDS + kind; }
constexpr int UNARY_FORMS = NUM_BINARY * 2 * BINARY_KINDS;
SR_HD constexpr int unary_form(int op, bool gradient) { return UNARY_FORMS + op * 2 + gradient; }
// The rest: load a leaf, PUSH_ after setting the accumulator aside; move the value set aside last from registers to
// local memory, or back; multiply slopes by the derivative with respect to the held or to the other operand.
enum Form {
    LOAD_FEATURE = UNARY_FORMS + NUM_UNARY * 2, PUSH_LOAD_FEATURE, LOAD_CONSTANT, PUSH_LOAD_CONSTANT,
    EVICT, REFILL, END, SCALE_HELD, SCALE_OTHER
};
static_assert(SCALE_OTHER < 1024);

// A form, then the constants first..last-1 it is about, then a feature or a place in local memory.
SR_HD constexpr uint32_t pack(int form, int first = 0, int last = 1, int leaf = 0) {
    return uint32_t(form | first << 10 | (last - 1) << 14 | leaf << 18);
}
constexpr int MAX_CODE = 2 * MAX_NODES + 4;
static_assert(MAX_CODE <= 64);

// A factor that all slopes of a range of constants share on every row: the derivative of an operator with respect to
// one operand while the other one is a constant.
struct Factor { uint32_t first : 4, last : 5, op : 6, left : 1, constant : 4; };

struct Program {  // apart from its code
    Factor factors[MAX_NODES / 2];
    uint32_t n_factors : 16, negative : 16;  // the constants whose slope has the wrong sign, one bit each
};
static_assert(MAX_CONSTANTS <= 16);

// Derivatives of binary operators that do not depend on the operand they are taken with respect to: bit op for the left
// operand and bit 32 + op for the right one. The expressions are opaque, so this tries many values of either sign.
inline uint64_t row_independent() {
    uint64_t result = 0;
    const auto test = [&](int bit, auto derivative) {
        for (double other : {-3.7e5, -1.3, -2e-4, 5e-6, 0.7, 11.0, 4.1e3}) {
            const double expected = derivative(1.0, other);
            for (double x : {-2e7, -611.0, -1.9, -0.3, -8e-5, 0.0, 3e-6, 0.45, 2.6, 97.0, 5.3e5})
                if (derivative(x, other) != expected) return;
        }
        result |= uint64_t(1) << bit;
    };
#define SR_CASE(Id, ...)                                                                                        \
    test(binary_id::Id,                                                                                         \
         [](double x, double c) { return chain(1.0, op::Id::dl(x, c, op::Id::eval(x, c))); });                  \
    test(32 + binary_id::Id,                                                                                    \
         [](double x, double c) { return chain(1.0, op::Id::dr(c, x, op::Id::eval(c, x))); });
    SR_BINARY_OPS(SR_CASE)
#undef SR_CASE
    return result;
}
static_assert(NUM_BINARY <= 32);

__device__ __forceinline__ float factor_value(int op, bool left, float c) {
    switch (op) {
#define SR_CASE(Id, ...)                                                             \
    case binary_id::Id:                                                              \
        return left ? chain(1.0f, op::Id::dl(1.0f, c, op::Id::eval(1.0f, c)))        \
                    : chain(1.0f, op::Id::dr(c, 1.0f, op::Id::eval(c, 1.0f)));
        SR_BINARY_OPS(SR_CASE)
#undef SR_CASE
    }
    return 1.0f;
}

// Writes the code from the last instruction to the first, going down from the root, and returns where it begins. Of two
// operands that are operators, the one that needs more values at once is evaluated first and set aside.
__device__ int compile(const Tree& tree, uint64_t independent, uint32_t (&code)[MAX_CODE], Program& program) {
    // The subtree that ends at a node: its size, the constants first..last-1 it holds, and how many values are held at
    // once while evaluating it, 0 for a leaf.
    struct Subtree { uint8_t size, first, last, need; };
    Subtree subtrees[MAX_NODES];
    int constants = 0;
    for (int i = 0; i < tree.size; ++i) {
        const Node node = tree.node[i];
        if (is_leaf(node)) {
            const int first = constants;
            constants += is_constant(node);
            subtrees[i] = {1, uint8_t(first), uint8_t(constants), 0};
        } else {
            const Subtree r = subtrees[i - 1];
            if (is_binary(node)) {
                const Subtree l = subtrees[i - 1 - r.size];
                const int need = l.need == r.need ? l.need + 1 : max(l.need, r.need);
                subtrees[i] = {uint8_t(l.size + r.size + 1), l.first, r.last, uint8_t(need)};
            } else {
                subtrees[i] = {uint8_t(r.size + 1), r.first, r.last, uint8_t(max(int(r.need), 1))};
            }
        }
    }

    int begin = MAX_CODE;
    const auto emit = [&](uint32_t instruction) { code[--begin] = instruction; };
    const auto emit_load = [&](int i, Subtree leaf, bool pushes) {
        const Node node = tree.node[i];
        emit(is_feature(node) ? pack(LOAD_FEATURE + pushes, 0, 1, feature_index(node))
                              : pack(LOAD_CONSTANT + pushes, leaf.first));
    };
    unsigned negative = 0, n_factors = 0;
    const auto negate = [&](Subtree s) { negative ^= (1u << s.last) - (1u << s.first); };

    emit(pack(END));
    int i = tree.size - 1;
    Subtree s = subtrees[i];
    if (s.need == 0) emit_load(i, s, false);  // a lone leaf
    uint8_t waiting[max_pending() + 1];       // operands to evaluate before those already written
    int n_waiting = 0;
    while (s.need > 0) {
        const Node node = tree.node[i];
        if (!is_binary(node)) {
            s = subtrees[--i];
            const int op = unary_index(node);
            const DerivativeKind kind = s.first < s.last ? unary_derivative(op) : PLUS_ONE;
            if (kind == MINUS_ONE) negate(s);
            if (kind == GENERAL) emit(pack(SCALE_HELD, s.first, s.last));
            emit(pack(unary_form(op, kind == GENERAL)));
        } else {
            const int op = binary_index(node), r = i - 1, l = r - subtrees[r].size;
            const Subtree right = subtrees[r], left = subtrees[l];
            const bool both = left.need > 0 && right.need > 0;
            const bool holds_left =
                both ? right.need > left.need : left.need > 0 || (right.need == 0 && !is_constant(tree.node[l]));
            const Subtree held = holds_left ? left : right, other = holds_left ? right : left;
            const int other_at = holds_left ? r : l;
            const bool by_constant = !both && is_constant(tree.node[other_at]);
            int needs = 0;
            if (held.first < held.last) {
                const DerivativeKind kind = binary_derivative(op, holds_left);
                if (kind == MINUS_ONE) negate(held);
                if (kind == GENERAL && by_constant && (independent >> (holds_left ? op : 32 + op) & 1))
                    program.factors[n_factors++] = {held.first, held.last, uint32_t(op), holds_left, other.first};
                else if (kind == GENERAL) needs |= HELD;
            }
            if (both && other.first < other.last) {
                const DerivativeKind kind = binary_derivative(op, !holds_left);
                if (kind == MINUS_ONE) negate(other);
                if (kind == GENERAL) needs |= OTHER_ONLY;
            }
            if (needs & OTHER_ONLY) emit(pack(SCALE_OTHER, other.first, other.last));
            if (needs & HELD) emit(pack(SCALE_HELD, held.first, held.last));
            if (both) {
                emit(pack(binary_form(op, holds_left, BY_PENDING + needs)));
                if (held.need > 1) emit(pack(REFILL, 0, 1, n_waiting));
                waiting[n_waiting++] = uint8_t(other_at);
            } else if (by_constant) {
                emit(pack(binary_form(op, holds_left, BY_CONSTANT + needs), other.first));
            } else {
                emit(pack(binary_form(op, holds_left, BY_FEATURE + needs), 0, 1, feature_index(tree.node[other_at])));
            }
            i = holds_left ? l : r;
            s = held;
        }
        if (s.need == 0) {
            emit_load(i, s, n_waiting > 0);
            if (n_waiting > 0) {  // on to an operand that is set aside once evaluated
                i = waiting[--n_waiting];
                s = subtrees[i];
                if (n_waiting > 0 && s.need == 1) emit(pack(EVICT, 0, 1, n_waiting - 1));
            }
        }
    }
    program.n_factors = n_factors;
    program.negative = negative;
    return begin;
}

// ---- One pass ----

// A number known when compiling, as an argument.
template <int I> struct Constant { __host__ __device__ constexpr operator int() const { return I; } };
template <class F, int... I> __device__ __forceinline__ void for_each(F&& f, std::integer_sequence<int, I...>) {
    (f(Constant<I>()), ...);
}
template <int COUNT, class F>
__device__ __forceinline__ void for_each(F&& f) {
    for_each(f, std::make_integer_sequence<int, COUNT>());
}

template <int I> struct BinaryAt;
template <int I> struct UnaryAt;
#define SR_AT(Id, ...) template <> struct BinaryAt<binary_id::Id> { using type = op::Id; };
SR_BINARY_OPS(SR_AT)
#undef SR_AT
#define SR_AT(Id, ...) template <> struct UnaryAt<unary_id::Id> { using type = op::Id; };
SR_UNARY_OPS(SR_AT)
#undef SR_AT

// The numbers of the instructions for trees with at most SLOPES constants, without gaps. There is separate code for
// every constant and for every range of slopes.
constexpr int UNARY_CODES = NUM_BINARY * 2 * BY_CONSTANT, LOAD_CODES = UNARY_CODES + NUM_UNARY * 2,
              MOVE_CODES = LOAD_CODES + 2;
constexpr int STOP = MOVE_CODES + 2, PLACED_CODES = STOP + 1,
              PER_PLACE = NUM_BINARY * 4 + 2;  // per place of a constant
SR_HD constexpr int scale_codes(int slopes) { return PLACED_CODES + slopes * PER_PLACE; }

template <int SLOPES> struct Codes {
    static constexpr int SCALE = scale_codes(SLOPES), COUNT = SCALE + SLOPES * (SLOPES + 1);
};

// An instruction as it is stored: its number, then what its operand is, then which one.
enum Operand { PLACE_IN_MEMORY, COLUMN, CONSTANT_BITS };
SR_HD uint32_t encode(uint32_t packed, int slopes) {
    const int form = packed & 0x3ff, first = packed >> 10 & 15, last = (packed >> 14 & 15) + 1, leaf = packed >> 18;
    int number = 0, operand = PLACE_IN_MEMORY, which = leaf;
    if (form < UNARY_FORMS) {
        const int kind = form % BINARY_KINDS, side = form / BINARY_KINDS;
        number = kind < BY_CONSTANT ? side * BY_CONSTANT + kind
                                    : PLACED_CODES + first * PER_PLACE + side * 2 + kind - BY_CONSTANT;
        operand = kind < BY_PENDING ? COLUMN : kind < BY_CONSTANT ? PLACE_IN_MEMORY : CONSTANT_BITS;
    } else if (form < LOAD_FEATURE) {
        number = UNARY_CODES + form - UNARY_FORMS;
    } else if (form < LOAD_CONSTANT) {
        number = LOAD_CODES + form - LOAD_FEATURE;
        operand = COLUMN;
    } else if (form < EVICT) {
        number = PLACED_CODES + first * PER_PLACE + NUM_BINARY * 4 + form - LOAD_CONSTANT;
        operand = CONSTANT_BITS;
    } else if (form < SCALE_HELD) {
        number = MOVE_CODES + form - EVICT;
    } else {
        number = scale_codes(slopes) + 2 * range_number(slopes, first, last) + form - SCALE_HELD;
    }
    return number | operand << 10 | (operand == CONSTANT_BITS ? first : which) << 12;
}
struct Instruction {  // as it is run
    uint32_t number;
    uint32_t operand;  // the byte offset of a feature, the bits of a constant, or a place in local memory
};

__device__ __forceinline__ Instruction fetch(uint32_t address) {
    Instruction now;
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(now.number), "=r"(now.operand) : "r"(address));
    return now;
}

// Sums over the rows, as a list: the squared residuals, then for each constant i the products of its slope with the
// slopes of constants 0..i and with the residual.
SR_HD constexpr int row_of(int i) { return 1 + i * (i + 3) / 2; }

// Outside the quick range a function can take 2,000 cycles. The argument is often a constant, so equal ones are not
// evaluated again.
template <class O, bool GRADIENT>
__device__ __noinline__ void unary_any_range(float* value, float* derivative, int rows) {
    float x = 0.0f, y = 0.0f, dx = 0.0f;
    for (int k = 0; k < rows; ++k) {
        if (k == 0 || value[k] != x) {
            x = value[k];
            y = O::eval(x);
            if constexpr (GRADIENT) dx = chain(1.0f, O::dx(x, y));
        }
        value[k] = y;
        if constexpr (GRADIENT) derivative[k] = dx;
    }
}

// Runs programs on 32 * ROWS rows at a time, ROWS on each lane.
//
// What lives across instructions is in banks of ROWS registers: the accumulator, the value set aside last, the
// derivative with respect to the held operand, and SLOPES slopes. The derivative with respect to an operand that was
// set aside replaces its value. All are declared as PTX registers. As ordinary arrays, the compiler front end copies
// them wherever branches of the interpreter join, which costs as many instructions as the arithmetic.
template <int ROWS, int SLOPES> struct Machine {
    using Asm = Banks<ROWS>;
    using Rows = typename Asm::Rows;
    using C = Codes<SLOPES>;
    using Pending = typename Asm::Slot[max_pending() - 1];
    enum Bank { VALUE, PENDING, DERIVATIVE, FIRST_SLOPE, BANKS = FIRST_SLOPE + SLOPES };

    __device__ __forceinline__ static void declare_registers() {
        Asm::template declare_registers<BANKS>();
    }

    // Sum number E is over products of these two banks. The accumulator holds the residuals by then.
    SR_HD static constexpr int row_with(int sum) {
        int row = 0;
        while (row + 1 < SLOPES && row_of(row + 1) <= sum) ++row;
        return row;
    }
    template <int E> static constexpr int LEFT_BANK = E == 0 ? VALUE : FIRST_SLOPE + row_with(E);
    template <int E>
    static constexpr int RIGHT_BANK = E == 0 || E - row_of(row_with(E)) > row_with(E)
                                          ? VALUE
                                          : FIRST_SLOPE + E - row_of(row_with(E));

    template <int A, int B, int K = 0> __device__ __forceinline__ static float add_products(float sum) {
        asm volatile("fma.rn.f32 %0, sr_bank%2, sr_bank%3, %1;"
                     : "=f"(sum)
                     : "f"(sum), "n"(A * ROWS + K), "n"(B * ROWS + K));
        if constexpr (K + 1 < ROWS) return add_products<A, B, K + 1>(sum);
        return sum;
    }
    // Sum number E over the ROWS rows of this lane, added to `sum`.
    template <int E>
    __device__ __forceinline__ static float add_to_sum(float sum) {
        return add_products<LEFT_BANK<E>, RIGHT_BANK<E>>(sum);
    }

    // `poison` stays zero until a value that an operator could hide is non-finite. This checks the results of operators
    // but not constants.
    template <class O, bool GRADIENT> __device__ __forceinline__ static void unary(bool exact, float& poison) {
        Rows value, derivative;
        Asm::template get<VALUE>(value);
        if (outside_range<O>(exact, value)) {
            Rows stored_value, stored_derivative;
#pragma unroll
            for (int k = 0; k < ROWS; ++k) stored_value[k] = value[k];
            unary_any_range<O, GRADIENT>(stored_value, stored_derivative, ROWS);
            Asm::template set<VALUE>(stored_value);
            if constexpr (GRADIENT) Asm::template set<DERIVATIVE>(stored_derivative);
        } else {
#pragma unroll
            for (int k = 0; k < ROWS; ++k) derivative[k] = 1.0f;
            unary_in_range<O, GRADIENT>(value, derivative, poison);
            Asm::template set<VALUE>(value);
            if constexpr (GRADIENT) Asm::template set<DERIVATIVE>(derivative);
        }
    }

    // OTHER is the bank that receives the derivative with respect to the other operand.
    template <class O, int SOURCE, bool LEFT, int NEEDS, int OTHER>
    __device__ __forceinline__ static void binary(uint32_t operand, uint32_t rows, bool exact, float& poison) {
        Rows value, derivative, other;
        if constexpr (SOURCE == BY_CONSTANT) {
#pragma unroll
            for (int k = 0; k < ROWS; ++k) other[k] = __uint_as_float(operand);
        } else {
            if constexpr (SOURCE == BY_FEATURE) Asm::template load_feature<DERIVATIVE>(operand, rows);
            Asm::template get<SOURCE == BY_FEATURE ? DERIVATIVE : PENDING>(other);
        }
        Asm::template get<VALUE>(value);
#pragma unroll
        for (int k = 0; k < ROWS; ++k) derivative[k] = 1.0f;
        if (LEFT ? outside_range<O>(exact, value, other) : outside_range<O>(exact, other, value)) {
            Rows stored_value, stored_derivative, stored_other;
#pragma unroll
            for (int k = 0; k < ROWS; ++k)
                stored_value[k] = value[k], stored_other[k] = other[k], stored_derivative[k] = 1.0f;
            binary_any_range<O, LEFT, NEEDS>(stored_value, stored_derivative, stored_other, ROWS);
            Asm::template finish_binary<NEEDS, VALUE, DERIVATIVE, OTHER>(
                stored_value, stored_derivative, stored_other);
        } else {
            binary_in_range<O, LEFT, NEEDS, SOURCE == BY_PENDING>(value, derivative, other, poison);
            Asm::template finish_binary<NEEDS, VALUE, DERIVATIVE, OTHER>(value, derivative, other);
        }
    }

    template <int CODE>
    __device__ __forceinline__ static void run_one(uint32_t operand, uint32_t rows, Pending& pending, bool exact,
                                                   float& poison) {
        if constexpr (CODE < UNARY_CODES) {
            constexpr int KIND = CODE % BY_CONSTANT, SOURCE = KIND < BY_PENDING ? BY_FEATURE : BY_PENDING,
                          NEEDS = KIND - SOURCE;
            binary<typename BinaryAt<CODE / (2 * BY_CONSTANT)>::type, SOURCE, CODE / BY_CONSTANT % 2, NEEDS,
                   PENDING>(operand, rows, exact, poison);
        } else if constexpr (CODE < LOAD_CODES) {
            unary<typename UnaryAt<(CODE - UNARY_CODES) / 2>::type, (CODE - UNARY_CODES) % 2>(exact, poison);
        } else if constexpr (CODE < MOVE_CODES) {
            if constexpr (CODE == LOAD_CODES + 1) Asm::template copy<PENDING, VALUE>();
            Asm::template load_feature<VALUE>(operand, rows);
        } else if constexpr (CODE < STOP) {
            Rows moved;
            if constexpr (CODE == MOVE_CODES) {
                Asm::template get<PENDING>(moved);
                Asm::save(pending[operand], moved);
            } else {
                Asm::load(moved, pending[operand], 1);
                Asm::template set<PENDING>(moved);
            }
        } else if constexpr (CODE >= PLACED_CODES && CODE < C::SCALE) {
            constexpr int PLACE = (CODE - PLACED_CODES) / PER_PLACE, WHAT = (CODE - PLACED_CODES) % PER_PLACE;
            if constexpr (WHAT < NUM_BINARY * 4) {
                constexpr int NEEDS = OTHER_ONLY + WHAT % 2 * HELD;
                binary<typename BinaryAt<WHAT / 4>::type, BY_CONSTANT, WHAT / 2 % 2, NEEDS, FIRST_SLOPE + PLACE>(
                    operand, rows, exact, poison);
            } else {
                if constexpr (WHAT == NUM_BINARY * 4 + 1) Asm::template copy<PENDING, VALUE>();
                Asm::template start_constant<VALUE, FIRST_SLOPE + PLACE>(operand);
            }
        } else if constexpr (CODE >= C::SCALE && CODE < C::COUNT) {
            constexpr int BY = (CODE - C::SCALE) % 2 ? PENDING : DERIVATIVE;
            Asm::template scale_range<BY, FIRST_SLOPE, SLOPES, (CODE - C::SCALE) / 2>();
        } else {
            __builtin_unreachable();
        }
    }

    // Runs the program at shared address `at` on the rows at shared address `rows`.
    __device__ __forceinline__ static void run(uint32_t at, uint32_t rows, Pending& pending, bool exact,
                                               float& poison) {
        static_assert(C::COUNT <= 1024);
        Instruction next = fetch(at);
        for (;;) {
            const Instruction now = next;
            at += sizeof(Instruction);
            next = fetch(at);  // while this one runs
            switch (now.number) {
#define SR_CASE(c)                                                  \
    case c:                                                         \
        if constexpr (c == STOP) return;                            \
        else run_one<c>(now.operand, rows, pending, exact, poison); \
        break;
#define SR_4(c) SR_CASE(c) SR_CASE(c + 1) SR_CASE(c + 2) SR_CASE(c + 3)
#define SR_16(c) SR_4(c) SR_4(c + 4) SR_4(c + 8) SR_4(c + 12)
#define SR_64(c) SR_16(c) SR_16(c + 16) SR_16(c + 32) SR_16(c + 48)
#define SR_256(c) SR_64(c) SR_64(c + 64) SR_64(c + 128) SR_64(c + 192)
                SR_256(0) SR_256(256) SR_256(512) SR_256(768)
#undef SR_256
#undef SR_64
#undef SR_16
#undef SR_4
#undef SR_CASE
                default: __builtin_unreachable();
            }
        }
    }
};

// ---- State between passes ----

struct Loss { float value, error; };  // the sum of squared residuals, in two parts

struct Fit {
    Loss loss;  // at the best constants so far
    float damping;
    uint8_t n_constants, steps;  // steps begun so far
};

// Trees are queued by their number of constants, because `update` works on 32 trees with the same number together.
constexpr int NARROW = 7;  // most trees have fewer constants; the others take slower code
constexpr int GROUPS = NARROW + 1;
SR_HD int group_of(int n_constants) {
    return n_constants == 0 ? 0 : (n_constants <= NARROW ? n_constants : NARROW + 1) - 1;
}
SR_HD int slopes_of(int n_constants) { return n_constants <= NARROW ? NARROW : MAX_CONSTANTS; }

// An entry of a queue: the tree, its group, and which of the two sets of constants and sums are the best so far.
constexpr int GROUP_SHIFT = 27, BEST_SHIFT = 31;
constexpr uint32_t TREE = (1u << GROUP_SHIFT) - 1, NOTHING = ~0u;
constexpr size_t MAX_BATCH = size_t(1) << 20;  // trees at a time, about 1 GB
constexpr int STRIDE = row_of(NARROW);

struct Queue { uint32_t count[GROUPS], taken, wide_taken; };

struct State {
    uint32_t count;  // of trees
    Fit* fits;
    Program* programs;
    uint32_t (*code)[64];
    float (*input)[MAX_CONSTANTS + 1];     // the constants for the next pass, then the largest useful sum of squares
    double (*constant[2])[MAX_CONSTANTS];  // the best and the next ones. Single precision would lose the smallest steps
    float* sums[2];                        // in rounds only, STRIDE for each tree
    uint32_t* active[2];                   // the queue for even and for odd rounds: GROUPS lists with room for all
    Queue* queues;                         // by round
};

// The lanes that `want` a new entry of a list get consecutive ones.
__device__ __forceinline__ uint32_t append(uint32_t* counter, bool want) {
    const int lane = threadIdx.x % 32;
    const unsigned lanes = __ballot_sync(~0u, want);
    if (!lanes) return 0;
    uint32_t first = 0;
    if (lane == 0) first = atomicAdd(counter, uint32_t(__popc(lanes)));
    return __shfl_sync(~0u, first, 0) + __popc(lanes & ((1u << lane) - 1));
}

// Compiles all trees and queues them for the first round.
__global__ void prepare(State state, const Tree* trees, FitSettings settings, uint64_t independent) {
    const int lane = threadIdx.x % 32;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i - lane < state.count; i += gridDim.x * blockDim.x) {
        const bool present = i < state.count;
        Tree tree;
        if (present) tree = trees[i];
        const int n = present ? tree.n_constants : 0,
                  group = group_of(n);
        for (int g = 0; g < GROUPS; ++g) {
            const uint32_t to = append(&state.queues[0].count[g], present && group == g);
            if (present && group == g)
                state.active[0][size_t(g) * state.count + to] = i | g << GROUP_SHIFT | 1u << BEST_SHIFT;
        }
        if (!present) continue;
        state.fits[i] = {{INFINITY, 0.0f}, settings.first_damping, tree.n_constants, 0};
        for (int c = 0; c < n; ++c) {
            state.input[i][c] = tree.constant[c];
            state.constant[0][i][c] = state.constant[1][i][c] = tree.constant[c];
        }
        state.input[i][MAX_CONSTANTS] = FLT_MAX;
        uint32_t code[MAX_CODE];
        const int begin = compile(tree, independent, code, state.programs[i]);
        for (int k = begin; k < MAX_CODE; ++k) state.code[i][k - begin] = encode(code[k], slopes_of(n));
    }
}

// ---- The passes ----

extern __shared__ char table[];  // the features, the target, then what each warp needs

// Where the groups are in a queue, those with the most constants first. In shared memory, one per block.
struct QueueShape {
    uint32_t start[GROUPS + 1], last_group, groups, batch;
    __device__ void set(const Queue& queue, int first_group, int end_group) {
        groups = end_group - first_group;
        last_group = end_group - 1;
        start[0] = 0;
        for (uint32_t g = 0; g < groups; ++g) start[g + 1] = start[g] + queue.count[last_group - g];
        batch = min(max(start[groups] / (gridDim.x * blockDim.x / 32 * 16), 1u), 8u);
    }
};

// What one warp needs for its passes. Rows are handled in blocks of 32 * ROWS. The columns in shared memory are padded
// to whole blocks with copies of rows, which can never make a tree invalid on their own.
template <int ROWS, int WARPS> struct Worker {
    static constexpr int CHUNK = 8;  // sums that are added up over the lanes at a time
    static constexpr int BLOCK_ROWS = 32 * ROWS;
    union WarpMemory {  // the code during a pass, then sums on their way to other lanes
        Instruction code[65];
        float4 sums[36][CHUNK / 4];
        float list[1];
    };
    const int rows, column_bytes, lane;
    const uint32_t columns, target;  // shared addresses
    WarpMemory& memory;
    QueueShape& shape;

    static size_t shared_bytes(const DeviceData& data) {
        return size_t(data.features + 1) * column_rows(data.rows, BLOCK_ROWS) * sizeof(float) +
               WARPS * sizeof(WarpMemory) + sizeof(QueueShape);
    }

    // Called once by every thread of the block.
    __device__ __forceinline__ Worker(const DeviceData& data, const Queue& queue, int first_group, int end_group)
        : rows(data.rows),
          column_bytes(column_rows(data.rows, BLOCK_ROWS) * sizeof(float)),
          lane(threadIdx.x % 32),
          columns(shared_address(table)),
          target(columns + data.features * column_bytes),
          memory(reinterpret_cast<WarpMemory*>(table + (data.features + 1) * column_bytes)[threadIdx.x / 32]),
          shape(
              *reinterpret_cast<QueueShape*>(table + (data.features + 1) * column_bytes + WARPS * sizeof(WarpMemory))) {
        if (threadIdx.x == 0) shape.set(queue, first_group, end_group);
        const int length = column_rows(data.rows, BLOCK_ROWS) / 4, size = (data.features + 1) * length;
        const auto read = [&](int i) {
            const int column = i / length, row = i % length * 4 < rows ? i % length * 4 : 0;
            const float* const from = column < data.features ? data.x + size_t(column) * data.stride : data.y;
            float4 quad = *reinterpret_cast<const float4*>(from + row);
            if (row + 1 >= rows) quad.y = quad.x;
            if (row + 2 >= rows) quad.z = quad.x;
            if (row + 3 >= rows) quad.w = quad.x;
            return quad;
        };
        constexpr int AT_ONCE = 4;  // loads in flight
        for (int i = threadIdx.x; i < size; i += AT_ONCE * blockDim.x) {
            float4 value[AT_ONCE];
#pragma unroll
            for (int k = 0; k < AT_ONCE; ++k) if (i + k * blockDim.x < size) value[k] = read(i + k * blockDim.x);
#pragma unroll
            for (int k = 0; k < AT_ONCE; ++k)
                if (i + k * blockDim.x < size) reinterpret_cast<float4*>(table)[i + k * blockDim.x] = value[k];
        }
        __syncthreads();
    }

    // Puts the program into shared memory. `word` is this lane's word of the stored code, the rest of which is at
    // `more`, and `input` is this lane's constant. `slopes` is the most constants the code was made for.
    __device__ __forceinline__ void load(uint32_t word, const uint32_t* more, float input) {
        int to = 0;
#pragma unroll 1
        for (;;) {
            const uint32_t number = word & 0x3ff, operand = word >> 10 & 3, which = word >> 12;
            const float constant = __shfl_sync(~0u, input, which);
            const bool ends = __any_sync(~0u, number == STOP);
            memory.code[to + lane] = {number, operand == CONSTANT_BITS ? __float_as_uint(constant)
                                              : operand == COLUMN      ? which * column_bytes
                                                                       : which};
            if (ends) break;
            to = 32;
            word = more[to + lane];
        }
        __syncwarp();
    }

    // Turns the accumulator of machine M into residuals. Rows of padding get residuals and slopes of zero.
    template <class M> __device__ __forceinline__ void subtract_target(int first) const {
        float value[M::Asm::QUADS * 4], other[M::Asm::QUADS * 4];
        M::Asm::template load_feature<M::DERIVATIVE>(target, (first + lane * 4) * sizeof(float));
        M::Asm::template get<M::DERIVATIVE>(other);
        M::Asm::template get<M::VALUE>(value);
#pragma unroll
        for (int k = 0; k < M::Asm::QUADS * 4; ++k) value[k] -= other[k];
        M::Asm::template set<M::VALUE>(value);
        if (first + M::Asm::QUADS * 128 > rows) clear_padding<M>(first);
    }
    template <class M, int BANK = 0> __device__ __forceinline__ void clear_padding(int first) const {
        if constexpr (BANK < M::BANKS) {
            if constexpr (BANK == M::VALUE || BANK >= M::FIRST_SLOPE) {
                float values[M::Asm::QUADS * 4];
                M::Asm::template get<BANK>(values);
#pragma unroll
                for (int k = 0; k < M::Asm::QUADS * 4; ++k)
                    values[k] = first + k / 4 * 128 + lane * 4 + k % 4 < rows ? values[k] : 0.0f;
                M::Asm::template set<BANK>(values);
            }
            clear_padding<M, BANK + 1>(first);
        }
    }

    // Runs the program and gives the residuals of every block to `add`, which returns this lane's sum of squares so
    // far. The result is infinite on every lane if a value is not finite or if the sum of squares exceeds `limit`.
    template <class M, class Add> __device__ __forceinline__ float run(float limit, Add&& add) const {
        const uint32_t code = shared_address(memory.code);
        // QuickMath can overflow where Math just does not, so only Math makes a tree invalid.
#pragma unroll 1
        for (int exact = 0; exact < 2; ++exact) {
            typename M::Pending pending;
            float loss = 0.0f;
            bool good = true;
#pragma unroll 1
            for (int first = 0; first < rows && good; first += M::Asm::QUADS * 128) {
                float poison = 0.0f;
                M::run(code, columns + (first + lane * 4) * sizeof(float), pending, exact, poison);
                subtract_target<M>(first);
                loss = add(first == 0) + poison;
                good = __all_sync(~0u, loss <= limit);
            }
            if (good) return loss;
            if (__all_sync(~0u, isfinite(loss))) return INFINITY;
        }
        return INFINITY;
    }

    __device__ __forceinline__ static void add(Loss& sum, float x) {
        const float total = sum.value + x, part = total - sum.value;
        sum.error += (sum.value - (total - part)) + (x - part);
        sum.value = total;
    }

    // Adds up `sum_of(e)` over the lanes for sums FIRST to COUNT - 1, and the rounding errors of that if ERRORS.
    // `store(first, used, sum)` is called on all lanes and finds sum number first + lane on the first `used` of them.
    // Only the first `count` sums are needed, and some after them may be nonsense.
    template <int FIRST, int COUNT, bool ERRORS, class F, class Store>
    __device__ __forceinline__ void collect(int count, F&& sum_of, Store&& store) {
        constexpr int USED = COUNT - FIRST < CHUNK ? COUNT - FIRST : CHUNK;
        // Lanes that read at the same time read from different banks of shared memory.
        const auto place = [&](int from) { return memory.list + (from + from / CHUNK) * CHUNK; };
        save<FIRST, USED>(place(lane), sum_of, std::make_integer_sequence<int, CHUNK / 4>());
        __syncwarp();
        const int entry = lane % CHUNK;
        const float* const from = place(lane - entry) + entry;
        Loss sum{from[0], 0.0f};
#pragma unroll
        for (int l = 1; l < CHUNK; ++l) {
            if (ERRORS) add(sum, from[l * CHUNK]);
            else sum.value += from[l * CHUNK];
        }
#pragma unroll
        for (int offset = CHUNK; offset < 32; offset *= 2) {
            if (ERRORS) {
                const float error = __shfl_xor_sync(~0u, sum.error, offset);
                add(sum, __shfl_xor_sync(~0u, sum.value, offset));
                sum.error += error;
            } else {
                sum.value += __shfl_xor_sync(~0u, sum.value, offset);
            }
        }
        store(FIRST, USED, sum);
        __syncwarp();
        if constexpr (FIRST + USED < COUNT)
            if (FIRST + USED < count) collect<FIRST + USED, COUNT, ERRORS>(count, sum_of, store);
    }
    template <int FIRST, int USED, class F, int... Q>
    __device__ __forceinline__ void save(float* to, F& sum_of, std::integer_sequence<int, Q...>) {
        ((reinterpret_cast<float4*>(to)[Q] =
              make_float4(sum_or_zero<FIRST, USED, 4 * Q>(sum_of), sum_or_zero<FIRST, USED, 4 * Q + 1>(sum_of),
                          sum_or_zero<FIRST, USED, 4 * Q + 2>(sum_of), sum_or_zero<FIRST, USED, 4 * Q + 3>(sum_of))),
         ...);
    }
    template <int FIRST, int USED, int E, class F> __device__ __forceinline__ static float sum_or_zero(F& sum_of) {
        if constexpr (E < USED) return sum_of(Constant<FIRST + E>());
        else return 0.0f;
    }
};

// Hands out the entries of a queue, those with the most constants first, and reads ahead: a warp needs less time for a
// pass than for the three memory accesses before it.
struct Reader {
    const QueueShape& shape;
    uint32_t raw, base = 0, used;
    struct Item { uint32_t entry, word; float input; } next;
    uint32_t after_next;

    __device__ __forceinline__ Reader(const State& state, const uint32_t* list, uint32_t* taken,
                                      const QueueShape& shape)
        : shape(shape) {
        used = shape.batch - 1;
        reserve(taken);
        next.entry = find(shape, state, list, position(taken));
        after_next = find(shape, state, list, position(taken));
        read_next(state);
    }
    __device__ __forceinline__ Item take(const State& state, const uint32_t* list, uint32_t* taken) {
        const Item item = next;
        if (item.entry == NOTHING) return item;
        next.entry = after_next;
        read_next(state);
        after_next = find(shape, state, list, position(taken));
        return item;
    }

private:
    __device__ __forceinline__ void reserve(uint32_t* taken) {
        if (threadIdx.x % 32 == 0) raw = atomicAdd(taken, shape.batch);
    }
    __device__ __forceinline__ uint32_t position(uint32_t* taken) {
        if (++used == shape.batch) {
            used = 0;
            base = __shfl_sync(~0u, raw, 0);
            reserve(taken);
        }
        return base + used;
    }
public:
    __device__ __forceinline__ static uint32_t find(const QueueShape& shape, const State& state, const uint32_t* list,
                                                    uint32_t k) {
        const int groups = shape.groups;
        if (k >= shape.start[groups]) return NOTHING;
        int g = 0;
#pragma unroll 1
        while (k >= shape.start[g + 1]) ++g;
        return list[size_t(shape.last_group - g) * state.count + k - shape.start[g]];
    }

private:
    __device__ __forceinline__ void read_next(const State& state) {
        if (next.entry == NOTHING) return;
        const uint32_t i = next.entry & TREE;
        next.word = state.code[i][threadIdx.x % 32];
        next.input = state.input[i][threadIdx.x % 16];
    }
};

// ---- Many trees on few rows ----

// Up to this many rows are a single block, so the sums need no registers while a program runs, and what comes between
// the passes takes most of the time. The trees therefore go through these kernels in rounds.
constexpr int SCREEN_ROWS = 256, SCREEN_WARPS = 16;
using ScreenWorker = Worker<8, SCREEN_WARPS>;
__global__ __maxnreg__((registers(SCREEN_WARPS))) void slope_pass(DeviceData data, State state, int round, bool last) {
    using M = Machine<8, NARROW>;
    Queue& queue = state.queues[round];
    const uint32_t* const list = state.active[round % 2];
    ScreenWorker worker(data, queue, 0, NARROW);
    Reader reader(state, list, &queue.taken, worker.shape);
    M::declare_registers();
    for (;;) {
        const Reader::Item item = reader.take(state, list, &queue.taken);
        if (item.entry == NOTHING) break;
        const uint32_t i = item.entry & TREE;
        float* const to = state.sums[1 - (item.entry >> BEST_SHIFT)] + size_t(i) * STRIDE;
        worker.load(item.word, state.code[i], item.input);
        const float loss = worker.template run<M>(__shfl_sync(~0u, item.input, MAX_CONSTANTS),
                                                  [&](bool) { return M::template add_to_sum<0>(0.0f); });
        if (loss == INFINITY) {
            if (worker.lane == 0) to[0] = INFINITY;
            continue;
        }
        const int count = last ? 1 : row_of((item.entry >> GROUP_SHIFT & 15) + 1);
        worker.template collect<0, row_of(NARROW), false>(
            count, [&](auto e) { return e == 0 ? loss : M::template add_to_sum<e>(0.0f); },
            [&](int first, int used, const Loss& sum) { if (worker.lane < used) to[first + worker.lane] = sum.value; });
    }
}

// ---- Between passes ----

// What the derivatives that are the same on every row contribute to the slopes at the constants `constant`.
template <int N>
__device__ __forceinline__ void find_factors(const Program& program, int n, const double* constant,
                                             float (&factor)[N]) {
    const uint32_t negative = program.negative, count = program.n_factors;
#pragma unroll
    for (int c = 0; c < N; ++c) factor[c] = negative >> c & 1 ? -1.0f : 1.0f;
#pragma unroll 1
    for (uint32_t f = 0; f < count; ++f) {
        const Factor now = program.factors[f];
        const float value = factor_value(now.op, now.left, float(constant[now.constant]));
#pragma unroll
        for (int c = 0; c < N; ++c) factor[c] *= c >= int(now.first) && c < int(now.last) ? value : 1.0f;
    }
}

// A power of two close to 1 / sqrt(square). Multiplying by one is exact in single precision.
__device__ __forceinline__ float scale_for(float square) {
    const int exponent = int(__float_as_uint(square) >> 23) - 127;
    return __uint_as_float(uint32_t(127 - (exponent >> 1)) << 23);
}

__device__ __forceinline__ double reciprocal(double x) {  // of a pivot, which is between 1e-12 and 8
    const double inverse = 1.0f / float(x);
    return fma(inverse, fma(-x, inverse, 1.0), inverse);
}

// Solves the damped normal equations by elimination in double precision, which is slow on this GPU, after scaling every
// slope to a length between 1 and 2, and writes the constants to try next. The slopes in the sums still lack `factor`.
// Returns false if that fails. `promise` is how much the sum of squares would fall if the tree were linear in its
// constants. N is the number of constants, or the most there can be; if UNROLLED, it must be the former.
template <int N, bool UNROLLED>
__device__ __forceinline__ bool solve(const float* sums, const float* errors, int n, float damping,
                                      const float (&factor)[N], const double* from, double* to, float& promise) {
    constexpr int UNROLL = UNROLLED ? N + 1 : 1;
    float scale[N], diagonal[N];
    double a[N + 1][N];  // the lower triangle, then the right-hand side
#pragma unroll UNROLL
    for (int i = 0; i < N; ++i) {
        if (i >= n) break;
        const float square = sums[row_of(i) + i];
        scale[i] =
            square > 0 && factor[i] != 0 ? scale_for(square) : 0.0f;  // without influence, a constant stays where it is
    }
#pragma unroll UNROLL
    for (int i = 0; i <= N; ++i) {
        if (i > n) break;
#pragma unroll UNROLL
        for (int j = 0; j < N; ++j) {
            if (j > i || j >= n) break;
            const int e = i < n ? row_of(i) + j : row_of(j) + j + 1;
            const float right = i < n ? scale[i] : -1.0f, scaled = sums[e] * scale[j] * right;
            a[i][j] = scaled;
            if (errors) a[i][j] += errors[e] * scale[j] * right;
            if (i != j) continue;
            diagonal[i] = scale[i] > 0 ? scaled : 1.0f;
            a[i][i] = scale[i] > 0 ? fma(a[i][i], double(damping), a[i][i]) : 1.0;
        }
    }
    double inverse[N], x[N];
#pragma unroll UNROLL
    for (int j = 0; j < N; ++j) {
        if (j >= n) break;
        if (!(a[j][j] > 0)) return false;
        inverse[j] = reciprocal(a[j][j]);
#pragma unroll UNROLL
        for (int i = j + 1; i <= N; ++i) {
            if (i > n) break;
            const double ratio = -a[i][j] * inverse[j];
#pragma unroll UNROLL
            for (int k = j + 1; k < N; ++k) {
                if (k > i || k >= n) break;
                a[i][k] = fma(ratio, a[k][j], a[i][k]);
            }
        }
    }
    bool finite = true;
    promise = 0.0f;
#pragma unroll UNROLL
    for (int i = N - 1; i >= 0; --i) {
        if (i >= n) continue;
        const double* const last = a[n];
        double sum = last[i];
#pragma unroll UNROLL
        for (int k = i + 1; k < N; ++k) {
            if (k >= n) break;
            sum = fma(-a[k][i], x[k], sum);
        }
        x[i] = sum * inverse[i];
        const float step = float(x[i]), right = float(last[i]);
        promise += right * right * float(inverse[i]) + damping * diagonal[i] * step * step;
        to[i] = scale[i] > 0 ? from[i] + double(step * scale[i] / factor[i]) : from[i];
        finite &= isfinite(float(to[i]));
    }
    return finite;
}

constexpr float SMALLEST_GAIN = 1e-7f;  // a fit goes on while a step gains more than this share of the loss
// A damping below the rounding errors of the sums has no effect, and it takes many rejected steps to get back from it.
constexpr float MIN_DAMPING = 1e-7f, SCREEN_MIN_DAMPING = 1e-6f;

// The two sets of constants of a fit, the best ones and the next ones, with the sums for each. `best` tells which is
// which.
struct Points {
    double* constant[2];
    float* sums[2];
};

// Accepts or rejects the constants of the last pass, with this loss, and chooses those for the next one. Returns
// whether there is a next one. The errors of the sums are `errors_at` after them, if that is not 0.
template <int N, bool UNROLLED = true>
__device__ __forceinline__ bool advance(Fit& fit, uint32_t& best, const Points& points, Loss loss,
                                        const Program& program, int n, int steps, int errors_at) {
    const bool first = fit.loss.value == INFINITY;
    if (first && !(loss.value < INFINITY)) return false;
    const float gain = first ? INFINITY : (fit.loss.value - loss.value) + (fit.loss.error - loss.error);
    if (gain > 0) {
        best = 1 - best;
        fit.loss = loss;
        if (!first) fit.damping = fmaxf(fit.damping * 0.1f, errors_at ? MIN_DAMPING : SCREEN_MIN_DAMPING);
        if (gain < SMALLEST_GAIN * loss.value) return false;
    } else {
        fit.damping *= 10;
    }
    const double* const constant = points.constant[best];
    double* const next = points.constant[1 - best];
    const float* const sums = points.sums[best];
    float factor[N];
    find_factors(program, n, constant, factor);
#pragma unroll 1
    for (; fit.steps < steps && fit.damping <= 1e8f; fit.damping *= 10) {
        ++fit.steps;  // also if the elimination fails
        float promise = 0.0f;
        if (!solve<N, UNROLLED>(sums, errors_at ? sums + errors_at : nullptr, n, fit.damping, factor, constant, next,
                                promise))
            continue;
        if (promise < SMALLEST_GAIN * fit.loss.value) return false;
        bool moved = false;
#pragma unroll (UNROLLED ? N : 1)
        for (int c = 0; c < N; ++c) {
            if (c >= n) break;
            moved |= float(next[c]) != float(constant[c]);
        }
        return moved;
    }
    return false;
}

// Goes on with 32 trees of a group.
template <int GROUP>
__device__ __forceinline__ void update_group(const State& state, int round, const FitSettings& settings, Tree* trees,
                                             float* losses, uint32_t first) {
    constexpr int N = GROUP + 1;  // but the first group has trees without constants too
    const int lane = threadIdx.x % 32;
    const uint32_t count = state.queues[round].count[GROUP], k = first + lane;
    bool again = false;
    uint32_t i = 0, best = 0;
    Fit fit;
    if (k < count) {
        const uint32_t entry = state.active[round % 2][size_t(GROUP) * state.count + k];
        i = entry & TREE;
        best = entry >> BEST_SHIFT;
        fit = state.fits[i];
        const Points points{{state.constant[0][i], state.constant[1][i]},
                            {state.sums[0] + size_t(i) * STRIDE, state.sums[1] + size_t(i) * STRIDE}};
        again = advance<N>(fit, best, points, {points.sums[1 - best][0], 0.0f}, state.programs[i], N,
                           fit.n_constants ? settings.steps : 0, 0);
        if (again) {
#pragma unroll
            for (int c = 0; c < N; ++c) state.input[i][c] = float(points.constant[1 - best][c]);
            state.input[i][MAX_CONSTANTS] = fit.loss.value * 1.00001f;
        } else {
            losses[i] = fit.loss.value / settings.rows;
            if (fit.loss.value < INFINITY)
                for (int c = 0; c < fit.n_constants; ++c) trees[i].constant[c] = float(points.constant[best][c]);
        }
        state.fits[i] = fit;
    }
    const uint32_t to = append(&state.queues[round + 1].count[GROUP], again);
    if (again)
        state.active[1 - round % 2][size_t(GROUP) * state.count + to] = i | GROUP << GROUP_SHIFT | best << BEST_SHIFT;
}

__global__ void update(State state, int round, FitSettings settings, Tree* trees, float* losses) {
    uint32_t start[NARROW + 1] = {0};  // in units of 32 trees
    for (int g = 0; g < NARROW; ++g) start[g + 1] = start[g] + (state.queues[round].count[g] + 31) / 32;
    int group = 0;
#pragma unroll 1
    for (uint32_t k = (blockIdx.x * blockDim.x + threadIdx.x) / 32; k < start[NARROW];
         k += gridDim.x * blockDim.x / 32) {
        while (k >= start[group + 1]) ++group;
        for_each<NARROW>([&](auto g) {
            if (g == group) update_group<g>(state, round, settings, trees, losses, 32 * (k - start[g]));
        });
    }
}

// ---- Few trees on all rows, and trees with many constants ----

// One warp makes the whole fit of a tree. Lane 0 does what comes between the passes.
template <bool WIDE> struct Alone {
    static constexpr int WARPS = WIDE ? 8 : 12, SLOPES = WIDE ? MAX_CONSTANTS : NARROW, SUMS = row_of(SLOPES);
    using M = Machine<WIDE ? 4 : 8, SLOPES>;
    using W = Worker<M::Asm::QUADS * 4, WARPS>;
};
template <bool WIDE> __global__ __maxnreg__((registers(Alone<WIDE>::WARPS)))
void fit_alone(DeviceData data, State state, FitSettings settings, Tree* trees, float* losses) {
    using A = Alone<WIDE>;
    using M = typename A::M;
    constexpr int SUMS = A::SUMS;
    Queue& queue = state.queues[0];
    typename A::W worker(data, queue, WIDE ? NARROW : 0, WIDE ? GROUPS : NARROW);
    const int lane = worker.lane;
    M::declare_registers();
    if constexpr (!WIDE) asm volatile(".reg .f32 sr_sum<%0>;" :: "n"(SUMS));
    float wide_sums[WIDE ? SUMS : 1];
    const auto get = [&](auto e) {
        if constexpr (WIDE) return wide_sums[e];
        float sum;
        asm volatile("mov.f32 %0, sr_sum%1;" : "=f"(sum) : "n"(int(e)));
        return sum;
    };
    const auto set = [&](auto e, float sum) {
        if constexpr (WIDE) wide_sums[e] = sum;
        else asm volatile("mov.f32 sr_sum%1, %0;" :: "f"(sum), "n"(int(e)));
    };
    double constant[2][A::SLOPES];  // these are for lane 0 only
    float sums[2][2 * SUMS];

    // The first trees are spread over the card, for calls with fewer trees than warps.
    uint32_t k = threadIdx.x / 32 * gridDim.x + blockIdx.x;
    for (;;) {
        const uint32_t entry = Reader::find(worker.shape, state, state.active[0], k);
        if (entry == NOTHING) break;
        const uint32_t i = entry & TREE, word = state.code[i][lane];
        Fit fit = state.fits[i];
        const int n = fit.n_constants, count = row_of(n);
        float input = lane < n ? state.input[i][lane] : 0.0f, limit = FLT_MAX;
        uint32_t best = 1;
        if (lane == 0) for (int c = 0; c < n; ++c) constant[0][c] = constant[1][c] = state.constant[0][i][c];
        for (;;) {
            worker.load(word, state.code[i], input);
            const bool last = fit.steps == settings.steps || n == 0;
            const float loss = worker.template run<M>(limit, [&](bool first) {
                if (first) for_each<SUMS>([&](auto e) { set(e, 0.0f); });
                set(Constant<0>(), M::template add_to_sum<0>(get(Constant<0>())));
                for_each<A::SLOPES>([&](auto row) {
                    if (row >= n || last) return;
                    for_each<row + 2>([&](auto e) {
                        const Constant<row_of(row) + e> sum;
                        set(sum, M::template add_to_sum<sum>(get(sum)));
                    });
                });
                return get(Constant<0>());
            });
            float* const to = sums[1 - best];
            float* const shared = worker.memory.list;
            if (loss < INFINITY) {
                worker.template collect<0, SUMS, true>(
                    last ? 1 : count, get, [&](int first, int used, const Loss& sum) {
                        if (lane < used) shared[lane] = sum.value, shared[8 + lane] = sum.error;
                        __syncwarp();
                        if (lane == 0)
                            for (int e = 0; e < used; ++e)
                                to[first + e] = shared[e], to[SUMS + first + e] = shared[8 + e];
                    });
            } else if (lane == 0) {
                to[0] = INFINITY, to[SUMS] = 0.0f;
            }
            bool again = false;
            if (lane == 0 && last) {
                const Loss now{to[0], to[SUMS]};
                if (now.value < INFINITY && (now.value - fit.loss.value) + (now.error - fit.loss.error) < 0)
                    fit.loss = now, best = 1 - best;
            } else if (lane == 0) {
                const Points points{{constant[0], constant[1]}, {sums[0], sums[1]}};
                const Loss now{to[0], to[SUMS]};
                again = advance<A::SLOPES, false>(fit, best, points, now, state.programs[i], n, settings.steps, SUMS);
                for (int c = 0; c < n; ++c) shared[c] = float(constant[1 - best][c]);
                shared[MAX_CONSTANTS] = fit.loss.value * 1.00001f;
            }
            __syncwarp();
            if (!__shfl_sync(~0u, int(again), 0)) break;
            best = __shfl_sync(~0u, best, 0);
            fit.steps = uint8_t(__shfl_sync(~0u, int(fit.steps), 0));
            input = lane < n ? shared[lane] : 0.0f;
            limit = shared[MAX_CONSTANTS];
            __syncwarp();
        }
        if (lane == 0) {
            losses[i] = fit.loss.value / settings.rows;
            if (fit.loss.value < INFINITY) for (int c = 0; c < n; ++c) trees[i].constant[c] = float(constant[best][c]);
            k = atomicAdd(WIDE ? &queue.wide_taken : &queue.taken, 1u) + gridDim.x * A::WARPS;
        }
        k = __shfl_sync(~0u, k, 0);
    }
}

template <class Kernel, class... Args>
void launch(Kernel* kernel, int blocks, int threads, size_t shared, cudaStream_t stream, Args... args) {
    if (shared) reserve_shared_memory(kernel, shared);
    kernel<<<blocks, threads, shared, stream>>>(args...);
    SR_CUDA(cudaGetLastError());
}

template <bool SCREEN>
void fit_batch(const DeviceData& data, const FitSettings& settings, Tree* trees, float* losses, uint32_t count) {
    const cudaStream_t stream = nullptr;  // the default one
    static const uint64_t independent = row_independent();
    static const cudaMemPool_t pool = [] {  // the default one gives its memory back to the system after every call
        cudaMemPoolProps properties{};
        properties.allocType = cudaMemAllocationTypePinned;
        properties.location.type = cudaMemLocationTypeDevice;
        SR_CUDA(cudaGetDevice(&properties.location.id));
        cudaMemPool_t made;
        SR_CUDA(cudaMemPoolCreate(&made, &properties));
        size_t keep = ~size_t(0);
        SR_CUDA(cudaMemPoolSetAttribute(made, cudaMemPoolAttrReleaseThreshold, &keep));
        return made;
    }();
    int gpu, multiprocessors;
    SR_CUDA(cudaGetDevice(&gpu));
    SR_CUDA(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, gpu));

    State state{count};
    char* memory = nullptr;
    size_t bytes = 0;
    const auto place_all = [&] {  // first to find the size, then for good
        bytes = 0;
        const auto place = [&](auto*& pointer, size_t n) {
            pointer = reinterpret_cast<std::remove_reference_t<decltype(pointer)>>(memory + bytes);
            bytes += (n * sizeof *pointer + 255) / 256 * 256;
        };
        place(state.queues, settings.steps + 2);
        const size_t cleared = bytes;
        place(state.fits, count);
        place(state.programs, count);
        place(state.code, count);
        place(state.input, count);
        for (int k = 0; k < 2; ++k) {
            place(state.constant[k], count);
            place(state.sums[k], SCREEN ? size_t(count) * STRIDE : 0);
            place(state.active[k], k == 0 || SCREEN ? size_t(count) * GROUPS : 0);
        }
        return cleared;
    };
    place_all();
    SR_CUDA(cudaMallocFromPoolAsync(&memory, bytes, pool, stream));
    SR_CUDA(cudaMemsetAsync(memory, 0, place_all(), stream));

    constexpr int THREADS = 256;
    static thread_local uint32_t* const wide = [] {  // whether there are wide trees, in memory the device can write to
        uint32_t* made;
        SR_CUDA(cudaMallocHost(&made, sizeof *made));
        return made;
    }();
    static thread_local const cudaEvent_t prepared = [] {
        cudaEvent_t made;
        SR_CUDA(cudaEventCreateWithFlags(&made, cudaEventDisableTiming));
        return made;
    }();
    static thread_local const cudaStream_t side = [] {
        cudaStream_t made;
        SR_CUDA(cudaStreamCreateWithFlags(&made, cudaStreamNonBlocking));
        return made;
    }();
    const auto launch_alone = [&](auto wide_ones, cudaStream_t on) {
        using A = Alone<wide_ones>;
        launch(fit_alone<wide_ones>, multiprocessors, A::WARPS * 32, A::W::shared_bytes(data), on, data, state,
               settings, trees, losses);
    };
    launch(prepare, multiprocessors, THREADS, 0, stream, state, (const Tree*)trees, settings, independent);
    SR_CUDA(cudaMemcpyAsync(wide, &state.queues[0].count[NARROW], sizeof *wide, cudaMemcpyDeviceToHost, stream));
    SR_CUDA(cudaEventRecord(prepared, stream));
    // The few wide trees take long, so they run beside the others.
    const auto launch_wide = [&] {
        SR_CUDA(cudaEventSynchronize(prepared));
        if (*wide == 0) return;
        launch_alone(std::true_type(), side);
        SR_CUDA(cudaEventRecord(prepared, side));
    };
    if (!SCREEN) {
        launch_alone(std::false_type(), stream);
        launch_wide();
    } else {
        for (int round = 0; round <= settings.steps; ++round) {
            launch(slope_pass, multiprocessors, SCREEN_WARPS * 32, ScreenWorker::shared_bytes(data), stream, data,
                   state, round, round == settings.steps);
            if (round == 0) launch_wide();
            launch(update, multiprocessors, THREADS, 0, stream, state, round, settings, trees, losses);
        }
    }
    SR_CUDA(cudaStreamWaitEvent(stream, prepared));
    SR_CUDA(cudaFreeAsync(memory, stream));
}

}  // namespace fitting

// Fits the constants of every tree by at most settings.steps LM steps on the mean squared error, and writes the best
// constants found and their loss. The loss is +inf if the tree is invalid at its starting constants. Trees without
// constants are scored. The result for a tree does not depend on the others. Waits until earlier GPU work is done.
inline void fit_constants(const DeviceData& data, const FitSettings& settings, Tree* trees, float* losses,
                          size_t count) {
    using namespace fitting;
    DeviceData used = data;
    if (settings.rows > 0 && settings.rows < data.rows) used.rows = settings.rows;
    FitSettings now = settings;
    now.rows = used.rows;
    for (size_t first = 0; first < count; first += MAX_BATCH) {
        const uint32_t batch = uint32_t(std::min(count - first, MAX_BATCH));
        const auto fit = used.rows <= SCREEN_ROWS ? fit_batch<true> : fit_batch<false>;
        fit(used, now, trees + first, losses + first, batch);
    }
}

}  // namespace sr
