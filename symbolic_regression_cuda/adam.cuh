// Constant optimization on the device with Adam: one tree per warp, every pass of a tree inside one kernel.
//
// Lane 0 translates the tree into a Program. The warp then sweeps the rows in blocks, ROWS rows per lane for each
// instruction. Each slope is the derivative of a subtree with respect to one of its constants. To update the slopes
// in registers less often, `tangent` holds a factor still owed to every slope of the subtree in the accumulator.
// Operators only multiply the tangent. The slopes are brought up to date when two subtrees that both depend on
// constants meet, or when the accumulator is set aside for another subtree.

// Trees with fewer constants need fewer registers and less code, so there is one kernel per range of constant counts.
#pragma once

#include "data.cuh"
#include "rows.cuh"

namespace sr {

struct OptimizerSettings { int steps = 8; double learning_rate = 0.05; };
struct EvalCounts { unsigned long long evals, nodes; };

namespace optimizer {

enum Source { FROM_FEATURE, FROM_CONSTANT, FROM_PENDING };  // of a binary operator's other operand

// An instruction does one thing, so that running it takes one jump. The operators come first: binary ones by source of
// the other operand, side of the accumulator and dependence, then unary ones without and with derivatives.
SR_HD constexpr int binary_code(int op, int source, bool left, int depends) {
    return ((op * 3 + source) * 2 + left) * 4 + depends;
}
constexpr int BINARY_CODES = NUM_BINARY * 24;
SR_HD constexpr int unary_code(int op, bool gradient) { return BINARY_CODES + op * 2 + gradient; }
enum Code {
    START_FEATURE = BINARY_CODES + NUM_UNARY * 2,  // load a leaf into the accumulator
    START_CONSTANT,                                // the same, with a tangent of one
    PUSH_START_FEATURE, PUSH_START_CONSTANT,       // first set the accumulator aside, in registers
    EVICT, REFILL,   // move the value set aside last from registers to local memory, or back
    // The rest is for derivatives only.
    SETTLE,          // the tangent becomes one
    SPILLED_HELD, SPILLED_OTHER,  // update slopes in local memory
    UPDATE_HELD      // update slopes in registers and settle, then the same with the other derivative as the factor
};

// Updates multiply the slopes of constants first..last-1 by a factor, the tangent or the derivative with respect to
// the other operand, or set the slope of one constant to it. With SLOPES slopes in registers, every combination of
// those has its own number.
template <int SLOPES> struct Update {
    static constexpr int FIRST_SCALE = SLOPES, COUNT = SLOPES + SLOPES * (SLOPES + 1) / 2;
    SR_HD static constexpr int scale(int first, int last) { return FIRST_SCALE + range_number(SLOPES, first, last); }
};

struct alignas(8) Instruction {
    int code;
    uint32_t operand;  // feature byte offset in `table`, constant bits, slot or range of spilled slopes
};
constexpr uint32_t IS_NEW = 1u << 31;  // set in a range if its slope is written for the first time
constexpr int MAX_INSTRUCTIONS = 4 * MAX_NODES;

struct Program {
    Instruction instructions[MAX_INSTRUCTIONS + 1];  // filled from the back; the last is only read ahead, never run
    uint32_t tree[sizeof(Tree) / 4];
    uint8_t constant_at[MAX_CONSTANTS];  // the instruction that holds each constant
    uint32_t subtrees[MAX_NODES];        // used by the Compiler
    uint8_t begin, length;               // the instructions that are used
    uint8_t new_slope;                   // the tree has one constant and its slope is just the tangent
};

extern __shared__ char table[];  // the features, then the targets, then one Program per warp

// Writes the instructions from the last to the first, going down from the root. Of two operands that are operators, the
// one that needs more values at once is evaluated first and set aside, and the other ends in the accumulator.
template <int SLOPES> class Compiler {
    // What is known about the subtree that ends at a node, packed in one word: its size, the constants first..last-1 it
    // holds, how many values are held at once while evaluating it (0 for a leaf), and flags.
    using Subtree = uint32_t;
    static constexpr uint32_t FIRST = 1u << 8, LAST = 1u << 16, NEED = 1u << 24;
    static constexpr uint32_t DEPENDS = 1u << 28;       // it holds a constant
    static constexpr uint32_t IS_UNWRITTEN = 1u << 29;  // it holds one constant, whose slope is still just the tangent
    static constexpr uint32_t OWES = 1u << 30;          // its tangent may differ from one
    __device__ static int size(Subtree s) { return s & 0xff; }
    __device__ static int first(Subtree s) { return s >> 8 & 0xff; }
    __device__ static int last(Subtree s) { return s >> 16 & 0xff; }
    __device__ static int need(Subtree s) { return s >> 24 & 0xf; }

    Program& program;
    const Tree& tree;
    const int column_bytes;
    int begin = MAX_INSTRUCTIONS;

    __device__ void emit(int code, uint32_t operand = 0) { program.instructions[--begin] = {code, operand}; }
    __device__ void emit_leaf(int code, int i, Subtree leaf) {
        const Node node = tree.node[i];
        if (is_feature(node)) {
            emit(code, feature_index(node) * column_bytes);
        } else {
            emit(code, __float_as_uint(tree.constant[first(leaf)]));
            program.constant_at[first(leaf)] = begin;
        }
    }
    __device__ void emit_start(int i, Subtree leaf, bool pushes) {
        emit_leaf(is_feature(tree.node[i]) ? (pushes ? PUSH_START_FEATURE : START_FEATURE)
                                           : (pushes ? PUSH_START_CONSTANT : START_CONSTANT), i, leaf);
    }
    __device__ void emit_update(bool by_tangent, Subtree s, bool is_new) {
        using U = Update<SLOPES>;
        const int a = first(s), b = last(s);
        if (a < SLOPES) emit(UPDATE_HELD + (by_tangent ? 0 : U::COUNT) + (is_new ? a : U::scale(a, min(b, SLOPES))));
        else if (by_tangent) emit(SETTLE);
        if (b > SLOPES)
            emit(by_tangent ? SPILLED_HELD : SPILLED_OTHER,
                 (max(a, SLOPES) - SLOPES) << 8 | (b - SLOPES) | (is_new ? IS_NEW : 0));
    }
    __device__ void describe_subtrees() {
        uint32_t constants = 0;
        Subtree r = 0;  // of the previous node
        for (int i = 0; i < tree.size; ++i) {
            const Node node = tree.node[i];
            Subtree s;
            if (is_leaf(node)) {
                s = 1 + constants * (FIRST + LAST);
                if (is_constant(node)) s += LAST + DEPENDS + IS_UNWRITTEN, ++constants;
            } else if (!is_binary(node)) {
                s = (r + 1) | OWES;
                if (need(r) == 0) s += NEED;
            } else {
                const Subtree l = program.subtrees[i - 1 - size(r)];
                const int nl = need(l), nr = need(r);
                s = (size(l) + size(r) + 1) + first(l) * FIRST + last(r) * LAST + ((l | r) & DEPENDS);
                s += (nl == nr ? nl + 1 : max(nl, nr)) * NEED;
                if (!(l & r & DEPENDS)) {
                    const Subtree dependent = l & DEPENDS ? l : r;
                    const bool set_aside = nl > 0 && nr > 0 && (nr > nl) == !(l & DEPENDS);
                    s |= OWES | (set_aside ? 0 : dependent & IS_UNWRITTEN);
                }
            }
            program.subtrees[i] = r = s;
        }
    }

public:
    __device__ Compiler(Program& program, int column_bytes)
        : program(program), tree(*reinterpret_cast<const Tree*>(program.tree)), column_bytes(column_bytes) {}

    __device__ void run() {
        describe_subtrees();
        int i = tree.size - 1;
        Subtree s = program.subtrees[i];
        program.new_slope = (s & IS_UNWRITTEN) != 0;
        if (need(s) == 0) emit_start(i, s, false);  // a lone leaf
        // Operands to evaluate before those already written: the node, and how many values are aside meanwhile.
        uint8_t waiting[max_pending() + 1];
        int n_waiting = 0;
        while (need(s) > 0) {
            const Node node = tree.node[i];
            int next = i - 1;
            Subtree next_subtree = program.subtrees[i - 1];
            if (!is_binary(node)) {
                emit(unary_code(unary_index(node), s & DEPENDS));
                if (need(next_subtree) == 0) emit_start(next, next_subtree, n_waiting > 0);
            } else {
                const int op = binary_index(node), r = i - 1, l = r - size(next_subtree);
                const Subtree right = next_subtree, left = program.subtrees[l];
                const int nl = need(left), nr = need(right);
                const bool both = nl > 0 && nr > 0;
                // The left operand ends in the accumulator.
                const bool holds_left = both ? nr > nl : nl > 0 || (nr == 0 && !is_constant(tree.node[l]));
                const Subtree held = holds_left ? left : right, other = holds_left ? right : left;
                if (left & right & DEPENDS) {
                    if (!both || binary_derivative(op, !holds_left) != PLUS_ONE) emit_update(false, other, !both);
                    emit_update(true, held, held & IS_UNWRITTEN);
                }
                const int depends = (held & DEPENDS ? HELD : 0) + (other & DEPENDS ? OTHER_ONLY : 0);
                const int source = both ? FROM_PENDING : other & DEPENDS ? FROM_CONSTANT : FROM_FEATURE;
                const int code = binary_code(op, source, holds_left, depends);
                next = holds_left ? l : r;
                next_subtree = held;
                if (both) {
                    emit(code);
                    if (need(held) > 1) emit(REFILL, n_waiting);
                    waiting[n_waiting++] = holds_left ? r : l;
                } else {
                    emit_leaf(code, holds_left ? r : l, other);
                    if (need(held) == 0) emit_start(next, held, n_waiting > 0);
                }
            }
            i = next;
            s = next_subtree;
            if (need(s) == 0 && n_waiting > 0) {  // on to an operand that is set aside once evaluated
                i = waiting[--n_waiting];
                s = program.subtrees[i];
                if (n_waiting > 0 && need(s) == 1) emit(EVICT, n_waiting - 1);
                if ((s & DEPENDS) && (s & OWES)) emit_update(true, s, s & IS_UNWRITTEN);
            }
        }
        program.begin = begin;
        program.length = MAX_INSTRUCTIONS - begin;
    }
};

template <class O, bool GRADIENT> __device__ __noinline__ void unary_any_range(float* value, float* tangent, int rows) {
    for (int k = 0; k < rows; ++k) {
        const float x = value[k];
        value[k] = O::eval(x);
        if constexpr (GRADIENT) tangent[k] = chain(tangent[k], O::dx(x, value[k]));
    }
}

// Runs a Program on 32 * ROWS rows, ROWS on each lane.
//
// The state that lives across instructions is one bank of ROWS registers each for: the value in the accumulator, its
// tangent, the other operand of a binary operator and then the derivative with respect to it, one value set aside,
// and SLOPES slopes. They are declared as PTX registers. As ordinary arrays, the compiler front end copies them
// wherever branches of the interpreter join, which costs as many instructions as the arithmetic.
template <int ROWS, int SLOPES> struct Interpreter {
    static_assert(SLOPES >= 1 && SLOPES < MAX_CONSTANTS);
    using Asm = Banks<ROWS>;
    using Rows = typename Asm::Rows;
    using Slot = typename Asm::Slot;
    struct LocalMemory {
        Slot pending[max_pending() - 1];
        Slot slope[MAX_CONSTANTS - SLOPES];
        float gradient[MAX_CONSTANTS - SLOPES];
    };
    enum Bank { VALUE, TANGENT, OTHER, PENDING, FIRST_SLOPE, BANKS = FIRST_SLOPE + SLOPES };

    __device__ __forceinline__ static void declare_registers() {
        Asm::template declare_registers<BANKS>();
        asm volatile(".reg .f32 sr_gradient<%0>;" :: "n"(SLOPES));
    }
    __device__ __forceinline__ static float dot(const Rows& a, const Rows& b) {
        float sum[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) sum[k] = a[k] * b[k];
#pragma unroll
        for (int k = 4; k < ROWS; ++k) sum[k % 4] += a[k] * b[k];
        return (sum[0] + sum[1]) + (sum[2] + sum[3]);
    }

    // `poison` records non-finite operator results that another operator could hide. Constants skip this check.
    template <class O, bool GRADIENT> __device__ __forceinline__ static void unary(bool exact, float& poison) {
        Rows value, tangent;
        Asm::template get<VALUE>(value);
        if constexpr (GRADIENT) Asm::template get<TANGENT>(tangent);
        if (outside_range<O>(exact, value)) {
            Rows stored_value, stored_tangent;
#pragma unroll
            for (int k = 0; k < ROWS; ++k) {
                stored_value[k] = value[k];
                if constexpr (GRADIENT) stored_tangent[k] = tangent[k];
            }
            unary_any_range<O, GRADIENT>(stored_value, stored_tangent, ROWS);
            Asm::template set<VALUE>(stored_value);
            if constexpr (GRADIENT) Asm::template set<TANGENT>(stored_tangent);
        } else {
            unary_in_range<O, GRADIENT>(value, tangent, poison);
            Asm::template set<VALUE>(value);
            if constexpr (GRADIENT) Asm::template set<TANGENT>(tangent);
        }
    }

    template <class O, int SOURCE, bool LEFT, int DEPENDS>
    __device__ __forceinline__ static void binary(uint32_t operand, uint32_t rows, bool exact, float& poison) {
        if constexpr ((SOURCE == FROM_FEATURE && (DEPENDS & OTHER_ONLY)) ||
                      (SOURCE == FROM_CONSTANT && DEPENDS == HELD)) {
            __builtin_unreachable();
        } else {
            Rows value, tangent, other;
            if constexpr (SOURCE == FROM_CONSTANT) {
#pragma unroll
                for (int k = 0; k < ROWS; ++k) other[k] = __uint_as_float(operand);
            } else {
                if constexpr (SOURCE == FROM_FEATURE) Asm::template load_feature<OTHER>(operand, rows);
                Asm::template get<SOURCE == FROM_FEATURE ? OTHER : PENDING>(other);
            }
            Asm::template get<VALUE>(value);
            if constexpr (DEPENDS & HELD) Asm::template get<TANGENT>(tangent);
            constexpr int TO = DEPENDS == BOTH ? OTHER : TANGENT;
            if (LEFT ? outside_range<O>(exact, value, other) : outside_range<O>(exact, other, value)) {
                Rows stored_value, stored_tangent, stored_other;
#pragma unroll
                for (int k = 0; k < ROWS; ++k) {
                    stored_value[k] = value[k];
                    stored_other[k] = other[k];
                    if constexpr (DEPENDS & HELD) stored_tangent[k] = tangent[k];
                }
                binary_any_range<O, LEFT, DEPENDS>(stored_value, stored_tangent, stored_other, ROWS);
                Asm::template finish_binary<DEPENDS, VALUE, TANGENT, TO>(stored_value, stored_tangent, stored_other);
            } else {
                binary_in_range<O, LEFT, DEPENDS, SOURCE == FROM_PENDING>(value, tangent, other, poison);
                Asm::template finish_binary<DEPENDS, VALUE, TANGENT, TO>(value, tangent, other);
            }
        }
    }

    template <int UPDATE> __device__ __forceinline__ static void update_slopes() {
        using U = Update<SLOPES>;
        constexpr int FACTOR = UPDATE < U::COUNT ? TANGENT : OTHER, WHICH = UPDATE % U::COUNT;
        if constexpr (UPDATE >= 2 * U::COUNT) {
            __builtin_unreachable();
        } else {
            if constexpr (WHICH < U::FIRST_SCALE) Asm::template copy<FIRST_SLOPE + WHICH, FACTOR>();
            else Asm::template scale_range<FACTOR, FIRST_SLOPE, SLOPES, WHICH - U::FIRST_SCALE>();
            if constexpr (FACTOR == TANGENT) Asm::template set_to_one<TANGENT>();
        }
    }
    template <int FACTOR> __device__ __forceinline__ static void update_spilled(uint32_t range, LocalMemory& memory) {
        Rows factor, slope;
        Asm::template get<FACTOR>(factor);
        const bool sets = range & IS_NEW;
        for (int c = (range & ~IS_NEW) >> 8; c < int(range & 0xff); ++c) {
            if (!sets) Asm::load(slope, memory.slope[c], 1);
#pragma unroll
            for (int k = 0; k < ROWS; ++k) slope[k] = sets ? factor[k] : slope[k] * factor[k];
            Asm::save(memory.slope[c], slope);
        }
    }

    __device__ __forceinline__ static void run(int code, uint32_t operand, uint32_t first_row, LocalMemory& memory,
                                               bool exact, float& poison) {
        constexpr int UPDATE_CASES = 64, USED = UPDATE_HELD + UPDATE_CASES;
        constexpr int TABLE = USED < 256 ? 256 : USED < 1024 ? 1024 : 4096;
        static_assert(2 * Update<SLOPES>::COUNT <= UPDATE_CASES && USED < TABLE);
        Rows rows;
        switch (code & (TABLE - 1)) {  // every value has a case, so the jump needs no range check
#define SR_FORM(Id, source, left, depends)                                 \
    case binary_code(binary_id::Id, source, left, depends):                \
        binary<op::Id, source, left, depends>(operand, first_row, exact, poison); \
        break;
#define SR_SIDES(Id, source, depends) SR_FORM(Id, source, false, depends) SR_FORM(Id, source, true, depends)
#define SR_SOURCES(Id, needs) \
    SR_SIDES(Id, FROM_FEATURE, needs) SR_SIDES(Id, FROM_CONSTANT, needs) SR_SIDES(Id, FROM_PENDING, needs)
#define SR_CASE(Id, ...) \
    SR_SOURCES(Id, NEITHER) SR_SOURCES(Id, HELD) SR_SOURCES(Id, OTHER_ONLY) SR_SOURCES(Id, BOTH)
            SR_BINARY_OPS(SR_CASE)
#undef SR_CASE
#undef SR_SOURCES
#undef SR_SIDES
#undef SR_FORM
#define SR_CASE(Id, ...)                                                       \
    case unary_code(unary_id::Id, false): unary<op::Id, false>(exact, poison); break; \
    case unary_code(unary_id::Id, true): unary<op::Id, true>(exact, poison); break;
            SR_UNARY_OPS(SR_CASE)
#undef SR_CASE
            case PUSH_START_FEATURE: Asm::template copy<PENDING, VALUE>(); [[fallthrough]];
            case START_FEATURE: Asm::template load_feature<VALUE>(operand, first_row); break;
            case PUSH_START_CONSTANT: Asm::template copy<PENDING, VALUE>(); [[fallthrough]];
            case START_CONSTANT: Asm::template start_constant<VALUE, TANGENT>(operand); break;
            case EVICT:
                Asm::template get<PENDING>(rows);
                Asm::save(memory.pending[operand], rows);
                break;
            case REFILL:
                Asm::load(rows, memory.pending[operand], 1);
                Asm::template set<PENDING>(rows);
                break;
            case SETTLE: Asm::template set_to_one<TANGENT>(); break;
            case SPILLED_HELD: update_spilled<TANGENT>(operand, memory); break;
            case SPILLED_OTHER: update_spilled<OTHER>(operand, memory); break;
#define SR_CASE(u) case UPDATE_HELD + u: update_slopes<u>(); break;
#define SR_CASES(u)                                                \
    SR_CASE(u) SR_CASE(u + 1) SR_CASE(u + 2) SR_CASE(u + 3)       \
    SR_CASE(u + 4) SR_CASE(u + 5) SR_CASE(u + 6) SR_CASE(u + 7)
            SR_CASES(0) SR_CASES(8) SR_CASES(16) SR_CASES(24) SR_CASES(32) SR_CASES(40) SR_CASES(48) SR_CASES(56)
#undef SR_CASES
#undef SR_CASE
            // Never run. They fill the table, and differ so that the compiler keeps the last entry.
            case TABLE - 1: Asm::template set_to_one<OTHER>(); break;
            default: Asm::template set_to_one<TANGENT>(); break;
        }
    }

    // Adds sum(adjoint * slope) over this lane's rows to the gradient of every constant from C on.
    template <int C>
    __device__ __forceinline__ static void add_gradient(const Rows& adjoint, int n_constants, LocalMemory& memory) {
        Rows slope;
        if constexpr (C < SLOPES) {
            Asm::template get<FIRST_SLOPE + C>(slope);
            asm volatile("add.f32 sr_gradient%1, sr_gradient%1, %0;" :: "f"(dot(adjoint, slope)), "n"(C));
            if (C + 1 < n_constants) add_gradient<C + 1>(adjoint, n_constants, memory);
        } else {
            for (int c = 0; c < n_constants - SLOPES; ++c) {
                Asm::load(slope, memory.slope[c], 1);
                memory.gradient[c] += dot(adjoint, slope);
            }
        }
    }
    template <int C = 0> __device__ __forceinline__ static void clear_gradient(int n_constants, LocalMemory& memory) {
        if constexpr (C < SLOPES) {
            asm volatile("mov.f32 sr_gradient%0, 0f00000000;" :: "n"(C));
            clear_gradient<C + 1>(n_constants, memory);
        } else {
            for (int c = 0; c < n_constants - SLOPES; ++c) memory.gradient[c] = 0.0f;
        }
    }
    // Lane c receives the gradient of constant c.
    template <int C = 0>
    __device__ __forceinline__ static void collect_gradient(int lane, int n_constants, const LocalMemory& memory,
                                                            float& mine) {
        if constexpr (C < SLOPES) {
            float sum;
            asm volatile("mov.f32 %0, sr_gradient%1;" : "=f"(sum) : "n"(C));
            sum = sum_over_lanes(sum);
            if (lane == C) mine = sum;
            if (C + 1 < n_constants) collect_gradient<C + 1>(lane, n_constants, memory, mine);
        } else {
            for (int c = SLOPES; c < n_constants; ++c) {
                const float sum = sum_over_lanes(memory.gradient[c - SLOPES]);
                if (lane == c) mine = sum;
            }
        }
    }
};

// All 32 lanes of a warp work on one tree together. Lane i owns constant i.
template <int ROWS, int SLOPES, int WARPS_PER_BLOCK> class WarpObjective {
    using I = Interpreter<ROWS, SLOPES>;
    using Rows = typename I::Rows;
    static constexpr int BLOCK_ROWS = 32 * ROWS;
    const int rows, column_bytes, target_offset, lane;
    Program& program;

public:
    static constexpr int WARPS = WARPS_PER_BLOCK;
    static_assert(WARPS % 4 == 0 && WARPS >= 8 && MAX_CONSTANTS <= 32);
    static constexpr int REGISTERS = registers(WARPS);

    int size = 0, n_constants = 0;
    float constant = 0.0f;  // this lane's

    static size_t shared_bytes(const DeviceData& data) {
        return size_t(data.features + 1) * column_rows(data.rows, BLOCK_ROWS) * sizeof(float) + WARPS * sizeof(Program);
    }

    // Called once by every thread of the block. Padding rows repeat row 0, so they can never be invalid on their own.
    __device__ __forceinline__ explicit WarpObjective(const DeviceData& data)
        : rows(data.rows), column_bytes(column_rows(data.rows, BLOCK_ROWS) * sizeof(float)),
          target_offset(data.features * column_bytes),
          lane(threadIdx.x % 32),
          program(reinterpret_cast<Program*>(table + target_offset + column_bytes)[threadIdx.x / 32]) {
        const int length = column_rows(data.rows, BLOCK_ROWS);
        for (int i = threadIdx.x; i < (data.features + 1) * length; i += blockDim.x) {
            const int column = i / length, row = i % length < rows ? i % length : 0;
            reinterpret_cast<float*>(table)[i] =
                column < data.features ? data.x[column * data.stride + row] : data.y[row];
        }
        I::declare_registers();
        __syncthreads();
    }

    __device__ void set_tree(const Tree& source) {
        constexpr int words = sizeof(Tree) / 4;
        static_assert(words <= 32);
        if (lane < words) program.tree[lane] = reinterpret_cast<const uint32_t*>(&source)[lane];
        __syncwarp();
        if (lane == 0) {
            program.instructions[MAX_INSTRUCTIONS] = {};
            Compiler<SLOPES>(program, column_bytes).run();
        }
        const Tree& tree = *reinterpret_cast<const Tree*>(program.tree);
        size = tree.size;
        n_constants = tree.n_constants;
        constant = lane < n_constants ? tree.constant[lane] : 0.0f;
        __syncwarp();
    }

    // Makes the next pass use every lane's `constant`.
    __device__ void publish_constants() {
        if (lane < n_constants) program.instructions[program.constant_at[lane]].operand = __float_as_uint(constant);
        __syncwarp();
    }

    // Later passes only compute the loss, with the constants last published.
    __device__ void drop_gradient() {
        if (lane == 0) {
            int length = 0;
            Instruction* const instructions = program.instructions + program.begin;
            for (int i = 0; i < program.length; ++i) {
                Instruction instruction = instructions[i];
                if (instruction.code >= SETTLE) continue;
                if (instruction.code < START_FEATURE) instruction.code &= instruction.code < BINARY_CODES ? ~3 : ~1;
                instructions[length++] = instruction;
            }
            program.length = length;
        }
        __syncwarp();
    }

    // Returns the mean squared error, or +inf if any node is non-finite on any row. With `with_gradient`, `slope`
    // receives the derivative with respect to this lane's constant. Must be inlined, to see the PTX registers.
    __device__ __forceinline__ float evaluate(bool with_gradient, float& slope) {
        // QuickMath can overflow where Math just does not, so only Math makes a tree invalid.
        float loss = INFINITY;
#pragma unroll 1
        for (int exact = 0; exact < 2 && !isfinite(loss); ++exact) loss = evaluate_with(exact, with_gradient, slope);
        return loss;
    }

private:
    __device__ __forceinline__ float evaluate_with(bool exact, bool with_gradient, float& slope) {
        typename I::LocalMemory memory;
        const int length = program.length;
        const uint32_t shared_table = shared_address(table);
        const bool new_slope = program.new_slope;
        float loss = 0.0f;
        I::clear_gradient(n_constants, memory);
        for (int first = 0; first < rows; first += BLOCK_ROWS) {
            const int row_offset = (first + lane * 4) * sizeof(float);
            const uint32_t first_row = shared_table + row_offset;
            float poison = 0.0f;
            // The next instruction is read while the current one runs.
            const Instruction* at = program.instructions + program.begin;
            const Instruction* const end = at + length;
            Instruction next = *at;
            for (bool more = true; more;) {
                const Instruction now = next;
                more = ++at < end;
                next = *at;
                I::run(now.code, now.operand, first_row, memory, exact, poison);
            }

            Rows residual, value;
            I::Asm::template get<I::VALUE>(value);
            I::Asm::load(residual, reinterpret_cast<const float4*>(table + target_offset + row_offset), 32);
#pragma unroll
            for (int k = 0; k < ROWS; ++k) residual[k] = value[k] - residual[k];
            if (first + BLOCK_ROWS > rows) {
#pragma unroll
                for (int k = 0; k < ROWS; ++k)
                    if (first + k / 4 * 128 + lane * 4 + k % 4 >= rows) residual[k] = 0.0f;
            }
            loss += I::dot(residual, residual) + poison;
            if (__any_sync(~0u, !isfinite(loss))) return INFINITY;
            if (with_gradient) {
                Rows adjoint;
                I::Asm::template get<I::TANGENT>(adjoint);
                if (new_slope) I::Asm::template copy<I::FIRST_SLOPE, I::TANGENT>();
#pragma unroll
                for (int k = 0; k < ROWS; ++k) adjoint[k] = new_slope ? residual[k] : adjoint[k] * residual[k];
                I::template add_gradient<0>(adjoint, n_constants, memory);
            }
        }
        if (with_gradient) {
            I::collect_gradient(lane, n_constants, memory, slope);
            slope *= 2.0f / rows;
        }
        return sum_over_lanes(loss) / rows;
    }
};

// Adam for this lane's constant, in double precision. Each pass uses the constant rounded to float.
struct Adam {
    double constant, mean = 0.0, square = 0.0;

    // Takes step number `step`, counted from 1, and returns the constant for the next pass.
    __device__ float update(float slope, double learning_rate, int step) {
        if (fabsf(slope) < 1e20f) {
            double mean_decay = 1.0, square_decay = 1.0;
            for (int k = 0; k < step; ++k) {
                mean_decay *= 0.9;
                square_decay *= 0.999;
            }
            mean = 0.9 * mean + (1.0 - 0.9) * slope;
            square = 0.999 * square + (1.0 - 0.999) * slope * slope;
            constant -= learning_rate * (mean / (1.0 - mean_decay)) / (sqrt(square / (1.0 - square_decay)) + 1e-8);
        }
        return float(constant);
    }
};

template <int ROWS, int SLOPES, int WARPS>
__global__ __maxnreg__((WarpObjective<ROWS, SLOPES, WARPS>::REGISTERS))
void optimize(DeviceData data, OptimizerSettings settings, Tree* trees, float* losses, unsigned char* improved,
              size_t count, EvalCounts* counts, size_t trees_per_count, unsigned long long* next,
              int min_constants, int max_constants) {
    WarpObjective<ROWS, SLOPES, WARPS> objective(data);
    const int lane = threadIdx.x % 32;
    for (;;) {
        unsigned long long i = 0;
        if (lane == 0) i = atomicAdd(next, 1ull);
        i = __shfl_sync(~0u, i, 0);
        if (i >= count) break;
        if (trees[i].n_constants < min_constants || trees[i].n_constants > max_constants) continue;
        objective.set_tree(trees[i]);
        Adam adam{objective.constant};
        int evals = 0;
        float baseline = 0.0f, best_loss = 0.0f, best_constant = 0.0f;
        for (int pass = 0; pass <= settings.steps; ++pass) {
            const bool last = pass == settings.steps;
            if (last) objective.drop_gradient();
            float slope = 0.0f;
            const float loss = objective.evaluate(!last, slope);
            ++evals;
            if (!isfinite(loss)) {
                if (!last) best_loss = baseline;  // discards every step
                break;
            }
            if (pass == 0) baseline = loss;
            if (pass == 0 || loss < best_loss) {
                best_loss = loss;
                best_constant = objective.constant;
            }
            if (last) break;
            // Double precision is slow on this GPU, so only the lanes that own a constant do this.
            if (lane < objective.n_constants) objective.constant = adam.update(slope, settings.learning_rate, pass + 1);
            objective.publish_constants();
        }
        if (best_loss < baseline) {
            if (lane < objective.n_constants) trees[i].constant[lane] = best_constant;
            if (lane == 0) losses[i] = best_loss;
            if (lane == 0) improved[i] = 1;
        }
        if (lane == 0) atomicAdd(&counts[i / trees_per_count].evals, (unsigned long long)(evals));
        if (lane == 0) atomicAdd(&counts[i / trees_per_count].nodes, (unsigned long long)(evals * objective.size));
    }
}

template <int ROWS, int SLOPES, int WARPS>
void launch(const DeviceData& data, const OptimizerSettings& settings, Tree* trees, float* losses,
            unsigned char* improved, size_t count, EvalCounts* counts, size_t trees_per_count,
            unsigned long long* next, int min_constants, int max_constants, cudaStream_t stream) {
    int gpu, multiprocessors;
    SR_CUDA(cudaGetDevice(&gpu));
    SR_CUDA(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, gpu));
    const int shared = int(WarpObjective<ROWS, SLOPES, WARPS>::shared_bytes(data));
    const auto kernel = optimize<ROWS, SLOPES, WARPS>;
    reserve_shared_memory(kernel, shared);
    SR_CUDA(cudaMemsetAsync(next, 0, sizeof *next, stream));
    kernel<<<multiprocessors, WARPS * 32, shared, stream>>>(
        data, settings, trees, losses, improved, count, counts, trees_per_count, next, min_constants, max_constants);
    SR_CUDA(cudaGetLastError());
}

}  // namespace optimizer

// Runs Adam on every tree that has constants. The loss it has to beat is that of the first pass, at the
// current constants: losses[i] is never read, so it may be out of date or infinite. Where the result is better, writes
// the constants and the loss and sets improved[i] = 1; otherwise leaves both unchanged and sets improved[i] = 0. The
// data must be finite. The result for a tree does not depend on which warp runs it. counts is device memory, and tree i
// adds to counts[i / trees_per_count]: evals is the number of passes begun, including one that stops at a non-finite
// value and ends the work on that tree, and nodes is the sum of tree sizes over those passes.
inline void optimize_constants(const DeviceData& data, const OptimizerSettings& settings, Tree* trees, float* losses,
                               unsigned char* improved, size_t count, EvalCounts* counts, size_t trees_per_count,
                               cudaStream_t stream) {
    unsigned long long* next;
    SR_CUDA(cudaMallocAsync(&next, sizeof *next, stream));
    SR_CUDA(cudaMemsetAsync(improved, 0, count, stream));
#define SR_LAUNCH(min_constants, max_constants, rows, slopes, warps) \
    optimizer::launch<rows, slopes, warps>(data, settings, trees, losses, improved, count, counts, \
                                           trees_per_count, next, min_constants, max_constants, stream);
    SR_LAUNCH(1, 2, 8, 2, 16)
    SR_LAUNCH(3, 4, 8, 4, 16)
    SR_LAUNCH(5, MAX_CONSTANTS, 8, 6, 12)
#undef SR_LAUNCH
    SR_CUDA(cudaFreeAsync(next, stream));
}

}  // namespace sr
