// Loss evaluator built as an accumulator machine.
//
// Every lane compiles its own tree into a short program. The 32 lanes then run the programs one after another, each
// lane on its own rows. One instruction applies one operator to ROWS rows per lane: it reads the accumulator and at
// most one other operand, and writes the accumulator. The value of a left operand that has to wait for the right one is
// saved, in registers if they are free.
//
// Constant subtrees are evaluated once per tree instead of once per row.
#pragma once

#include "data.cuh"
#include "rows.cuh"

namespace sr {

// Build with --jump-table-density=50: without it, nvcc turns the opcode switch into a tree of compares.
namespace accumulator {

constexpr int ROWS = 24;              // rows per lane and instruction
constexpr int BATCH = 4;              // programs moved to shared memory at a time
constexpr int CHUNKS = Banks<ROWS>::QUADS;  // 128-bit loads per operand
constexpr int CHUNK_ROWS = 32 * 4;    // rows one warp reads with one 128-bit load per lane
constexpr int PASS_ROWS = 32 * ROWS;  // rows per warp and program run

// Operands that can wait at once: each needs a left operand of two nodes and its operator, around a right one of two.
constexpr int MAX_SAVED = (MAX_NODES - 2) / 3;
constexpr int MAX_INSTRUCTIONS = MAX_NODES + 1;  // operators, one load per value held, and ADD_LOSS

// Opcodes: unary operators; then for each binary operator its variants, by where the operand is and on which side; then
// the instructions below. A saved value is always the left operand.
enum Variant : int {
    IMMEDIATE_RIGHT, IMMEDIATE_LEFT, COLUMN_RIGHT, COLUMN_LEFT, SAVED_LEFT, SAVED_DEEPER_LEFT, VARIANTS
};
__host__ __device__ constexpr int binary_opcode(int id, int variant) { return NUM_UNARY + id * VARIANTS + variant; }
enum Control : int {
    LOAD_IMMEDIATE = NUM_UNARY + NUM_BINARY * VARIANTS,
    LOAD_COLUMN,
    SAVE_THEN_LOAD,         // keep the accumulator in registers, then load a column
    SAVE_DEEPER_THEN_LOAD,  // keep it in thread-local memory, because the registers are taken
    ADD_LOSS,
};
static_assert(ADD_LOSS <= 0xff);

struct Instruction {
    uint32_t opcode;
    uint32_t operand;  // the bits of an immediate value, or the byte offset of a column
};

// A program as the compiler writes it, small enough to move with eight loads and stores.
struct PackedProgram {
    uint16_t code[32];                  // opcode | operand << 8. An operand is a feature's node byte or an index
    float constant[MAX_CONSTANTS + 1];  // into `constant`, which counts from 1
};
static_assert(MAX_INSTRUCTIONS <= 32 && sizeof(PackedProgram) % 16 == 0);

struct WarpPrograms {
    PackedProgram packed[BATCH];  // the next programs to run
    Instruction code[32];         // the running program
};

// Always uses Math: a constant subtree with a non-finite value rejects the tree, and nothing checks that value again.
template <class O> __device__ __forceinline__ float eval_constant(float x) {
    float value[1] = {x};
    eval_rows<O>(true, value, value);
    return value[0];
}

__device__ __forceinline__ float apply_operator(Node n, float l, float r) {  // a unary operator reads r
    switch (n) {
#define SR_CASE(Id, ...) case unary_id::Id: return eval_constant<op::Id>(r);
        SR_UNARY_OPS(SR_CASE)
#undef SR_CASE
#define SR_CASE(Id, ...) case BINARY + binary_id::Id: return op::Id::eval(l, r);
        SR_BINARY_OPS(SR_CASE)
#undef SR_CASE
    }
    return r;
}

// Compiles `tree` into `program`. Returns false if a constant subtree has a non-finite value, which makes the tree
// invalid on every row.
//
// One pass in postfix order emits the program, evaluating left operands first. All state is in bit sets with one bit
// per node, because reading arrays back from thread-local memory is what costs most when many threads share the cache.
// The 32 lanes compile different trees at the same time, so the loop selects values instead of branching.
__device__ __forceinline__ bool compile(const Tree& tree, PackedProgram& program) {
    static_assert(MAX_NODES <= 32);
    // Read the whole tree before anything waits for a part of it: one cache miss instead of one per word.
    unsigned touched = 0;
#pragma unroll
    for (int w = 0; w < (MAX_NODES + 2) / 4; ++w) touched |= reinterpret_cast<const unsigned*>(&tree)[w];
    asm volatile("" : : "r"(touched));
    bool finite = true;
#pragma unroll
    for (int k = 0; k < MAX_CONSTANTS; ++k) {
        const float value = tree.constant[k];
        program.constant[k + 1] = value;
        finite &= (fabsf(value) < INFINITY) | (k >= tree.n_constants);
    }

    unsigned open = 0;       // roots of finished subtrees that no operator has used yet; the highest is the newest
    unsigned simple = 0;     // leaves and constant subtrees: an instruction reads them as its operand
    unsigned constants = 0;  // constant subtrees, with the operators in them in `folded` and their leaves in `values`
    unsigned folded = 0, values = 0;
    int at = 0;
    unsigned right_node = 0;
    const int size = tree.size;
    // A constant subtree is identified by its last constant, which is where its value will be.
    const auto constant_at = [&](int i) { return unsigned(__popc(values & ((2u << i) - 1))); };
#pragma unroll 1
    for (int i = 0; i < size; ++i) {
        const unsigned n = tree.node[i], bit = 1u << i, right = bit >> 1;
        const bool leaf = n >= CONSTANT, binary = (n >= BINARY) & !leaf;
        // A unary operator gets a constant left operand that it ignores.
        const int l = 31 - __clz((open & ~right) | 1);
        const unsigned left = binary ? 1u << l : 0;
        const bool left_constant = !binary | ((constants & left) != 0), right_constant = (constants & right) != 0;
        const bool left_simple = !binary | ((simple & left) != 0), right_simple = (simple & right) != 0;
        const bool fold = !leaf & left_constant & right_constant, emit = !leaf & !fold;
        const bool read_right = right_simple & !left_constant;

        const unsigned left_node = tree.node[l];
        const unsigned left_operand = left_constant ? constant_at(l) : left_node;
        const unsigned right_operand = right_constant ? constant_at(i) : right_node;
        const int held = __popc(open & ~simple);  // all but the newest are saved, and that one is in the accumulator

        const unsigned load = (held ? SAVE_THEN_LOAD + (held > 1) : LOAD_COLUMN) |
                              (read_right ? left_node : right_node) << 8;
        if (emit & left_simple & right_simple) program.code[at] = load;
        at += emit & left_simple & right_simple;

        const int from_leaf =
            ((read_right ? right_constant : left_constant) ? IMMEDIATE_RIGHT : COLUMN_RIGHT) + !read_right;
        const int variant = left_simple | right_simple ? from_leaf : SAVED_LEFT + (held > 2);
        const unsigned opcode = binary ? binary_opcode(int(n) - BINARY, variant) : n;
        if (emit) program.code[at] = opcode | (read_right ? right_operand : left_operand) << 8;
        at += emit;

        open = (leaf ? open : open & ~(left | right)) | bit;
        simple |= leaf | fold ? bit : 0;
        constants |= (n == CONSTANT) | fold ? bit : 0;
        values |= n == CONSTANT ? bit : 0;
        folded |= fold ? bit : 0;
        right_node = n;
    }
    const unsigned root = 1u << (size - 1);
    if (simple & root)
        program.code[at++] = constants & root ? LOAD_IMMEDIATE | constant_at(size - 1) << 8
                                              : LOAD_COLUMN | right_node << 8;
    program.code[at] = ADD_LOSS;

    unsigned unused = ~0u;  // constants whose value no folded operator has used yet, one bit each
#pragma unroll 1
    for (; folded; folded &= folded - 1) {
        const int i = __ffs(folded) - 1, r = constant_at(i), l = 31 - __clz((unused & ((1u << r) - 1)) | 1);
        const Node n = tree.node[i];
        const float value = apply_operator(n, program.constant[l], program.constant[r]);
        program.constant[r] = value;
        finite &= fabsf(value) < INFINITY;
        if (is_binary(n)) unused &= ~(1u << l);
    }
    return finite;
}

}  // namespace accumulator

// Only for data that never changes once it can be read.
__device__ __forceinline__ float4 load_constant_shared(unsigned address) {
    float4 v;
    asm("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(address));
    return v;
}
__device__ __forceinline__ accumulator::Instruction fetch(unsigned address) {
    accumulator::Instruction now;
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(now.opcode), "=r"(now.operand) : "r"(address) : "memory");
    return now;
}

struct LossEvaluator {
    // The compiler sizes its register budget from this, so it also decides how the interpreter is scheduled.
    static constexpr int WARPS_PER_BLOCK = 12;
    static int blocks(int multiprocessors) { return multiprocessors; }
    static size_t shared_bytes(const DeviceData& data) {
        return WARPS_PER_BLOCK * sizeof(accumulator::WarpPrograms) +
               (data.features + 1) * column_rows(data.rows, accumulator::PASS_ROWS) * sizeof(float);
    }

    int rows, features, stride;
    float inverse_rows;
    accumulator::WarpPrograms* current;
    unsigned columns;               // shared address of the features, then the target

    // Called once by every thread of the block before anything else. May synchronize the block.
    __device__ void begin(const DeviceData& data, char* shared) {
        using namespace accumulator;
        rows = data.rows;
        inverse_rows = 1.0f / data.rows;
        features = data.features;
        stride = column_rows(data.rows, PASS_ROWS);
        current = reinterpret_cast<WarpPrograms*>(shared) + threadIdx.x / 32;
        float* copy = reinterpret_cast<float*>(shared + WARPS_PER_BLOCK * sizeof(WarpPrograms));
        columns = shared_address(copy);
        // Padding repeats real rows, so it can never make a tree invalid.
        for (int i = threadIdx.x; i < (features + 1) * stride; i += blockDim.x) {
            const int column = i / stride, row = i % stride % rows;
            copy[i] = column < features ? data.x[column * data.stride + row] : data.y[row];
        }
        __syncthreads();
    }

    // Called by all 32 lanes of a warp together. Each lane passes its own tree, or present = false.
    // Returns the mean squared error of the lane's own tree, or +inf if any node is non-finite on any row.
    __device__ float evaluate(bool present, const Tree& tree) {
        using namespace accumulator;
        const int lane = threadIdx.x % 32;
        PackedProgram program = {};
        const bool runs = present && compile(tree, program);
        float mine = INFINITY;
        int turn = 0;
        for (unsigned todo = __ballot_sync(~0u, runs); todo; todo &= todo - 1) {
            if (turn % BATCH == 0) {
                const int mine_in = __popc(todo & ((1u << lane) - 1));
                if ((todo >> lane & 1) && mine_in < BATCH) current->packed[mine_in] = program;
                __syncwarp();
            }
            unpack(current->packed[turn++ % BATCH], lane);
            __syncwarp();
            const int owner = __ffs(todo) - 1;
            // QuickMath can overflow where Math just does not, so only Math makes a tree invalid.
            float sum = INFINITY;
#pragma unroll 1
            for (int exact = 0; exact < 2 && !(sum < INFINITY); ++exact)
                sum = score(shared_address(current->code), exact);
            if (lane == owner) mine = sum;
            __syncwarp();
        }
        return mine < INFINITY ? mine * inverse_rows : INFINITY;
    }

private:
    // Each lane expands one instruction.
    __device__ __forceinline__ void unpack(const accumulator::PackedProgram& program, int lane) const {
        using namespace accumulator;
        const unsigned packed = program.code[lane], operand = packed >> 8;
        const unsigned value = __float_as_uint(program.constant[operand % (MAX_CONSTANTS + 1)]);
        const unsigned column = (operand - FEATURE) * stride * sizeof(float);
        current->code[lane] = {packed & 0xff, operand >= FEATURE ? column : value};
    }

    using Storage = Banks<accumulator::ROWS>;
    using Values = Storage::Rows;

    // Calls f(k, x) for k = 0..ROWS-1 with x[k] of a column.
    template <class F> __device__ static __forceinline__ void for_column(unsigned address, F&& f) {
#pragma unroll
        for (int c = 0; c < accumulator::CHUNKS; ++c) {
            const float4 v = load_constant_shared(address + c * accumulator::CHUNK_ROWS * 4);
            f(4 * c, v.x);
            f(4 * c + 1, v.y);
            f(4 * c + 2, v.z);
            f(4 * c + 3, v.w);
        }
    }

    // Add NaN to `poison` if O could hide a non-finite value.
    template <class O, bool ACCUMULATOR_IS_RIGHT>
    __device__ static __forceinline__ void apply(Values& acc, const Values& operand, bool operand_may_be_bad,
                                                 bool exact, float& poison) {
        if constexpr (O::hides_nonfinite) {
#pragma unroll
            for (int k = 0; k < accumulator::ROWS; ++k) {
                poison = fmaf(acc[k], 0.0f, poison);
                if (operand_may_be_bad) poison = fmaf(operand[k], 0.0f, poison);
            }
        }
        if constexpr (ACCUMULATOR_IS_RIGHT) eval_rows<O>(exact, acc, operand, acc);
        else eval_rows<O>(exact, acc, acc, operand);
    }

    template <int KNOWN_CHUNKS>
    __device__ static __forceinline__ void add_loss(const Values& acc, unsigned target, int rows_left, float& sum) {
        for_column(target, [&](int k, float y) {
            if (k / 4 < KNOWN_CHUNKS || rows_left > k / 4 * accumulator::CHUNK_ROWS + k % 4)
                sum = fmaf(acc[k] - y, acc[k] - y, sum);
        });
    }

    // Sum of squared errors over all rows, or a non-finite value if the tree is invalid. Uses only Math if `exact`.
    __device__ __forceinline__ float score(unsigned start, bool exact) const {
        using namespace accumulator;
        const int lane = threadIdx.x % 32;
        float sum = 0.0f, poison = 0.0f;
        Values acc;
        Values saved;
        // Saving with a plain copy, or leaving `acc` uninitialized, makes ptxas move the accumulator at every step.
        const float one = rows > 0;
        Storage::Slot saved_deeper[MAX_SAVED - 1];
#pragma unroll
        for (int k = 0; k < ROWS; ++k) acc[k] = 0.0f;
        for (int first = 0; first < rows; first += PASS_ROWS) {
            const unsigned here = columns + (first + 4 * lane) * 4;
            unsigned next = start;
            int deeper = 0;  // values in saved_deeper
            Instruction now;
            for (;;) {
                now = fetch(next);
                next += sizeof(Instruction);
                switch (now.opcode) {
#define SR_CASE(Id, ...)                                                                                       \
    case unary_id::Id:                                                                                         \
        if constexpr (op::Id::hides_nonfinite)                                                                 \
            _Pragma("unroll") for (int k = 0; k < ROWS; ++k) poison = fmaf(acc[k], 0.0f, poison);              \
        eval_rows<op::Id>(exact, acc, acc);                                                                    \
        break;
                    SR_UNARY_OPS(SR_CASE)
#undef SR_CASE
#define SR_FROM_LEAF(Id, SIDE, RIGHT)                                                                          \
    case binary_opcode(binary_id::Id, IMMEDIATE_##SIDE): {                                                     \
        Values x;                                                                                              \
        _Pragma("unroll") for (int k = 0; k < ROWS; ++k) x[k] = __uint_as_float(now.operand);                  \
        apply<op::Id, RIGHT>(acc, x, false, exact, poison);                                                    \
        break;                                                                                                 \
    }                                                                                                          \
    case binary_opcode(binary_id::Id, COLUMN_##SIDE): {                                                        \
        Values x;                                                                                              \
        for_column(here + now.operand, [&](int k, float value) { x[k] = value; });                             \
        apply<op::Id, RIGHT>(acc, x, false, exact, poison);                                                    \
        break;                                                                                                 \
    }
#define SR_CASE(Id, ...)                                                                                       \
    SR_FROM_LEAF(Id, RIGHT, false)                                                                             \
    SR_FROM_LEAF(Id, LEFT, true)                                                                               \
    case binary_opcode(binary_id::Id, SAVED_LEFT): apply<op::Id, true>(acc, saved, true, exact, poison); break; \
    case binary_opcode(binary_id::Id, SAVED_DEEPER_LEFT): {                                                    \
        Values x;                                                                                              \
        --deeper;                                                                                              \
        Storage::load(x, saved_deeper[deeper], 1);                                                           \
        apply<op::Id, true>(acc, x, true, exact, poison);                                                      \
        break;                                                                                                 \
    }
                    SR_BINARY_OPS(SR_CASE)
#undef SR_CASE
#undef SR_FROM_LEAF
                    case SAVE_THEN_LOAD:
#pragma unroll
                        for (int k = 0; k < ROWS; ++k) saved[k] = acc[k] * one;
                        for_column(here + now.operand, [&](int k, float x) { acc[k] = x; });
                        break;
                    case SAVE_DEEPER_THEN_LOAD:
                        Storage::save(saved_deeper[deeper], acc);
                        ++deeper;
                        for_column(here + now.operand, [&](int k, float x) { acc[k] = x; });
                        break;
                    case LOAD_COLUMN: for_column(here + now.operand, [&](int k, float x) { acc[k] = x; }); break;
                    case LOAD_IMMEDIATE:
#pragma unroll
                        for (int k = 0; k < ROWS; ++k) acc[k] = __uint_as_float(now.operand);
                        break;
                    default: goto finished;  // ADD_LOSS
                }
            }
        finished:
            const int rows_left = rows - first - 4 * lane;
            const unsigned target = here + features * stride * sizeof(float);
            if (rows - first >= PASS_ROWS) add_loss<CHUNKS>(acc, target, rows_left, sum);
            else if (rows - first >= PASS_ROWS - CHUNK_ROWS) add_loss<CHUNKS - 1>(acc, target, rows_left, sum);
            else add_loss<0>(acc, target, rows_left, sum);
            if (__any_sync(~0u, !(sum + poison < INFINITY))) return INFINITY;
        }
        return sum_over_lanes(sum);
    }
};

}  // namespace sr
