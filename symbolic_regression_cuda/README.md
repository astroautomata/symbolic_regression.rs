# Symbolic regression on one GPU

Two programs that find formulas for a table of data, on one NVIDIA GPU:

- **`evolution`** is the search of [`symbolic_regression`](../symbolic_regression), this repository's Rust crate. On the GPU, it evaluates 68 times as many formulas per second as the crate does on 96 CPU cores.
- **`nearby`** is a newer search that works differently. It fits the constants of every formula before judging it, and tries every small change to the best formulas. It finds good formulas much sooner, so use it to fit your data.

Both are written in CUDA C++. They do not use the Rust crates, and the crates do not call them yet.

## Run them

On a machine with an RTX PRO 6000 Blackwell and CUDA 12.8 or later:

```sh
flags="-O3 -std=c++17 -arch=sm_120 --jump-table-density=50 -Xcompiler -ffp-contract=off"
nvcc $flags evolution.cu -o evolution
nvcc $flags nearby.cu -o nearby
./evolution table.csv --seconds 10
./nearby table.csv --seconds 3
```

`table.csv` has one row of comma-separated numbers per line, and its last column is the target. Names in the first line are skipped, and the columns are called `x0`, `x1` and so on. Both programs print the best formula of every size, up to 30. They recalculate its loss on the CPU, in double precision, and stop with an error if the GPU's loss disagrees.

|Option|Default|Meaning|
|---|---|---|
|`--seconds S`|10|How long to search|
|`--seed N`|0|Another number gives another search|
|`--maxdepth N`|10|The most levels a formula may have; 30 removes the limit|
|`--islands N`|32 per multiprocessor, 6,016 on this card|How many populations evolve side by side. Only `evolution`.|
|`--population N`|256|Formulas per island. Only `evolution`.|
|`--cycles N`|5|Generations between two exchanges of formulas among the islands. Only `evolution`.|

The whole table has to fit into the GPU's shared memory, about 100 KB: 1,500 rows of 13 features, or 6,000 rows of 2. Larger tables are refused. There are no weights, no other loss than the mean squared error, and no constraints other than size and depth. Losses are sums of squares in single precision, so divide the target by a constant if its values are above 1e17 or all below 1e-12.

## How `evolution` works

Evolution keeps a population of formulas, changes them at random, scores every change against the table, and keeps the better ones. An island is one such population, which evolves on its own.

A small table does not hold enough work for a GPU, so the program evolves thousands of islands at once. The GPU runs its threads in groups of 32, called warps. A warp evolves 32 islands together, in two alternating steps:

1. Each thread picks and changes a formula for its own island.
2. All 32 threads score these formulas together, one after another, and split the rows of the table between them.

Warps take groups of islands from a queue, so all of them stay busy until an iteration ends. Then the GPU simplifies every formula, optimizes its constants with Adam, and lets the islands exchange their best formulas.

Each island follows the rules in `symbolic_regression/src/`: tournaments, mutation, crossover, annealing, the weighting of sizes by how common they are, and simplification. The GPU differs from the crate in these ways:

- It optimizes the constants of every formula, with Adam. The crate uses BFGS, or Newton's method for a single constant, and by default only for 14% of the formulas.
- Its islands exchange formulas after all of them have finished an iteration. In the crate, each population does so as soon as it finishes.
- The crate weights sizes by how common they were among the last 100,000 formulas. The GPU scales that number with the number of formulas in all islands.
- It rounds differently. It adds up the rows in another order, and it computes sines, cosines and quotients with faster formulas where those are accurate. Losses therefore differ in the last digits, and a formula right next to a pole can be valid in one and invalid in the other.
- It has no limits on single operators or their nesting, no custom complexities, no gradual increase of the size limit, no mini-batches, and no mutation that optimizes constants.

## How `nearby` works

A better formula usually looks worse than its parent until its constants are fitted again. Evolution judges it before that, and so discards many improvements. This search fits the constants first. It starts from the single columns and one constant, keeps the 64 best formulas of every size, and repeats these steps, hundreds of times per second:

1. **Try every small change.** Take the two best formulas of every size that have not had their turn, and make every formula that is one change away: one operator more, one operator fewer, or one symbol replaced.
2. **Add as many larger jumps.** Change a random kept formula in two or three places at once, or put a part of one kept formula into another.
3. **Fit first.** Fit the constants of all these formulas on 256 random rows, with 4 steps of the Levenberg-Marquardt method.
4. **Keep the best.** Fit the best 128 of every size on all rows, with 6 more steps, and keep those that beat the formulas already there. A formula with the same loss as a kept one that is not larger is a copy, and is dropped.

Such a descent soon ends at formulas that no small change improves. Once it has gone as long without a gain of 0.1% as it took to get there, the search starts over from the single columns, and keeps the best formulas of all descents.

With the operators of `trigonometric.inc` and 1,500 rows of 12 features, the GPU fits 28 to 40 million formulas per second and starts over two to four times per second. With `common.inc` and the measured tables below, it fits 3 to 19 million.

## Operators

The operators are chosen at build time from a list in `opsets/`. The first list is the default; for another one, add for example `-DSR_OPSET='"opsets/trigonometric.inc"'` to the build command.

|List|Operators|
|---|---|
|`common.inc`|`+ - * /`, `exp`, `log`, `sqrt`, `sin`|
|`trigonometric.inc`|`+ - * /`, `sin`, `cos`, square, negation|
|`no_addition.inc`|`* /`, maximum, `exp`, `log`, `tanh`; for tests|

A new list needs the value and the derivatives of every operator; `opset.cuh` explains the format. Nothing else knows which operators exist, with one exception that comes from the crate: `evolution` merges constants in nested sums, differences and products if the list has operators named `add`, `sub` or `mul`. What `nearby` needs to know, such as whether two operands can change places, it finds out by evaluating them.

## Files

|File|What it does|
|---|---|
|`evolution.cu`, `nearby.cu`, `program.h`|The programs; their options, table reader and output|
|`evolution.cuh`|One iteration of all islands, step by step|
|`evolve.cuh`, `islands.cuh`|The generations of an iteration, and the state of the islands|
|`sweep.cuh`|Between two iterations: simplification, best formulas and migration|
|`mutate.cuh`|Random changes and crossover, for both programs; selection and acceptance|
|`loss.cuh`|Scores the 32 formulas of a warp|
|`adam.cuh`|Optimizes constants with Adam|
|`nearby.cuh`|The newer search|
|`fit.cuh`|Its constant fitting: millions of small formulas at once|
|`rows.cuh`|Arithmetic on blocks of rows, for the files that evaluate formulas|
|`opset.cuh`, `opsets/`|The operators and their derivatives|
|`tree.cuh`, `data.cuh`|Formulas and random numbers; the table|
|`reference.h`|Losses and printing on the CPU|
|`test_*.cu`, `test_program.sh`, `testing.h`|The tests|

`./test.sh` builds and runs all tests with all three lists of operators. They compare losses, derivatives and optimized constants with the same calculations on the CPU; whole evolutions, member by member, with a plain version of the search there; and the small changes of `nearby` with a separate list of them. They also check that both programs find a known formula, keep to their options and refuse bad input.

## Results

### Formulas per second

|Median of three runs|`symbolic_regression`, 96 CPU cores|`evolution`, one GPU|GPU / CPU|
|---|---|---|---|
|Evaluations per second|4.00 million|274 million|68|
|Islands per second|262|18,805|72|

An evaluation is one pass of one formula over the whole table. Both sides ran the same search on a table of synthetic house prices with 1,500 rows and 12 columns: islands of 256 formulas, 150 cycles, tournaments of 4, a crossover probability of 0.3, 8 steps of Adam for every formula, and the operators of `trigonometric.inc`. The CPU side, two AMD EPYC 9474F processors with 96 cores in total, evolved one population per core at a time. It ran version 0.12.2 of the crate, to which the same Adam optimizer was added for this comparison; that optimizer is not in this repository. The GPU, an RTX PRO 6000 Blackwell Server Edition at 400 W, evolved 577,536 islands. This runs the same search on your own table, in about half a minute, and prints its speed:

```sh
nvcc $flags -DSR_OPSET='"opsets/trigonometric.inc"' evolution.cu -o evolution_trigonometric
./evolution_trigonometric table.csv --islands 577536 --cycles 150 --seconds 1
```

SymbolicRegression.jl 2.8.0 ran this search 1.8 times as fast as the crate with `turbo=true`, and half as fast without, on 90 cores of an AMD EPYC 9B14. So the GPU is about 40 and 140 times as fast as SymbolicRegression.jl.

Good formulas do not come 68 times sooner. With settings tuned for each side, the crate on 96 cores needed 5 to 10 times as long as `evolution` to find equally good formulas for the house prices. Short iterations find them soonest. They are therefore the default, although they keep the GPU only partly busy, at about 100 million evaluations per second.

### Time to the right formula

How soon does a search write down the law behind a table? Five tables hold laws from the Feynman lectures: 1,500 rows, 2% noise, and eight or fewer of 12 columns in use. Each cell is the median time over five seeds until a search had a formula that predicts new data without noise to within 0.5% of its spread.

|Law|`nearby`|`evolution`|Same ideas as `nearby`, 90 CPU cores|SymbolicRegression.jl 2.8.0, 90 CPU cores|
|---|---|---|---|---|
|`grating`: a (sin(nθ/2) / sin(θ/2))²|0.03 s|0.8 s|1.5 s|1.2 s|
|`scattering`: (e r w² / (w² − v²))²|0.03 s|0.8 s|0.5 s|0.9 s|
|`wave`: a (cos(wt) + b cos(wt)²)|0.04 s|1.1 s|0.8 s|0.7 s|
|`resonance`: p e t (sin((w−v)t/2) / ((w−v)t/2))²|0.07 s|4.6 s|2.9 s|6.1 s|
|`gravity`: m M / ((x−X)² + (y−Y)² + (z−Z)²)|0.23 s|once in five searches of 30 s|6.6 s|not within 100 s|

"Same ideas" is an experimental branch of SymbolicRegression.jl that also fits first and tries small changes to its best formulas. It shows what the hardware alone gains.

On these five tables and the house prices, `nearby` needed 0.04 to 0.08 s until its formulas were as good as those of SymbolicRegression.jl 2.8.0 after 100 s, by the geometric mean of the lowest loss over all sizes from 1 to 30.

### Measured data

The next table compares `nearby` with the two versions of SymbolicRegression.jl on four measured datasets from the UCI repository, without a limit on depth. The searches saw 80% of the rows. The score is the mean over all sizes from 1 to 30 of log10(1 + 1/error), where the error is the lowest mean squared error up to that size, relative to predicting the mean. The times are those at which `nearby` reached the scores that the other searches had after 100 s, as medians of five seeds.

|Dataset|Rows × columns|Same ideas, 90 cores, 100 s|2.8.0, 90 cores, 100 s|
|---|---|---|---|
|Airfoil Self-Noise|1,202 × 5|11 s|0.44 s|
|Concrete Compressive Strength|824 × 8|2.1 s|0.12 s|
|Energy Efficiency|614 × 8|7.9 s|0.28 s|
|Yacht Hydrodynamics|246 × 6|not within 60 s|0.06 s|

On the other 20% of the rows, which no search saw, the final formulas have these scores:

|Dataset|`nearby`, 1 s|`nearby`, 60 s|Same ideas, 100 s|2.8.0, 100 s|
|---|---|---|---|---|
|Airfoil|0.559|0.590|0.589|0.549|
|Concrete|0.654|0.666|0.654|0.655|
|Energy|1.658|1.735|1.718|1.627|
|Yacht|1.954|1.947|1.949|1.895|

**Copy the constants with all printed digits.** The sine of a column times a huge constant gives every distinct value of that column a number of its own, and measured columns often have few distinct values. A search that tries billions of formulas finds such lookup tables: after 60 s, between 1 and 4 of the 27 to 30 best formulas of `nearby` more than double their error if their constants are rounded to 6 digits. With constants rounded to 4 digits, the scores on new rows after 60 s fall to 0.512, 0.601, 1.349 and 1.777.

The times to a formula and the scores were measured in December 2026 on Google Cloud: one RTX PRO 6000 Blackwell Server Edition at 600 W (`g4-standard-48`) against 90 cores of an AMD EPYC 9B14 (`c3d-highcpu-180`). The clocks leave out the start of the CUDA runtime and Julia's compilation. `evolution` ran with its default settings. The settings of `nearby` were chosen on `grating`, `scattering` and the house prices, and those of SymbolicRegression.jl 2.8.0 on the house prices alone. Restarts were added to `nearby` after a first look at the results for the five laws; they change nothing in the first 0.17 s.
