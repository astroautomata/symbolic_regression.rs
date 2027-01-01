# Symbolic regression on one GPU

This program finds formulas for a table of data, on one NVIDIA GPU. It is the search of [`symbolic_regression`](../symbolic_regression), this repository's Rust crate. On the GPU, it evaluates 68 times as many formulas per second as the crate does on 96 CPU cores.

It is written in CUDA C++. It does not use the Rust crates, and the crates do not call it yet.

## Run it

On a machine with an RTX PRO 6000 Blackwell and CUDA 12.8 or later:

```sh
flags="-O3 -std=c++17 -arch=sm_120 --jump-table-density=50 -Xcompiler -ffp-contract=off"
nvcc $flags evolution.cu -o evolution
./evolution table.csv --seconds 10
```

`table.csv` has one row of comma-separated numbers per line, and its last column is the target. Names in the first line are skipped, and the columns are called `x0`, `x1` and so on. The program prints the best formula of every size, up to 30. It recalculates its loss on the CPU, in double precision, and stops with an error if the GPU's loss disagrees.

|Option|Default|Meaning|
|---|---|---|
|`--seconds S`|10|How long to search|
|`--seed N`|0|Another number gives another search|
|`--maxdepth N`|10|The most levels a formula may have; 30 removes the limit|
|`--islands N`|32 per multiprocessor, 6,016 on this card|How many populations evolve side by side.|
|`--population N`|256|Formulas per island.|
|`--cycles N`|5|Generations between two exchanges of formulas among the islands.|

The whole table has to fit into the GPU's shared memory, about 100 KB: 1,500 rows of 13 features, or 6,000 rows of 2. Larger tables are refused. There are no weights, no other loss than the mean squared error, and no constraints other than size and depth. Losses are sums of squares in single precision, so divide the target by a constant if its values are above 1e17 or all below 1e-12.

## How it works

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

## Operators

The operators are chosen at build time from a list in `opsets/`. The first list is the default; for another one, add for example `-DSR_OPSET='"opsets/trigonometric.inc"'` to the build command.

|List|Operators|
|---|---|
|`common.inc`|`+ - * /`, `exp`, `log`, `sqrt`, `sin`|
|`trigonometric.inc`|`+ - * /`, `sin`, `cos`, square, negation|
|`no_addition.inc`|`* /`, maximum, `exp`, `log`, `tanh`; for tests|

A new list needs the value and the derivatives of every operator; `opset.cuh` explains the format. Nothing else knows which operators exist, with one exception that comes from the crate: simplification merges constants in nested sums, differences and products if the list has operators named `add`, `sub` or `mul`.

## Files

|File|What it does|
|---|---|
|`evolution.cu`, `program.h`|The program; its options, table reader and output|
|`evolution.cuh`|One iteration of all islands, step by step|
|`evolve.cuh`, `islands.cuh`|The generations of an iteration, and the state of the islands|
|`sweep.cuh`|Between two iterations: simplification, best formulas and migration|
|`mutate.cuh`|Random changes, crossover, selection and acceptance|
|`loss.cuh`|Scores the 32 formulas of a warp|
|`adam.cuh`|Optimizes constants with Adam|
|`rows.cuh`|Arithmetic on blocks of rows, for the files that evaluate formulas|
|`opset.cuh`, `opsets/`|The operators and their derivatives|
|`tree.cuh`, `data.cuh`|Formulas and random numbers; the table|
|`reference.h`|Losses and printing on the CPU|
|`test_*.cu`, `test_program.sh`, `testing.h`|The tests|

`./test.sh` builds and runs all tests with all three lists of operators. They compare losses, derivatives and optimized constants with the same calculations on the CPU, and whole evolutions, member by member, with a plain version of the search there. They also check that the program finds a known formula, keeps to its options and refuses bad input.

## Results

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
