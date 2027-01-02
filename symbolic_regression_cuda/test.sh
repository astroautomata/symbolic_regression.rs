#!/bin/bash
# Builds and runs every test with every list of operators, on the first GPU.
set -euo pipefail
cd "$(dirname "$0")"
build=$(mktemp -d)
trap 'rm -r "$build"' EXIT
tests="test_loss test_adam test_evolution test_fit test_nearby"

jobs=()
for operators in common trigonometric no_addition; do
    mkdir "$build/$operators"
    for program in $tests evolution nearby; do
        nvcc -O3 -std=c++17 -arch=sm_120 --jump-table-density=50 -Xcompiler -ffp-contract=off \
            -DSR_OPSET="\"opsets/$operators.inc\"" "$program.cu" -o "$build/$operators/$program" &
        jobs+=($!)
    done
done
for job in "${jobs[@]}"; do wait "$job"; done

for operators in common trigonometric no_addition; do
    for test in $tests; do
        echo "== $test, $operators"
        "$build/$operators/$test"
    done
done
for program in evolution nearby; do
    echo "== test_program, $program"
    ./test_program.sh "$build/trigonometric/$program"
done
echo "ALL TESTS PASSED"
