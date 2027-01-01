#!/bin/bash
# Checks the program on small tables: it must find a known formula, respect its options, and refuse bad input.
#
#   test_program.sh PROGRAM        PROGRAM is evolution or nearby, built with opsets/trigonometric.inc
set -uo pipefail
program=$(realpath "$1")
engine=${program##*/}
scratch=$(mktemp -d)
trap 'rm -r "$scratch"' EXIT
cd "$scratch"
failed=0

report() { # report STATUS TEXT
    if [ "$1" = 0 ]; then echo "ok: $2"; else echo "WRONG: $2"; failed=1; fi
}

table() { # table ROWS FEATURES FORMULA : random numbers x[0], x[1], ... in [-3, 3), then the value of an awk formula
    awk -v rows="$1" -v features="$2" 'BEGIN {
        srand(3)
        for (r = 0; r < rows; ++r) {
            for (f = 0; f < features; ++f) { x[f] = 6 * rand() - 3; printf "%.7g,", x[f] }
            printf "%.7g\n", '"$3"'
        }
    }'
}

finds() { # finds TABLE [OPTIONS...] : one of the formulas must fit up to rounding
    "$program" "$@" > "$1.out" &&
        awk '$1 ~ /^[0-9]+$/ && $2 < 1e-9 { found = 1 } END { exit !found }' "$1.out"
    report $? "finds the formula behind $*"
}

refuses() { # refuses MESSAGE ARGUMENT...
    local output status
    output=$("$program" "${@:2}" 2>&1)
    status=$?
    [[ $status = 1 && $output == "error: "*"$1"* ]]
    report $? "refuses '${*:2}' with '$1'"
}

if [[ $engine == nearby ]]; then
    law='2.5 * cos(1.3 * x[0]) + x[1] ^ 2 / (x[2] + 4.2)'
    table 40 3 "$law" > rows_40.csv
    (echo "a,b,c,target"; table 257 3 "$law") > names.csv
    table 3000 3 "$law" | sed 's/$/\r/' > windows.csv
    for name in rows_40 names windows; do finds "$name.csv" --seconds 2; done
    depths=(3)
    options=()
else
    (echo "a,b,c,target"; table 257 3 'x[0] * x[1] + x[2]') > names.csv
    for seed in 0 1 2 3 4; do finds names.csv --seconds 0.25 --seed "$seed"; done
    awk '$2 == "evaluations" && $3 == "in" && $5 == "s" && $7 == "per" && $8 == "second)," &&
         $1 > 0 && $4 >= 0.25 && substr($6, 2) + 0 > 0 && $9 > 0 && $12 > 0 && $15 > 0 && $15 % 32 == 0 { ok = 1 }
         END { exit !ok }' names.csv.out
    report $? "prints evaluations per second, mean size, iterations and islands"
    options=(--islands 1024 --population 40 --cycles 10)
    "$program" names.csv --seconds 1e-8 "${options[@]}" > short.out &&
        grep -q ', 1 iteration of 1024 islands$' short.out
    report $? "completes one iteration even when the time runs out"
    depths=(1 2 3)
fi

for depth in "${depths[@]}"; do
    "$program" names.csv --seconds 0.5 --maxdepth "$depth" "${options[@]}" > shallow.out &&
        awk -v limit="$depth" '$1 ~ /^[0-9]+$/ {
            level = deepest = 1
            for (i = 1; i <= length($0); ++i) {
                c = substr($0, i, 1)
                if (c == "(" && ++level > deepest) deepest = level
                if (c == ")") --level
            }
            ++formulas
            if (deepest > limit) bad = 1
        } END { exit bad || !formulas }' shallow.out
    report $? "keeps to --maxdepth $depth"
done

printf 'a,b\n1,2\n1,two\n' > word.csv
printf 'a,b\n1,2\nnan,3\n' > nan.csv
printf 'a,b\n1,2\n,3\n' > gap.csv
printf 'a,b\n1,2\n1,2,3\n' > ragged.csv
printf 'a\n1\n2\n' > one_column.csv
printf 'a,b\n' > empty.csv
table 20000 12 'x[0]' > large.csv
table 100 2 '1e20 * x[0]' > overflow.csv
for name in word nan gap; do refuses "line 3: not a row of finite numbers" $name.csv; done
refuses "line 3: not as many columns as before" ragged.csv
refuses "needs 2 to 129 columns" one_column.csv
refuses "has no rows" empty.csv
refuses "cannot read" missing.csv
refuses "too large for this GPU" large.csv
refuses "every loss overflows" overflow.csv --seconds 0.1 "${options[@]}"
refuses "usage: $engine TABLE"
refuses "more than one table" names.csv names.csv
refuses "unknown argument --second" names.csv --second 1
refuses "no value for --seed" names.csv --seed
for value in 0 31 -1 x ""; do refuses "bad value for --maxdepth" names.csv --maxdepth "$value"; done
for value in 0 -1 nan 1s; do refuses "bad value for --seconds" names.csv --seconds "$value"; done
for value in -1 nan 1s 9223372036854775808; do refuses "bad value for --seed" names.csv --seed "$value"; done
if [[ $engine == evolution ]]; then
    for value in 0 -32 2147483648; do refuses "bad value for --islands" names.csv --islands "$value"; done
    refuses "multiple of 32" names.csv --islands 33
    for value in 0 11 65537; do refuses "bad value for --population" names.csv --population "$value"; done
    for value in 0 -1 2147483648; do refuses "bad value for --cycles" names.csv --cycles "$value"; done
    refuses "--cycles is out of range" names.csv --cycles 131072 --population 65536
else
    for option in --islands --population --cycles; do refuses "unknown argument $option" names.csv "$option" 32; done
fi
exit $failed
