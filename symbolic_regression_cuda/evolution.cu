// The island search of symbolic_regression on one GPU.
//   evolution TABLE [--seconds S] [--seed N] [--maxdepth N] [--islands N] [--population N] [--cycles N]
// By default each multiprocessor gets 32 islands of 256 members, with 5 cycles per iteration.
#include <climits>

#include "evolution.cuh"
#include "program.h"
using namespace sr;

int main(int argc, char** argv) {
    EvolutionSettings settings;
    const Arguments args = parse(argc, argv, "evolution", {{"--islands", settings.islands, 1, INT_MAX / TOP_N},
                                                           {"--population", settings.population, TOP_N, 65536},
                                                           {"--cycles", settings.cycles, 1, INT_MAX}});
    if (settings.islands % LANES) fail("--islands must be a multiple of " + std::to_string(LANES));
    if (settings.cycles > INT_MAX / settings.events_per_cycle()) fail("--cycles is out of range for this population");
    settings.seed = args.seed;
    settings.options.maxdepth = args.limits.maxdepth;
    const HostData host = read_table(args.table);
    const Timer timer;
    Evolution search(settings, host);
    int iterations = 0;
    do {
        search.iterate();
        ++iterations;
    } while (timer.elapsed() < args.seconds);
    const double seconds = timer.elapsed();
    const auto& best = search.best();
    if (std::none_of(best.begin(), best.end(), [](const Formula& f) { return std::isfinite(f.loss); }))
        fail(OVERFLOW_MESSAGE);
    print_formulas(best, host);

    const Islands& state = search.device_state();
    EvalCounts total{1, 1};  // include the baseline prediction of zero, scored once for all islands
    for (const auto* counts : {state.search_counts, state.optimizer_counts}) {
        for (const EvalCounts& c : download(counts, state.count)) {
            total.evals += c.evals;
            total.nodes += c.nodes;
        }
    }
    printf("%.4g evaluations in %.3f s (%.4g per second), %.1f nodes each, %d iteration%s of %d islands\n",
           double(total.evals), seconds, total.evals / seconds, double(total.nodes) / total.evals, iterations,
           iterations == 1 ? "" : "s", state.count);
}
