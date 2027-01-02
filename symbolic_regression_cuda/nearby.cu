// Fit the constants of every new formula before comparing it with the others.
//   nearby TABLE [--seconds S] [--seed N] [--maxdepth N]
#include "nearby.cuh"
#include "program.h"
using namespace sr;

int main(int argc, char** argv) {
    const Arguments args = parse(argc, argv, "nearby");
    const HostData host = read_table(args.table);
    const Timer timer;
    NearbySearch search({}, args.limits, host, args.seed);
    if (search.beam(1).empty()) fail(OVERFLOW_MESSAGE);
    while (timer.elapsed() < args.seconds && search.round()) {}
    const double seconds = timer.elapsed();
    print_formulas(search.best(), host);
    const auto& stats = search.stats;
    printf("%.4g formulas fitted in %.3f s, starting over %llu times\n",
           double(stats.systematic + stats.changed + stats.crossed), seconds, stats.restarts);
}
