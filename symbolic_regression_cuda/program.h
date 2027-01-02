// The command line, the table reader and the output, whose losses are checked on the CPU.
#pragma once

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <sstream>

#include "mutate.cuh"
#include "reference.h"

namespace sr {

[[noreturn]] inline void fail(const std::string& message) {
    std::fprintf(stderr, "error: %s\n", message.c_str());
    std::exit(1);
}

struct Arguments {
    std::string table;
    double seconds = 10;
    uint64_t seed = 0;
    Limits limits;
};

struct IntegerOption {
    const char* name;
    int& value;
    int minimum, maximum;
};

inline Arguments parse(int argc, char** argv, const char* program, std::initializer_list<IntegerOption> extra = {}) {
    Arguments args;
    for (int i = 1; i < argc; ++i) {
        const std::string name = argv[i];
        if (name.rfind("--", 0) != 0) {
            if (!args.table.empty()) fail("more than one table");
            args.table = name;
            continue;
        }
        const auto option = std::find_if(extra.begin(), extra.end(), [&](const auto& o) { return name == o.name; });
        if (option == extra.end() && name != "--seconds" && name != "--seed" && name != "--maxdepth")
            fail("unknown argument " + name);
        if (++i == argc) fail("no value for " + name);
        char* end;
        auto check = [&](bool ok) {
            if (*argv[i] == 0 || *end || errno || !ok) fail("bad value for " + name + ": " + argv[i]);
        };
        errno = 0;
        if (name == "--seconds") {
            args.seconds = std::strtod(argv[i], &end);
            check(args.seconds > 0 && std::isfinite(args.seconds));
        } else {
            const long long value = std::strtoll(argv[i], &end, 10);
            if (name == "--seed") {
                check(value >= 0);
                args.seed = value;
            } else if (name == "--maxdepth") {
                check(value >= 1 && value <= MAX_NODES);
                args.limits.maxdepth = int(value);
            } else {
                check(value >= option->minimum && value <= option->maximum);
                option->value = int(value);
            }
        }
    }
    if (args.table.empty()) {
        std::string usage = std::string("usage: ") + program + " TABLE [--seconds S] [--seed N] [--maxdepth N]";
        for (const auto& option : extra) usage += std::string(" [") + option.name + " N]";
        fail(usage);
    }
    return args;
}

inline HostData read_table(const std::string& path) {
    std::ifstream file(path);
    if (!file) fail("cannot read " + path);
    std::vector<std::vector<float>> rows;
    std::string line;
    for (int number = 1; std::getline(file, line); ++number) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        std::vector<float> row;
        bool numeric = true;
        std::istringstream cells(line);
        for (std::string cell; std::getline(cells, cell, ',');) {
            char* end;
            row.push_back(std::strtof(cell.c_str(), &end));
            numeric &= end != cell.c_str() && end[std::strspn(end, " \t\r")] == 0 && std::isfinite(row.back());
        }
        if (number == 1 && !numeric) continue;  // the names of the columns
        if (!numeric) fail(path + ", line " + std::to_string(number) + ": not a row of finite numbers");
        if (!rows.empty() && row.size() != rows[0].size())
            fail(path + ", line " + std::to_string(number) + ": not as many columns as before");
        rows.push_back(std::move(row));
    }
    if (rows.empty()) fail(path + " has no rows");
    HostData host;
    host.rows = int(rows.size());
    host.features = int(rows[0].size()) - 1;
    if (host.features < 1 || host.features > MAX_FEATURES)
        fail(path + " needs 2 to " + std::to_string(MAX_FEATURES + 1) + " columns");
    for (int f = 0; f < host.features; ++f)
        for (const auto& row : rows) host.x.push_back(row[f]);
    for (const auto& row : rows) host.y.push_back(row.back());
    return host;
}

constexpr char OVERFLOW_MESSAGE[] = "every loss overflows in single precision; divide the target by a constant";

// Print double-precision losses and check them against the GPU where rounding has little effect.
inline void print_formulas(const std::vector<Formula>& formulas, const HostData& host) {
    bool agree = true;
    double square = 0;
    for (float y : host.y) square += double(y) * y;
    const double rounding = 1e-6 * std::sqrt(square / host.rows);  // of a prediction in single precision
    printf("size  loss            formula\n");
    for (const Formula& f : formulas) {
        if (!std::isfinite(f.loss)) continue;
        const auto exact = evaluate_reference<double>(f.tree, host);
        printf("%4d  %-14.8g  %s\n", f.tree.size, exact.loss, to_infix(f.tree).c_str());
        const bool well_conditioned = losses_agree(evaluate_reference<float>(f.tree, host).loss, exact.loss, 1e-4);
        const double error = std::sqrt(exact.loss);
        const bool close = std::fabs(std::sqrt(f.loss) - error) <= 5e-4 * error + rounding;
        if (well_conditioned && !(exact.valid && close)) agree = false;
    }
    if (!agree) fail("a loss from the GPU does not agree with the host");
}

class Timer {
public:
    Timer() {
        SR_CUDA(cudaDeviceSynchronize());  // start the CUDA runtime before the clock
        start = Clock::now();
    }
    double elapsed() const { return std::chrono::duration<double>(Clock::now() - start).count(); }

private:
    using Clock = std::chrono::steady_clock;
    Clock::time_point start;
};

}  // namespace sr
