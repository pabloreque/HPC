/*
Pablo Requeijo, December 2 2026.
HPC coursework: PIC.
Catch2 checks of the particle decomposition (src/distribution.hpp) that
need no MPI: the split of the particle indices among processes, and the
single-process behaviour of the serial build. The sums over several
processes are checked by tests/test_mpi.cpp, run with mpirun.
*/

#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cstddef>
#include <vector>

#include "distribution.hpp"

namespace {

// Particle counts of the split tests: none, fewer than the processes,
// and counts that do or do not divide evenly.
const std::vector<std::size_t> kParticleCounts = {0, 1, 7, 12800, 12801};
// Process counts of the split tests.
const std::vector<int> kProcessCounts = {1, 2, 3, 16};

// Checks that the ranges of 'count' processes cover [0, total) in order,
// without gaps or overlaps, with sizes differing by at most one.
void checkRangesTile(std::size_t total, int count) {
    std::size_t expectedBegin = 0;
    std::size_t smallest = total;
    std::size_t largest = 0;
    for (int rank = 0; rank < count; ++rank) {
        const IndexRange range = localRange(total, rank, count);
        REQUIRE(range.begin == expectedBegin);
        const std::size_t size = range.end - range.begin;
        smallest = std::min(smallest, size);
        largest = std::max(largest, size);
        expectedBegin = range.end;
    }
    REQUIRE(expectedBegin == total);
    REQUIRE(largest - smallest <= 1);
}

} // namespace

TEST_CASE("The particle ranges of the processes cover every particle once, "
          "with sizes differing by at most one",
          "[distribution]") {
    for (const std::size_t total : kParticleCounts) {
        for (const int count : kProcessCounts) {
            CAPTURE(total, count);
            checkRangesTile(total, count);
        }
    }
}

TEST_CASE("Without MPI a single process owns every particle and the sums "
          "over processes change nothing",
          "[distribution]") {
    REQUIRE(processCount() == 1);
    REQUIRE(isRootProcess());
    const std::vector<int> all = {4, 8, 15, 16, 23, 42};
    REQUIRE(localShare(all) == all);
    REQUIRE(sumOverProcesses(2.5) == 2.5);
}
