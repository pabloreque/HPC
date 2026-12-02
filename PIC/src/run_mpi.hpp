/*
Pablo Requeijo, December 2 2026.
HPC coursework: PIC.
Particle decomposition over MPI processes.

Each process owns a contiguous share of the particles and a full copy of
the grid. Pushing and depositing only touch the local particles; the
partial moments are then summed over all processes (MPI_Allreduce), so
that every process holds the same total moments and solves the field
equations itself (see README, Parallelism).

Without MPI (PIC_USE_MPI undefined: Python module, Catch2 suite) there is
one process: it owns every particle and the sums do nothing.
*/
#pragma once

#include <algorithm> // std::copy: unpack a reduced buffer into the fields
#include <cstddef>
#include <initializer_list>
#include <vector>

#ifdef PIC_USE_MPI
#include <mpi.h>
#endif

#include "grid.hpp"

// Number of processes sharing the particles (1 without MPI).
inline int processCount() {
#ifdef PIC_USE_MPI
    int count = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &count);
    return count;
#else
    return 1;
#endif
}

// Rank of this process, from 0 to processCount() - 1 (0 without MPI).
inline int processRank() {
#ifdef PIC_USE_MPI
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    return rank;
#else
    return 0;
#endif
}

// Whether this process is rank 0, the one that prints and writes files.
inline bool isRootProcess() {
    return processRank() == 0;
}

// Half-open range [begin, end) of item indices.
struct IndexRange {
    std::size_t begin = 0;
    std::size_t end = 0;
};

// Items of process 'rank' when 'total' items are split into 'count'
// contiguous ranges whose sizes differ by at most one: the first
// total % count ranks get one extra item.
inline IndexRange localRange(std::size_t total, int rank, int count) {
    const std::size_t ranks = static_cast<std::size_t>(count);
    const std::size_t r = static_cast<std::size_t>(rank);
    const std::size_t base = total / ranks;
    const std::size_t extra = total % ranks;
    const std::size_t begin = r * base + (r < extra ? r : extra);
    return IndexRange{begin, begin + base + (r < extra ? 1 : 0)};
}

// The share of 'all' owned by this process. Every process builds the same
// full list (same input, same seed) and keeps its own range, so the
// initial state does not depend on the number of processes.
template <class T> std::vector<T> localShare(const std::vector<T> &all) {
    const IndexRange range =
        localRange(all.size(), processRank(), processCount());
    const auto first = all.begin();
    return std::vector<T>(first + static_cast<std::ptrdiff_t>(range.begin),
                          first + static_cast<std::ptrdiff_t>(range.end));
}

// Replaces 'values' by their element-wise sum over all processes, the
// same on every process. Collective: every process must call it.
inline void sumOverProcesses(std::vector<double> &values) {
#ifdef PIC_USE_MPI
    if (processCount() > 1) {
        MPI_Allreduce(MPI_IN_PLACE, values.data(),
                      static_cast<int>(values.size()), MPI_DOUBLE, MPI_SUM,
                      MPI_COMM_WORLD);
    }
#else
    (void)values;
#endif
}

// Sum of 'value' over all processes. Collective.
inline double sumOverProcesses(double value) {
    std::vector<double> buffer{value};
    sumOverProcesses(buffer);
    return buffer.front();
}

// Concatenates the node values of 'fields' into one buffer.
inline std::vector<double> packFields(std::initializer_list<Field *> fields) {
    std::vector<double> buffer;
    for (const Field *field : fields) {
        buffer.insert(buffer.end(), field->values.begin(), field->values.end());
    }
    return buffer;
}

// Copies a buffer made by packFields back into 'fields'.
inline void unpackFields(const std::vector<double> &buffer,
                         std::initializer_list<Field *> fields) {
    auto source = buffer.begin();
    for (Field *field : fields) {
        const auto count = static_cast<std::ptrdiff_t>(field->values.size());
        std::copy(source, source + count, field->values.begin());
        source += count;
    }
}

// Replaces every field by its node-by-node sum over all processes.
// Collective. The fields travel in one message: each message has a fixed
// latency on top of its size, so one Allreduce of 4 nx values is cheaper
// than four of nx.
inline void sumFieldsOverProcesses(std::initializer_list<Field *> fields) {
    if (processCount() == 1) {
        return;
    }
    std::vector<double> buffer = packFields(fields);
    sumOverProcesses(buffer);
    unpackFields(buffer, fields);
}

// Initializes MPI on construction and finalizes it on destruction, so it
// is finalized however main returns. Does nothing without MPI.
class MpiSession {
  public:
    // Starts MPI (MPI_Init) with the program arguments.
    MpiSession(int &argc, char **&argv) {
#ifdef PIC_USE_MPI
        MPI_Init(&argc, &argv);
#else
        (void)argc;
        (void)argv;
#endif
    }

    // Stops MPI (MPI_Finalize).
    ~MpiSession() {
#ifdef PIC_USE_MPI
        MPI_Finalize();
#endif
    }

    MpiSession(const MpiSession &) = delete;
    MpiSession &operator=(const MpiSession &) = delete;
};
