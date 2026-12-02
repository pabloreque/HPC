/*
Pablo Requeijo, September 24 2026 (Session 2); October 1 2026 (Session 3).
HPC coursework: PIC.
Generic driver: reads .ini input files, writes HDF5 results.

Reads arbitrary initial conditions from an .ini input file (see examples/)
and runs one of two modes (see input_file.hpp):
- test-particle mode: Boris pusher in uniform static E/B, optionally in a
  periodic box; writes (times x particles) tables;
- hybrid mode: self-consistent 1D hybrid PIC (run_hybrid_step.hpp); writes
  snapshots of the fields, the ion moments and the energies.
Results go to an HDF5 file under the requested group.

With MPI (mpirun -np P), hybrid runs split the particles among the P
processes (run_mpi.hpp); rank 0 prints and writes the file. The
time loop's wall-clock time is printed, for the scaling tests. Test-
particle runs are not split: rank 0 runs them alone.

Usage:
  pic_prequeijo <input.ini> [output.h5] [group]
  pic_prequeijo <input.ini> [output.h5] --group <group>
  pic_prequeijo --help
Defaults: output.h5 = "results.h5", group = "/trajectory".
If output.h5 exists it is opened read-write and the group is replaced;
otherwise it is created. Each notebook dataset is one example run into
its own group (full list in README.md), e.g.:
  ./pic_prequeijo ../examples/cyclotron.ini results.h5 /cyclotron
  ./pic_prequeijo ../examples/drift.ini results.h5 /drift
  ./pic_prequeijo ../examples/periodic_drift.ini results.h5 /periodic_drift
  ./pic_prequeijo ../examples/alfven_R.ini results.h5 /alfven_R
  ./pic_prequeijo ../examples/alfven_L.ini results.h5 /alfven_L
  ./pic_prequeijo ../examples/thermal_noise.ini results.h5 /thermal_noise
  ./pic_prequeijo ../examples/density_sine.ini results.h5 /density_sine
*/

#include <H5Cpp.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "particle_boris.hpp"
#include "input_cli.hpp"
#include "output_diagnostics.hpp"
#include "run_mpi.hpp"
#include "output_hdf5.hpp"
#include "run_hybrid_step.hpp"
#include "input_file.hpp"
#include "run_simulation.hpp"
#include "particle_trajectory.hpp"
#include "vector3.hpp"

// Averages the velocity over all recorded samples.
Vector3 meanVelocity(const Trajectory &trajectory) {
    Vector3 sum;
    for (const Vector3 &velocity : trajectory.velocity) {
        sum = sum + velocity;
    }
    return (1.0 / static_cast<double>(trajectory.velocity.size())) * sum;
}

// Prints |v0|, |v_final| and mean velocity of particle 'index'.
void printSummary(const Trajectory &trajectory, std::size_t index) {
    const double speed0 = norm(trajectory.velocity.front());
    const double speedN = norm(trajectory.velocity.back());
    const Vector3 mean = meanVelocity(trajectory);
    std::printf("  particle %zu: |v0|=%.12f |v_final|=%.12f drift=%.3e "
                "mean(v)=(%.6f, %.6f, %.6f)\n",
                index, speed0, speedN, std::fabs(speedN - speed0), mean.x,
                mean.y, mean.z);
}

// Prints the last line of every run: how many times were saved and where.
void printWritten(std::size_t timeCount, const RunConfig &config) {
    std::cout << "Wrote " << timeCount << " time" << (timeCount == 1 ? "" : "s")
              << " from '" << config.inputPath << "' to '" << config.outputPath
              << config.groupName << "'\n";
}

// Opens (or creates) the output file of 'config', replaces its group and
// stores the run settings in it as attributes.
H5::Group openRunGroup(H5::H5File &file, const Input &input,
                       const RunConfig &config) {
    file = openOutputFile(config.outputPath);
    H5::Group group = recreateGroup(file, config.groupName);
    writeRunAttributes(group, input);
    return group;
}

// Runs every particle of 'input' and writes their trajectories.
void runTestParticles(const Input &input, const RunConfig &config) {
    std::cout << "test_particles: particles=" << input.particles.size()
              << " steps=" << input.numSteps << "\n";
    const std::vector<Trajectory> trajectories = simulateTestParticles(input);
    for (std::size_t p = 0; p < trajectories.size(); ++p) {
        printSummary(trajectories[p], p);
    }
    H5::H5File file;
    H5::Group group = openRunGroup(file, input, config);
    writeTrajectories(group, trajectories, input.particles);
    printWritten(trajectories.front().time.size(), config);
}

// Prints magnetic, kinetic and total energy (see Energies) plus
// max |div B| of a state. Collective (the kinetic energy is summed over
// the processes); rank 0 prints.
void printEnergies(const char *label, const HybridState &state) {
    const Energies w = energies(state);
    if (!isRootProcess()) {
        return;
    }
    std::printf("  %s: W_B=%.10f W_K=%.10f W=%.10f max|divB|=%.2e\n", label,
                w.magnetic, w.kinetic, w.total, maxDivergenceB(state));
}

// Prints every stability warning of a hybrid run on stderr.
void printStabilityWarnings(const HybridRun &run) {
    for (const std::string &warning :
         stabilityWarnings(run.input, run.state.grid)) {
        std::cerr << "warning: " << warning << "\n";
    }
}

// Prints the grid size, the particle count over all processes and the
// step count of a hybrid run. Collective; rank 0 prints.
void printHybridHeader(const HybridRun &run) {
    const long particles = totalParticleCount(run.state);
    if (!isRootProcess()) {
        return;
    }
    printStabilityWarnings(run);
    std::cout << "hybrid: nx=" << run.state.grid.nx
              << " particles=" << particles << " steps=" << run.input.numSteps
              << " processes=" << processCount() << "\n";
}

// Advances 'run' by 'steps' steps and returns the wall-clock time taken,
// in seconds.
double timedAdvance(HybridRun &run, int steps) {
    const auto start = std::chrono::steady_clock::now();
    advanceHybridRun(run, steps);
    const std::chrono::duration<double> elapsed =
        std::chrono::steady_clock::now() - start;
    return elapsed.count();
}

// Writes the snapshots of a finished hybrid run to the output group.
void writeHybridOutput(const HybridRun &run,
                       const std::vector<FieldSnapshot> &snapshots,
                       const RunConfig &config) {
    H5::H5File file;
    H5::Group group = openRunGroup(file, run.input, config);
    writeFieldHistory(group, snapshots, run.state.grid);
    printWritten(snapshots.size(), config);
}

// Runs the self-consistent hybrid PIC simulation on every process; rank 0
// prints the loop time and writes the field history.
void runHybrid(const Input &input, const RunConfig &config) {
    HybridRun run = startHybridRun(input);
    printHybridHeader(run);
    printEnergies("initial", run.state);
    const double loopSeconds = timedAdvance(run, input.numSteps);
    printEnergies("final  ", run.state);
    // Collective, so outside the rank 0 branch.
    const std::vector<FieldSnapshot> snapshots = savedSnapshots(run);
    if (isRootProcess()) {
        std::printf("  time loop: %.6f s\n", loopSeconds);
        writeHybridOutput(run, snapshots, config);
    }
}

// Throws runtime_error, on every process, if the output file cannot be
// written: checked before the run so that its results are not lost. Rank 0
// alone opens the file, because HDF5 locks it. Collective.
void requireWritableOutput(const RunConfig &config) {
    const std::string problem =
        isRootProcess() ? outputProblem(config.outputPath) : "";
    if (sumOverProcesses(problem.empty() ? 0.0 : 1.0) > 0.0) {
        throw std::runtime_error(problem);
    }
}

// Runs the mode selected by the input file: hybrid runs on every process,
// test-particle runs on rank 0 only.
void runSimulation(const Input &input, const RunConfig &config) {
    H5::Exception::dontPrint();
    requireWritableOutput(config);
    if (input.hybrid) {
        runHybrid(input, config);
    } else if (isRootProcess()) {
        runTestParticles(input, config);
    }
}

// Prints an error message on stderr, from rank 0 only: every process
// parses the same input, so they would all print the same message.
void reportError(const std::string &message) {
    if (isRootProcess()) {
        std::cerr << message << "\n";
    }
}

// Parses the CLI and input file, runs the simulation, and returns
// 1 with a message on stderr if any of these steps fails.
int main(int argc, char *argv[]) {
    const MpiSession mpi(argc, argv);
    RunConfig config;
    try {
        config = parseArgs(argc, argv);
    } catch (const std::exception &error) {
        reportError(error.what());
        return 1;
    }
    if (config.helpRequested) {
        if (isRootProcess()) {
            std::cout << usageMessage(argv[0]) << "\n";
        }
        return 0;
    }

    Input input;
    try {
        input = parseInputFile(config.inputPath);
    } catch (const std::exception &error) {
        reportError(std::string("error: ") + error.what());
        return 1;
    }

    try {
        runSimulation(input, config);
    } catch (const H5::Exception &) {
        reportError("HDF5 error while writing '" + config.outputPath +
                    config.groupName + "'");
        return 1;
    } catch (const std::exception &error) {
        reportError(std::string("error: ") + error.what());
        return 1;
    }
    return 0;
}
