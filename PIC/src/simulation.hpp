/*
Pablo Requeijo, November 26 2026.
HPC coursework: PIC.
Simulation runs shared by the C++ driver (main.cpp) and the Python module
(python/bindings.cpp), so both front ends simulate exactly the same thing:

- test-particle mode: one Boris trajectory per particle;
- hybrid mode: initial state, time loop with field snapshots, energy and
  div B diagnostics, stability warnings.
*/
#pragma once

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "boris_pusher.hpp"
#include "distribution.hpp"
#include "field_solver.hpp"
#include "grid.hpp"
#include "hybrid_settings.hpp"
#include "hybrid_step.hpp"
#include "input.hpp"
#include "loader.hpp"
#include "parse.hpp"
#include "snapshot.hpp"
#include "trajectory.hpp"
#include "vector3.hpp"

// Integrates every particle of a test-particle input in its uniform E, B.
inline std::vector<Trajectory> simulateTestParticles(const Input &input) {
    const EMFields fields{input.E, input.B};
    std::vector<Trajectory> trajectories;
    for (const Particle3D &particle : input.particles) {
        trajectories.push_back(simulateBorisPusher(
            particle, fields, input.dt, input.numSteps, input.length));
    }
    return trajectories;
}

// A hybrid simulation in progress: its input, the current state, the
// number of steps done so far and the snapshots taken so far.
struct HybridRun {
    Input input;
    HybridParameters params;
    HybridState state;
    int step = 0;
    std::vector<FieldSnapshot> history;
};

// Range checks of a hybrid input, whether parsed from a .txt file or built
// in memory (Python). Throws invalid_argument on failure.
inline void validateHybridInput(const Input &input) {
    validateRunSettings(input);
    require(input.hybrid.has_value(), "not a hybrid input (no nx=)");
    require(input.length.has_value(), "missing required key 'length'");
    validateHybridSettings(*input.hybrid, input.B);
}

// Builds the initial hybrid state from the input settings. Every process
// loads all the particles and keeps its share (see localShare).
inline HybridState initialHybridState(const Input &input) {
    const HybridSettings &settings = *input.hybrid;
    const Grid1D grid = makeGrid(settings.nx, *input.length);
    return initializeState(
        grid, initialMagneticField(input.B, settings.wave, grid),
        localShare(loadPlasma(settings.population, settings.wave, grid)),
        settings.electrons);
}

// Number of macroparticles summed over every process. Collective.
inline long totalParticleCount(const HybridState &state) {
    const double local = static_cast<double>(state.particles.size());
    return static_cast<long>(sumOverProcesses(local));
}

// Validates 'input', builds its initial state and takes the t = 0
// snapshot.
inline HybridRun startHybridRun(const Input &input) {
    validateHybridInput(input);
    const HybridSettings &settings = *input.hybrid;
    HybridRun run{
        input,
        HybridParameters{input.dt, settings.iterations, settings.electrons},
        initialHybridState(input)};
    run.history.push_back(takeSnapshot(run.state, 0.0));
    return run;
}

// Time reached by 'run'.
inline double currentTime(const HybridRun &run) {
    return run.step * run.input.dt;
}

// Magnetic energy sum(B^2/2) dx over the grid.
inline double magneticEnergy(const HybridState &state) {
    double sum = 0.0;
    for (const Field *component : {&state.B.x, &state.B.y, &state.B.z}) {
        for (double b : component->values) {
            sum += 0.5 * b * b;
        }
    }
    return sum * state.grid.dx;
}

// Ion kinetic energy sum(w m v^2/2) dx over the macroparticles of every
// process. Collective.
inline double kineticEnergy(const HybridState &state) {
    double sum = 0.0;
    for (const Particle1D &particle : state.particles) {
        sum += 0.5 * particle.weight * particle.species.mass *
               dot(particle.velocity, particle.velocity);
    }
    return sumOverProcesses(sum) * state.grid.dx;
}

// Energy budget of a hybrid state. W = W_B + W_K leaves out the electron
// thermal energy and the ohmic losses, so it is only expected to be
// conserved for Te = eta = nu = 0.
struct Energies {
    double magnetic = 0.0;
    double kinetic = 0.0;
    double total = 0.0;
};

// Magnetic, kinetic and total energy of a hybrid state.
inline Energies energies(const HybridState &state) {
    const double magnetic = magneticEnergy(state);
    const double kinetic = kineticEnergy(state);
    return Energies{magnetic, kinetic, magnetic + kinetic};
}

// Throws runtime_error if the energy of 'run' is not a finite number: the
// run blew up. Collective: every process gets the same energy, so all of
// them throw together.
inline void requireFiniteEnergy(const HybridRun &run) {
    if (std::isfinite(energies(run.state).total)) {
        return;
    }
    std::ostringstream message;
    message << "simulation blew up: the energy is not finite at step "
            << run.step << " (t=" << currentTime(run) << "); try a smaller dt";
    throw std::runtime_error(message.str());
}

// Checks the energy of 'run', then adds a snapshot to its history.
inline void recordSnapshot(HybridRun &run) {
    requireFiniteEnergy(run);
    run.history.push_back(takeSnapshot(run.state, currentTime(run)));
}

// Advances 'run' by 'steps' hybrid steps, taking a snapshot every
// output_every steps counted from t = 0. Throws runtime_error if the run
// blows up (checked before the first step, so a run that already blew up
// stays where it is, at every snapshot and after the last step).
inline void advanceHybridRun(HybridRun &run, int steps) {
    requireFiniteEnergy(run);
    const int outputEvery = run.input.hybrid->outputEvery;
    for (int k = 0; k < steps; ++k) {
        hybridStep(run.state, run.params);
        ++run.step;
        if (run.step % outputEvery == 0) {
            recordSnapshot(run);
        }
    }
    requireFiniteEnergy(run);
}

// The snapshots written to a file: the history of 'run' plus its current
// state, unless that one is already the last snapshot. Collective.
inline std::vector<FieldSnapshot> savedSnapshots(const HybridRun &run) {
    std::vector<FieldSnapshot> snapshots = run.history;
    if (run.step % run.input.hybrid->outputEvery != 0) {
        snapshots.push_back(takeSnapshot(run.state, currentTime(run)));
    }
    return snapshots;
}

// Largest |dBx/dx|: the discrete div B of the 1D Yee mesh.
inline double maxDivergenceB(const HybridState &state) {
    const Field divB = derivativeX(state.B.x, state.grid);
    double largest = 0.0;
    for (double value : divB.values) {
        largest = std::max(largest, std::fabs(value));
    }
    return largest;
}

// Approximate stability limit on dt of a hybrid input (see timestepLimit).
inline double hybridTimestepLimit(const Input &input, const Grid1D &grid) {
    const HybridSettings &settings = *input.hybrid;
    return timestepLimit(grid, norm(input.B),
                         minimumDensity(settings.population),
                         settings.electrons);
}

// Warning if dt exceeds the approximate stability limit of the grid-scale
// whistler and resistive damping; empty otherwise.
inline std::string timestepWarning(const Input &input, const Grid1D &grid) {
    const double limit = hybridTimestepLimit(input, grid);
    if (input.dt <= limit) {
        return "";
    }
    const ElectronModel &electrons = input.hybrid->electrons;
    const bool dissipative =
        electrons.resistivity > 0.0 || electrons.hyperResistivity > 0.0;
    std::ostringstream message;
    message << "dt=" << input.dt << " exceeds the stability limit ~" << limit
            << " (grid whistler"
            << (dissipative ? " + resistive damping)" : ", n dx^2 / 2|B0|)");
    return message.str();
}

// Warning if a single ICN correction is requested (first order, lets
// whistlers grow at every dt); empty otherwise.
inline std::string correctionWarning(const Input &input) {
    if (input.hybrid->iterations != 1) {
        return "";
    }
    return "iterations=1 is unstable for whistlers "
           "(|g|^2 = 1 + (omega dt)^4/4); use 2";
}

// Every stability warning that applies to a hybrid input on 'grid'.
inline std::vector<std::string> stabilityWarnings(const Input &input,
                                                  const Grid1D &grid) {
    std::vector<std::string> warnings;
    for (const std::string &warning :
         {timestepWarning(input, grid), correctionWarning(input)}) {
        if (!warning.empty()) {
            warnings.push_back(warning);
        }
    }
    return warnings;
}
