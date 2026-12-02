/*
Pablo Requeijo, September 24 2026 (Session 2); November 26 2026.
HPC coursework: PIC.
Test-particle trajectories: recording a Boris run step by step, and the
tables it is saved as (x, y, z, vx, vy, vz). The HDF5 writer and the
Python module both take the tables from here, so a file and a NumPy dict
always use the same names.
*/
#pragma once

#include <array>
#include <cstddef> // std::size_t: sample count for the trajectory vectors
#include <optional>
#include <vector>

#include "grid.hpp"
#include "particle_boris.hpp"
#include "vector3.hpp"

struct Trajectory {
    std::vector<double> time;
    std::vector<Vector3> position;
    std::vector<Vector3> velocity;
};

// Appends the time, position and velocity of one step to the trajectory.
inline void recordSample(Trajectory &trajectory, double time,
                         const Particle3D &state) {
    trajectory.time.push_back(time);
    trajectory.position.push_back(state.position);
    trajectory.velocity.push_back(state.velocity);
}

// Integrates numSteps Boris steps from initialState, recording every
// step plus the initial state. With periodicLength set, x is wrapped into
// [0, periodicLength) after every step.
inline Trajectory
simulateBorisPusher(const Particle3D &initialState, const EMFields &fields,
                    double dt, int numSteps,
                    const std::optional<double> &periodicLength = {}) {
    Trajectory trajectory;
    // One more than numSteps: the initial state is recorded too.
    const std::size_t samples = static_cast<std::size_t>(numSteps) + 1;
    trajectory.time.reserve(samples);
    trajectory.position.reserve(samples);
    trajectory.velocity.reserve(samples);

    Particle3D state = initialState;
    recordSample(trajectory, 0.0, state);
    for (int step = 1; step <= numSteps; ++step) {
        state = borisStep(state, fields, dt);
        if (periodicLength) {
            state.position.x = wrapPosition(state.position.x, *periodicLength);
        }
        recordSample(trajectory, step * dt, state);
    }
    return trajectory;
}

// One saved table of a test-particle run: its dataset name and its values,
// row-major (times x particles).
struct TrajectoryTable {
    const char *name;
    std::vector<double> values;
};

// Position and velocity of one recorded step, in saved order.
inline std::array<double, 6> sampleValues(const Trajectory &trajectory,
                                          std::size_t step) {
    const Vector3 &r = trajectory.position[step];
    const Vector3 &v = trajectory.velocity[step];
    return {r.x, r.y, r.z, v.x, v.y, v.z};
}

// The tables x, y, z, vx, vy, vz of a run, one column per particle. Every
// trajectory has the same times.
inline std::array<TrajectoryTable, 6>
trajectoryTables(const std::vector<Trajectory> &trajectories) {
    std::array<TrajectoryTable, 6> tables = {
        TrajectoryTable{"x", {}},  TrajectoryTable{"y", {}},
        TrajectoryTable{"z", {}},  TrajectoryTable{"vx", {}},
        TrajectoryTable{"vy", {}}, TrajectoryTable{"vz", {}}};
    for (std::size_t step = 0; step < trajectories.front().time.size();
         ++step) {
        for (const Trajectory &trajectory : trajectories) {
            const std::array<double, 6> values = sampleValues(trajectory, step);
            for (std::size_t c = 0; c < values.size(); ++c) {
                tables[c].values.push_back(values[c]);
            }
        }
    }
    return tables;
}

// Charge of every particle.
inline std::vector<double> charges(const std::vector<Particle3D> &particles) {
    std::vector<double> values;
    for (const Particle3D &particle : particles) {
        values.push_back(particle.species.charge);
    }
    return values;
}

// Mass of every particle.
inline std::vector<double> masses(const std::vector<Particle3D> &particles) {
    std::vector<double> values;
    for (const Particle3D &particle : particles) {
        values.push_back(particle.species.mass);
    }
    return values;
}
