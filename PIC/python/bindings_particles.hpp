/*
Pablo Requeijo, December 2 2026.
HPC coursework: PIC.
Python function run_test_particles: its arguments, what it returns and its
binding.
*/
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "bindings_arrays.hpp"
#include "input_file.hpp"
#include "input_parse.hpp"
#include "input_settings.hpp"
#include "particle_boris.hpp"
#include "particle_trajectory.hpp"
#include "run_simulation.hpp"
#include "vector3.hpp"

// --- Simulation ----------------------------------------------------------

// Reads an input file of this mode. Throws invalid_argument on the other.
inline Input testParticleInputFromFile(const std::filesystem::path &path) {
    Input input = parseInputFile(path.string());
    require(runMode(input) == RunMode::TestParticles,
            path.string() + " has mode = hybrid: use HybridSimulation");
    return input;
}

// Runs a test-particle input. Returns a dict of arrays laid out like the
// HDF5 file: t (times), q and m (particles), and x, y, z, vx, vy, vz of
// shape (times, particles).
inline py::dict runTestParticles(const Input &input) {
    validateTestParticles(input);
    std::vector<Trajectory> trajectories;
    {
        py::gil_scoped_release release;
        trajectories = simulateTestParticles(input);
    }
    const std::vector<double> &time = trajectories.front().time;
    py::dict arrays;
    arrays["t"] = toArray(time);
    arrays["q"] = toArray(charges(input.particles));
    arrays["m"] = toArray(masses(input.particles));
    for (const TrajectoryTable &table : trajectoryTables(trajectories)) {
        arrays[table.name] =
            toArray(table.values, time.size(), input.particles.size());
    }
    return arrays;
}

// Builds test particles from per-particle arrays: q, m (N), x, v (N x 3).
inline std::vector<Particle3D> particlesFromArrays(const py::handle &q,
                                                   const py::handle &m,
                                                   const py::handle &x,
                                                   const py::handle &v) {
    const std::vector<double> charge = toVector(q, "q");
    const std::vector<double> mass = toVector(m, "m");
    const std::vector<Vector3> position = toVector3List(x, "x");
    const std::vector<Vector3> velocity = toVector3List(v, "v");
    const std::size_t count = charge.size();
    require(mass.size() == count && position.size() == count &&
                velocity.size() == count,
            "q, m, x and v must describe the same number of particles");
    std::vector<Particle3D> particles;
    for (std::size_t p = 0; p < count; ++p) {
        particles.push_back(
            Particle3D{position[p], velocity[p], Species{charge[p], mass[p]}});
    }
    return particles;
}

// --- Binding -------------------------------------------------------------

constexpr const char *kRunTestParticlesFileDoc = R"doc(
Runs a test-particle input file (Boris pusher in uniform E, B).

Parameters
----------
path : str or os.PathLike
    Input file with mode = test_particles.

Returns
-------
dict of ndarray
    As in the HDF5 file: t (times,), q and m (particles,), and x, y, z,
    vx, vy, vz of shape (times, particles).
)doc";

constexpr const char *kRunTestParticlesDoc = R"doc(
Runs test particles in uniform static fields (Boris pusher).

Parameters
----------
q, m : array of N floats
    Charge and mass (> 0) of each particle.
x, v : array of shape (N, 3)
    Initial position and velocity of each particle.
E, B : sequence of 3 floats
    Uniform electric and magnetic fields.
dt : float
    Time step (> 0).
steps : int
    Number of steps (>= 0).
length : float, optional
    Periodic box length along x; None (default) for an unbounded box.

Returns
-------
dict of ndarray
    t (times,), q and m (particles,), and x, y, z, vx, vy, vz of shape
    (times, particles).
)doc";

// Binds both forms of run_test_particles: from a file, from arrays.
inline void bindTestParticles(py::module_ &module) {
    module.def(
        "run_test_particles",
        [](const std::filesystem::path &path) {
            return runTestParticles(testParticleInputFromFile(path));
        },
        py::arg("path"), kRunTestParticlesFileDoc);
    module.def(
        "run_test_particles",
        [](const py::handle &q, const py::handle &m, const py::handle &x,
           const py::handle &v, const py::handle &E, const py::handle &B,
           double dt, int steps, std::optional<double> length) {
            Input input;
            input.particles = particlesFromArrays(q, m, x, v);
            input.E = toVector3(E, "E");
            input.B = toVector3(B, "B");
            input.dt = dt;
            input.numSteps = steps;
            input.length = length;
            return runTestParticles(input);
        },
        py::kw_only(), py::arg("q"), py::arg("m"), py::arg("x"), py::arg("v"),
        py::arg("E"), py::arg("B"), py::arg("dt"), py::arg("steps"),
        py::arg("length") = py::none(), kRunTestParticlesDoc);
}
