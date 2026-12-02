/*
Pablo Requeijo, December 2 2026.
HPC coursework: PIC.
Python class HybridSimulation: its keyword arguments, what it returns and its
binding.
*/
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <H5Cpp.h>

#include <cstddef>
#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <variant>
#include <vector>

#include "bindings_arrays.hpp"
#include "grid.hpp"
#include "input_cli.hpp"
#include "input_file.hpp"
#include "input_hybrid.hpp"
#include "input_parse.hpp"
#include "input_profile.hpp"
#include "input_settings.hpp"
#include "output_diagnostics.hpp"
#include "output_hdf5.hpp"
#include "output_snapshot.hpp"
#include "particle_boris.hpp"
#include "run_hybrid_step.hpp"
#include "run_simulation.hpp"

// --- Input ---------------------------------------------------------------

// Initial bulk velocity components, one value per primal node each.
struct VelocityColumns {
    std::vector<double> ux, uy, uz;

    // The column of keyword 'key', or nullptr for any other keyword.
    std::vector<double> *find(const std::string &key) {
        return key == "ux"   ? &ux
               : key == "uy" ? &uy
               : key == "uz" ? &uz
                             : nullptr;
    }
};

// The profile that an array given as keyword 'key' fills, or nullptr if
// that keyword takes no array.
inline std::vector<double> *scalarProfileOf(Input &input,
                                            const std::string &key) {
    NodeProfiles &profiles = input.hybrid->population.profiles;
    return key == "density" ? &profiles.density
           : key == "vth"   ? &profiles.thermalSpeed
                            : nullptr;
}

// cast(value, key, type): a Python value with the C++ type of 'type'.
template <class T>
SettingValue castValue(const py::handle &value, const std::string &,
                       const T &) {
    return value.cast<T>();
}

// Vector overload of castValue.
inline SettingValue castValue(const py::handle &value, const std::string &key,
                              const Vector3 &) {
    return toVector3(value, key);
}

// Stores one keyword argument that is in the settings table.
inline void applySettingKeyword(Input &input, const std::string &key,
                                const py::handle &value) {
    const Setting *setting = findSetting(key);
    // Profiles come as arrays in Python, never as a file.
    if (setting == nullptr || key == "profile_file" ||
        useIn(*setting, RunMode::Hybrid) == Use::No) {
        throw py::type_error("unexpected keyword argument '" + key + "'");
    }
    try {
        setting->set(input, std::visit(
                                [&](const auto &type) {
                                    return castValue(value, key, type);
                                },
                                setting->type));
    } catch (const py::cast_error &) {
        throw py::type_error("bad type for '" + key +
                             "': " + py::repr(value).cast<std::string>());
    }
}

// Applies one keyword argument: a velocity component, an array for density
// or vth, or a plain setting. An unknown name or a value of the wrong type
// raises TypeError, like a wrong keyword in a Python call.
inline void applyKeyword(Input &input, VelocityColumns &velocity,
                         const std::string &key, const py::handle &value) {
    if (std::vector<double> *column = velocity.find(key)) {
        *column = toVector(value, key);
        return;
    }
    std::vector<double> *profile = scalarProfileOf(input, key);
    if (profile != nullptr && !isScalar(value)) {
        *profile = toVector(value, key);
        return;
    }
    applySettingKeyword(input, key, value);
}

// Builds a hybrid Input from keyword arguments named like the input keys.
// Values are range-checked later, by startHybridRun. steps= may be left
// out: run() takes a step count.
inline Input hybridInputFromKwargs(const py::kwargs &kwargs) {
    Input input = defaultInput(RunMode::Hybrid);
    VelocityColumns velocity;
    std::set<std::string> given;
    for (const auto &[key, value] : kwargs) {
        const std::string name = key.cast<std::string>();
        applyKeyword(input, velocity, name, value);
        given.insert(name);
    }
    requireAllKeys(RunMode::Hybrid, given, "steps");
    input.hybrid->population.profiles.bulkVelocity =
        bulkVelocityRows(velocity.ux, velocity.uy, velocity.uz);
    checkWaveKeys(input, given);
    return input;
}

// Reads an input file of this mode. Throws invalid_argument on the other.
inline Input hybridInputFromFile(const std::filesystem::path &path) {
    Input input = parseInputFile(path.string());
    require(runMode(input) == RunMode::Hybrid,
            path.string() +
                " has mode = test_particles: use run_test_particles");
    return input;
}

// --- Simulation ----------------------------------------------------------

// Adds the primal and dual node positions x_primal, x_dual to 'arrays'.
inline void addNodePositions(py::dict &arrays, const Grid1D &grid) {
    arrays["x_primal"] = toArray(nodePositions(grid, Centering::Primal));
    arrays["x_dual"] = toArray(nodePositions(grid, Centering::Dual));
}

// The snapshots of 'run' as NumPy arrays, named like the HDF5 datasets:
// t, the energies, x_primal, x_dual and one (snapshots x nx) array per
// saved quantity.
inline py::dict historyArrays(const HybridRun &run) {
    py::dict arrays;
    arrays["t"] = toArray(snapshotTimes(run.history));
    for (const SnapshotSeries &series : energySeries(run.history)) {
        arrays[series.name] = toArray(series.values);
    }
    addNodePositions(arrays, run.state.grid);
    const auto nx = static_cast<std::size_t>(run.state.grid.nx);
    for (std::size_t q = 0; q < kSavedFieldCount; ++q) {
        arrays[kSavedFieldNames[q]] =
            toArray(stackSnapshots(run.history, q), run.history.size(), nx);
    }
    return arrays;
}

// The saved grid quantities at the current time, one 1D array each, plus
// t and the energies (numbers), x_primal and x_dual.
inline py::dict currentFieldArrays(const HybridRun &run) {
    const FieldSnapshot snapshot = takeSnapshot(run.state, currentTime(run));
    const auto fields = snapshotFields(snapshot);
    py::dict arrays;
    arrays["t"] = snapshot.time;
    for (const SnapshotSeries &series : energySeries({snapshot})) {
        arrays[series.name] = series.values.front();
    }
    addNodePositions(arrays, run.state.grid);
    for (std::size_t q = 0; q < kSavedFieldCount; ++q) {
        arrays[kSavedFieldNames[q]] = toArray(fields[q]->values);
    }
    return arrays;
}

// The macroparticles at the current time: x, vx, vy, vz and weight, one
// value per particle.
inline py::dict particleArrays(const HybridState &state) {
    std::vector<double> x, vx, vy, vz, weight;
    for (const Particle1D &particle : state.particles) {
        x.push_back(particle.position);
        vx.push_back(particle.velocity.x);
        vy.push_back(particle.velocity.y);
        vz.push_back(particle.velocity.z);
        weight.push_back(particle.weight);
    }
    py::dict arrays;
    arrays["x"] = toArray(x);
    arrays["vx"] = toArray(vx);
    arrays["vy"] = toArray(vy);
    arrays["vz"] = toArray(vz);
    arrays["weight"] = toArray(weight);
    return arrays;
}

// Writes the history and settings of 'run' to group 'groupName' of the
// HDF5 file 'path', exactly as the C++ driver does. Throws
// invalid_argument on the names that the driver rejects.
inline void saveRun(const HybridRun &run, const std::filesystem::path &path,
                    const std::string &groupName) {
    Input settings = run.input;
    settings.numSteps = run.step;
    saveRunGroup(
        checkedOutputPath(path.string()), normalizedGroupName(groupName),
        settings, [&](H5::Group &group) {
            writeFieldHistory(group, savedSnapshots(run), run.state.grid);
        });
}

// Emits each stability warning of 'run' as a Python RuntimeWarning.
inline void warnStability(const HybridRun &run) {
    for (const std::string &warning :
         stabilityWarnings(run.input, run.state.grid)) {
        if (PyErr_WarnEx(PyExc_RuntimeWarning, warning.c_str(), 1) != 0) {
            throw py::error_already_set();
        }
    }
}

// A hybrid run owned by Python, advanced on demand.
class HybridSimulation {
  public:
    // Starts the run of 'input' and emits its stability warnings.
    explicit HybridSimulation(const Input &input)
        : run_(startHybridRun(input)) {
        warnStability(run_);
    }

    // Advances 'steps' steps; by default, up to the input's steps=.
    void run(std::optional<int> steps) {
        const int count = steps.value_or(run_.input.numSteps - run_.step);
        require(count >= 0, "steps must be >= 0");
        // The loop touches no Python object: let other threads run.
        py::gil_scoped_release release;
        advanceHybridRun(run_, count);
    }

    // Read access to the run, for the module functions above.
    const HybridRun &state() const {
        return run_;
    }

    // Short description: grid size, particle count, step and time.
    std::string repr() const {
        return "HybridSimulation(nx=" + std::to_string(run_.state.grid.nx) +
               ", particles=" + std::to_string(run_.state.particles.size()) +
               ", step=" + std::to_string(run_.step) +
               ", t=" + std::to_string(currentTime(run_)) + ")";
    }

  private:
    HybridRun run_;
};

// --- Binding -------------------------------------------------------------

constexpr const char *kHybridSimulationDoc = R"doc(
Self-consistent 1D3V hybrid PIC run (kinetic ions, massless fluid
electrons, periodic Yee mesh), advanced on demand.

Build it from an input file with ``HybridSimulation.from_file(path)``, or
from keyword arguments named like the input keys (README.md):

Parameters
----------
dt, length : float
    Time step and periodic box length (required).
B : sequence of 3 floats
    Initial uniform magnetic field B0 (required).
nx, ppc : int
    Number of cells and macroparticles per cell (required).
steps : int, optional
    Default step count of ``run()`` (default 0).
iterations, output_every : int, optional
    ICN corrections per step (default 2), snapshot period in steps
    (default 1).
Te, eta, nu : float, optional
    Electron temperature, resistivity, hyper-resistivity (default 0).
density, vth : float or array of nx floats, optional
    Uniform value (defaults 1 and 0) or one value per primal node.
ux, uy, uz : array of nx floats, optional
    Ion bulk velocity components per primal node (default 0).
seed : int, optional
    Seed of the thermal velocity draws (default 1).
wave_mode, wave_amplitude, wave_branch : optional
    R/L eigenmode: wavelengths in the box, amplitude, "R" or "L".
    A wave needs wave_mode and wave_amplitude.

Raises
------
ValueError
    If a value is out of range, as for the input file.
TypeError
    For an unknown keyword argument.

Warns
-----
RuntimeWarning
    If dt exceeds the approximate stability limit, or iterations=1.
)doc";

// Binds HybridSimulation and its methods.
inline void bindHybridSimulation(py::module_ &module) {
    py::class_<HybridSimulation>(module, "HybridSimulation",
                                 kHybridSimulationDoc)
        .def(py::init([](const py::kwargs &kwargs) {
            return HybridSimulation(hybridInputFromKwargs(kwargs));
        }))
        .def_static(
            "from_file",
            [](const std::filesystem::path &path) {
                return HybridSimulation(hybridInputFromFile(path));
            },
            py::arg("path"),
            "Builds the run of an input file with mode = hybrid.")
        .def("run", &HybridSimulation::run, py::arg("steps") = py::none(),
             "Advances `steps` steps (default: up to the input's steps=), "
             "taking a snapshot every output_every steps.")
        .def(
            "history",
            [](const HybridSimulation &sim) {
                return historyArrays(sim.state());
            },
            "Snapshots so far as a dict of arrays named like the HDF5 "
            "datasets: t, energy_magnetic, energy_kinetic, energy_total, "
            "x_primal, x_dual, and Ex..Ez, Bx..Bz, n, ux..uz, Ti of shape "
            "(snapshots, nx).")
        .def(
            "fields",
            [](const HybridSimulation &sim) {
                return currentFieldArrays(sim.state());
            },
            "Values now: t, the energies, x_primal, x_dual and one (nx,) array "
            "per saved quantity.")
        .def(
            "particles",
            [](const HybridSimulation &sim) {
                return particleArrays(sim.state().state);
            },
            "Macroparticles now: x, vx, vy, vz and weight, of shape (N,).")
        .def(
            "max_div_b",
            [](const HybridSimulation &sim) {
                return maxDivergenceB(sim.state().state);
            },
            "Largest |dBx/dx| on the mesh (0 up to round-off).")
        .def(
            "save",
            [](const HybridSimulation &sim, const std::filesystem::path &path,
               const std::string &group) { saveRun(sim.state(), path, group); },
            py::arg("path"), py::arg("group"),
            "Writes the snapshots, the current state and the settings to an "
            "HDF5 group, like the C++ driver (other groups of the file are "
            "kept). `path` must end in .h5 and `group` be a single name.")
        .def_property_readonly(
            "step",
            [](const HybridSimulation &sim) { return sim.state().step; },
            "Number of steps done.")
        .def_property_readonly(
            "time",
            [](const HybridSimulation &sim) {
                return currentTime(sim.state());
            },
            "Current time, step * dt.")
        .def_property_readonly(
            "timestep_limit",
            [](const HybridSimulation &sim) {
                const HybridRun &run = sim.state();
                return hybridTimestepLimit(run.input, run.state.grid);
            },
            "Approximate stability limit on dt (grid-scale whistler and "
            "resistive damping).")
        .def("__repr__", &HybridSimulation::repr);
}
