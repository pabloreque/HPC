/*
Pablo Requeijo, October 1 2026.
Session 3, HPC coursework: hybrid PIC.
Hybrid-model settings (grid, electron model, population, wave): the
HybridSettings struct, how each hybrid key fills it, and its range checks.

Scope: this file knows the hybrid model, not the input file. It sees one
key=value at a time and whole HybridSettings, never lines, paths or which
keys appeared, so the same checks serve the .txt parser (input_file.hpp) and
inputs built in memory (the Python module). Keys shared by both modes
(dt, steps, B, length) and checks that depend on the file itself (required
keys, key conflicts, reading profile_file) belong to input_file.hpp.

An nx= line switches the input file to hybrid mode (see input_file.hpp):

  nx            number of cells (the box length comes from length=)
  iterations    ICN corrections per step (default 2)
  output_every  field snapshot period in steps (default 1)
  Te, eta       electron temperature and resistivity (default 0)
  nu            hyper-resistivity (default 0)
  ppc           particles per cell
  density       uniform ion density (default 1)
  vth           uniform thermal speed, per-component std dev (default 0:
                cold)
  profile_file  initial n, ux, uy, uz, vth on the nx primal nodes, as
                named columns (format in profile_file.hpp); path relative
                to the input file. A column excludes the matching uniform
                key (density=, vth=).
  seed          random seed of the thermal velocities (default 1)
  wave_mode     wavelengths in the box of the eigenmode (default 0: none)
  wave_amplitude, wave_branch (R or L)
*/
#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "field_solver.hpp"
#include "loader.hpp"
#include "parse.hpp"
#include "vector3.hpp"

struct HybridSettings {
    int nx = 0;
    int iterations = 2;
    int outputEvery = 1;
    // Initial moment profile file (profile_file=); empty for uniform
    // moments. input_file.hpp reads it into population.profiles.
    std::string profileFile;
    ElectronModel electrons;
    PopulationSettings population;
    WaveSettings wave;
};

// Parses "R" or "L". Throws invalid_argument otherwise.
inline WaveBranch parseWaveBranch(const std::string &value) {
    if (value == "R") {
        return WaveBranch::R;
    }
    if (value == "L") {
        return WaveBranch::L;
    }
    throw std::invalid_argument("bad value for 'wave_branch', expected R or L");
}

// Parses a non-negative integer seed. Throws invalid_argument otherwise.
inline unsigned parseSeed(const std::string &value, const std::string &key) {
    const int seed = parseInt(value, key);
    // Read as int first: a negative value would silently wrap to a huge
    // unsigned instead of being rejected.
    require(seed >= 0, "seed must be >= 0");
    return static_cast<unsigned>(seed);
}

// Handles nx, iterations, output_every, Te, eta, nu. Returns false
// otherwise.
inline bool applySolverKey(HybridSettings &settings, const std::string &key,
                           const std::string &value) {
    if (key == "nx") {
        settings.nx = parseInt(value, key);
    } else if (key == "iterations") {
        settings.iterations = parseInt(value, key);
    } else if (key == "output_every") {
        settings.outputEvery = parseInt(value, key);
    } else if (key == "Te") {
        settings.electrons.temperature = parseDouble(value, key);
    } else if (key == "eta") {
        settings.electrons.resistivity = parseDouble(value, key);
    } else if (key == "nu") {
        settings.electrons.hyperResistivity = parseDouble(value, key);
    } else {
        return false;
    }
    return true;
}

// Handles ppc, density, vth, seed. Returns false otherwise.
inline bool applyPopulationKey(PopulationSettings &population,
                               const std::string &key,
                               const std::string &value) {
    if (key == "ppc") {
        population.ppc = parseInt(value, key);
    } else if (key == "density") {
        population.density = parseDouble(value, key);
    } else if (key == "vth") {
        population.vth = parseDouble(value, key);
    } else if (key == "seed") {
        population.seed = parseSeed(value, key);
    } else {
        return false;
    }
    return true;
}

// Handles wave_mode, wave_amplitude, wave_branch. Returns false otherwise.
inline bool applyWaveKey(WaveSettings &wave, const std::string &key,
                         const std::string &value) {
    if (key == "wave_mode") {
        wave.mode = parseInt(value, key);
    } else if (key == "wave_amplitude") {
        wave.amplitude = parseDouble(value, key);
    } else if (key == "wave_branch") {
        wave.branch = parseWaveBranch(value);
    } else {
        return false;
    }
    return true;
}

// Handles profile_file. Returns false otherwise.
inline bool applyProfileFileKey(HybridSettings &settings,
                                const std::string &key,
                                const std::string &value) {
    if (key != "profile_file") {
        return false;
    }
    settings.profileFile = value;
    return true;
}

// Handles every hybrid-mode key. Returns false if 'key' is not one.
inline bool applyHybridKey(HybridSettings &settings, const std::string &key,
                           const std::string &value) {
    return applySolverKey(settings, key, value) ||
           applyProfileFileKey(settings, key, value) ||
           applyPopulationKey(settings.population, key, value) ||
           applyWaveKey(settings.wave, key, value);
}

// Range checks of the grid, time scheme and electron model settings.
inline void validateSolverSettings(const HybridSettings &settings) {
    require(settings.nx > 0, "nx must be > 0");
    require(settings.iterations >= 1, "iterations must be >= 1");
    require(settings.outputEvery >= 1, "output_every must be >= 1");
    require(settings.electrons.temperature >= 0.0, "Te must be >= 0");
    require(settings.electrons.resistivity >= 0.0, "eta must be >= 0");
    require(settings.electrons.hyperResistivity >= 0.0, "nu must be >= 0");
    requireFinite(settings.electrons.temperature, "Te");
    requireFinite(settings.electrons.resistivity, "eta");
    requireFinite(settings.electrons.hyperResistivity, "nu");
}

// Range checks of the ion population settings.
inline void validatePopulationSettings(const PopulationSettings &population) {
    require(population.ppc > 0, "ppc must be > 0");
    require(population.density > 0.0, "density must be > 0");
    require(population.vth >= 0.0, "vth must be >= 0");
    requireFinite(population.density, "density");
    requireFinite(population.vth, "vth");
}

// True if any initial moment is given node by node.
inline bool hasProfiles(const NodeProfiles &profiles) {
    return !profiles.density.empty() || !profiles.bulkVelocity.empty() ||
           !profiles.thermalSpeed.empty();
}

// Throws invalid_argument unless profile 'name' is empty (uniform moment)
// or has one value per primal node.
inline void requireNodeCount(std::size_t count, int nx,
                             const std::string &name) {
    require(count == 0 || count == static_cast<std::size_t>(nx),
            "profile '" + name + "' needs nx=" + std::to_string(nx) +
                " values, got " + std::to_string(count));
}

// Throws invalid_argument if a value of the profiles is NaN or infinite.
inline void requireFiniteProfiles(const NodeProfiles &profiles) {
    for (double n : profiles.density) {
        requireFinite(n, "n");
    }
    for (const Vector3 &u : profiles.bulkVelocity) {
        requireFinite(u, "u");
    }
    for (double vth : profiles.thermalSpeed) {
        requireFinite(vth, "vth");
    }
}

// Range checks of the initial moment profiles: one value per primal node,
// n > 0 and vth >= 0 everywhere. The profile file reader already checks
// this row by row; profiles built in memory (Python) are only checked
// here, and a wrong length would make the loader read out of bounds.
inline void validateProfiles(const NodeProfiles &profiles, int nx) {
    requireNodeCount(profiles.density.size(), nx, "n");
    requireNodeCount(profiles.bulkVelocity.size(), nx, "u");
    requireNodeCount(profiles.thermalSpeed.size(), nx, "vth");
    const std::vector<double> &n = profiles.density;
    const std::vector<double> &vth = profiles.thermalSpeed;
    require(std::all_of(n.begin(), n.end(), [](double v) { return v > 0.0; }),
            "n must be > 0");
    require(
        std::all_of(vth.begin(), vth.end(), [](double v) { return v >= 0.0; }),
        "vth must be >= 0");
    requireFiniteProfiles(profiles);
}

// The eigenmode relation in loader.hpp assumes B0 = (1, 0, 0) and n0 = 1.
inline void validateWaveSettings(const HybridSettings &settings,
                                 const Vector3 &B0) {
    require(settings.wave.mode >= 0, "wave_mode must be >= 0");
    requireFinite(settings.wave.amplitude, "wave_amplitude");
    if (settings.wave.mode == 0) {
        require(settings.wave.amplitude == 0.0,
                "wave_amplitude needs wave_mode > 0");
        return;
    }
    // At nx/2 wavelengths or more the nodes sample a different, longer wave.
    require(settings.wave.mode < 0.5 * settings.nx,
            "wave_mode must be < nx/2 (shorter waves do not fit the grid)");
    require(B0.x == 1.0 && B0.y == 0.0 && B0.z == 0.0,
            "a wave needs B=1 0 0 (normalized eigenmode)");
    require(settings.population.density == 1.0, "a wave needs density=1");
    require(settings.profileFile.empty(),
            "a wave needs uniform moments (no profile_file=)");
    require(!hasProfiles(settings.population.profiles),
            "a wave needs uniform moments (no profiles)");
}

// Validates all hybrid settings. Throws invalid_argument on failure.
inline void validateHybridSettings(const HybridSettings &settings,
                                   const Vector3 &B0) {
    validateSolverSettings(settings);
    validatePopulationSettings(settings.population);
    validateProfiles(settings.population.profiles, settings.nx);
    validateWaveSettings(settings, B0);
}
