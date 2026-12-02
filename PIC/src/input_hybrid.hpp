/*
Pablo Requeijo, October 1 2026.
Session 3, HPC coursework: hybrid PIC.
Hybrid-model settings (grid, electron model, population, wave): the
HybridSettings struct and its range checks.

Scope: what the settings are and which values are valid, independent of
where they come from. Their names and sections are in input_settings.hpp;
the same checks serve the input file and the Python module.
*/
#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "grid_fields.hpp"
#include "particle_loader.hpp"
#include "input_parse.hpp"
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

// Name of a branch, as written in wave_branch=.
inline std::string branchName(WaveBranch branch) {
    return branch == WaveBranch::R ? "R" : "L";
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
    require(population.seed >= 0, "seed must be >= 0");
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
        requireFinite(n, "density");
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
    requireNodeCount(profiles.density.size(), nx, "density");
    requireNodeCount(profiles.bulkVelocity.size(), nx, "u");
    requireNodeCount(profiles.thermalSpeed.size(), nx, "vth");
    const std::vector<double> &n = profiles.density;
    const std::vector<double> &vth = profiles.thermalSpeed;
    require(std::all_of(n.begin(), n.end(), [](double v) { return v > 0.0; }),
            "density must be > 0");
    require(
        std::all_of(vth.begin(), vth.end(), [](double v) { return v >= 0.0; }),
        "vth must be >= 0");
    requireFiniteProfiles(profiles);
}

// The eigenmode relation in particle_loader.hpp assumes B0 = (1, 0, 0) and n0
// = 1.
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
