/*
Pablo Requeijo, December 2 2026.
HPC coursework: PIC.
The table of input settings: every key is defined once, here, with its
section, the modes that use it and where its value lives in Input.

The input file reader (input_file.hpp), the Python keyword arguments
(python/bindings_hybrid.hpp) and the HDF5 attributes (output_hdf5.hpp) all go
through this table, so a key has the same name and type in the three. To add
a setting, add one line to settingsTable() and its range check to
validateHybridSettings or validateRunSettings.
*/
#pragma once

#include <functional>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "input.hpp"
#include "input_parse.hpp"
#include "vector3.hpp"

using SettingValue = std::variant<int, double, Vector3, std::string>;

enum class RunMode { TestParticles, Hybrid };

// Whether a mode uses a setting.
enum class Use { No, Optional, Required };

struct Setting {
    std::string section;
    std::string name;
    Use inHybrid;
    Use inTestParticles;
    // A value of the setting's type; only its type matters.
    SettingValue type;
    // Current value, or none if it does not apply to this input.
    std::function<std::optional<SettingValue>(const Input &)> get;
    std::function<void(Input &, const SettingValue &)> set;
};

// The mode of an input built from a file or from Python.
inline RunMode runMode(const Input &input) {
    return input.hybrid ? RunMode::Hybrid : RunMode::TestParticles;
}

// Name of a mode, as written in mode=.
inline std::string modeName(RunMode mode) {
    return mode == RunMode::Hybrid ? "hybrid" : "test_particles";
}

// Parses the value of mode=. Throws invalid_argument on other names.
inline RunMode parseMode(const std::string &text) {
    for (RunMode mode : {RunMode::Hybrid, RunMode::TestParticles}) {
        if (text == modeName(mode)) {
            return mode;
        }
    }
    throw std::invalid_argument("bad value for 'mode', expected hybrid or "
                                "test_particles");
}

// How 'mode' uses a setting.
inline Use useIn(const Setting &setting, RunMode mode) {
    return mode == RunMode::Hybrid ? setting.inHybrid : setting.inTestParticles;
}

// A setting stored as is in the variable that access(input) refers to.
template <class Access>
Setting plainSetting(const std::string &section, const std::string &name,
                     Use inHybrid, Use inTestParticles, Access access) {
    using T = std::decay_t<decltype(access(std::declval<Input &>()))>;
    return Setting{section,
                   name,
                   inHybrid,
                   inTestParticles,
                   T{},
                   [access](const Input &in) -> std::optional<SettingValue> {
                       return access(in);
                   },
                   [access](Input &in, const SettingValue &value) {
                       access(in) = std::get<T>(value);
                   }};
}

// The box length, which an unbounded test-particle run does not have.
inline Setting lengthSetting() {
    return Setting{"grid",
                   "length",
                   Use::Required,
                   Use::Optional,
                   0.0,
                   [](const Input &in) -> std::optional<SettingValue> {
                       return in.length
                                  ? std::optional<SettingValue>(*in.length)
                                  : std::nullopt;
                   },
                   [](Input &in, const SettingValue &value) {
                       in.length = std::get<double>(value);
                   }};
}

// The wave branch, which only applies if there is a wave.
inline Setting waveBranchSetting() {
    return Setting{"wave",
                   "wave_branch",
                   Use::Optional,
                   Use::No,
                   std::string{},
                   [](const Input &in) -> std::optional<SettingValue> {
                       const WaveSettings &wave = in.hybrid->wave;
                       return wave.mode == 0 ? std::nullopt
                                             : std::optional<SettingValue>(
                                                   branchName(wave.branch));
                   },
                   [](Input &in, const SettingValue &value) {
                       in.hybrid->wave.branch =
                           parseWaveBranch(std::get<std::string>(value));
                   }};
}

// 'setting' without a value when applies(input) is false.
inline Setting onlyIf(std::function<bool(const Input &)> applies,
                      Setting setting) {
    setting.get = [applies, get = setting.get](const Input &in) {
        return applies(in) ? get(in) : std::nullopt;
    };
    return setting;
}

// Settings of the run, the grid, the fields and the electrons.
inline std::vector<Setting> runSettings() {
    constexpr Use no = Use::No, opt = Use::Optional, req = Use::Required;
    return {
        plainSetting("run", "dt", req, req,
                     [](auto &in) -> auto & { return in.dt; }),
        plainSetting("run", "steps", req, req,
                     [](auto &in) -> auto & { return in.numSteps; }),
        plainSetting("run", "output_every", opt, no,
                     [](auto &in) -> auto & { return in.hybrid->outputEvery; }),
        plainSetting("run", "iterations", opt, no,
                     [](auto &in) -> auto & { return in.hybrid->iterations; }),
        plainSetting("grid", "nx", req, no,
                     [](auto &in) -> auto & { return in.hybrid->nx; }),
        lengthSetting(),
        plainSetting("fields", "E", no, req,
                     [](auto &in) -> auto & { return in.E; }),
        plainSetting("fields", "B", req, req,
                     [](auto &in) -> auto & { return in.B; }),
        plainSetting("electrons", "Te", opt, no,
                     [](auto &in) -> auto & {
                         return in.hybrid->electrons.temperature;
                     }),
        plainSetting("electrons", "eta", opt, no,
                     [](auto &in) -> auto & {
                         return in.hybrid->electrons.resistivity;
                     }),
        plainSetting("electrons", "nu", opt, no, [](auto &in) -> auto & {
            return in.hybrid->electrons.hyperResistivity;
        })};
}

// Settings of the ions and of the initial wave. A uniform density or vth
// has no value when a profile replaces it.
inline std::vector<Setting> ionSettings() {
    constexpr Use no = Use::No, opt = Use::Optional, req = Use::Required;
    return {
        plainSetting(
            "ions", "ppc", req, no,
            [](auto &in) -> auto & { return in.hybrid->population.ppc; }),
        onlyIf(
            [](const Input &in) {
                return in.hybrid->population.profiles.density.empty();
            },
            plainSetting("ions", "density", opt, no,
                         [](auto &in) -> auto & {
                             return in.hybrid->population.density;
                         })),
        onlyIf(
            [](const Input &in) {
                return in.hybrid->population.profiles.thermalSpeed.empty();
            },
            plainSetting(
                "ions", "vth", opt, no,
                [](auto &in) -> auto & { return in.hybrid->population.vth; })),
        plainSetting(
            "ions", "seed", opt, no,
            [](auto &in) -> auto & { return in.hybrid->population.seed; }),
        onlyIf([](const Input &in) { return !in.hybrid->profileFile.empty(); },
               plainSetting(
                   "ions", "profile_file", opt, no,
                   [](auto &in) -> auto & { return in.hybrid->profileFile; })),
        plainSetting("wave", "wave_mode", opt, no,
                     [](auto &in) -> auto & { return in.hybrid->wave.mode; }),
        plainSetting(
            "wave", "wave_amplitude", opt, no,
            [](auto &in) -> auto & { return in.hybrid->wave.amplitude; }),
        waveBranchSetting()};
}

// Every setting of both modes except mode= and the particles.
inline const std::vector<Setting> &settingsTable() {
    static const std::vector<Setting> table = [] {
        std::vector<Setting> settings = runSettings();
        for (const Setting &setting : ionSettings()) {
            settings.push_back(setting);
        }
        return settings;
    }();
    return table;
}

// The setting called 'name', or nullptr if there is none.
inline const Setting *findSetting(const std::string &name) {
    for (const Setting &setting : settingsTable()) {
        if (setting.name == name) {
            return &setting;
        }
    }
    return nullptr;
}

// Throws invalid_argument listing every key that 'mode' requires, that is
// not in 'given' and that is not called 'exempt'.
inline void requireAllKeys(RunMode mode, const std::set<std::string> &given,
                           const std::string &exempt = "") {
    std::string missing;
    for (const Setting &setting : settingsTable()) {
        const bool needed =
            useIn(setting, mode) == Use::Required && setting.name != exempt;
        if (needed && given.count(setting.name) == 0) {
            missing += (missing.empty() ? "" : ", ") + setting.name;
        }
    }
    require(missing.empty(), "missing required keys for mode = " +
                                 modeName(mode) + ": " + missing);
}

// Throws invalid_argument if the keys 'given' for 'input' contradict each
// other: a wave without all its keys.
inline void checkWaveKeys(const Input &input,
                          const std::set<std::string> &given) {
    if (!input.hybrid) {
        return;
    }
    const WaveSettings &wave = input.hybrid->wave;
    require(wave.mode > 0 || given.count("wave_branch") == 0,
            "wave_branch needs wave_mode > 0");
    require(wave.mode == 0 || given.count("wave_amplitude") > 0,
            "wave_mode needs wave_amplitude");
}

// Initial input of a mode, with the default value of every setting.
inline Input defaultInput(RunMode mode) {
    Input input;
    if (mode == RunMode::Hybrid) {
        input.hybrid = HybridSettings{};
    }
    return input;
}
