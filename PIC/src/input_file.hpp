/*
Pablo Requeijo, September 24 2026 (Session 2); October 1 2026 (Session 3).
HPC coursework: PIC.
Reader of .ini input files (see examples/).

  # comment
  [run]
  mode = hybrid            or test_particles
  dt = 0.002
  ...

Every key belongs to one section (input_settings.hpp lists them); inside a
section the order does not matter. In test-particle mode each particle has
its own section [particle_0], [particle_1], ... with q, m, x and v.
A hybrid input may name a profile_file, read here into the initial moment
profiles (format in input_profile.hpp); its path is relative to the input.

Anything unexpected (unknown, repeated, misplaced or missing keys, bad
values) fails with a message naming the file and, if possible, the line.
*/
#pragma once

#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "input.hpp"
#include "input_hybrid.hpp"
#include "input_parse.hpp"
#include "input_profile.hpp"
#include "input_settings.hpp"
#include "particle_boris.hpp"
#include "vector3.hpp"

// --- Sections and keys of the file ---------------------------------------

// One "key = value" line and where it was found.
struct IniEntry {
    std::string section;
    std::string key;
    std::string value;
    int lineNo = 0;
};

// Position of an input file while it is read: current section and line,
// and what was already seen, to reject repetitions.
struct IniReader {
    std::string section;
    std::set<std::string> sections;
    std::set<std::string> keys;
    std::vector<IniEntry> entries;

    // Opens the section of a "[name]" line.
    void openSection(const std::string &line) {
        require(line.back() == ']', "expected ']' at the end of the section");
        section = trim(line.substr(1, line.size() - 2));
        require(sections.insert(section).second,
                "section [" + section + "] appears twice");
    }

    // Stores one "key = value" line of the current section.
    void addEntry(const std::string &line, int lineNo) {
        const KeyLine keyLine = splitKeyValue(line);
        require(!section.empty(),
                "'" + keyLine.key + "' comes before any [section]");
        require(keys.insert(section + "." + keyLine.key).second,
                "'" + keyLine.key + "' appears twice in [" + section + "]");
        entries.push_back({section, keyLine.key, keyLine.value, lineNo});
    }

    // Reads one line, without comments, that is not blank.
    void readLine(const std::string &line, int lineNo) {
        if (line.front() == '[') {
            openSection(line);
        } else {
            addEntry(line, lineNo);
        }
    }
};

// Reads every "key = value" line of an input file, in order.
inline std::vector<IniEntry> readIniFile(const std::string &path) {
    std::ifstream file(path);
    if (!file || std::filesystem::is_directory(path)) {
        throw std::runtime_error("cannot open input file '" + path + "'");
    }
    IniReader reader;
    std::string line;
    for (int lineNo = 1; std::getline(file, line); ++lineNo) {
        line = stripComment(line);
        try {
            if (!line.empty()) {
                reader.readLine(line, lineNo);
            }
        } catch (const std::invalid_argument &error) {
            throw std::runtime_error(lineError(path, lineNo, error.what()));
        }
    }
    return reader.entries;
}

// --- Settings ------------------------------------------------------------

// The mode set by [run] mode=. Throws invalid_argument if it is missing.
inline RunMode modeOf(const std::vector<IniEntry> &entries) {
    for (const IniEntry &entry : entries) {
        if (entry.section == "run" && entry.key == "mode") {
            return parseMode(entry.value);
        }
    }
    throw std::invalid_argument("missing 'mode = hybrid' or 'mode = "
                                "test_particles' in [run]");
}

// Stores the value of one key in 'input', whose mode must use it.
inline void applySetting(Input &input, const IniEntry &entry) {
    const Setting *setting = findSetting(entry.key);
    require(setting != nullptr, "unknown key '" + entry.key + "'");
    require(setting->section == entry.section,
            "'" + entry.key + "' belongs in [" + setting->section +
                "], not in [" + entry.section + "]");
    require(useIn(*setting, runMode(input)) != Use::No,
            "'" + entry.key +
                "' is not used in mode = " + modeName(runMode(input)));
    const auto parse = [&entry](const auto &type) -> SettingValue {
        return parseValue(entry.value, entry.key, type);
    };
    setting->set(input, std::visit(parse, setting->type));
}

// --- Particles -----------------------------------------------------------

// Prefix of the section of one particle, followed by its number.
inline const std::string kParticlePrefix = "particle_";

// The values of one [particle_N] section.
using ParticleKeys = std::map<std::string, std::string>;

// True for the entries of a [particle_N] section.
inline bool isParticleEntry(const IniEntry &entry) {
    return entry.section.rfind(kParticlePrefix, 0) == 0;
}

// Throws invalid_argument unless 'key' is one of q, m, x, v.
inline void checkParticleKey(const std::string &key) {
    require(key == "q" || key == "m" || key == "x" || key == "v",
            "unknown particle key '" + key + "' (expected q, m, x, v)");
}

// The particle of section 'name', which must have q, m, x and v.
inline Particle3D makeParticle(const std::string &name,
                               const ParticleKeys &keys) {
    for (const char *key : {"q", "m", "x", "v"}) {
        require(keys.count(key) > 0,
                "[" + name + "] needs '" + std::string(key) + "'");
    }
    const Species species{parseDouble(keys.at("q"), "q"),
                          parseDouble(keys.at("m"), "m")};
    return Particle3D{parseVector3(keys.at("x"), "x"),
                      parseVector3(keys.at("v"), "v"), species};
}

// The particles of sections [particle_0], [particle_1], ... in order.
inline std::vector<Particle3D>
makeParticles(const std::map<std::string, ParticleKeys> &sections) {
    std::vector<Particle3D> particles;
    for (std::size_t p = 0; p < sections.size(); ++p) {
        const std::string name = kParticlePrefix + std::to_string(p);
        const auto section = sections.find(name);
        require(section != sections.end(),
                "particles must be numbered from 0: [" + name + "] is missing");
        particles.push_back(makeParticle(name, section->second));
    }
    return particles;
}

// --- Profile file --------------------------------------------------------

// Resolves 'path' relative to the directory of the input file
// 'inputPath'; an absolute 'path' is returned unchanged.
inline std::string resolveRelativeTo(const std::string &inputPath,
                                     const std::string &path) {
    return (std::filesystem::path(inputPath).parent_path() / path).string();
}

// Throws if a moment is given both by a uniform key and by a column of
// the profile file.
inline void checkProfileConflicts(const std::set<std::string> &given,
                                  const NodeProfiles &profiles) {
    require(given.count("density") == 0 || profiles.density.empty(),
            "'density' conflicts with the density column of the profile file");
    require(given.count("vth") == 0 || profiles.thermalSpeed.empty(),
            "'vth' conflicts with the vth column of the profile file");
}

// Reads the profile file of 'input', if any, into its initial profiles.
inline void loadProfiles(Input &input, const std::string &path,
                         const std::set<std::string> &given) {
    if (!input.hybrid || input.hybrid->profileFile.empty()) {
        return;
    }
    HybridSettings &hybrid = *input.hybrid;
    hybrid.population.profiles =
        readProfileFile(resolveRelativeTo(path, hybrid.profileFile), hybrid.nx);
    checkProfileConflicts(given, hybrid.population.profiles);
}

// --- Whole file ----------------------------------------------------------

// Collects the lines of an input file into an Input.
struct InputBuilder {
    Input input;
    std::set<std::string> given;
    std::map<std::string, ParticleKeys> particles;

    // Stores one line: the mode (already known), a particle or a setting.
    void apply(const IniEntry &entry) {
        if (entry.section == "run" && entry.key == "mode") {
            return;
        }
        if (isParticleEntry(entry)) {
            require(!input.hybrid,
                    "[" + entry.section + "] is not used in mode = hybrid");
            checkParticleKey(entry.key);
            particles[entry.section][entry.key] = entry.value;
            return;
        }
        applySetting(input, entry);
        given.insert(entry.key);
    }
};

// Checks required keys and value ranges once every line is read.
inline void validateInput(const InputBuilder &builder) {
    const Input &input = builder.input;
    requireAllKeys(runMode(input), builder.given);
    checkWaveKeys(input, builder.given);
    if (input.hybrid) {
        validateRunSettings(input);
        validateHybridSettings(*input.hybrid, input.B);
    } else {
        validateTestParticles(input);
    }
}

// Stores every entry in an input of the file's mode. Errors name the line.
inline InputBuilder buildInput(const std::vector<IniEntry> &entries,
                               const std::string &path) {
    InputBuilder builder;
    builder.input = defaultInput(modeOf(entries));
    for (const IniEntry &entry : entries) {
        try {
            builder.apply(entry);
        } catch (const std::invalid_argument &error) {
            throw std::runtime_error(
                lineError(path, entry.lineNo, error.what()));
        }
    }
    return builder;
}

// Reads an input file into a validated Input.
inline Input parseInputFile(const std::string &path) {
    const std::vector<IniEntry> entries = readIniFile(path);
    try {
        InputBuilder builder = buildInput(entries, path);
        builder.input.particles = makeParticles(builder.particles);
        validateInput(builder);
        loadProfiles(builder.input, path, builder.given);
        return builder.input;
    } catch (const std::invalid_argument &error) {
        throw std::runtime_error(path + ": " + error.what());
    }
}
