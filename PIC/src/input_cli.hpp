/*
Pablo Requeijo, September 24 2026.
Session 2, HPC coursework: Boris pusher.
Command-line parsing for the generic driver.
*/
#pragma once

#include <filesystem>
#include <stdexcept> // std::runtime_error for invalid CLI arguments
#include <string>

struct RunConfig {
    std::string inputPath;
    std::string outputPath = "results.h5";
    std::string groupName = "/trajectory";
    // --help was given: print the usage text and run nothing.
    bool helpRequested = false;
};

// True if arg ends in ".h5".
inline bool hasH5Suffix(const std::string &arg) {
    return std::filesystem::path(arg).extension() == ".h5";
}

// Positionals are the arguments after the input file: [output.h5] [group].
constexpr int kMaxPositionals = 2;

// The output path in 'arg'. Throws runtime_error unless it ends in ".h5".
inline std::string checkedOutputPath(const std::string &arg) {
    if (!hasH5Suffix(arg)) {
        throw std::runtime_error("output file '" + arg + "' must end in .h5");
    }
    return arg;
}

// The group name with its leading '/'. Throws runtime_error unless it is
// one non-empty name (no subgroups).
inline std::string normalizedGroupName(const std::string &groupName) {
    const bool hasSlash = !groupName.empty() && groupName.front() == '/';
    const std::string name = hasSlash ? groupName.substr(1) : groupName;
    if (name.empty() || name.find('/') != std::string::npos) {
        throw std::runtime_error("bad group '" + groupName +
                                 "', expected one name such as /run");
    }
    return "/" + name;
}

// Builds the usage text shown by --help or without an input file.
inline std::string usageMessage(const std::string &program) {
    return "Usage: " + program + " <input.ini> [output.h5] [group]\n" +
           "Defaults: output.h5 = results.h5, group = /trajectory";
}

// Stores the argument number 'position' after the input file.
inline void applyPositional(RunConfig &config, const std::string &arg,
                            int position) {
    if (arg.rfind("--", 0) == 0) {
        throw std::runtime_error("unknown option '" + arg + "'");
    }
    if (position >= kMaxPositionals) {
        throw std::runtime_error("unexpected argument '" + arg + "'");
    }
    if (position == 0) {
        config.outputPath = checkedOutputPath(arg);
    } else {
        config.groupName = normalizedGroupName(arg);
    }
}

// Parses argv into a RunConfig. Throws runtime_error on bad arguments.
inline RunConfig parseArgs(int argc, char *argv[]) {
    if (argc < 2) {
        throw std::runtime_error("missing input file\n" +
                                 usageMessage(argv[0]));
    }
    RunConfig config;
    config.inputPath = argv[1];
    if (config.inputPath == "--help" || config.inputPath == "-h") {
        config.helpRequested = true;
        return config;
    }
    for (int i = 2; i < argc; ++i) {
        applyPositional(config, argv[i], i - 2);
    }
    return config;
}
