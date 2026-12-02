/*
Pablo Requeijo, September 24 2026 (Session 2); October 1 2026 (Session 3).
HPC coursework: PIC.
Parsing helpers shared by the input files (key=value input, profile file):
value parsing, comments, and reading key=value lines with their numbers.
*/
#pragma once

#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "vector3.hpp"

// Throws invalid_argument with 'message' if 'condition' is false.
inline void require(bool condition, const std::string &message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

// Throws invalid_argument if 'value' is NaN or infinite.
inline void requireFinite(double value, const std::string &name) {
    require(std::isfinite(value), name + " must be finite");
}

// Throws invalid_argument if a component of 'value' is NaN or infinite.
inline void requireFinite(const Vector3 &value, const std::string &name) {
    requireFinite(value.x, name);
    requireFinite(value.y, name);
    requireFinite(value.z, name);
}

// Formats "path:lineNo: message" for errors tied to one input line.
inline std::string lineError(const std::string &path, int lineNo,
                             const std::string &message) {
    return path + ":" + std::to_string(lineNo) + ": " + message;
}

// Trims leading and trailing whitespace (spaces, tabs, newlines).
inline std::string trim(const std::string &text) {
    const std::string::size_type first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return "";
    }
    const std::string::size_type last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}

// True if only whitespace is left in the stream (no trailing garbage).
inline bool fullyConsumed(std::istringstream &in) {
    return (in >> std::ws).eof();
}

// Parses one real number. Throws invalid_argument on bad input.
inline double parseDouble(const std::string &text, const std::string &key) {
    std::istringstream in(text);
    double value;
    if (!(in >> value) || !fullyConsumed(in)) {
        throw std::invalid_argument("bad value for '" + key +
                                    "', expected a number");
    }
    return value;
}

// Parses one integer. Throws invalid_argument on bad input.
inline int parseInt(const std::string &text, const std::string &key) {
    std::istringstream in(text);
    int value;
    if (!(in >> value) || !fullyConsumed(in)) {
        throw std::invalid_argument("bad value for '" + key +
                                    "', expected an integer");
    }
    return value;
}

// Parses "x y z" into a Vector3. Throws invalid_argument on bad input.
inline Vector3 parseVector3(const std::string &text, const std::string &key) {
    std::istringstream in(text);
    Vector3 value;
    if (!(in >> value.x >> value.y >> value.z) || !fullyConsumed(in)) {
        throw std::invalid_argument("bad value for '" + key +
                                    "', expected three numbers");
    }
    return value;
}

// Drops a trailing '#' comment and the surrounding whitespace.
inline std::string stripComment(const std::string &line) {
    return trim(line.substr(0, line.find('#')));
}

struct KeyLine {
    std::string key;
    std::string value;
};

// Splits "key = value" into trimmed key and value. Fails on lines without
// '=' or with an empty value.
inline KeyLine splitKeyValue(const std::string &line, const std::string &path,
                             int lineNo) {
    const std::string::size_type equalsPosition = line.find('=');
    if (equalsPosition == std::string::npos) {
        throw std::runtime_error(lineError(path, lineNo, "expected key=value"));
    }
    KeyLine keyLine{trim(line.substr(0, equalsPosition)),
                    trim(line.substr(equalsPosition + 1))};
    if (keyLine.value.empty()) {
        throw std::runtime_error(
            lineError(path, lineNo, "empty value for '" + keyLine.key + "'"));
    }
    return keyLine;
}

// Reads the next meaningful "key=value" line: strips '#' comments and
// skips blank lines. Returns false at EOF. lineNo tracks physical lines
// for errors.
inline bool nextKeyLine(std::ifstream &file, const std::string &path,
                        int &lineNo, KeyLine &out) {
    std::string line;
    while (std::getline(file, line)) {
        ++lineNo;
        line = stripComment(line);
        if (!line.empty()) {
            out = splitKeyValue(line, path, lineNo);
            return true;
        }
    }
    return false;
}
