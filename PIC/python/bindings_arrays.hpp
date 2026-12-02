/*
Pablo Requeijo, December 2 2026.
HPC coursework: PIC.
Conversions between NumPy arrays and the C++ types of the simulation.
*/
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstddef>
#include <string>
#include <vector>

#include "input_parse.hpp"
#include "vector3.hpp"

namespace py = pybind11;

// A NumPy argument seen as contiguous doubles; other dtypes and Python
// sequences are converted (copied only when needed).
using DoubleArray =
    py::array_t<double, py::array::c_style | py::array::forcecast>;

// Copies a vector of doubles into a 1D NumPy array.
inline py::array_t<double> toArray(const std::vector<double> &values) {
    return py::array_t<double>(static_cast<py::ssize_t>(values.size()),
                               values.data());
}

// Copies row-major doubles into a (rows x columns) NumPy array.
inline py::array_t<double> toArray(const std::vector<double> &values,
                                   std::size_t rows, std::size_t columns) {
    const std::vector<py::ssize_t> shape = {static_cast<py::ssize_t>(rows),
                                            static_cast<py::ssize_t>(columns)};
    return py::array_t<double>(shape, values.data());
}

// Copies a 1D array argument 'name' into a vector of doubles.
inline std::vector<double> toVector(const py::handle &value,
                                    const std::string &name) {
    const DoubleArray array = DoubleArray::ensure(value);
    require(array && array.ndim() == 1,
            "'" + name + "' must be a 1D array of numbers");
    return std::vector<double>(array.data(), array.data() + array.size());
}

// Copies an (N x 3) array argument 'name' into 3D vectors.
inline std::vector<Vector3> toVector3List(const py::handle &value,
                                          const std::string &name) {
    const DoubleArray array = DoubleArray::ensure(value);
    require(array && array.ndim() == 2 && array.shape(1) == 3,
            "'" + name + "' must be an (N, 3) array of numbers");
    const auto in = array.unchecked<2>();
    std::vector<Vector3> vectors;
    for (py::ssize_t i = 0; i < in.shape(0); ++i) {
        vectors.push_back(Vector3{in(i, 0), in(i, 1), in(i, 2)});
    }
    return vectors;
}

// Reads a 3-component argument 'name' (sequence or array) into a Vector3.
inline Vector3 toVector3(const py::handle &value, const std::string &name) {
    const std::vector<double> components = toVector(value, name);
    require(components.size() == 3, "'" + name + "' must have 3 components");
    return Vector3{components[0], components[1], components[2]};
}

// True if 'value' is a single number rather than an array.
inline bool isScalar(const py::handle &value) {
    const DoubleArray array = DoubleArray::ensure(value);
    return array && array.ndim() == 0;
}
