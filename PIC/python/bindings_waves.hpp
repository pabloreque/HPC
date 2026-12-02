/*
Pablo Requeijo, December 2 2026.
HPC coursework: PIC.
Python functions wave_frequency and discrete_wave_frequency.
*/
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <functional>
#include <string>
#include <utility> // std::move: return the array as a py::object
#include <vector>

#include "bindings_arrays.hpp"
#include "input_hybrid.hpp"
#include "input_parse.hpp"
#include "particle_loader.hpp"

// --- Frequencies ---------------------------------------------------------

// Applies 'frequency' to every wavenumber of k: a number for a scalar k,
// an array of the same shape otherwise. Throws invalid_argument if a
// wavenumber is not > 0.
inline py::object
mapWavenumbers(const DoubleArray &k,
               const std::function<double(double)> &frequency) {
    py::array_t<double> omega(
        std::vector<py::ssize_t>(k.shape(), k.shape() + k.ndim()));
    for (py::ssize_t i = 0; i < k.size(); ++i) {
        require(k.data()[i] > 0.0, "k must be > 0");
        omega.mutable_data()[i] = frequency(k.data()[i]);
    }
    if (k.ndim() == 0) {
        return py::float_(*omega.data());
    }
    return std::move(omega);
}

// Cold-plasma eigenfrequency of branch "R" or "L" at wavenumber k: a
// number for a scalar k, an array of the same shape otherwise.
inline py::object waveFrequencies(const DoubleArray &k,
                                  const std::string &name) {
    const WaveBranch branch = parseWaveBranch(name);
    return mapWavenumbers(
        k, [branch](double kk) { return waveFrequency(kk, branch); });
}

// Eigenfrequency of branch "R" or "L" on the discrete scheme (Yee curl,
// linear shape, 'ppc' evenly spaced cold ions per cell of size dx), with
// the shape of k.
inline py::object discreteWaveFrequencies(const DoubleArray &k, double dx,
                                          int ppc, const std::string &name) {
    const WaveBranch branch = parseWaveBranch(name);
    require(dx > 0.0, "dx must be > 0");
    require(ppc > 0, "ppc must be > 0");
    return mapWavenumbers(k, [=](double kk) {
        return discreteWaveFrequency(kk, dx, ppc, branch);
    });
}

// --- Binding -------------------------------------------------------------

constexpr const char *kWaveFrequencyDoc = R"doc(
Analytic eigenfrequency of the parallel R or L wave in a cold plasma
with massless electrons, for exp(i(kx - omega t)): the roots of
omega^2 + k^2 omega - k^2 = 0 (normalized units, B0 = n0 = 1).

Parameters
----------
k : float or array
    Wavenumber, k > 0, in 1/d_i.
branch : {"R", "L"}
    "L" gives omega > 0, "R" (whistler) gives omega < 0.

Returns
-------
float or ndarray
    omega in units of Omega_ci, with the shape of k.
)doc";

constexpr const char *kDiscreteWaveFrequencyDoc = R"doc(
Eigenfrequency of the parallel R or L wave on the discrete scheme of this
code: the roots of omega^2 + (K^2 - sigma) omega - K^2 = 0, with the Yee
wavenumber K = (2/dx) sin(k dx/2) and the linear-shape ion response
deficit sigma = 4 sin^2(k dx/2) (1/6 + 1/(12 ppc^2)) (src/particle_loader.hpp).
It is the exact linear dispersion of the code's spatial discretization
for cold ions loaded by the driver (evenly spaced), and tends to
wave_frequency as dx -> 0.

Parameters
----------
k : float or array
    Wavenumber, k > 0, in 1/d_i.
dx : float
    Cell size, in d_i.
ppc : int
    Macroparticles per cell.
branch : {"R", "L"}
    "L" gives omega > 0, "R" (whistler) gives omega < 0.

Returns
-------
float or ndarray
    omega in units of Omega_ci, with the shape of k.
)doc";

// Binds both wave frequency functions.
inline void bindWaveFrequencies(py::module_ &module) {
    module.def("wave_frequency", &waveFrequencies, py::arg("k"),
               py::arg("branch"), kWaveFrequencyDoc);
    module.def("discrete_wave_frequency", &discreteWaveFrequencies,
               py::arg("k"), py::arg("dx"), py::arg("ppc"), py::arg("branch"),
               kDiscreteWaveFrequencyDoc);
}
