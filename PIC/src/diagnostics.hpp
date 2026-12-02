/*
Pablo Requeijo, December 2 2026.
HPC coursework: PIC.
Diagnostics of a hybrid state: energies and div B.
*/
#pragma once

#include <algorithm>
#include <cmath>

#include "boris_pusher.hpp"
#include "distribution.hpp"
#include "field_solver.hpp"
#include "grid.hpp"
#include "hybrid_step.hpp"
#include "vector3.hpp"

// Magnetic energy sum(B^2/2) dx over the grid.
inline double magneticEnergy(const HybridState &state) {
    double sum = 0.0;
    for (const Field *component : {&state.B.x, &state.B.y, &state.B.z}) {
        for (double b : component->values) {
            sum += 0.5 * b * b;
        }
    }
    return sum * state.grid.dx;
}

// Ion kinetic energy sum(w m v^2/2) dx over the macroparticles of every
// process. Collective.
inline double kineticEnergy(const HybridState &state) {
    double sum = 0.0;
    for (const Particle1D &particle : state.particles) {
        sum += 0.5 * particle.weight * particle.species.mass *
               dot(particle.velocity, particle.velocity);
    }
    return sumOverProcesses(sum) * state.grid.dx;
}

// Energy budget of a hybrid state. W = W_B + W_K leaves out the electron
// thermal energy and the ohmic losses, so it is only expected to be
// conserved for Te = eta = nu = 0.
struct Energies {
    double magnetic = 0.0;
    double kinetic = 0.0;
    double total = 0.0;
};

// Magnetic, kinetic and total energy of a hybrid state.
inline Energies energies(const HybridState &state) {
    const double magnetic = magneticEnergy(state);
    const double kinetic = kineticEnergy(state);
    return Energies{magnetic, kinetic, magnetic + kinetic};
}

// Largest |dBx/dx|: the discrete div B of the 1D Yee mesh.
inline double maxDivergenceB(const HybridState &state) {
    const Field divB = derivativeX(state.B.x, state.grid);
    double largest = 0.0;
    for (double value : divB.values) {
        largest = std::max(largest, std::fabs(value));
    }
    return largest;
}
