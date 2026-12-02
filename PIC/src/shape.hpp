/*
Pablo Requeijo, October 1 2026.
Session 3, HPC coursework: hybrid PIC.
First-order (linear) shape function: particle <-> grid transfers.

A particle at x_p between nodes x_i and x_{i+1} contributes
(1 - (x_p - x_i)/dx) of its weight to node i and (x_p - x_i)/dx to node
i+1. The same weights interpolate grid fields back to the particle
from whichever centering (primal or dual) each field component lives on.
Indices wrap periodically.

Moments: in normalized units (e = 1), quasi-neutrality n_e = sum_s q_s n_s,
so the deposited ion charge density is the electron density n used by
Ohm's law, and the ion bulk velocity is the charge-weighted mean
u = (sum q w v S) / (sum q w S).
*/
#pragma once

#include <algorithm> // std::max: density floor in safeDensity
#include <cmath>
#include <cstddef>
#include <vector>

#include "boris_pusher.hpp"
#include "distribution.hpp"
#include "grid.hpp"
#include "vector3.hpp"

// Densities below this are clamped before dividing by them, so an empty
// cell does not produce inf/NaN (a sign of too few particles per cell).
constexpr double kDensityFloor = 1e-10;

// Clamps a density to kDensityFloor before it is used as a divisor.
inline double safeDensity(double n) {
    return std::max(n, kDensityFloor);
}

// The two nodes surrounding a position and their linear weights.
struct LinearWeights {
    int leftNode;
    int rightNode;
    double leftWeight;
    double rightWeight;
};

// Largest cell number converted to int, so that its right neighbour also
// fits in an int.
constexpr double kMaxCellNumber = 1e9;

// Converts a cell number to int. C++ leaves the conversion of NaN or huge
// values undefined, so a run that blew up gets node 0 (a NaN position still
// gives NaN weights).
inline int cellIndex(double cell) {
    return std::fabs(cell) < kMaxCellNumber ? static_cast<int>(cell) : 0;
}

// Linear weights of position x on nodes of the given centering.
inline LinearWeights linearWeights(double x, Centering centering,
                                   const Grid1D &grid) {
    // Position in units of node spacing, counted from the first node of
    // this centering: 2.3 means 30 % of the way from node 2 to node 3.
    const double fractionalIndex = x / grid.dx - centeringOffset(centering);
    const double cell = std::floor(fractionalIndex);
    const double fraction = fractionalIndex - cell;
    const int i = cellIndex(cell);
    return LinearWeights{wrapIndex(i, grid.nx), wrapIndex(i + 1, grid.nx),
                         1.0 - fraction, fraction};
}

// Mean of the two node values of 'w', weighted by its linear weights.
inline double gather(const Field &field, const LinearWeights &w) {
    return w.leftWeight * field.values[w.leftNode] +
           w.rightWeight * field.values[w.rightNode];
}

// Interpolates a grid field at position x (from the field's centering).
inline double interpolate(const Field &field, double x, const Grid1D &grid) {
    return gather(field, linearWeights(x, field.centering, grid));
}

// Interpolates every component of a vector field at position x.
inline Vector3 interpolate(const VecField &field, double x,
                           const Grid1D &grid) {
    return Vector3{interpolate(field.x, x, grid), interpolate(field.y, x, grid),
                   interpolate(field.z, x, grid)};
}

// Adds 'amount' to the two nodes of 'w', split by the linear weights.
inline void scatter(Field &field, const LinearWeights &w, double amount) {
    field.values[w.leftNode] += w.leftWeight * amount;
    field.values[w.rightNode] += w.rightWeight * amount;
}

// Adds a vector 'amount' to the two nodes of 'w', component by component.
inline void scatter(VecField &field, const LinearWeights &w,
                    const Vector3 &amount) {
    scatter(field.x, w, amount.x);
    scatter(field.y, w, amount.y);
    scatter(field.z, w, amount.z);
}

// Ion moments on the grid, the inputs of Ohm's law.
struct Moments {
    // Electron density n = ion charge density (quasi-neutrality), primal.
    Field density;
    // Ion bulk velocity u, all components primal.
    VecField velocity;
};

// Deposits one particle's charge and charge flux onto primal nodes.
inline void depositParticle(Moments &moments, const Particle1D &p,
                            const Grid1D &grid) {
    const LinearWeights w = linearWeights(p.position, Centering::Primal, grid);
    const double charge = p.species.charge * p.weight;
    scatter(moments.density, w, charge);
    scatter(moments.velocity, w, charge * p.velocity);
}

// Turns the deposited flux n*u into the bulk velocity u, node by node.
inline void fluxToVelocity(Moments &moments) {
    for (std::size_t i = 0; i < moments.density.values.size(); ++i) {
        const double n = safeDensity(moments.density.values[i]);
        moments.velocity.x.values[i] /= n;
        moments.velocity.y.values[i] /= n;
        moments.velocity.z.values[i] /= n;
    }
}

// Deposits the charge density and the charge flux n*u of 'particles'
// on primal nodes, without dividing by n (the flux still adds up across
// processes, the velocity does not).
inline Moments depositChargeAndFlux(const std::vector<Particle1D> &particles,
                                    const Grid1D &grid) {
    Moments moments{makeField(Centering::Primal, grid),
                    makePrimalVecField(grid)};
    for (const Particle1D &p : particles) {
        depositParticle(moments, p, grid);
    }
    return moments;
}

// Computes density and bulk velocity on primal nodes from the particles
// of every process: each deposits its own, the sums are added over the
// processes, then the flux is turned into a velocity. Collective.
inline Moments depositMoments(const std::vector<Particle1D> &particles,
                              const Grid1D &grid) {
    Moments moments = depositChargeAndFlux(particles, grid);
    sumFieldsOverProcesses({&moments.density, &moments.velocity.x,
                            &moments.velocity.y, &moments.velocity.z});
    fluxToVelocity(moments);
    return moments;
}

// Mass-weighted sums of one population on the primal nodes, from which
// the ion temperature follows.
struct SecondMomentSums {
    // Sum of w S (number density).
    Field number;
    // Sum of w m S.
    Field mass;
    // Sum of w m v S.
    VecField momentum;
    // Sum of w m |v|^2 S.
    Field energy;
};

// Deposits one particle into the second-moment sums.
inline void depositSecondMoment(SecondMomentSums &sums, const Particle1D &p,
                                const Grid1D &grid) {
    const LinearWeights w = linearWeights(p.position, Centering::Primal, grid);
    const double massWeight = p.weight * p.species.mass;
    scatter(sums.number, w, p.weight);
    scatter(sums.mass, w, massWeight);
    scatter(sums.momentum, w, massWeight * p.velocity);
    scatter(sums.energy, w, massWeight * dot(p.velocity, p.velocity));
}

// Temperature T = (K - |P|^2/M) / (3 N) at node i from the sums
// K = w m v^2, P = w m v, M = w m, N = w: the kinetic energy left after
// removing the bulk flow, per particle and per degree of freedom.
inline double nodeTemperature(const SecondMomentSums &sums, std::size_t i) {
    const Vector3 momentum{sums.momentum.x.values[i], sums.momentum.y.values[i],
                           sums.momentum.z.values[i]};
    const double thermalEnergy =
        sums.energy.values[i] -
        dot(momentum, momentum) / safeDensity(sums.mass.values[i]);
    return thermalEnergy / (3.0 * safeDensity(sums.number.values[i]));
}

// Deposits the second-moment sums of 'particles' on primal nodes.
inline SecondMomentSums
depositSecondMomentSums(const std::vector<Particle1D> &particles,
                        const Grid1D &grid) {
    SecondMomentSums sums{
        makeField(Centering::Primal, grid), makeField(Centering::Primal, grid),
        makePrimalVecField(grid), makeField(Centering::Primal, grid)};
    for (const Particle1D &p : particles) {
        depositSecondMoment(sums, p, grid);
    }
    return sums;
}

// Ion temperature on the primal nodes from the second-moment sums.
inline Field temperatureFromSums(const SecondMomentSums &sums,
                                 const Grid1D &grid) {
    Field temperature = makeField(Centering::Primal, grid);
    for (std::size_t i = 0; i < temperature.values.size(); ++i) {
        temperature.values[i] = nodeTemperature(sums, i);
    }
    return temperature;
}

// Isotropic ion temperature T = <m |v - u|^2> / 3 on the primal nodes,
// with u the mass-weighted bulk velocity. A Maxwellian of per-component
// std dev vth gives T = m vth^2. Diagnostic only: Ohm's law does not need
// it, so it is computed at output times, not every step. Collective: the
// sums are added over the processes before T is formed.
inline Field depositTemperature(const std::vector<Particle1D> &particles,
                                const Grid1D &grid) {
    SecondMomentSums sums = depositSecondMomentSums(particles, grid);
    sumFieldsOverProcesses({&sums.number, &sums.mass, &sums.momentum.x,
                            &sums.momentum.y, &sums.momentum.z, &sums.energy});
    return temperatureFromSums(sums, grid);
}

// Linear weights of one position on both kinds of nodes.
struct YeeWeights {
    LinearWeights primal;
    LinearWeights dual;
};

// Linear weights of position x on the primal and the dual nodes.
inline YeeWeights yeeWeights(double x, const Grid1D &grid) {
    return YeeWeights{linearWeights(x, Centering::Primal, grid),
                      linearWeights(x, Centering::Dual, grid)};
}

// Interpolates a vector field, picking the weights of each component's
// centering.
inline Vector3 gather(const VecField &field, const YeeWeights &weights) {
    const auto gatherComponent = [&weights](const Field &component) {
        const bool isPrimal = component.centering == Centering::Primal;
        return gather(component, isPrimal ? weights.primal : weights.dual);
    };
    return Vector3{gatherComponent(field.x), gatherComponent(field.y),
                   gatherComponent(field.z)};
}

// Interpolates the Yee-mesh E and B at a particle position x. The weights
// are computed once per centering, not once per component: this is the
// innermost loop of the push.
inline EMFields gatherFields(const VecField &E, const VecField &B, double x,
                             const Grid1D &grid) {
    const YeeWeights weights = yeeWeights(x, grid);
    return EMFields{gather(E, weights), gather(B, weights)};
}
