/*
Pablo Requeijo, October 1 2026.
Session 3, HPC coursework: hybrid PIC.
Catch2 tests of the linear shape function (src/grid_shape.hpp): moment
deposition and field interpolation on the periodic Yee mesh.
*/

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "grid.hpp"
#include "grid_shape.hpp"
#include "particle_loader.hpp"
#include "tolerances.hpp"

namespace {

const Grid1D kGrid = makeGrid(16, 4.0);

// A proton at rest at x with the given weight.
Particle1D protonAt(double x, double weight) {
    return Particle1D{x, Vector3{}, Species{1.0, 1.0}, weight};
}

// Sum of all node values of a field.
double total(const Field &field) {
    double sum = 0.0;
    for (double value : field.values) {
        sum += value;
    }
    return sum;
}

// Particles of different weights at positions that are multiples of
// 1/64: with dx = 1/4 every position, shift by dx and shape weight is
// exact in binary, so the shift test compares exact numbers.
std::vector<Particle1D> scatteredParticles() {
    return {protonAt(0.0, 1.0), protonAt(0.390625, 0.5), protonAt(1.25, 2.0),
            protonAt(2.703125, 0.75), protonAt(3.984375, 1.5)};
}

// Copy of the particles moved by 'shift' and folded back into the box.
std::vector<Particle1D> shifted(std::vector<Particle1D> particles,
                                double shift) {
    for (Particle1D &p : particles) {
        p.position = wrapPosition(p.position + shift, kGrid.length);
    }
    return particles;
}

// Field f(x_i) = a + b*x_i on the nodes of the given centering.
Field linearField(double a, double b, Centering centering) {
    Field f = makeField(centering, kGrid);
    for (int i = 0; i < kGrid.nx; ++i) {
        f.values[i] = a + b * nodePosition(i, centering, kGrid);
    }
    return f;
}

// Requires the bulk velocity of node i to equal 'expected' to round-off.
void requireBulkVelocity(const Moments &moments, int i,
                         const Vector3 &expected) {
    CAPTURE(i);
    // Largest particle speed component of the weighted-mean test.
    const double velocityScale = 5.0;
    // Two particles in the flux and two in the density, plus the division.
    const double tolerance =
        roundoffTolerance(4.0 * kShapeOperations + 1.0, velocityScale);
    REQUIRE(moments.velocity.x.at(i) ==
            Catch::Approx(expected.x).margin(tolerance));
    REQUIRE(moments.velocity.y.at(i) ==
            Catch::Approx(expected.y).margin(tolerance));
    REQUIRE(moments.velocity.z.at(i) ==
            Catch::Approx(expected.z).margin(tolerance));
}

// Box length and wavenumber (one wavelength) of the sine in the interpolation
// convergence test.
constexpr double kSineBoxLength = 1.0;
constexpr double kSineK = kTwoPi / kSineBoxLength;

// Largest error of interpolating sin(kx) to the middle of every cell, where
// the straight line between two nodes is furthest from the curve.
double sineInterpolationError(int nx, Centering centering) {
    const Grid1D grid = makeGrid(nx, kSineBoxLength);
    Field sine = makeField(centering, grid);
    for (int i = 0; i < nx; ++i) {
        sine.values[i] = std::sin(kSineK * nodePosition(i, centering, grid));
    }
    double largest = 0.0;
    for (int i = 0; i < nx; ++i) {
        const double x = nodePosition(i, opposite(centering), grid);
        largest = std::max(largest, std::fabs(interpolate(sine, x, grid) -
                                              std::sin(kSineK * x)));
    }
    return largest;
}

} // namespace

TEST_CASE("A uniform load deposits exactly the requested density",
          "[shape][deposit]") {
    const PopulationSettings population{7, 2.5, 0.0, 1};
    const std::vector<Particle1D> particles =
        loadPlasma(population, WaveSettings{}, kGrid);
    const Moments moments = depositMoments(particles, kGrid);
    // Each node sums the contributions of the particles of its two cells.
    const double tolerance =
        roundoffTolerance(2.0 * population.ppc * kShapeOperations, 2.5);
    for (int i = 0; i < kGrid.nx; ++i) {
        REQUIRE(moments.density.values[i] ==
                Catch::Approx(2.5).margin(tolerance));
        REQUIRE(moments.velocity.y.values[i] == 0.0);
    }
}

TEST_CASE("Deposition conserves the total charge across the periodic seam",
          "[shape][deposit]") {
    const std::vector<Particle1D> particles = {
        protonAt(0.0, 1.0), protonAt(1e-12, 0.5),
        protonAt(kGrid.length - 0.01, 2.0), protonAt(1.37, 0.25)};
    const Moments moments = depositMoments(particles, kGrid);
    const double tolerance = roundoffTolerance(
        (particles.size() * kShapeOperations) + kGrid.nx, 3.75);
    REQUIRE(total(moments.density) == Catch::Approx(3.75).margin(tolerance));
}

TEST_CASE("A particle near x = L shares its charge with nodes nx-1 and 0",
          "[shape][deposit]") {
    const double x = kGrid.length - 0.25 * kGrid.dx;
    const Moments moments = depositMoments({protonAt(x, 1.0)}, kGrid);
    const double tolerance = roundoffTolerance(kShapeOperations, x);
    REQUIRE(moments.density.values[kGrid.nx - 1] ==
            Catch::Approx(0.25).margin(tolerance));
    REQUIRE(moments.density.values[0] == Catch::Approx(0.75).margin(tolerance));
}

TEST_CASE("Interpolation is exact for constant and linear fields",
          "[shape][gather]") {
    for (Centering centering : {Centering::Primal, Centering::Dual}) {
        const Field constant = linearField(1.5, 0.0, centering);
        const Field linear = linearField(0.5, 2.0, centering);
        // Interior points only: a linear field is not periodic, so the
        // seam cell would mix both ends of the ramp.
        for (double x : {0.9, 1.234, 2.0, 3.1}) {
            CAPTURE(x);
            const double expected = 0.5 + 2.0 * x;
            REQUIRE(interpolate(constant, x, kGrid) ==
                    Catch::Approx(1.5).margin(
                        roundoffTolerance(kShapeOperations, 1.5)));
            REQUIRE(interpolate(linear, x, kGrid) ==
                    Catch::Approx(expected).margin(
                        roundoffTolerance(kShapeOperations, expected)));
        }
    }
}

TEST_CASE("One particle gives 1 - f to its left node and f to its right one",
          "[shape][deposit]") {
    // Fractions exact in binary, so the expected weights are exact; f = 0
    // is a particle sitting on a node, which must not touch node i+1.
    for (double f : {0.0, 0.25, 0.5, 0.875}) {
        for (int i : {0, 7, kGrid.nx - 1}) {
            CAPTURE(f, i);
            const double x = (i + f) * kGrid.dx;
            const Moments moments = depositMoments({protonAt(x, 1.0)}, kGrid);
            const double tolerance = roundoffTolerance(kShapeOperations, 1.0);
            REQUIRE(moments.density.at(i) ==
                    Catch::Approx(1.0 - f).margin(tolerance));
            REQUIRE(moments.density.at(i + 1) ==
                    Catch::Approx(f).margin(tolerance));
            REQUIRE(total(moments.density) ==
                    Catch::Approx(1.0).margin(tolerance));
        }
    }
}

TEST_CASE("A particle at exactly x = L deposits like one at x = 0",
          "[shape][deposit]") {
    const Moments atEnd = depositMoments({protonAt(kGrid.length, 1.0)}, kGrid);
    const Moments atStart = depositMoments({protonAt(0.0, 1.0)}, kGrid);
    REQUIRE(atEnd.density.values == atStart.density.values);
}

TEST_CASE("Depositing two groups together equals the sum of their deposits",
          "[shape][deposit]") {
    const std::vector<Particle1D> groupA = scatteredParticles();
    const std::vector<Particle1D> groupB = shifted(groupA, 0.3);
    std::vector<Particle1D> both = groupA;
    both.insert(both.end(), groupB.begin(), groupB.end());
    const Moments momentsA = depositMoments(groupA, kGrid);
    const Moments momentsB = depositMoments(groupB, kGrid);
    const Moments momentsBoth = depositMoments(both, kGrid);
    // Only the order of the additions differs: round-off of one node sum.
    const double tolerance = roundoffTolerance(both.size() * kShapeOperations,
                                               total(momentsBoth.density));
    for (int i = 0; i < kGrid.nx; ++i) {
        CAPTURE(i);
        REQUIRE(momentsBoth.density.values[i] ==
                Catch::Approx(momentsA.density.values[i] +
                              momentsB.density.values[i])
                    .margin(tolerance));
    }
}

TEST_CASE("Shifting every particle by one cell shifts the density one node",
          "[shape][deposit][periodic]") {
    const std::vector<Particle1D> particles = scatteredParticles();
    const Moments moments = depositMoments(particles, kGrid);
    const Moments shiftedMoments =
        depositMoments(shifted(particles, kGrid.dx), kGrid);
    // Positions, shift and weights are exact in binary (see
    // scatteredParticles), so the two deposits agree exactly, including
    // the particle pushed across the seam.
    for (int i = 0; i < kGrid.nx; ++i) {
        CAPTURE(i);
        REQUIRE(shiftedMoments.density.at(i + 1) == moments.density.at(i));
    }
}

TEST_CASE("Interpolation is the transpose of deposition",
          "[shape][deposit][gather]") {
    // Same weights both ways: the force the grid field puts on the
    // particles, sum_p q w E(x_p), equals the field weighted by the
    // deposited charge, sum_i rho_i E_i. This is why a particle feels no
    // force from its own charge and why momentum is exchanged
    // consistently between particles and fields.
    const std::vector<Particle1D> particles = scatteredParticles();
    Field field = makeField(Centering::Primal, kGrid);
    for (int i = 0; i < kGrid.nx; ++i) {
        field.values[i] = std::sin(1.7 * i) + 0.1 * i;
    }
    const Moments moments = depositMoments(particles, kGrid);
    double gridSum = 0.0, particleSum = 0.0, totalCharge = 0.0;
    for (int i = 0; i < kGrid.nx; ++i) {
        gridSum += moments.density.values[i] * field.values[i];
    }
    for (const Particle1D &p : particles) {
        const double charge = p.species.charge * p.weight;
        particleSum += charge * interpolate(field, p.position, kGrid);
        totalCharge += std::fabs(charge);
    }
    double fieldScale = 0.0;
    for (double value : field.values) {
        fieldScale = std::max(fieldScale, std::fabs(value));
    }
    const double tolerance =
        roundoffTolerance(2.0 * particles.size() * kShapeOperations + kGrid.nx,
                          totalCharge * fieldScale);
    REQUIRE(particleSum == Catch::Approx(gridSum).margin(tolerance));
}

TEST_CASE("The temperature is the spread around the bulk velocity",
          "[shape][temperature]") {
    // Two particles on node 3 with velocities u +- v e_x: bulk velocity u
    // and T = <m |v - u|^2> / 3 = m v^2 / 3. With v = 0 it is a cold
    // drifting beam, which must have T = 0 however fast it drifts.
    const Vector3 bulk{0.4, -0.3, 0.2};
    const double mass = 2.0;
    const double x = 3.0 * kGrid.dx;
    for (double v : {0.0, 0.5}) {
        CAPTURE(v);
        const Vector3 spread{v, 0.0, 0.0};
        const std::vector<Particle1D> particles = {
            Particle1D{x, bulk + spread, Species{1.0, mass}, 0.5},
            Particle1D{x, bulk - spread, Species{1.0, mass}, 0.5}};
        const Field temperature = depositTemperature(particles, kGrid);
        const Moments moments = depositMoments(particles, kGrid);
        // T subtracts |P|^2/M from K: round-off relative to the kinetic
        // energy m (|u|^2 + v^2), not to the (possibly zero) result.
        const double scale = mass * (dot(bulk, bulk) + v * v);
        REQUIRE(temperature.values[3] ==
                Catch::Approx(mass * v * v / 3.0)
                    .margin(roundoffTolerance(4.0 * kShapeOperations, scale)));
        REQUIRE(moments.velocity.x.values[3] ==
                Catch::Approx(bulk.x).margin(
                    roundoffTolerance(2.0 * kShapeOperations, 1.0)));
    }
}

TEST_CASE("The bulk velocity is the mean weighted by particle and shape weight",
          "[shape][deposit][bulk]") {
    const Vector3 slow{1.0, -2.0, 4.0}, fast{5.0, 2.0, 0.0};
    const Species proton{1.0, 1.0};
    const double nodeThree = 3.0 * kGrid.dx;
    const double insideCell = 3.25 * kGrid.dx;
    const double cellMiddle = 3.5 * kGrid.dx;
    // Same place, weights 1 and 3: u = (slow + 3 fast) / 4 on both nodes,
    // whatever the fraction of the cell.
    const Moments together =
        depositMoments({Particle1D{insideCell, slow, proton, 1.0},
                        Particle1D{insideCell, fast, proton, 3.0}},
                       kGrid);
    requireBulkVelocity(together, 3, Vector3{4.0, 1.0, 1.0});
    requireBulkVelocity(together, 4, Vector3{4.0, 1.0, 1.0});
    // 'fast' moved to the middle of the cell gives half of its weight to
    // node 3: u_3 = (slow + 1.5 fast) / 2.5. Node 4 only sees 'fast'.
    const Moments apart =
        depositMoments({Particle1D{nodeThree, slow, proton, 1.0},
                        Particle1D{cellMiddle, fast, proton, 3.0}},
                       kGrid);
    requireBulkVelocity(apart, 3, Vector3{3.4, 0.4, 1.6});
    requireBulkVelocity(apart, 4, fast);
}

TEST_CASE("Interpolation of a sine converges at second order in dx",
          "[shape][gather][convergence]") {
    const int coarseCells = 16;
    const double coarseDx = kSineBoxLength / coarseCells;
    // Analytic reference: no reference error to subtract.
    const double expected =
        expectedConvergenceRatio(2, std::numeric_limits<double>::infinity());
    const double tolerance =
        convergenceRatioTolerance(2, spatialTruncation(kSineK, coarseDx));
    // Upper bound of a linear interpolation error: dx^2 max|f''| / 8.
    const double bound = coarseDx * coarseDx * kSineK * kSineK / 8.0;
    for (Centering centering : {Centering::Primal, Centering::Dual}) {
        CAPTURE(centering == Centering::Dual);
        const double coarse = sineInterpolationError(coarseCells, centering);
        const double fine = sineInterpolationError(2 * coarseCells, centering);
        REQUIRE(coarse <= bound);
        REQUIRE(coarse / fine == Catch::Approx(expected).margin(tolerance));
    }
}

TEST_CASE("Dual interpolation joins nodes nx-1 and 0 across the seam",
          "[shape][gather][periodic]") {
    // The last dual node is at L - dx/2 and the first at dx/2, so x = 0 (or
    // L) is halfway between them.
    Field field = makeField(Centering::Dual, kGrid);
    field.values[kGrid.nx - 1] = 1.0;
    field.values[0] = 3.0;
    const double quarterCell = 0.25 * kGrid.dx;
    // The fraction of a cell is the difference of numbers of order nx.
    const double tolerance =
        roundoffTolerance(kShapeOperations, kGrid.nx * 3.0);
    REQUIRE(interpolate(field, kGrid.length - quarterCell, kGrid) ==
            Catch::Approx(1.5).margin(tolerance));
    REQUIRE(interpolate(field, 0.0, kGrid) ==
            Catch::Approx(2.0).margin(tolerance));
    REQUIRE(interpolate(field, kGrid.length, kGrid) ==
            Catch::Approx(2.0).margin(tolerance));
    REQUIRE(interpolate(field, quarterCell, kGrid) ==
            Catch::Approx(2.5).margin(tolerance));
}

TEST_CASE("Linear weights stay on the grid for NaN and huge positions",
          "[shape]") {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (double x : {nan, 1e300, -1e300}) {
        const LinearWeights w = linearWeights(x, Centering::Primal, kGrid);
        REQUIRE(w.leftNode == 0);
        REQUIRE(w.rightNode == 1);
    }
    REQUIRE(
        std::isnan(linearWeights(nan, Centering::Primal, kGrid).leftWeight));
}

TEST_CASE("Gathering E and B equals interpolating each component",
          "[shape][gather]") {
    VecField E = makeElectricField(kGrid);
    VecField B = makeMagneticField(kGrid);
    // A different field in each component, so a swapped one is noticed.
    double phase = 0.0;
    for (Field *f : {&E.x, &E.y, &E.z, &B.x, &B.y, &B.z}) {
        phase += 1.0;
        for (int i = 0; i < kGrid.nx; ++i) {
            f->values[i] = std::sin(1.7 * i + phase);
        }
    }
    // Both halves of a cell, both sides of the seam, and outside the box
    // (the push samples the fields before wrapping the position).
    for (double x : {0.05, 0.2, 1.37, 3.95, -0.1, 4.2}) {
        CAPTURE(x);
        const EMFields fields = gatherFields(E, B, x, kGrid);
        REQUIRE(fields.E.x == interpolate(E.x, x, kGrid));
        REQUIRE(fields.E.y == interpolate(E.y, x, kGrid));
        REQUIRE(fields.E.z == interpolate(E.z, x, kGrid));
        REQUIRE(fields.B.x == interpolate(B.x, x, kGrid));
        REQUIRE(fields.B.y == interpolate(B.y, x, kGrid));
        REQUIRE(fields.B.z == interpolate(B.z, x, kGrid));
    }
}

TEST_CASE("Empty cells give zero velocity and temperature, not NaN",
          "[shape][deposit][temperature]") {
    // One moving particle on node 3: every other node is empty.
    const std::vector<Particle1D> particles = {Particle1D{
        3.0 * kGrid.dx, Vector3{1.0, -2.0, 4.0}, Species{1.0, 1.0}, 1.0}};
    const Moments moments = depositMoments(particles, kGrid);
    const Field temperature = depositTemperature(particles, kGrid);
    for (int i = 0; i < kGrid.nx; ++i) {
        if (i == 3) {
            continue;
        }
        CAPTURE(i);
        REQUIRE(moments.density.values[i] == 0.0);
        REQUIRE(moments.velocity.x.values[i] == 0.0);
        REQUIRE(moments.velocity.y.values[i] == 0.0);
        REQUIRE(moments.velocity.z.values[i] == 0.0);
        REQUIRE(temperature.values[i] == 0.0);
    }
}
