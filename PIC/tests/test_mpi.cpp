/*
Pablo Requeijo, December 2 2026.
HPC coursework: PIC.
Catch2 checks of the particle decomposition on several MPI processes
(ctest runs them with mpirun, 3 processes by default): the processes own
every particle exactly once, and the moments, temperature and kinetic
energy summed over the processes equal those of one process holding all
the particles.

The two only differ in the order of the floating-point additions (each
process sums its share, then the shares are added), so they agree to
round-off. A sum of K terms in any order is within (K - 1) eps sum|terms|
of the exact sum, so two orders differ by at most 2 K eps sum|terms|.
TESTS.md gives the details.

Every process takes part in every collective call before any check:
Catch2 CHECKs do not stop a test case, so a failure on one process cannot
leave the others waiting in a collective call.
*/

#include <catch2/catch_session.hpp>
#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "grid_shape.hpp"
#include "particle_loader.hpp"
#include "run_hybrid_step.hpp"
#include "run_mpi.hpp"
#include "run_simulation.hpp"
#include "tolerances.hpp"

namespace {

// Warm plasma with a wave on 64 cells, 101 particles per cell: 6464
// particles, which no small process count divides evenly.
constexpr int kCells = 64;
constexpr double kLength = 20.0;
const PopulationSettings kPopulation{101, 1.0, 0.5, 7};
const WaveSettings kWave{1, 0.1, WaveBranch::R};
// Each primal node receives deposits from the particles of its two
// neighbouring cells.
constexpr double kTermsPerNode = 2.0 * 101.0;

const Grid1D kGrid = makeGrid(kCells, kLength);

// Every particle of the test plasma (the same on every process).
std::vector<Particle1D> allParticles() {
    return loadPlasma(kPopulation, kWave, kGrid);
}

// Largest |velocity component| of any particle.
double maxSpeedComponent(const std::vector<Particle1D> &particles) {
    double largest = 0.0;
    for (const Particle1D &p : particles) {
        largest = std::max({largest, std::fabs(p.velocity.x),
                            std::fabs(p.velocity.y), std::fabs(p.velocity.z)});
    }
    return largest;
}

// Moments of all the particles deposited by one process, without any sum
// over processes.
Moments serialMoments(const std::vector<Particle1D> &particles) {
    Moments moments = depositChargeAndFlux(particles, kGrid);
    fluxToVelocity(moments);
    return moments;
}

// Kinetic energy of all the particles summed by one process.
double serialKineticEnergy(const std::vector<Particle1D> &particles) {
    double sum = 0.0;
    for (const Particle1D &p : particles) {
        sum += 0.5 * p.weight * p.species.mass * dot(p.velocity, p.velocity);
    }
    return sum * kGrid.dx;
}

// Checks node by node that two fields differ by at most 'tolerance(i)'.
template <class Tolerance>
void checkFieldsClose(const Field &actual, const Field &expected,
                      const Tolerance &tolerance) {
    for (std::size_t i = 0; i < actual.values.size(); ++i) {
        CAPTURE(i, actual.values[i], expected.values[i]);
        CHECK(std::fabs(actual.values[i] - expected.values[i]) <= tolerance(i));
    }
}

} // namespace

TEST_CASE("The processes own every particle exactly once", "[mpi]") {
    const std::vector<Particle1D> all = allParticles();
    const std::vector<Particle1D> local = localShare(all);
    const double total = sumOverProcesses(static_cast<double>(local.size()));
    const std::size_t smallest = all.size() / processCount();
    CHECK(total == static_cast<double>(all.size()));
    CHECK(local.size() >= smallest);
    CHECK(local.size() <= smallest + 1);
}

TEST_CASE("The moments summed over the processes equal the serial deposit "
          "to round-off",
          "[mpi]") {
    const std::vector<Particle1D> all = allParticles();
    const Moments distributed = depositMoments(localShare(all), kGrid);
    const Moments serial = serialMoments(all);
    const double vmax = maxSpeedComponent(all);
    // Positive charges: sum|terms| is n itself.
    checkFieldsClose(distributed.density, serial.density, [&](std::size_t i) {
        return roundoffTolerance(2.0 * kTermsPerNode, serial.density.values[i]);
    });
    // u = F/n: the flux F is off by 2K eps n vmax and n by 2K eps n, each
    // moving u by up to 2K eps vmax, plus the rounding of the division.
    const auto velocityTolerance = [&](std::size_t) {
        return roundoffTolerance(4.0 * kTermsPerNode + 1.0, vmax);
    };
    checkFieldsClose(distributed.velocity.x, serial.velocity.x,
                     velocityTolerance);
    checkFieldsClose(distributed.velocity.y, serial.velocity.y,
                     velocityTolerance);
    checkFieldsClose(distributed.velocity.z, serial.velocity.z,
                     velocityTolerance);
}

TEST_CASE("The temperature summed over the processes equals the serial one "
          "to round-off",
          "[mpi]") {
    const std::vector<Particle1D> all = allParticles();
    const Field distributed = depositTemperature(localShare(all), kGrid);
    const Field serial =
        temperatureFromSums(depositSecondMomentSums(all, kGrid), kGrid);
    const double vmax = maxSpeedComponent(all);
    const double mass = all.front().species.mass;
    // T = (E - |P|^2/M)/(3N) is a difference: its error scales with the
    // energy sums, not with T. Each of E, |P|^2/M and N contributes at most
    // 2K eps times m vmax^2 (per particle and component), 3 components
    // each, divided by 3: 10 K eps m vmax^2 in all.
    checkFieldsClose(distributed, serial, [&](std::size_t) {
        return roundoffTolerance(10.0 * kTermsPerNode, mass * vmax * vmax);
    });
}

TEST_CASE("The kinetic energy summed over the processes equals the serial "
          "one to round-off",
          "[mpi]") {
    const std::vector<Particle1D> all = allParticles();
    const HybridState state{kGrid, VecField{}, VecField{}, localShare(all),
                            Moments{}};
    const double distributed = kineticEnergy(state);
    const double serial = serialKineticEnergy(all);
    // Positive terms, one per particle.
    CHECK(std::fabs(distributed - serial) <=
          roundoffTolerance(2.0 * static_cast<double>(all.size()), serial));
}

// Runs the Catch2 session inside an MPI session, so every test can make
// collective calls.
int main(int argc, char *argv[]) {
    const MpiSession mpi(argc, argv);
    return Catch::Session().run(argc, argv);
}
