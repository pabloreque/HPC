/*
Pablo Requeijo, November 26 2026.
HPC coursework: PIC.
Python module pic_prequeijo (pybind11): a second front end to the same
simulation code as the C++ driver (src/run_simulation.hpp), returning NumPy
arrays named like the driver's HDF5 datasets.

  import pic_prequeijo as pic
  sim = pic.HybridSimulation.from_file("examples/alfven_R.ini")
  sim.run()                        # to the file's steps= (or sim.run(100))
  history = sim.history()          # t, x_primal, x_dual, Ex, ..., Ti
  sim.save("build/results.h5", "/alfven_R")

  run = pic.run_test_particles("examples/cyclotron.ini")   # t, x, ..., vz

Every array returned is a copy: modifying it does not change the run.

The parts are in bindings_hybrid.hpp, bindings_particles.hpp and
bindings_waves.hpp.
*/
#include <pybind11/pybind11.h>

#include <H5Cpp.h>

#include "bindings_hybrid.hpp"
#include "bindings_particles.hpp"
#include "bindings_waves.hpp"

PYBIND11_MODULE(pic_prequeijo, module) {
    module.doc() = "1D3V hybrid PIC and Boris test particles (C++ core).";
    // HDF5 errors become Python exceptions: HDF5 must not print them too.
    H5::Exception::dontPrint();
    bindHybridSimulation(module);
    bindTestParticles(module);
    bindWaveFrequencies(module);
}
